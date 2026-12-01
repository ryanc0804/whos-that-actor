"""Test-set labeling tool.

Paste/drop screenshots, tag which show (and optionally season/episode) they're from, and pick
the actor for every detected face from that show's cast. Labels go to <dir>/labels.json
(autosaved on every click); screenshots go to <dir>/images/.

Run with:  uv run wta label            (then open http://127.0.0.1:8770)
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .. import config
from ..tmdb import TMDb

STATIC = Path(__file__).parent / "static"
DEFAULT_DIR = config.ROOT / "testset"

# Detection settings used to propose face boxes. A larger det_size than the default 640 so
# small background faces in 1080p frames are still proposed; faces under MIN_SIZE px are
# dropped because nothing can recognize them anyway.
DET_SIZE = 960
MIN_SIZE = 20

STATUSES = {None, "actor", "extra", "unsure", "not_face"}
TAGS = ["profile", "dark", "blur", "occluded", "makeup", "age_gap"]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    """labels.json + images/ + emb/ (face embeddings, only used for suggestions)."""

    def __init__(self, root: Path):
        self.root = root
        self.images = root / "images"
        self.emb = root / "emb"
        self.file = root / "labels.json"
        self.images.mkdir(parents=True, exist_ok=True)
        self.emb.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.data = json.loads(self.file.read_text()) if self.file.exists() else {"version": 1, "images": {}}

    def save(self):
        with self.lock:
            tmp = self.file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1))
            tmp.replace(self.file)

    def get(self, image_id: str) -> dict:
        rec = self.data["images"].get(image_id)
        if not rec:
            raise HTTPException(404, "no such image")
        return rec


class Models:
    """Face engine + gallery, loaded lazily (and the gallery reloaded when rebuilt)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._engine = None
        self._gallery = None
        self._gallery_mtime = None

    def engine(self):
        with self._lock:
            if self._engine is None:
                from ..faces import FaceEngine

                self._engine = FaceEngine(det_size=DET_SIZE)
            return self._engine

    def gallery(self):
        from ..gallery import GALLERY
        from ..match import Gallery

        if not GALLERY.exists():
            return None
        with self._lock:
            m = GALLERY.stat().st_mtime
            if self._gallery is None or m != self._gallery_mtime:
                self._gallery = Gallery()
                self._gallery_mtime = m
            return self._gallery


def cast_for(tmdb: TMDb, show: dict | None, season=None, episode=None) -> list[dict]:
    """Cast list, most specific first: the episode's credits (incl. guest stars), then the
    season's, then the whole show's. Each person appears once."""
    if not show:
        return []
    out, seen = [], set()

    def add(people, scope):
        for c in people:
            if c["id"] in seen:
                continue
            seen.add(c["id"])
            roles = c.get("roles") or [{"character": c.get("character"), "episode_count": None}]
            out.append({
                "id": c["id"], "name": c.get("name"), "profile_path": c.get("profile_path"),
                "character": " / ".join(r.get("character") or "" for r in roles if r.get("character"))[:80],
                "episodes": c.get("total_episode_count"), "scope": scope,
            })

    if show["media"] == "movie":
        add(tmdb.movie_cast(show["id"]), "movie")
        return out
    sid = show["id"]
    if season not in (None, "") and episode not in (None, ""):
        ep = tmdb.get(f"/tv/{sid}/season/{int(season)}/episode/{int(episode)}/credits")
        add(ep.get("cast", []) + ep.get("guest_stars", []), "episode")
    if season not in (None, ""):
        add(sorted(tmdb.get(f"/tv/{sid}/season/{int(season)}/aggregate_credits").get("cast", []),
                   key=lambda c: -(c.get("total_episode_count") or 0)), "season")
    add(sorted(tmdb.tv_cast(sid), key=lambda c: -(c.get("total_episode_count") or 0)), "show")
    return out


def create_app(root: Path = DEFAULT_DIR) -> FastAPI:
    app = FastAPI(title="Who's That Actor? test-set labeler")
    store = Store(root)
    models = Models()
    tmdb = TMDb()

    def summary(rec):
        faces = [f for f in rec["faces"] if f["status"] != "not_face"]
        return {
            "id": rec["id"], "added": rec["added"], "show": rec.get("show"),
            "season": rec.get("season"), "episode": rec.get("episode"),
            "n_faces": len(faces), "n_done": sum(f["status"] is not None for f in faces),
            "n_actor": sum(f["status"] == "actor" for f in faces),
        }

    # ---- pages / files -------------------------------------------------------------
    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/images/{image_id}/file")
    def image_file(image_id: str):
        return FileResponse(store.images / store.get(image_id)["file"])

    # ---- state -----------------------------------------------------------------------
    @app.get("/api/state")
    def state():
        recs = sorted(store.data["images"].values(), key=lambda r: r["added"])
        faces = [f for r in recs for f in r["faces"] if f["status"] != "not_face"]
        shows = {}
        for r in recs:
            if r.get("show"):
                n = sum(f["status"] == "actor" for f in r["faces"])
                shows[r["show"]["name"]] = shows.get(r["show"]["name"], 0) + n
        return {
            "images": [summary(r) for r in recs],
            "stats": {
                "images": len(recs),
                "faces": len(faces),
                "labeled_actor": sum(f["status"] == "actor" for f in faces),
                "unlabeled": sum(f["status"] is None for f in faces),
                "missed_faces": sum(r.get("missed_faces", 0) for r in recs),
                "per_show": shows,
            },
            "tags": TAGS,
        }

    # ---- upload ----------------------------------------------------------------------
    @app.post("/api/images")
    async def upload(file: UploadFile = File(...), show: str = Form(""),
                     season: str = Form(""), episode: str = Form("")):
        raw = await file.read()
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, "not an image")
        image_id = hashlib.sha1(raw).hexdigest()[:12]
        if image_id in store.data["images"]:
            return {"record": store.data["images"][image_id], "duplicate": True}
        ext = Path(file.filename or "").suffix.lower()
        ext = ext if ext in (".png", ".jpg", ".jpeg", ".webp") else ".png"
        (store.images / f"{image_id}{ext}").write_bytes(raw)

        faces = [f for f in models.engine().faces(img) if f.size >= MIN_SIZE]
        np.save(store.emb / f"{image_id}.npy", np.array([f.embedding for f in faces], np.float32).reshape(-1, 512))
        rec = {
            "id": image_id, "file": f"{image_id}{ext}", "added": _now(),
            "original_name": file.filename, "width": img.shape[1], "height": img.shape[0],
            "show": json.loads(show) if show else None,
            "season": int(season) if season.strip() else None,
            "episode": int(episode) if episode.strip() else None,
            "missed_faces": 0, "notes": "",
            "faces": [{
                "bbox": [round(float(v), 1) for v in f.bbox], "det_score": round(f.det_score, 3),
                "size": round(f.size, 1), "status": None, "person_id": None, "name": None, "tags": [],
            } for f in faces],
        }
        store.data["images"][image_id] = rec
        store.save()
        return {"record": rec, "duplicate": False}

    # ---- one image -------------------------------------------------------------------
    @app.get("/api/images/{image_id}")
    def get_image(image_id: str):
        rec = store.get(image_id)
        suggestions = [[] for _ in rec["faces"]]
        g = models.gallery()
        emb_file = store.emb / f"{image_id}.npy"
        if g is not None and rec.get("show") and emb_file.exists():
            cast_ids = {c["id"] for c in cast_for(tmdb, rec["show"], rec.get("season"), rec.get("episode"))}
            rows = g.rows_for(cast_ids)
            emb = np.load(emb_file)
            if len(rows):
                for i, e in enumerate(emb[: len(rec["faces"])]):
                    suggestions[i] = [{"id": m.person_id, "name": m.name, "score": round(m.score, 3),
                                       "profile_path": m.profile_path}
                                      for m in g.top_k(g.scores(e), 3, rows)]
        return {"record": rec, "suggestions": suggestions}

    @app.put("/api/images/{image_id}")
    def update_image(image_id: str, body: dict = Body(...)):
        rec = store.get(image_id)
        for key in ("show", "season", "episode", "missed_faces", "notes"):
            if key in body:
                rec[key] = body[key]
        for i, upd in (body.get("faces") or {}).items():
            face = rec["faces"][int(i)]
            if "status" in upd:
                if upd["status"] not in STATUSES:
                    raise HTTPException(400, f"bad status {upd['status']}")
                face["status"] = upd["status"]
                if upd["status"] != "actor":
                    face["person_id"] = face["name"] = None
            if "person_id" in upd:
                face["person_id"], face["name"] = upd["person_id"], upd.get("name")
                face["status"] = "actor" if upd["person_id"] else face["status"]
            if "tags" in upd:
                face["tags"] = [t for t in upd["tags"] if t in TAGS]
        rec["updated"] = _now()
        store.save()
        return {"record": rec, "summary": summary(rec)}

    @app.delete("/api/images/{image_id}")
    def delete_image(image_id: str):
        rec = store.get(image_id)
        del store.data["images"][image_id]
        store.save()
        (store.images / rec["file"]).unlink(missing_ok=True)
        (store.emb / f"{image_id}.npy").unlink(missing_ok=True)
        return {"ok": True}

    # ---- TMDb lookups ----------------------------------------------------------------
    @app.get("/api/search/show")
    def search_show(q: str):
        tv = [{"media": "tv", "id": r["id"], "name": r["name"], "year": (r.get("first_air_date") or "")[:4],
               "poster_path": r.get("poster_path"), "popularity": r.get("popularity", 0)}
              for r in tmdb.search_tv(q)[:8]]
        mv = [{"media": "movie", "id": r["id"], "name": r["title"], "year": (r.get("release_date") or "")[:4],
               "poster_path": r.get("poster_path"), "popularity": r.get("popularity", 0)}
              for r in tmdb.search_movie(q)[:5]]
        return sorted(tv + mv, key=lambda r: -r["popularity"])

    @app.get("/api/cast")
    def cast(media: str, id: int, season: int | None = None, episode: int | None = None):
        people = cast_for(tmdb, {"media": media, "id": id}, season, episode)
        g = models.gallery()
        for p in people:
            p["in_gallery"] = bool(g and p["id"] in g.row)
        return people

    @app.get("/api/search/person")
    def search_person(q: str):
        res = tmdb.get("/search/person", query=q, include_adult="false").get("results", [])
        return [{"id": r["id"], "name": r["name"], "profile_path": r.get("profile_path"),
                 "character": ", ".join(k.get("title") or k.get("name") or "" for k in r.get("known_for", [])[:2])}
                for r in res[:10]]

    return app
