"""Test-set labeling tool.

Paste/drop screenshots, tag which show (and optionally season/episode) they're from, and pick
the actor for every detected face from that show's cast. Labels go to <dir>/labels.json
(autosaved on every click); screenshots go to <dir>/images/.

Run with:  uv run wta label            (then open http://127.0.0.1:8770)

FastAPI app with one static page (static/index.html). Unlike the web app it needs TMDb
credentials (show search and cast lists come from the TMDb API) and it writes to disk.

    GET    /                          the page
    GET    /api/state                 every screenshot's summary + overall counts
    POST   /api/images                upload a screenshot (detects its faces)
    GET    /api/images/{id}           one screenshot's record + per-face suggestions
    PUT    /api/images/{id}           update its show / season / episode / notes / face labels
    DELETE /api/images/{id}           remove it, its labels and its embeddings
    GET    /api/images/{id}/file      the screenshot itself
    GET    /api/search/show?q=        TMDb TV + movie search
    GET    /api/cast?media=&id=       cast list (episode, season, then show credits)
    GET    /api/search/person?q=      TMDb person search, for actors missing from the cast list

labels.json layout: {"version": 1, "images": {id: record}}, where a record holds the file name,
size, show ({media, id, name, year}), season, episode, missed_faces, notes, and one entry per
detected face: bbox, det_score, size, status (None = not labeled yet, or one of STATUSES),
person_id, name and tags.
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

# face status: None = not labeled yet; "actor" = person_id/name set; "extra" = uncredited background
# person; "unsure" = labeler can't tell; "not_face" = false detection (excluded from the counts)
STATUSES = {None, "actor", "extra", "unsure", "not_face"}
# difficulty tags a face can carry; the evaluation reports accuracy per tag
TAGS = ["profile", "dark", "blur", "occluded", "makeup", "age_gap"]


def _now():
    """Current UTC time as an ISO 8601 string to the second (e.g. "2026-01-31T12:00:00+00:00")."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    """labels.json + images/ + emb/ (face embeddings, only used for suggestions).

    The whole label file is kept in memory (data) and rewritten after every change.

    Attributes:
        root: The test-set folder.
        images: Folder of the uploaded screenshots, named <id><ext>.
        emb: Folder of per-screenshot face embeddings, <id>.npy (one 512-d row per detected face).
        file: Path of labels.json.
        lock: Serializes writes of labels.json.
        data: The parsed labels.json ({"version": 1, "images": {id: record}}).
    """

    def __init__(self, root: Path):
        """Create the folders if needed and load labels.json (or start an empty one).

        Args:
            root: The test-set folder.
        """
        self.root = root
        self.images = root / "images"
        self.emb = root / "emb"
        self.file = root / "labels.json"
        self.images.mkdir(parents=True, exist_ok=True)
        self.emb.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.data = json.loads(self.file.read_text()) if self.file.exists() else {"version": 1, "images": {}}

    def save(self):
        """Write data to labels.json atomically (temp file, then rename) so a crash can't truncate it."""
        with self.lock:
            tmp = self.file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1))
            tmp.replace(self.file)

    def get(self, image_id: str) -> dict:
        """One screenshot's record (the live dict: changes to it are saved by the next save()).

        Args:
            image_id: The screenshot id (first 12 hex digits of the file's SHA-1).

        Returns:
            The record from labels.json.

        Raises:
            HTTPException: 404 if there is no screenshot with that id.
        """
        rec = self.data["images"].get(image_id)
        if not rec:
            raise HTTPException(404, "no such image")
        return rec


class Models:
    """Face engine + gallery, loaded lazily (and the gallery reloaded when rebuilt).

    Loading is deferred to the first request that needs them, so the page opens immediately.
    """

    def __init__(self):
        """Start with nothing loaded."""
        self._lock = threading.Lock()
        self._engine = None
        self._gallery = None
        self._gallery_mtime = None

    def engine(self):
        """The face engine (SCRFD + ArcFace at DET_SIZE), created on first use.

        Returns:
            The shared faces.FaceEngine.
        """
        with self._lock:
            if self._engine is None:
                from ..faces import FaceEngine

                self._engine = FaceEngine(det_size=DET_SIZE)
            return self._engine

    def gallery(self):
        """The actor gallery, used only for suggestions and the "not in gallery" badges.

        Reloaded whenever gallery.npz has changed on disk (e.g. after `wta gallery` ran while the
        labeler was open).

        Returns:
            The current match.Gallery, or None if no gallery has been built yet.
        """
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
    season's, then the whole show's. Each person appears once.

    Season and show lists are sorted by number of episodes. For a movie it is just the film's cast.
    The episode credits are only used when the season is known as well.

    Args:
        tmdb: TMDb client (responses are cached on disk).
        show: {"media": "tv" | "movie", "id": TMDb id, ...}, or None (no show picked).
        season: Season number, or None / "" if unknown.
        episode: Episode number within the season, or None / "" if unknown.

    Returns:
        One dict per person: id, name, profile_path, character (all their characters in that scope
        joined with " / ", at most 80 characters), episodes (total episode count; None for episode
        and movie credits) and scope ("episode", "season", "show" or "movie": where they were found).
    """
    if not show:
        return []
    out, seen = [], set()

    def add(people, scope):
        """Append the people not listed yet, tagged with the scope they came from.

        Args:
            people: TMDb cast entries: aggregate credits (with "roles") or plain credits (with
                "character").
            scope: Label stored in each new entry's "scope".
        """
        for c in people:
            if c["id"] in seen:
                continue
            seen.add(c["id"])
            # aggregate credits list several roles per person; plain credits have one "character"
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
    # 1. this episode's main cast and guest stars (only addressable with the season number)
    if season not in (None, "") and episode not in (None, ""):
        ep = tmdb.get(f"/tv/{sid}/season/{int(season)}/episode/{int(episode)}/credits")
        add(ep.get("cast", []) + ep.get("guest_stars", []), "episode")
    # 2. everyone in this season, most episodes first
    if season not in (None, ""):
        add(sorted(tmdb.get(f"/tv/{sid}/season/{int(season)}/aggregate_credits").get("cast", []),
                   key=lambda c: -(c.get("total_episode_count") or 0)), "season")
    # 3. everyone in any season of the show, most episodes first
    add(sorted(tmdb.tv_cast(sid), key=lambda c: -(c.get("total_episode_count") or 0)), "show")
    return out


def create_app(root: Path = DEFAULT_DIR) -> FastAPI:
    """Build the labeling app: the label store, the lazily loaded models and the routes.

    Args:
        root: Test-set folder holding labels.json, images/ and emb/ (created if missing).

    Returns:
        The FastAPI application.

    Raises:
        tmdb.TMDbError: If no TMDb credentials are configured (TMDB_READ_TOKEN or TMDB_API_KEY).
    """
    app = FastAPI(title="Who's That Actor? test-set labeler")
    store = Store(root)
    models = Models()
    tmdb = TMDb()

    def summary(rec):
        """Compact per-screenshot info for the sidebar.

        Faces marked "not_face" are left out of every count.

        Args:
            rec: One screenshot's record.

        Returns:
            {id, added, show, season, episode, n_faces, n_done (faces with any status), n_actor
            (faces labeled with an actor)}.
        """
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
        """GET /: the labeling page (static/index.html)."""
        return FileResponse(STATIC / "index.html")

    @app.get("/api/images/{image_id}/file")
    def image_file(image_id: str):
        """GET /api/images/{image_id}/file: the screenshot file as uploaded.

        Raises:
            HTTPException: 404 for an unknown id.
        """
        return FileResponse(store.images / store.get(image_id)["file"])

    # ---- state -----------------------------------------------------------------------
    @app.get("/api/state")
    def state():
        """GET /api/state: every screenshot's summary and the overall progress.

        Returns:
            {"images": [summary(), oldest first], "stats": {images, faces (excluding "not_face"),
            labeled_actor, unlabeled, missed_faces (sum of the per-screenshot counts), per_show
            (show name -> faces labeled with an actor)}, "tags": TAGS}.
        """
        recs = sorted(store.data["images"].values(), key=lambda r: r["added"])
        faces = [f for r in recs for f in r["faces"] if f["status"] != "not_face"]
        # labeled actor faces per show name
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
        """POST /api/images: add a screenshot, detect its faces and create its record.

        The id is the first 12 hex digits of the file's SHA-1, so uploading the same file twice
        returns the existing record instead of adding a copy.

        Args:
            file: Multipart image file.
            show: Form field: the show as JSON ({media, id, name, year}), or "" for none yet.
            season: Form field: season number, or "".
            episode: Form field: episode number, or "".

        Returns:
            {"record": the screenshot's record, "duplicate": whether it was already there}.

        Raises:
            HTTPException: 400 if the file is not a readable image.
        """
        raw = await file.read()
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, "not an image")
        # content hash as id: the same screenshot can't be added twice
        image_id = hashlib.sha1(raw).hexdigest()[:12]
        if image_id in store.data["images"]:
            return {"record": store.data["images"][image_id], "duplicate": True}
        # save the original bytes (pasted images have no usable extension: stored as .png)
        ext = Path(file.filename or "").suffix.lower()
        ext = ext if ext in (".png", ".jpg", ".jpeg", ".webp") else ".png"
        (store.images / f"{image_id}{ext}").write_bytes(raw)

        # detect faces; their embeddings are kept (row i = face i) for the cast suggestions
        faces = [f for f in models.engine().faces(img) if f.size >= MIN_SIZE]
        np.save(store.emb / f"{image_id}.npy", np.array([f.embedding for f in faces], np.float32).reshape(-1, 512))
        # new record: every face starts unlabeled (status None)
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
        """GET /api/images/{image_id}: one screenshot's record and per-face actor suggestions.

        Suggestions are each face's 3 most similar gallery actors among the cast of the screenshot's
        show (episode, season and show credits), by cosine to the face's stored embedding. They are
        empty when there is no gallery, no show set, or no embeddings file.

        Returns:
            {"record": the record, "suggestions": one list per face of {id, name, score,
            profile_path}}.

        Raises:
            HTTPException: 404 for an unknown id.
        """
        rec = store.get(image_id)
        suggestions = [[] for _ in rec["faces"]]
        g = models.gallery()
        emb_file = store.emb / f"{image_id}.npy"
        if g is not None and rec.get("show") and emb_file.exists():
            # gallery rows of the cast members that are in the gallery
            cast_ids = {c["id"] for c in cast_for(tmdb, rec["show"], rec.get("season"), rec.get("episode"))}
            rows = g.rows_for(cast_ids)
            emb = np.load(emb_file)
            if len(rows):
                # top 3 within the cast for each face (embedding row i belongs to face i)
                for i, e in enumerate(emb[: len(rec["faces"])]):
                    suggestions[i] = [{"id": m.person_id, "name": m.name, "score": round(m.score, 3),
                                       "profile_path": m.profile_path}
                                      for m in g.top_k(g.scores(e), 3, rows)]
        return {"record": rec, "suggestions": suggestions}

    @app.put("/api/images/{image_id}")
    def update_image(image_id: str, body: dict = Body(...)):
        """PUT /api/images/{image_id}: change a screenshot's fields and face labels (autosave).

        Only the fields present in the body change. Setting a face's status to anything other than
        "actor" clears its person; setting a person_id marks the face as "actor".

        Args:
            image_id: The screenshot id (path parameter).
            body: JSON object with any of show, season, episode, missed_faces, notes, and faces:
                {face index (string): {status?, person_id?, name?, tags?}}.

        Returns:
            {"record": the updated record, "summary": its summary() for the sidebar}.

        Raises:
            HTTPException: 404 for an unknown id, 400 for a status not in STATUSES.
        """
        rec = store.get(image_id)
        # screenshot-level fields are copied as given
        for key in ("show", "season", "episode", "missed_faces", "notes"):
            if key in body:
                rec[key] = body[key]
        # per-face updates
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
                # unknown tags are ignored
                face["tags"] = [t for t in upd["tags"] if t in TAGS]
        rec["updated"] = _now()
        store.save()
        return {"record": rec, "summary": summary(rec)}

    @app.delete("/api/images/{image_id}")
    def delete_image(image_id: str):
        """DELETE /api/images/{image_id}: remove a screenshot's record, its file and its embeddings.

        Returns:
            {"ok": true}.

        Raises:
            HTTPException: 404 for an unknown id.
        """
        rec = store.get(image_id)
        del store.data["images"][image_id]
        store.save()
        (store.images / rec["file"]).unlink(missing_ok=True)
        (store.emb / f"{image_id}.npy").unlink(missing_ok=True)
        return {"ok": True}

    # ---- TMDb lookups ----------------------------------------------------------------
    @app.get("/api/search/show")
    def search_show(q: str):
        """GET /api/search/show?q=: TV shows and movies matching a title, for the show picker.

        Args:
            q: Search text.

        Returns:
            Up to 8 TV and 5 movie results merged and sorted by TMDb popularity, each
            {media, id, name, year (as a string, "" if unknown), poster_path, popularity}.
        """
        tv = [{"media": "tv", "id": r["id"], "name": r["name"], "year": (r.get("first_air_date") or "")[:4],
               "poster_path": r.get("poster_path"), "popularity": r.get("popularity", 0)}
              for r in tmdb.search_tv(q)[:8]]
        mv = [{"media": "movie", "id": r["id"], "name": r["title"], "year": (r.get("release_date") or "")[:4],
               "poster_path": r.get("poster_path"), "popularity": r.get("popularity", 0)}
              for r in tmdb.search_movie(q)[:5]]
        return sorted(tv + mv, key=lambda r: -r["popularity"])

    @app.get("/api/cast")
    def cast(media: str, id: int, season: int | None = None, episode: int | None = None):
        """GET /api/cast: the cast list for the right-hand panel.

        Args:
            media: "tv" or "movie".
            id: TMDb id of the show or movie.
            season: Optional season number.
            episode: Optional episode number (used only together with season).

        Returns:
            cast_for()'s list, each entry with "in_gallery" added (whether the model can match them).
        """
        people = cast_for(tmdb, {"media": media, "id": id}, season, episode)
        g = models.gallery()
        for p in people:
            p["in_gallery"] = bool(g and p["id"] in g.row)
        return people

    @app.get("/api/search/person")
    def search_person(q: str):
        """GET /api/search/person?q=: any TMDb person, for actors missing from the cast list.

        Args:
            q: Name to search for.

        Returns:
            Up to 10 results, each {id, name, profile_path, character}, where "character" holds the
            person's first two known-for titles (shown on the line where the cast list shows the
            character).
        """
        res = tmdb.get("/search/person", query=q, include_adult="false").get("results", [])
        return [{"id": r["id"], "name": r["name"], "profile_path": r.get("profile_path"),
                 "character": ", ".join(k.get("title") or k.get("name") or "" for k in r.get("known_for", [])[:2])}
                for r in res[:10]]

    return app
