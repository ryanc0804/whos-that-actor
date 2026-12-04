"""Web app: paste a screenshot, get each face's top-5 actors, their filmographies, and the likely show.

FastAPI + one static page (static/index.html). Everything runs in this process: face detection
and matching (InsightFace), the scene classifier (ONNX) and show inference. Actor photos and
posters load from TMDb's image CDN and filmographies come from the gallery's TMDb credits, so no
TMDb API key is needed at runtime.

    GET  /                    the page
    POST /api/identify        multipart "image" (+ optional "shows", "scene" = 0/1) -> faces + titles
    GET  /api/person/{id}     one gallery actor's filmography
    GET  /api/health          what's loaded
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

STATIC = Path(__file__).parent / "static"
MAX_BYTES = 20 * 1024 * 1024
MAX_SIDE = 1920  # larger screenshots are downscaled first (faces stay well above the detector's minimum)
DET_SIZE = 640


class Pipeline:
    """Everything the app needs, loaded once."""

    def __init__(self, det_size: int = DET_SIZE):
        from ..faces import FaceEngine
        from ..match import Gallery
        from ..scene.infer import MODEL_DIR, SceneClassifier
        from ..shows import ShowIndex

        t = time.perf_counter()
        self.gallery = Gallery()
        self.engine = FaceEngine(det_size=det_size)
        self.clf = SceneClassifier() if (MODEL_DIR / "model.onnx").exists() else None
        self.index = ShowIndex(self.gallery, extra_titles=self.clf.titles() if self.clf else None)
        self.posters: dict[str, str] = {}
        for p in self.gallery.people.values():
            for c in p.get("credits", []):
                if c.get("poster_path") and c.get("media_type") in ("tv", "movie"):
                    self.posters.setdefault(f"{c['media_type']}:{c['id']}", c["poster_path"])
        self.lock = threading.Lock()
        self.load_seconds = round(time.perf_counter() - t, 1)

    def run(self, img: np.ndarray, use_shows: bool = True, use_scene: bool = True) -> dict:
        from ..match import DEFAULT_THRESHOLD, identify
        from ..shows import infer_shows, scene_evidence

        t0 = time.perf_counter()
        with self.lock:
            results = identify(img, self.engine, self.gallery, k=5, threshold=DEFAULT_THRESHOLD)
            t_faces = time.perf_counter()
            scene_top, inf, scene = [], None, None
            if use_shows and use_scene and self.clf:
                probs = self.clf.probs(img, [r.bbox for r in results])
                scene = scene_evidence(self.index, probs, self.clf.keys, self.clf.class_prior)
                scene_top = [{"key": s.key, "title": s.name, "year": s.year, "prob": round(s.prob, 4)}
                             for s in self.clf.top_k(probs, 3)]
            if use_shows and (results or scene is not None):
                inf = infer_shows(results, self.index, k=5, scene=scene)
        t_end = time.perf_counter()

        people = self.gallery.people
        faces = []
        for r in results:
            faces.append({
                "bbox": r.bbox, "size": r.size, "det_score": r.det_score, "unknown": bool(r.unknown),
                "p_out": None if r.p_out is None else round(r.p_out, 4),
                "matches": [{
                    "person_id": m.person_id, "name": m.name, "score": round(m.score, 4),
                    "prob": None if m.prob is None else round(m.prob, 4), "profile_path": m.profile_path,
                    "known_for": [c["title"] for c in acting_credits(people.get(str(m.person_id), {}))][:3],
                } for m in r.matches],
            })
        titles = []
        if inf:
            for t in inf.titles[:3]:
                titles.append({"key": t.key, "title": t.title, "year": t.year, "media_type": t.media_type, "id": t.id,
                               "prob": round(t.prob, 4), "poster_path": self.posters.get(t.key),
                               "support": {str(i): name for i, (_, name) in t.support.items()}})
        return {
            "image": {"width": int(img.shape[1]), "height": int(img.shape[0])},
            "faces": faces,
            "titles": titles,
            "p_other": None if inf is None else round(inf.p_other, 4),
            "reranked": bool(inf and inf.reranked),
            "scene": scene_top,
            "timing_ms": {"faces": round(1000 * (t_faces - t0)), "total": round(1000 * (t_end - t0))},
        }

    def person(self, pid: int) -> dict:
        p = self.gallery.people.get(str(pid))
        if not p:
            raise HTTPException(404, "not in the gallery")
        credits = [{"key": c["key"], "media_type": c["media_type"], "id": c["id"], "title": c.get("title"),
                    "year": c.get("year"), "character": c.get("character") or "", "episodes": c.get("episodes"),
                    "popularity": c.get("popularity") or 0, "poster_path": c.get("poster_path")}
                   for c in acting_credits(p)]
        return {"id": pid, "name": p.get("name"), "profile_path": p.get("profile_path"),
                "tmdb_url": f"https://www.themoviedb.org/person/{pid}", "credits": credits}


def acting_credits(person: dict) -> list[dict]:
    """A gallery actor's TV/movie acting credits, most popular first: no self/host/voice credits,
    no cameos as themselves, each title once (with "key" added)."""
    name = (person.get("name") or "").strip().lower()
    seen, out = set(), []
    for c in person.get("credits", []):
        key = f"{c.get('media_type')}:{c.get('id')}"
        if c.get("self") or c.get("media_type") not in ("tv", "movie") or key in seen:
            continue
        if name and (c.get("character") or "").strip().lower() == name:
            continue
        seen.add(key)
        out.append(c | {"key": key})
    return out


def decode(raw: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "could not read that image (PNG, JPEG or WebP)")
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


def create_app(pipeline: Pipeline | None = None) -> FastAPI:
    app = FastAPI(title="Who's That Actor?", docs_url=None, redoc_url=None)
    pipe = pipeline or Pipeline()

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/health")
    def health():
        return {"ok": True, "actors": len(pipe.gallery), "titles": len(pipe.index),
                "scene_classifier": pipe.clf is not None, "load_seconds": pipe.load_seconds}

    @app.post("/api/identify")
    def identify_route(image: UploadFile = File(...), shows: int = Form(1), scene: int = Form(1)):
        raw = image.file.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise HTTPException(413, "image over 20 MB")
        return pipe.run(decode(raw), use_shows=bool(shows), use_scene=bool(scene))

    @app.get("/api/person/{pid}")
    def person(pid: int):
        return pipe.person(pid)

    return app
