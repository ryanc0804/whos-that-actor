"""Web app: paste a screenshot, get each face's top-5 actors, their filmographies, and the likely show.

FastAPI + one static page (static/index.html). Everything runs in this process: face detection
and matching (InsightFace), the scene classifier (ONNX) and show inference. Actor photos and
posters load from TMDb's image CDN and filmographies come from the gallery's TMDb credits, so no
TMDb API key is needed at runtime.

    GET  /                    the page
    POST /api/identify        multipart "image" (+ optional "shows", "scene" = 0/1 and "title", a
                              title key the user named) -> faces + titles
    GET  /api/titles?q=...    titles whose name contains q (the page's show box)
    GET  /api/person/{id}     one gallery actor's filmography
    GET  /api/health          what's loaded

The models are loaded once, when the app is created (Pipeline), and shared by all requests;
uploaded images are decoded in memory and never written to disk.
"""

from __future__ import annotations

import heapq
import threading
import time
import unicodedata
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

STATIC = Path(__file__).parent / "static"
MAX_BYTES = 20 * 1024 * 1024  # upload size limit (20 MB)
MAX_SIDE = 1920  # larger screenshots are downscaled first (faces stay well above the detector's minimum)
DET_SIZE = 640  # face detector input size (px), the InsightFace default


class Pipeline:
    """Everything the app needs, loaded once.

    Holds the gallery (actor templates + TMDb metadata), the face engine (SCRFD + ArcFace), the scene
    classifier if a trained model exists, the title index used for show inference, and a poster
    lookup for the titles. A lock serializes requests through the models.

    Attributes:
        gallery: match.Gallery with every actor's template and TMDb record (name, photo, credits).
        engine: faces.FaceEngine used for detection and embeddings.
        clf: scene.infer.SceneClassifier, or None when data/scene/model/model.onnx is missing (the
            show is then guessed from the faces only).
        index: shows.ShowIndex over every title credited to a gallery actor, plus the classifier's shows.
        posters: "media_type:id" -> TMDb poster path, taken from the gallery's credits.
        search: TitleSearch over the index's titles (GET /api/titles).
        lock: threading.Lock held while a request runs the models.
        load_seconds: How long loading took (reported by /api/health).
    """

    def __init__(self, det_size: int = DET_SIZE):
        """Load the gallery and all models (takes a few seconds; done once per process).

        Args:
            det_size: Input size of the face detector in pixels.
        """
        from ..faces import FaceEngine
        from ..match import Gallery
        from ..scene.infer import MODEL_DIR, SceneClassifier
        from ..shows import ShowIndex

        t = time.perf_counter()
        self.gallery = Gallery()
        self.engine = FaceEngine(det_size=det_size)
        # the scene classifier is optional: without it the show is inferred from the faces alone
        self.clf = SceneClassifier() if (MODEL_DIR / "model.onnx").exists() else None
        self.index = ShowIndex(self.gallery, extra_titles=self.clf.titles() if self.clf else None)
        # poster per title, from any gallery actor's credit of it (first one seen wins); titles that
        # only come from the scene classifier have no poster here
        self.posters: dict[str, str] = {}
        for p in self.gallery.people.values():
            for c in p.get("credits", []):
                if c.get("poster_path") and c.get("media_type") in ("tv", "movie"):
                    self.posters.setdefault(f"{c['media_type']}:{c['id']}", c["poster_path"])
        self.search = TitleSearch(self.index.meta, self.index.cast_size, self.posters)
        self.lock = threading.Lock()
        self.load_seconds = round(time.perf_counter() - t, 1)

    def run(self, img: np.ndarray, use_shows: bool = True, use_scene: bool = True,
            title: str | None = None) -> dict:
        """Identify every face in one image and infer the likely title (the /api/identify response).

        Steps: detect and match the faces against the gallery (top 5 by cosine), run the scene
        classifier with the faces greyed out, combine both into P(title) and re-rank each face's
        matches by it (shows.infer_shows), then convert everything to plain JSON.

        Args:
            img: BGR image (already decoded and downscaled by decode()).
            use_shows: Infer the title and re-rank the faces by it ("show context" switch on the page).
            use_scene: Also use the scene classifier for the title (only applies when use_shows is on).
            title: Key of a title the user named ("tv:1402"), or None. It gets most of the title prior
                (shows.hinted_prior), and even a single face is re-ranked by it. Must be in self.index;
                only applies when use_shows is on.

        Returns:
            A JSON-ready dict:
                image: {width, height} of img, the coordinate system of every bbox.
                faces: one per detected face, largest first: bbox [x1, y1, x2, y2], size (shorter box
                    side, px), det_score, unknown (probably not in the gallery), p_out (P(not in the
                    gallery) after re-ranking, else None) and matches (top 5: person_id, name, score
                    = raw cosine, prob = posterior after re-ranking or None, profile_path, known_for =
                    up to 3 of the actor's most popular titles).
                titles: up to 3 likely titles: key ("tv:1399"), title, year, media_type, id, prob,
                    poster_path, and support (face index as a string -> name of that face's likely cast
                    member in the title).
                p_other: P(none of these titles), or None when show inference did not run.
                reranked: Whether the faces' matches were re-ranked by the title guess.
                scene: The scene classifier's own top 3 ({key, title, year, prob}); empty if not used.
                hint: The named title ({key, title, year, media_type}) if one was used, else None.
                timing_ms: {faces: detection + matching, total: everything under the lock}.
        """
        from ..match import DEFAULT_THRESHOLD, identify
        from ..shows import (
            MIN_FACES,
            P_OTHER,
            hinted_prior,
            infer_shows,
            scene_evidence,
        )

        # a named title replaces the popularity prior, and is evidence enough to re-rank a lone face
        log_prior, p_other, min_faces, hint = None, P_OTHER, MIN_FACES, None
        if use_shows and title:
            log_prior, p_other = hinted_prior(self.index, title)
            min_faces = 1
            m = self.index.meta[self.index.keys[title]]
            hint = {k: m[k] for k in ("key", "title", "year", "media_type")}

        t0 = time.perf_counter()
        # one request at a time through the models
        with self.lock:
            # detect + match: top 5 actors per face by cosine, "unknown" below the threshold
            results = identify(img, self.engine, self.gallery, k=5, threshold=DEFAULT_THRESHOLD)
            t_faces = time.perf_counter()
            scene_top, inf, scene = [], None, None
            # scene evidence: P(show | frame) with the face boxes greyed out, as a per-title log LR
            if use_shows and use_scene and self.clf:
                probs = self.clf.probs(img, [r.bbox for r in results])
                scene = scene_evidence(self.index, probs, self.clf.keys, self.clf.class_prior)
                scene_top = [{"key": s.key, "title": s.name, "year": s.year, "prob": round(s.prob, 4)}
                             for s in self.clf.top_k(probs, 3)]
            # show inference needs a face or the scene; it also re-ranks results' matches in place
            if use_shows and (results or scene is not None):
                inf = infer_shows(results, self.index, k=5, scene=scene, log_prior=log_prior,
                                  p_other=p_other, min_faces=min_faces)
        t_end = time.perf_counter()

        # ---- convert to JSON (outside the lock: no model calls below)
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
                # support: face index -> the cast member of this title that face most likely is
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
            "hint": hint,
            "timing_ms": {"faces": round(1000 * (t_faces - t0)), "total": round(1000 * (t_end - t0))},
        }

    def person(self, pid: int) -> dict:
        """One gallery actor's filmography (the /api/person/{id} response).

        Args:
            pid: TMDb person id.

        Returns:
            {id, name, profile_path, tmdb_url, credits}, where credits is acting_credits() reduced to
            key, media_type, id, title, year, character ("" if unknown), episodes, popularity (0 if
            unknown) and poster_path, in stored order (most popular first).

        Raises:
            HTTPException: 404 if the person is not in the gallery.
        """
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
    no cameos as themselves, each title once (with "key" added).

    The order is the stored one (gallery.fetch sorts each actor's credits by TMDb popularity).
    Self/host/voice/narrator credits and talk, news and reality shows were flagged "self" when the
    gallery was built (tmdb.is_self_credit); cameos are credits whose character is the actor's own
    name. When TMDb lists several characters in one title, only the first credit is kept.

    Args:
        person: One people.json record (needs "name" and "credits").

    Returns:
        The kept credit dicts, each copied with key = "media_type:id" (e.g. "tv:1399").
    """
    name = (person.get("name") or "").strip().lower()
    seen, out = set(), []
    for c in person.get("credits", []):
        key = f"{c.get('media_type')}:{c.get('id')}"
        # skip self credits, anything that isn't TV or a movie, and repeats of a title already kept
        if c.get("self") or c.get("media_type") not in ("tv", "movie") or key in seen:
            continue
        # a cameo "as themselves" credited under the actor's own name
        if name and (c.get("character") or "").strip().lower() == name:
            continue
        seen.add(key)
        out.append(c | {"key": key})
    return out


ARTICLES = {"the", "a", "an"}  # leading words a search may leave out ("walking dead")


def _words(s: str) -> list[str]:
    """Split a title or query into comparable words: case and accents ignored, apostrophes dropped
    ("Grey's" -> "greys") and any other punctuation treated as a space ("Spider-Man" -> spider, man).

    Args:
        s: A title or search text.

    Returns:
        The words, lowercase, letters and digits only.
    """
    # NFKD splits accented letters into letter + combining mark; the marks are then dropped
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s.casefold()) if not unicodedata.combining(ch))
    s = s.replace("'", "").replace("’", "")
    return "".join(ch if ch.isalnum() else " " for ch in s).split()


class TitleSearch:
    """Find titles in the show index by name, for the page's show box (GET /api/titles).

    Names are compared with spaces and punctuation removed, so "spiderman", "spider man" and
    "Spider-Man" all match, and a leading "The"/"A"/"An" may be left out. Results come exact matches
    first, then titles that start with the query, then titles that contain it, each group most popular
    first.
    """

    def __init__(self, meta: list[dict], cast_size, posters: dict[str, str]):
        """Precompute each title's search keys.

        Args:
            meta: shows.ShowIndex.meta (key, media_type, id, title, year, popularity per title).
            cast_size: ShowIndex.cast_size, gallery actors credited in each title (shown in results).
            posters: title key -> TMDb poster path (Pipeline.posters).
        """
        self.meta, self.cast_size, self.posters = meta, cast_size, posters
        # per title: (all words joined, the same without a leading article)
        self.names = []
        for m in meta:
            w = _words(m["title"] or "")
            core = w[1:] if len(w) > 1 and w[0] in ARTICLES else w
            self.names.append(("".join(w), "".join(core)))

    def __call__(self, q: str, limit: int = 8) -> list[dict]:
        """Search titles by name.

        Args:
            q: What the user typed; fewer than 2 letters or digits returns nothing.
            limit: Most results to return.

        Returns:
            Up to limit dicts {key, title, year, media_type, cast (gallery actors credited in it),
            poster_path}, best match first.
        """
        q = "".join(_words(q))
        if len(q) < 2:
            return []
        hits = []
        for t, (full, core) in enumerate(self.names):
            if q not in full:  # core is a suffix of full, so this covers both
                continue
            # 0 = exact (with or without the article), 1 = starts with q, 2 = contains q
            tier = 0 if q in (full, core) else 1 if full.startswith(q) or core.startswith(q) else 2
            hits.append((tier, -(self.meta[t]["popularity"] or 0.0), t))
        out = []
        for _, _, t in heapq.nsmallest(limit, hits):
            m = self.meta[t]
            out.append({"key": m["key"], "title": m["title"], "year": m["year"], "media_type": m["media_type"],
                        "cast": int(self.cast_size[t]), "poster_path": self.posters.get(m["key"])})
        return out


def decode(raw: bytes) -> np.ndarray:
    """Decode an uploaded image and downscale it so its longer side is at most MAX_SIDE.

    Args:
        raw: The uploaded file's bytes (PNG, JPEG, WebP or anything else OpenCV reads).

    Returns:
        BGR uint8 image (what InsightFace expects).

    Raises:
        HTTPException: 400 if the bytes are not an image OpenCV can decode.
    """
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "could not read that image (PNG, JPEG or WebP)")
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    # only shrink, never enlarge; INTER_AREA avoids aliasing when downscaling
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


def create_app(pipeline: Pipeline | None = None) -> FastAPI:
    """Build the FastAPI app and its routes (`wta serve` and the Hugging Face Space run this).

    Args:
        pipeline: The models to serve. None loads the real Pipeline; tests pass a stub with the same
            attributes (gallery, index with .keys, clf, load_seconds, search) and methods (run, person).

    Returns:
        The FastAPI application (interactive API docs are turned off).
    """
    app = FastAPI(title="Who's That Actor?", docs_url=None, redoc_url=None)
    pipe = pipeline or Pipeline()

    @app.get("/")
    def index():
        """GET /: the single-page front end (static/index.html), revalidated on every load."""
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/health")
    def health():
        """GET /api/health: what is loaded.

        Returns:
            {"ok": true, "actors": gallery size, "titles": titles in the show index,
            "scene_classifier": whether the classifier is loaded, "load_seconds": model load time}.
        """
        return {"ok": True, "actors": len(pipe.gallery), "titles": len(pipe.index),
                "scene_classifier": pipe.clf is not None, "load_seconds": pipe.load_seconds}

    @app.post("/api/identify")
    def identify_route(image: UploadFile = File(...), shows: int = Form(1), scene: int = Form(1),
                       title: str = Form("")):
        """POST /api/identify: identify the faces in an uploaded screenshot.

        Args:
            image: Multipart file field with the screenshot (at most MAX_BYTES).
            shows: Form field, 1 (default) to infer the show and re-rank by it, 0 for faces only.
            scene: Form field, 1 (default) to use the scene classifier for the show guess, 0 to skip it.
            title: Form field, the key of a title the user named ("tv:1402", from /api/titles), or ""
                (default) for none.

        Returns:
            The Pipeline.run dict (image size, faces with their top-5 matches, likely titles, p_other,
            reranked, scene top 3, hint, timing).

        Raises:
            HTTPException: 413 if the file is over 20 MB, 400 if it is not a readable image or the title
                is not one the app knows.
        """
        if title and title not in pipe.index.keys:
            raise HTTPException(400, "unknown title (pick one from /api/titles)")
        # read one byte past the limit: if it arrives, the file is too large
        raw = image.file.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise HTTPException(413, "image over 20 MB")
        return pipe.run(decode(raw), use_shows=bool(shows), use_scene=bool(scene), title=title or None)

    @app.get("/api/titles")
    def titles(q: str = "", limit: int = 8):
        """GET /api/titles?q=...: titles the app knows whose name contains q (the show box).

        Args:
            q: Query parameter, the text typed so far (at least 2 letters or digits).
            limit: Query parameter, most results to return (capped at 20).

        Returns:
            A list of {key, title, year, media_type, cast, poster_path} (TitleSearch), best match first.
        """
        return pipe.search(q[:100], max(1, min(limit, 20)))

    @app.get("/api/person/{pid}")
    def person(pid: int):
        """GET /api/person/{pid}: one gallery actor's filmography.

        Args:
            pid: TMDb person id (path parameter).

        Returns:
            The Pipeline.person dict: {id, name, profile_path, tmdb_url, credits}.

        Raises:
            HTTPException: 404 if the actor is not in the gallery (raised by Pipeline.person).
        """
        return pipe.person(pid)

    return app
