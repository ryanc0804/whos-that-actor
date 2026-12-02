"""Scene-classifier dataset from TMDb: episode stills + text-free backdrops of popular TV shows.

    data/scene/shows.json     classes ("train": the shows the classifier knows, "unseen": held out)
    data/scene/images/<id>/   frames, resized to IMG_WIDTH px wide
    data/scene/manifest.json  one record per image: class, split, source, episode, face boxes

Splits are by episode (hash of show + episode), so near-identical frames from one episode never
sit on both sides. Backdrops have no episode and only go to train. Val/test/unseen images that
are near-duplicates of any train image (dHash) are dropped. "unseen" holds stills from shows
ranked just below the training set, to measure how the classifier behaves on shows it doesn't
know (it should be unsure).

Face boxes are stored so training and inference can grey the faces out: the classifier then
has to use sets, lighting, color grading and costumes, and its evidence stays separate from the
face matcher's when the two are combined.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .. import config
from ..tmdb import IMG, TMDb

SCENE_DIR = config.DATA / "scene"
SHOWS = SCENE_DIR / "shows.json"
MANIFEST = SCENE_DIR / "manifest.json"
IMAGES = SCENE_DIR / "images"
FACES_CACHE = SCENE_DIR / "faces.json"

IMG_WIDTH = 448
# animation, documentary, news, reality, talk: no recurring live-action sets, or no acting
EXCLUDE_GENRES = {16, 99, 10763, 10764, 10767}
SPLIT = (0.70, 0.15)  # train, val; the rest is test
DUP_BITS = 5  # dHash Hamming distance at or below which two images count as the same frame


def class_key(show_id: int) -> str:
    return f"tv:{show_id}"


# ---------------------------------------------------------------- shows
def select_shows(tmdb: TMDb, n_train: int, n_unseen: int) -> dict:
    """Most-voted English-language live-action shows; the next n_unseen are held out."""
    if SHOWS.exists():
        cur = json.loads(SHOWS.read_text())
        if len(cur["train"]) == n_train and len(cur["unseen"]) == n_unseen:
            return cur
    shows, page = [], 1
    while len(shows) < n_train + n_unseen:
        batch = tmdb.discover("tv", page)
        if not batch:
            break
        for s in batch:
            if EXCLUDE_GENRES & set(s.get("genre_ids") or []):
                continue
            date = s.get("first_air_date") or ""
            shows.append({"id": s["id"], "key": class_key(s["id"]), "name": s["name"],
                          "year": int(date[:4]) if date[:4].isdigit() else None,
                          "vote_count": s.get("vote_count"), "popularity": s.get("popularity")})
        page += 1
    out = {"train": shows[:n_train], "unseen": shows[n_train:n_train + n_unseen]}
    SHOWS.parent.mkdir(parents=True, exist_ok=True)
    SHOWS.write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- frames
def _episodes(tmdb: TMDb, show_id: int, max_episodes: int) -> list[tuple[int, int]]:
    """Up to max_episodes (season, episode) pairs, spread evenly over all regular seasons."""
    info = tmdb.get(f"/tv/{show_id}")
    eps = [(s["season_number"], e) for s in info.get("seasons", [])
           if s.get("season_number", 0) > 0 for e in range(1, (s.get("episode_count") or 0) + 1)]
    if len(eps) > max_episodes:
        eps = [eps[i] for i in np.linspace(0, len(eps) - 1, max_episodes).round().astype(int)]
    return eps


def collect(tmdb: TMDb, show: dict, max_episodes: int, stills_per_episode: int,
            max_backdrops: int, workers: int = 16) -> list[dict]:
    sid = show["id"]
    eps = _episodes(tmdb, sid, max_episodes)

    def ep_stills(se):
        s, e = se
        stills = tmdb.get(f"/tv/{sid}/season/{s}/episode/{e}/images").get("stills", [])
        return [(f"s{s}e{e}", st["file_path"]) for st in stills[:stills_per_episode]]

    items = []
    with ThreadPoolExecutor(workers) as ex:
        for got in ex.map(ep_stills, eps):
            for ep, fp in got:
                items.append({"key": show["key"], "source": "still", "episode": ep, "file_path": fp})
    if max_backdrops:
        backs = tmdb.get(f"/tv/{sid}/images", include_image_language="null").get("backdrops", [])
        for b in backs[:max_backdrops]:
            items.append({"key": show["key"], "source": "backdrop", "episode": None, "file_path": b["file_path"]})
    seen = set()
    out = []
    for it in items:  # the same file can be listed as a still of two episodes
        if it["file_path"] not in seen:
            seen.add(it["file_path"])
            it["path"] = f"images/{sid}/{it['file_path'].lstrip('/').rsplit('.', 1)[0]}.jpg"
            out.append(it)
    return out


def _download_resized(session, file_path: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for _ in range(3):
        try:
            r = session.get(f"{IMG}/w780{file_path}", timeout=30, headers={"Authorization": None})
            if r.status_code == 404:
                return False
            r.raise_for_status()
            img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return False
            h, w = img.shape[:2]
            if w > IMG_WIDTH:
                img = cv2.resize(img, (IMG_WIDTH, round(h * IMG_WIDTH / w)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(buf.tobytes())
            tmp.replace(dest)
            return True
        except Exception:
            continue
    return False


# ---------------------------------------------------------------- splits, duplicates
def episode_split(key: str, episode: str | None) -> str:
    if episode is None:
        return "train"
    u = int(hashlib.sha1(f"{key}:{episode}".encode()).hexdigest()[:8], 16) / 0x100000000
    return "train" if u < SPLIT[0] else "val" if u < SPLIT[0] + SPLIT[1] else "test"


def dhash(img_bgr: np.ndarray) -> int:
    g = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def drop_near_duplicates(items: list[dict], max_bits: int = DUP_BITS) -> int:
    """Remove val/test/unseen items whose dHash is within max_bits of any train item."""
    train = np.array([it["dhash"] for it in items if it["split"] == "train"], np.uint64)
    dropped = 0
    for it in items:
        if it["split"] != "train":
            d = np.bitwise_count(train ^ np.uint64(it["dhash"])).min() if len(train) else 64
            if d <= max_bits:
                it["split"] = "dup"
                dropped += 1
    return dropped


# ---------------------------------------------------------------- build
def build(n_train: int = 200, n_unseen: int = 30, max_episodes: int = 60, stills_per_episode: int = 4,
          max_backdrops: int = 80, unseen_episodes: int = 20, workers: int = 16) -> dict:
    tmdb = TMDb()
    shows = select_shows(tmdb, n_train, n_unseen)
    items = []
    for s in tqdm(shows["train"], desc="train shows"):
        items += collect(tmdb, s, max_episodes, stills_per_episode, max_backdrops, workers)
    for s in tqdm(shows["unseen"], desc="unseen shows"):
        got = collect(tmdb, s, unseen_episodes, 2, 0, workers)
        for it in got:
            it["unseen"] = True
        items += got

    with ThreadPoolExecutor(workers) as ex:
        ok = list(tqdm(ex.map(lambda it: _download_resized(tmdb.s, it["file_path"], SCENE_DIR / it["path"]), items),
                       total=len(items), desc="images"))
    items = [it for it, k in zip(items, ok) if k]

    from ..faces import FaceEngine, read_image

    faces = json.loads(FACES_CACHE.read_text()) if FACES_CACHE.exists() else {}
    engine = None
    for i, it in enumerate(tqdm(items, desc="faces + dhash")):
        img = read_image(SCENE_DIR / it["path"])
        h, w = img.shape[:2]
        it["dhash"] = dhash(img)
        if it["path"] not in faces:
            engine = engine or FaceEngine(det_size=640)
            faces[it["path"]] = [[round(float(v), 4) for v in (f.bbox / [w, h, w, h])] for f in engine.faces(img)]
        it["faces"] = faces[it["path"]]
        it["split"] = "unseen" if it.pop("unseen", False) else episode_split(it["key"], it["episode"])
        if i % 2000 == 0:
            FACES_CACHE.write_text(json.dumps(faces))
    FACES_CACHE.write_text(json.dumps(faces))

    n_dup = drop_near_duplicates(items)
    MANIFEST.write_text(json.dumps(items))
    counts = {sp: sum(1 for it in items if it["split"] == sp) for sp in ("train", "val", "test", "unseen", "dup")}
    n_by_key = Counter(it["key"] for it in items if it["split"] == "train")
    per_class = np.array([n_by_key[s["key"]] for s in shows["train"]])
    return {"images": len(items), **counts, "near_duplicates_dropped": n_dup,
            "train_per_class_min_median_max": [int(per_class.min()), int(np.median(per_class)), int(per_class.max())],
            "with_faces": sum(1 for it in items if it["faces"])}
