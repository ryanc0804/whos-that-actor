"""Build the actor gallery: pick actors, fetch metadata + photos from TMDb, embed faces,
and assemble one template embedding per actor.

Every stage is incremental/resumable, so the same commands can be re-run (or run on another
machine) and only do the missing work. Stages:

  1. select   -> data/gallery/selected.json    which person ids are in the gallery
  2. fetch    -> data/gallery/people.json      names, photo list, filmography per actor
  3. photos   -> data/images/profiles/<id>/    up to K profile photos per actor
  4. embed    -> data/gallery/faces/<id>.npz   every detected face in every photo
  5. assemble -> data/gallery/gallery.npz      one cleaned template per actor
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

from . import config
from .tmdb import TMDb, slim_credit

SELECTED = config.GALLERY_DIR / "selected.json"
PEOPLE = config.GALLERY_DIR / "people.json"
FACES = config.GALLERY_DIR / "faces"
GALLERY = config.GALLERY_DIR / "gallery.npz"


def _load(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def _save(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


# ---------------------------------------------------------------- 1. select
def select(tmdb: TMDb, n_popular: int, n_tv: int = 0, n_movies: int = 0,
           tv_cast: int = 25, movie_cast: int = 12) -> list[int]:
    """Gallery = most popular actors on TMDb ∪ main casts of the best-known shows/movies.

    /person/popular alone skews toward whoever is trending this week (and toward non-US
    markets), so the cast lists of well-known titles fill in the supporting actors.
    """
    sel: dict[str, dict] = _load(SELECTED, {})

    def add(pid, source):
        sel.setdefault(str(pid), {"sources": []})
        if source not in sel[str(pid)]["sources"]:
            sel[str(pid)]["sources"].append(source)

    have = sum(1 for v in sel.values() if "popular" in v["sources"])
    page = 1
    with tqdm(total=n_popular, initial=min(have, n_popular), desc="popular actors") as bar:
        while have < n_popular and page <= 500:
            for p in tmdb.popular_people(page):
                if p.get("adult") or p.get("known_for_department") != "Acting":
                    continue
                if "popular" not in sel.get(str(p["id"]), {}).get("sources", []):
                    add(p["id"], "popular")
                    have += 1
                    bar.update(1)
                if have >= n_popular:
                    break
            page += 1

    for media, n_titles, n_cast in (("tv", n_tv, tv_cast), ("movie", n_movies, movie_cast)):
        titles = []
        page = 1
        while len(titles) < n_titles:
            batch = tmdb.discover(media, page)
            if not batch:
                break
            titles += batch
            page += 1
        for t in tqdm(titles[:n_titles], desc=f"{media} casts"):
            if media == "tv":
                cast = sorted(tmdb.tv_cast(t["id"]), key=lambda c: -(c.get("total_episode_count") or 0))
            else:
                cast = sorted(tmdb.movie_cast(t["id"]), key=lambda c: c.get("order", 999))
            for c in cast[:n_cast]:
                if c.get("known_for_department") == "Acting" and not c.get("adult"):
                    add(c["id"], f"{media}:{t['id']}")

    _save(SELECTED, sel)
    return [int(k) for k in sel]


# ---------------------------------------------------------------- 2. fetch
def _person_record(raw: dict, max_photos: int) -> dict | None:
    if not raw or raw.get("adult"):
        return None
    photos = [raw["profile_path"]] if raw.get("profile_path") else []
    others = sorted(raw.get("images", {}).get("profiles", []),
                    key=lambda im: (im.get("vote_average", 0), im.get("width", 0)), reverse=True)
    for im in others:
        if im["file_path"] not in photos:
            photos.append(im["file_path"])
    credits = [slim_credit(c) for c in raw.get("combined_credits", {}).get("cast", [])]
    credits.sort(key=lambda c: c["popularity"], reverse=True)
    return {
        "id": raw["id"],
        "name": raw.get("name"),
        "gender": raw.get("gender"),
        "popularity": raw.get("popularity"),
        "known_for_department": raw.get("known_for_department"),
        "profile_path": raw.get("profile_path"),
        "photos": photos[:max_photos],
        "n_photos_available": len(photos),
        "credits": credits,
    }


def fetch(tmdb: TMDb, ids: list[int], max_photos: int = 5, workers: int = 16) -> dict:
    people: dict[str, dict] = _load(PEOPLE, {})
    todo = [i for i in ids if str(i) not in people]
    with ThreadPoolExecutor(workers) as ex:
        for raw in tqdm(ex.map(tmdb.person, todo), total=len(todo), desc="actor details"):
            rec = _person_record(raw, max_photos)
            if rec:
                people[str(rec["id"])] = rec
    _save(PEOPLE, people)
    return people


# ---------------------------------------------------------------- 3. photos
def photo_path(person_id: int | str, file_path: str) -> Path:
    return config.PROFILE_IMAGES / str(person_id) / file_path.lstrip("/")


def download_photos(tmdb: TMDb, people: dict, ids: list[int], workers: int = 16):
    jobs = [(pid, fp) for pid in map(str, ids) if pid in people for fp in people[pid]["photos"]
            if not photo_path(pid, fp).exists()]
    with ThreadPoolExecutor(workers) as ex:
        list(tqdm(ex.map(lambda j: tmdb.download_image(j[1], photo_path(*j)), jobs),
                  total=len(jobs), desc="photos"))


# ---------------------------------------------------------------- 4. embed
def embed(people: dict, ids: list[int], det_size: int = 320):
    """Store *every* face found in every photo; choosing the right one happens in assemble()."""
    from .faces import FaceEngine, read_image

    todo = []
    for pid in map(str, ids):
        if pid not in people:
            continue
        out = FACES / f"{pid}.npz"
        photos = [fp for fp in people[pid]["photos"] if photo_path(pid, fp).exists()]
        if out.exists():
            with np.load(out) as z:
                if list(z["photos"]) == photos:
                    continue
        todo.append((pid, photos, out))
    if not todo:
        return
    engine = FaceEngine(det_size=det_size)
    FACES.mkdir(parents=True, exist_ok=True)
    for pid, photos, out in tqdm(todo, desc="embedding actors"):
        photo_idx, embs, dets, sizes = [], [], [], []
        for i, fp in enumerate(photos):
            try:
                img = read_image(photo_path(pid, fp))
            except ValueError:
                continue
            for f in engine.faces(img):
                photo_idx.append(i)
                embs.append(f.embedding)
                dets.append(f.det_score)
                sizes.append(f.size)
        np.savez(out, photos=np.array(photos), photo_idx=np.array(photo_idx, np.int16),
                 emb=np.array(embs, np.float32).reshape(-1, 512),
                 det=np.array(dets, np.float32), size=np.array(sizes, np.float32))


# ---------------------------------------------------------------- 5. assemble
def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-8)


def build_template(photo_idx, emb, det, size, min_det=0.6, min_size=40, outlier_sim=0.3):
    """Pick the actor's face in each photo and average them, dropping outliers.

    1. Photos with exactly one usable face are trusted first; their mean is a provisional
       identity. 2. In photos with several faces (co-stars, red carpet), keep the face
       closest to that identity. 3. Drop photos whose face disagrees with the mean
       (mislabeled or very different-looking), then re-average.
    Returns (template, kept_embeddings) or None if no usable face.
    """
    ok = (det >= min_det) & (size >= min_size)
    if not ok.any():
        ok = det >= 0.5
        if not ok.any():
            return None
    photo_idx, emb, size = photo_idx[ok], emb[ok], size[ok]
    photos = np.unique(photo_idx)
    counts = {p: int((photo_idx == p).sum()) for p in photos}
    singles = [emb[photo_idx == p][0] for p in photos if counts[p] == 1]
    if singles:
        ref = _normalize(np.mean(singles, axis=0))
    else:  # every photo has several faces: fall back to the largest face per photo
        ref = _normalize(np.mean([emb[photo_idx == p][np.argmax(size[photo_idx == p])] for p in photos], axis=0))
    chosen = np.stack([emb[photo_idx == p][np.argmax(emb[photo_idx == p] @ ref)] for p in photos])

    # Compare each photo with the mean of the *other* kept photos. Including the photo in
    # its own mean props it up: with 5 photos a wrong person still scores ~0.33. With fewer
    # than 3 photos there is no majority to side with, so keep them all.
    keep = np.ones(len(chosen), bool)
    for _ in range(2 if len(chosen) >= 3 else 0):
        others = chosen[keep].sum(axis=0)[None, :] - chosen * keep[:, None]
        sims = np.einsum("ij,ij->i", chosen, others) / np.maximum(np.linalg.norm(others, axis=1), 1e-8)
        new_keep = sims >= outlier_sim
        if new_keep.sum() == 0:
            new_keep = sims == sims.max()
        if (new_keep == keep).all():
            break
        keep = new_keep
    kept = chosen[keep]
    return _normalize(kept.mean(axis=0)), kept


def assemble(people: dict, ids: list[int] | None = None) -> dict:
    ids = [int(k) for k in people] if ids is None else ids
    pids, templates, photo_emb, photo_owner = [], [], [], []
    stats = {"actors": 0, "no_face": 0, "photos_kept": 0, "photos_dropped": 0}
    for pid in tqdm(ids, desc="assembling"):
        f = FACES / f"{pid}.npz"
        if not f.exists():
            continue
        with np.load(f) as z:
            if len(z["emb"]) == 0:
                stats["no_face"] += 1
                continue
            res = build_template(z["photo_idx"], z["emb"], z["det"], z["size"])
            n_photos = len(np.unique(z["photo_idx"]))
        if res is None:
            stats["no_face"] += 1
            continue
        tpl, kept = res
        row = len(pids)
        pids.append(pid)
        templates.append(tpl)
        photo_emb.extend(kept)
        photo_owner.extend([row] * len(kept))
        stats["actors"] += 1
        stats["photos_kept"] += len(kept)
        stats["photos_dropped"] += n_photos - len(kept)
    np.savez(GALLERY, person_ids=np.array(pids, np.int64),
             templates=np.array(templates, np.float32),
             photo_emb=np.array(photo_emb, np.float32), photo_owner=np.array(photo_owner, np.int32))
    return stats
