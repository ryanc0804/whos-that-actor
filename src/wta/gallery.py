"""Build the actor gallery: pick actors, fetch metadata + photos from TMDb, embed faces,
and assemble one template embedding per actor.

Every stage is incremental/resumable, so the same commands can be re-run (or run on another
machine) and only do the missing work. Stages:

  1. select   -> data/gallery/selected.json    which person ids are in the gallery
  2. fetch    -> data/gallery/people.json      names, photo list, filmography per actor
  3. photos   -> data/images/profiles/<id>/    up to K profile photos per actor
  4. embed    -> data/gallery/faces/<id>.npz   every detected face in every photo
  5. assemble -> data/gallery/gallery.npz      one cleaned template per actor

`wta gallery` (cli.cmd_gallery) runs all five in order; `wta assemble` re-runs only the last one.
match.Gallery loads the result.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

from . import config
from .tmdb import TMDb, slim_credit

SELECTED = config.GALLERY_DIR / "selected.json"  # str(person_id) -> {"sources": [...]}
PEOPLE = config.GALLERY_DIR / "people.json"  # str(person_id) -> actor record (_person_record)
FACES = config.GALLERY_DIR / "faces"  # <person_id>.npz: every face found in that actor's photos
GALLERY = config.GALLERY_DIR / "gallery.npz"  # templates + kept photo embeddings (match.Gallery)


def _load(path: Path, default):
    """Read a JSON file.

    Args:
        path: JSON file to read.
        default: value returned when the file does not exist yet (first run).

    Returns:
        The parsed JSON, or `default`.
    """
    return json.loads(path.read_text()) if path.exists() else default


def _save(path: Path, obj):
    """Write obj as JSON atomically, creating parent folders as needed.

    The JSON is written to a temporary file that then replaces the target, so an interrupted run never
    leaves a half-written file behind (the stages rely on these files to resume).

    Args:
        path: destination JSON file.
        obj: JSON-serializable object.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)  # atomic rename (overwrites the old file)


# ---------------------------------------------------------------- 1. select
def select(tmdb: TMDb, n_popular: int, n_tv: int = 0, n_movies: int = 0,
           tv_cast: int = 25, movie_cast: int = 12) -> list[int]:
    """Gallery = most popular actors on TMDb ∪ main casts of the best-known shows/movies.

    /person/popular alone skews toward whoever is trending this week (and toward non-US
    markets), so the cast lists of well-known titles fill in the supporting actors.

    The selection is merged into selected.json, so earlier selections are kept and a re-run only adds
    actors. Each actor records why it was selected ("popular", "tv:<id>" or "movie:<id>").

    Args:
        tmdb: TMDb client.
        n_popular: target number of actors from /person/popular, counting those that earlier runs
            already selected as popular.
        n_tv: number of most-voted English-language TV shows (TMDb.discover) whose casts are added.
        n_movies: same for movies.
        tv_cast: cast members per show, by total episode count.
        movie_cast: cast members per movie, by billing order.

    Returns:
        TMDb person ids of every selected actor, including ones selected by earlier runs.
    """
    sel: dict[str, dict] = _load(SELECTED, {})

    def add(pid, source):
        """Mark person `pid` as selected and record `source` (e.g. "popular", "tv:1399") once."""
        sel.setdefault(str(pid), {"sources": []})
        if source not in sel[str(pid)]["sources"]:
            sel[str(pid)]["sources"].append(source)

    # Popular actors: page through /person/popular until n_popular are selected. Pages are re-read
    # from 1 on every run (the ranking changes over time), so `have` counts actors already selected as
    # popular and only new ones are added. TMDb serves at most 500 pages.
    have = sum(1 for v in sel.values() if "popular" in v["sources"])
    page = 1
    with tqdm(total=n_popular, initial=min(have, n_popular), desc="popular actors") as bar:
        while have < n_popular and page <= 500:
            for p in tmdb.popular_people(page):
                # actors only: the popular list also has directors, writers, etc.
                if p.get("adult") or p.get("known_for_department") != "Acting":
                    continue
                if "popular" not in sel.get(str(p["id"]), {}).get("sources", []):
                    add(p["id"], "popular")
                    have += 1
                    bar.update(1)
                if have >= n_popular:
                    break
            page += 1

    # Casts of the best-known titles: collect the top n_titles from /discover, then add each one's
    # leading cast members
    for media, n_titles, n_cast in (("tv", n_tv, tv_cast), ("movie", n_movies, movie_cast)):
        titles = []
        page = 1
        while len(titles) < n_titles:
            batch = tmdb.discover(media, page)
            if not batch:
                break  # ran out of results
            titles += batch
            page += 1
        for t in tqdm(titles[:n_titles], desc=f"{media} casts"):
            # TV: most episodes first, since aggregate credits list everyone who appeared in any
            # season, one-episode guests included; movies: TMDb's billing order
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
    """Reduce a TMDb /person response to the record stored in people.json.

    Args:
        raw: response of TMDb.person() (details + "images" + "combined_credits"); {} if not found.
        max_photos: number of photo paths to keep.

    Returns:
        A dict with id, name, gender, popularity, known_for_department, profile_path, photos (up to
        max_photos TMDb file paths, the main profile photo first, then the best-rated others),
        n_photos_available, and credits (tmdb.slim_credit dicts, most popular title first). None for
        a missing person or an adult-content profile.
    """
    if not raw or raw.get("adult"):
        return None
    # main profile photo first (TMDb's pick), then the others by user rating, then resolution
    photos = [raw["profile_path"]] if raw.get("profile_path") else []
    others = sorted(raw.get("images", {}).get("profiles", []),
                    key=lambda im: (im.get("vote_average", 0), im.get("width", 0)), reverse=True)
    for im in others:
        if im["file_path"] not in photos:  # the main photo is usually also in the images list
            photos.append(im["file_path"])
    # filmography (movie + TV acting credits), used for display and for show inference (shows.py)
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
    """Fetch metadata, photo lists and filmographies for actors not yet in people.json.

    Requests run in a thread pool; TMDb's own throttle keeps them under the rate limit across threads.
    Actors without a usable record (not found or adult) are not stored, so they are looked up again on
    the next run.

    Args:
        tmdb: TMDb client.
        ids: TMDb person ids to have records for.
        max_photos: photo paths to keep per actor.
        workers: number of concurrent requests.

    Returns:
        The full people dict (str(person_id) -> record), including actors fetched by earlier runs.
    """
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
    """Local path of one downloaded profile photo.

    Args:
        person_id: TMDb person id.
        file_path: TMDb image path, e.g. "/abc123.jpg".

    Returns:
        data/images/profiles/<person_id>/<file name>.
    """
    return config.PROFILE_IMAGES / str(person_id) / file_path.lstrip("/")


def download_photos(tmdb: TMDb, people: dict, ids: list[int], workers: int = 16):
    """Download every listed profile photo that is not on disk yet.

    Args:
        tmdb: TMDb client.
        people: people dict from fetch().
        ids: actors whose photos to download (ids without a record are skipped).
        workers: number of concurrent downloads.
    """
    # one job per (actor, photo) still missing on disk
    jobs = [(pid, fp) for pid in map(str, ids) if pid in people for fp in people[pid]["photos"]
            if not photo_path(pid, fp).exists()]
    with ThreadPoolExecutor(workers) as ex:
        # ex.map is lazy: list() drives it to completion while tqdm shows progress
        list(tqdm(ex.map(lambda j: tmdb.download_image(j[1], photo_path(*j)), jobs),
                  total=len(jobs), desc="photos"))


# ---------------------------------------------------------------- 4. embed
def embed(people: dict, ids: list[int], det_size: int = 320):
    """Store *every* face found in every photo; choosing the right one happens in assemble().

    Writes data/gallery/faces/<id>.npz per actor with:
      photos     (n_photos,) str     the photo paths that were processed
      photo_idx  (F,) int16          index into photos of the photo each face came from
      emb        (F, 512) float32    L2-normalized ArcFace embeddings
      det        (F,) float32        detection scores
      size       (F,) float32        face sizes (shorter box side, pixels)
    where F is the number of faces found (0 if none). An actor is skipped when its file exists and
    lists exactly the photos now on disk; adding photos makes it re-embed that actor.

    Args:
        people: people dict from fetch().
        ids: actors to embed (ids without a record are skipped).
        det_size: detector input size (faces.FaceEngine); profile photos are mostly close-ups, so a
            smaller input than the default 640 is enough and faster.
    """
    from .faces import FaceEngine, read_image

    # Work out which actors need (re-)embedding before loading the models
    todo = []
    for pid in map(str, ids):
        if pid not in people:
            continue
        out = FACES / f"{pid}.npz"
        photos = [fp for fp in people[pid]["photos"] if photo_path(pid, fp).exists()]
        if out.exists():
            with np.load(out) as z:
                if list(z["photos"]) == photos:
                    continue  # already embedded from the same photos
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
                continue  # corrupt download: the photo stays in `photos` but contributes no faces
            for f in engine.faces(img):
                photo_idx.append(i)
                embs.append(f.embedding)
                dets.append(f.det_score)
                sizes.append(f.size)
        # reshape(-1, 512) keeps the 2-D shape (0, 512) when no face was found
        np.savez(out, photos=np.array(photos), photo_idx=np.array(photo_idx, np.int16),
                 emb=np.array(embs, np.float32).reshape(-1, 512),
                 det=np.array(dets, np.float32), size=np.array(sizes, np.float32))


# ---------------------------------------------------------------- 5. assemble
def _normalize(v: np.ndarray) -> np.ndarray:
    """L2-normalize vectors along the last axis.

    Args:
        v: (..., D) array.

    Returns:
        Array of the same shape with unit-length rows; the norm is clipped at 1e-8 so a zero vector
        does not divide by zero.
    """
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-8)


def build_template(photo_idx, emb, det, size, min_det=0.6, min_size=40, outlier_sim=0.3):
    """Pick the actor's face in each photo and average them, dropping outliers.

    1. Photos with exactly one usable face are trusted first; their mean is a provisional
       identity. 2. In photos with several faces (co-stars, red carpet), keep the face
       closest to that identity. 3. Drop photos whose face disagrees with the mean
       (mislabeled or very different-looking), then re-average.

    Args:
        photo_idx: (F,) int photo index of each face (as stored by embed()).
        emb: (F, 512) float32 L2-normalized face embeddings.
        det: (F,) detection scores.
        size: (F,) face sizes in pixels.
        min_det: minimum detection score for a face to be usable.
        min_size: minimum face size in pixels for a face to be usable.
        outlier_sim: a photo is dropped when the cosine between its face and the mean of the other
            kept photos is below this.

    Returns:
        (template, kept_embeddings) or None if no usable face. template is (512,) float32,
        L2-normalized; kept_embeddings is (n_kept, 512) float32, one chosen face per kept photo
        (at least one).
    """
    # Usable faces: confident and big enough. If no face passes, fall back to every face with
    # det >= 0.5 regardless of size (the detector's default threshold, so in practice every face found).
    ok = (det >= min_det) & (size >= min_size)
    if not ok.any():
        ok = det >= 0.5
        if not ok.any():
            return None
    photo_idx, emb, size = photo_idx[ok], emb[ok], size[ok]
    photos = np.unique(photo_idx)
    counts = {p: int((photo_idx == p).sum()) for p in photos}

    # Step 1: provisional identity from photos with a single usable face
    singles = [emb[photo_idx == p][0] for p in photos if counts[p] == 1]
    if singles:
        ref = _normalize(np.mean(singles, axis=0))
    else:  # every photo has several faces: fall back to the largest face per photo
        ref = _normalize(np.mean([emb[photo_idx == p][np.argmax(size[photo_idx == p])] for p in photos], axis=0))
    # Step 2: in each photo keep the face most similar to the provisional identity -> (n_photos, 512)
    chosen = np.stack([emb[photo_idx == p][np.argmax(emb[photo_idx == p] @ ref)] for p in photos])

    # Step 3: outlier removal.
    # Compare each photo with the mean of the *other* kept photos. Including the photo in
    # its own mean props it up: with 5 photos a wrong person still scores ~0.33. With fewer
    # than 3 photos there is no majority to side with, so keep them all.
    keep = np.ones(len(chosen), bool)
    for _ in range(2 if len(chosen) >= 3 else 0):
        # leave-one-out sums for all photos at once: the sum over kept photos minus the photo itself
        # (if it is kept; a dropped photo is compared with the full kept sum)
        others = chosen[keep].sum(axis=0)[None, :] - chosen * keep[:, None]
        # row-wise dot products / |others|: the cosine to the leave-one-out mean (chosen rows are unit
        # length, and scaling a sum to a mean does not change the angle)
        sims = np.einsum("ij,ij->i", chosen, others) / np.maximum(np.linalg.norm(others, axis=1), 1e-8)
        new_keep = sims >= outlier_sim
        if new_keep.sum() == 0:
            new_keep = sims == sims.max()  # never drop everything: keep the most typical photo
        if (new_keep == keep).all():
            break  # converged
        keep = new_keep
    kept = chosen[keep]
    return _normalize(kept.mean(axis=0)), kept


def assemble(people: dict, ids: list[int] | None = None) -> dict:
    """Build one template per actor from the stored faces and write gallery.npz.

    gallery.npz holds (G = actors with a template, P = kept photos):
      person_ids   (G,) int64            TMDb person id per gallery row
      templates    (G, 512) float32      L2-normalized template per actor (build_template)
      photo_emb    (P, 512) float32      the kept per-photo embeddings, grouped by actor
      photo_owner  (P,) int32            gallery row of each photo; ascending, so each actor's photos
                                         are contiguous (match.Gallery.scores relies on this)

    Args:
        people: people dict from fetch(); only its keys are used, as the default actor list.
        ids: actors to include (default: every actor in people). Actors without a faces file are
            skipped.

    Returns:
        Counts: "actors" (with a template), "no_face" (no usable face in any photo), "photos_kept",
        and "photos_dropped" (photos with a detected face that did not make it into the template:
        no usable face, or an outlier).
    """
    ids = [int(k) for k in people] if ids is None else ids
    pids, templates, photo_emb, photo_owner = [], [], [], []
    stats = {"actors": 0, "no_face": 0, "photos_kept": 0, "photos_dropped": 0}
    for pid in tqdm(ids, desc="assembling"):
        f = FACES / f"{pid}.npz"
        if not f.exists():
            continue  # not embedded yet
        with np.load(f) as z:
            if len(z["emb"]) == 0:
                stats["no_face"] += 1
                continue
            res = build_template(z["photo_idx"], z["emb"], z["det"], z["size"])
            n_photos = len(np.unique(z["photo_idx"]))  # photos with at least one detected face
        if res is None:
            stats["no_face"] += 1
            continue
        tpl, kept = res
        row = len(pids)  # this actor's gallery row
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
