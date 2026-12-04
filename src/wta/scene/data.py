"""Scene-classifier dataset from TMDb: episode stills + text-free backdrops of popular TV shows.

    data/scene/shows.json     classes ("train": the shows the classifier knows, "unseen": held out)
    data/scene/images/<id>/   frames, downscaled to IMG_WIDTH px wide
    data/scene/manifest.json  one record per image: class, split, source, episode, face boxes
    data/scene/faces.json     face-detection cache (image path -> normalized boxes), so reruns are fast

Splits are by episode (hash of show + episode), so near-identical frames from one episode never
sit on both sides. Backdrops have no episode and only go to train. Val/test/unseen images that
are near-duplicates of any train image (dHash) are dropped (kept in the manifest with split
"dup", so no split uses them). "unseen" holds stills from shows ranked just below the training
set, to measure how the classifier behaves on shows it doesn't know (it should be unsure).

Face boxes are stored so training and inference can grey the faces out: the classifier then
has to use sets, lighting, color grading and costumes, and its evidence stays separate from the
face matcher's when the two are combined.

Entry point: build() (`wta scene-data`). Every step is resumable: TMDb responses are cached by
tmdb.TMDb, downloaded images and detected faces are skipped when already on disk.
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
    """Class key of a TV show, in the same "tv:<id>" form shows.ShowIndex uses for titles.

    Args:
        show_id: TMDb TV id.

    Returns:
        "tv:<show_id>".
    """
    return f"tv:{show_id}"


# ---------------------------------------------------------------- shows
def select_shows(tmdb: TMDb, n_train: int, n_unseen: int) -> dict:
    """Most-voted English-language live-action shows; the next n_unseen are held out.

    Walks TMDb's /discover/tv (most votes first) page by page, skipping EXCLUDE_GENRES, until
    n_train + n_unseen shows are found or the pages run out. The result is saved to SHOWS and
    reused as long as the requested counts don't change.

    Args:
        tmdb: TMDb client.
        n_train: number of shows the classifier learns (its classes).
        n_unseen: number of next-ranked shows held out entirely.

    Returns:
        {"train": [...], "unseen": [...]}, each a list of dicts with id, key ("tv:<id>"), name,
        year (first-air year or None), vote_count and popularity, in discover order.
    """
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
    # the list is ranked, so the unseen shows are the ones just below the training set
    out = {"train": shows[:n_train], "unseen": shows[n_train:n_train + n_unseen]}
    SHOWS.parent.mkdir(parents=True, exist_ok=True)
    SHOWS.write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- frames
def _episodes(tmdb: TMDb, show_id: int, max_episodes: int) -> list[tuple[int, int]]:
    """Up to max_episodes (season, episode) pairs, spread evenly over all regular seasons.

    Season 0 (specials) is skipped. Spreading the sample over the whole run, rather than taking
    the first episodes, covers the sets and looks of later seasons too.

    Args:
        tmdb: TMDb client.
        show_id: TMDb TV id.
        max_episodes: most episodes to return.

    Returns:
        (season_number, episode_number) pairs in airing order.
    """
    info = tmdb.get(f"/tv/{show_id}")
    # every episode of every regular season, in order
    eps = [(s["season_number"], e) for s in info.get("seasons", [])
           if s.get("season_number", 0) > 0 for e in range(1, (s.get("episode_count") or 0) + 1)]
    if len(eps) > max_episodes:
        # evenly spaced indices from the first to the last episode
        eps = [eps[i] for i in np.linspace(0, len(eps) - 1, max_episodes).round().astype(int)]
    return eps


def collect(tmdb: TMDb, show: dict, max_episodes: int, stills_per_episode: int,
            max_backdrops: int, workers: int = 16) -> list[dict]:
    """List the images to download for one show: episode stills, then text-free backdrops.

    Args:
        tmdb: TMDb client.
        show: a show record from select_shows() (needs "id" and "key").
        max_episodes: most episodes to sample (see _episodes).
        stills_per_episode: most stills taken from each episode (TMDb's first ones).
        max_backdrops: most backdrops to add; 0 for none. Only backdrops with no language are
            requested, i.e. without a title or logo drawn on them.
        workers: threads for the per-episode image requests.

    Returns:
        One dict per unique image: key (class key), source ("still" or "backdrop"), episode
        ("s<season>e<episode>", None for backdrops), file_path (TMDb path) and path (local
        file, relative to SCENE_DIR: images/<show id>/<TMDb file name>.jpg).
    """
    sid = show["id"]
    eps = _episodes(tmdb, sid, max_episodes)

    def ep_stills(se):
        """Stills of one episode.

        Args:
            se: (season, episode) pair.

        Returns:
            Up to stills_per_episode (episode label "s<S>e<E>", TMDb file path) pairs.
        """
        s, e = se
        stills = tmdb.get(f"/tv/{sid}/season/{s}/episode/{e}/images").get("stills", [])
        return [(f"s{s}e{e}", st["file_path"]) for st in stills[:stills_per_episode]]

    # stills, fetched in parallel (ex.map keeps episode order)
    items = []
    with ThreadPoolExecutor(workers) as ex:
        for got in ex.map(ep_stills, eps):
            for ep, fp in got:
                items.append({"key": show["key"], "source": "still", "episode": ep, "file_path": fp})
    # backdrops: include_image_language="null" asks for images with no language (no text on them)
    if max_backdrops:
        backs = tmdb.get(f"/tv/{sid}/images", include_image_language="null").get("backdrops", [])
        for b in backs[:max_backdrops]:
            items.append({"key": show["key"], "source": "backdrop", "episode": None, "file_path": b["file_path"]})
    # drop repeated files (the first listing wins) and assign each a local path
    seen = set()
    out = []
    for it in items:  # the same file can be listed as a still of two episodes
        if it["file_path"] not in seen:
            seen.add(it["file_path"])
            it["path"] = f"images/{sid}/{it['file_path'].lstrip('/').rsplit('.', 1)[0]}.jpg"
            out.append(it)
    return out


def _download_resized(session, file_path: str, dest: Path) -> bool:
    """Download one TMDb image (w780), downscale it to IMG_WIDTH px wide and save it as JPEG.

    The file is written to a .part file first and then renamed, so an interrupted run never
    leaves a truncated image behind; an existing non-empty dest is not downloaded again.

    Args:
        session: requests.Session to use (TMDb.s, shared by the download threads).
        file_path: TMDb image path, e.g. "/abc.jpg".
        dest: where to save the JPEG (quality 90).

    Returns:
        True if dest exists afterwards; False if the image is gone (404), can't be decoded, or
        three attempts failed.
    """
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for _ in range(3):
        try:
            # the image CDN needs no auth: drop the session's API bearer token for this request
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
            continue  # network or HTTP error: try again
    return False


# ---------------------------------------------------------------- splits, duplicates
def episode_split(key: str, episode: str | None) -> str:
    """Assign a frame to train / val / test by its episode, so one episode is never split.

    The split is a deterministic function of (show, episode): the first 32 bits of
    SHA-1("<key>:<episode>") scaled to [0, 1) and compared with SPLIT. A hash rather than a
    random draw (or Python's hash(), which is salted per process) gives the same split on every
    run and machine, and every still of an episode lands in the same split.

    Args:
        key: class key ("tv:<id>").
        episode: "s<season>e<episode>", or None for backdrops.

    Returns:
        "train", "val" or "test" (about 70 / 15 / 15% of episodes); always "train" for backdrops.
    """
    if episode is None:
        return "train"
    u = int(hashlib.sha1(f"{key}:{episode}".encode()).hexdigest()[:8], 16) / 0x100000000
    return "train" if u < SPLIT[0] else "val" if u < SPLIT[0] + SPLIT[1] else "test"


def dhash(img_bgr: np.ndarray) -> int:
    """64-bit difference hash (dHash) of an image, for finding near-duplicate frames.

    The image is converted to grey and shrunk to 9x8 px; each bit says whether a pixel is
    brighter than its left neighbour (8 comparisons per row, 8 rows). It survives resizing,
    recompression and small color changes, but differs between different frames, so the
    Hamming distance between two hashes measures how alike two images are.

    Args:
        img_bgr: (H, W, 3) uint8 BGR image.

    Returns:
        The 64 bits as a Python int (row-major, first bit most significant).
    """
    # cv2.resize takes (width, height): g is 8 rows x 9 columns
    g = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    # 64 bools -> 8 bytes -> one big-endian uint64
    return int(np.packbits(bits).view(">u8")[0])


def drop_near_duplicates(items: list[dict], max_bits: int = DUP_BITS) -> int:
    """Remove val/test/unseen items whose dHash is within max_bits of any train item.

    "Remove" means the item's split is set to "dup" in place, so no split uses it. Only
    duplicates of train frames matter: a test frame that is a re-encoded train frame would
    measure memorization, not recognition.

    Args:
        items: manifest records with "split" and "dhash" (from dhash()). Modified in place.
        max_bits: largest Hamming distance that still counts as the same frame.

    Returns:
        The number of items marked "dup".
    """
    train = np.array([it["dhash"] for it in items if it["split"] == "train"], np.uint64)
    dropped = 0
    for it in items:
        if it["split"] != "train":
            # Hamming distance to every train hash at once: XOR, then count the set bits
            d = np.bitwise_count(train ^ np.uint64(it["dhash"])).min() if len(train) else 64
            if d <= max_bits:
                it["split"] = "dup"
                dropped += 1
    return dropped


# ---------------------------------------------------------------- build
def build(n_train: int = 200, n_unseen: int = 30, max_episodes: int = 60, stills_per_episode: int = 4,
          max_backdrops: int = 80, unseen_episodes: int = 20, workers: int = 16) -> dict:
    """Build the whole dataset (`wta scene-data`): shows, images, face boxes, splits, manifest.

    Args:
        n_train: shows the classifier learns.
        n_unseen: next-ranked shows held out entirely (the "unseen" split).
        max_episodes: most episodes sampled per training show.
        stills_per_episode: most stills per episode of a training show.
        max_backdrops: most text-free backdrops per training show (all go to train).
        unseen_episodes: most episodes sampled per unseen show (2 stills each, no backdrops).
        workers: threads for TMDb requests and downloads.

    Returns:
        Summary counts: images in the manifest, images per split (train, val, test, unseen,
        dup), near_duplicates_dropped, min / median / max train images per show, and how many
        images have at least one detected face. The manifest itself is written to MANIFEST.
    """
    # 1. pick the shows and list their images
    tmdb = TMDb()
    shows = select_shows(tmdb, n_train, n_unseen)
    items = []
    for s in tqdm(shows["train"], desc="train shows"):
        items += collect(tmdb, s, max_episodes, stills_per_episode, max_backdrops, workers)
    for s in tqdm(shows["unseen"], desc="unseen shows"):
        got = collect(tmdb, s, unseen_episodes, 2, 0, workers)
        for it in got:
            it["unseen"] = True  # temporary flag, turned into the split below
        items += got

    # 2. download (skips files already on disk) and keep only the images that arrived
    with ThreadPoolExecutor(workers) as ex:
        ok = list(tqdm(ex.map(lambda it: _download_resized(tmdb.s, it["file_path"], SCENE_DIR / it["path"]), items),
                       total=len(items), desc="images"))
    items = [it for it, k in zip(items, ok) if k]

    from ..faces import FaceEngine, read_image

    # 3. per image: dHash, face boxes (cached; the detector is only loaded if something is new)
    #    and the split
    faces = json.loads(FACES_CACHE.read_text()) if FACES_CACHE.exists() else {}
    engine = None
    for i, it in enumerate(tqdm(items, desc="faces + dhash")):
        img = read_image(SCENE_DIR / it["path"])
        h, w = img.shape[:2]
        it["dhash"] = dhash(img)
        if it["path"] not in faces:
            engine = engine or FaceEngine(det_size=640)
            # boxes as fractions of width/height (independent of the image size), 4 decimals
            faces[it["path"]] = [[round(float(v), 4) for v in (f.bbox / [w, h, w, h])] for f in engine.faces(img)]
        it["faces"] = faces[it["path"]]
        it["split"] = "unseen" if it.pop("unseen", False) else episode_split(it["key"], it["episode"])
        if i % 2000 == 0:  # checkpoint the face cache now and then
            FACES_CACHE.write_text(json.dumps(faces))
    FACES_CACHE.write_text(json.dumps(faces))

    # 4. mark val/test/unseen copies of train frames, write the manifest, summarize
    n_dup = drop_near_duplicates(items)
    MANIFEST.write_text(json.dumps(items))
    counts = {sp: sum(1 for it in items if it["split"] == sp) for sp in ("train", "val", "test", "unseen", "dup")}
    n_by_key = Counter(it["key"] for it in items if it["split"] == "train")
    per_class = np.array([n_by_key[s["key"]] for s in shows["train"]])
    return {"images": len(items), **counts, "near_duplicates_dropped": n_dup,
            "train_per_class_min_median_max": [int(per_class.min()), int(np.median(per_class)), int(per_class.max())],
            "with_faces": sum(1 for it in items if it["faces"])}
