"""Evaluation and failure analysis of the face matcher (`wta eval`).

Hand-labeled screenshots (`wta label`) are the real test, but they take hours to make, so two
test sets are also built automatically from TMDb. Each covers part of what the labels would:

photos   Held-out profile photos, with exact labels. For 800 gallery actors: one TMDb profile
         photo that was *not* used to build their template (exact duplicates of a template photo
         dropped). For 500 actors from the casts of the scene dataset's shows who are *not* in the
         gallery: their main photo. This measures closed-set accuracy (top-1 / top-5), open-set
         rejection (the unknown threshold: identification rate at a false-accept rate), and,
         by degrading the aligned faces (lower resolution, blur, darkness, JPEG), what each
         screenshot-like problem costs on its own.

frames   TMDb episode stills: the scene dataset's val / test / unseen frames (448 px wide), so
         real TV frames, but the faces aren't labeled. What is known is who is credited in the
         episode. A wrong match lands on someone credited in that episode by chance only ~0.3%
         of the time, so "the top match is credited in this episode" estimates precision. It
         errs low when the right actor is uncredited (extras, missing guest credits) and
         slightly high when a wrong match is a co-star. The unknown threshold is chosen on val
         and reported on test. Precision is broken down by face size, pose (yaw from the
         landmarks), blur and brightness, and the actors that attract the most wrong matches
         ("hubs") are listed. Re-ranking with show context is reported too, as an upper bound:
         it moves matches toward the show's cast, which can make a wrong co-star look right.

testset  The hand-labeled screenshots (testset/labels.json), when there are any: exact top-1 /
         top-5 with and without show context, unknown rejection, and accuracy by the labeler's
         difficulty tags.

Everything is cached under data/eval/; failure contact sheets are written there too.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from . import config

EVAL_DIR = config.DATA / "eval"
PHOTO_SET = EVAL_DIR / "photos.json"
PHOTO_DIR = EVAL_DIR / "photos"
PHOTO_FEATS = EVAL_DIR / "photo_feats.npz"
FRAME_FEATS = EVAL_DIR / "frame_feats.npz"
CREDITS = EVAL_DIR / "episode_credits.json"
RESULTS = EVAL_DIR / "eval.json"

SIZE_BINS = (0, 20, 28, 40, 56, 80, 10_000)  # face size (shorter box side, px)
YAW_BINS = (0, 0.15, 0.3, 0.5, 10)  # |nose offset| / eye distance: 0 frontal, >0.5 near profile
DEGRADE = {  # applied to the aligned 112x112 face
    "resolution": (112, 64, 48, 32, 24, 16),  # face downscaled to N px and back
    "blur": (0, 1, 2, 3, 4),  # Gaussian sigma, px at 112
    "dark": (1.0, 0.5, 0.3, 0.2, 0.1),  # brightness factor, plus sensor-like noise
    "jpeg": (95, 50, 20, 10, 5),  # JPEG quality
}
PRECISION_TARGETS = (0.90, 0.95)


# ------------------------------------------------------------------ shared helpers
def _save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))


def _rec_model(engine):
    return engine.app.models["recognition"]


def _embed_crops(engine, crops: np.ndarray, batch: int = 128) -> np.ndarray:
    """ArcFace embeddings of aligned 112x112 BGR faces, L2-normalized."""
    rec = _rec_model(engine)
    out = []
    for i in range(0, len(crops), batch):
        f = rec.get_feat(list(crops[i:i + batch]))
        out.append(f / np.linalg.norm(f, axis=1, keepdims=True))
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 512), np.float32)


def _align(img, kps) -> np.ndarray:
    from insightface.utils import face_align

    return face_align.norm_crop(img, landmark=np.asarray(kps, np.float32), image_size=112)


def _yaw(kps) -> float:
    """Horizontal nose offset from the eyes' midpoint, in eye distances (0 = frontal)."""
    k = np.asarray(kps)
    eye_d = np.linalg.norm(k[1] - k[0])
    return float(abs(k[2, 0] - (k[0, 0] + k[1, 0]) / 2) / max(eye_d, 1e-3))


def _top_k(emb: np.ndarray, templates: np.ndarray, k: int = 5, chunk: int = 4096):
    """Top-k gallery rows and scores for each embedding (row-wise)."""
    rows, scores = [], []
    for i in range(0, len(emb), chunk):
        s = emb[i:i + chunk] @ templates.T
        idx = np.argpartition(-s, k, axis=1)[:, :k]
        part = np.take_along_axis(s, idx, 1)
        order = np.argsort(-part, axis=1)
        rows.append(np.take_along_axis(idx, order, 1))
        scores.append(np.take_along_axis(part, order, 1))
    if not rows:
        return np.zeros((0, k), np.int64), np.zeros((0, k), np.float32)
    return np.concatenate(rows), np.concatenate(scores)


def _r(x, n=4):
    return None if x is None else round(float(x), n)


def _contact_sheet(tiles: list[tuple[np.ndarray, list[str]]], out: Path, cols: int = 6, tile: int = 160):
    """Grid of face crops with up to 3 caption lines each."""
    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    cap_h = 48
    sheet = np.full((rows * (tile + cap_h), cols * tile, 3), 255, np.uint8)
    for i, (img, lines) in enumerate(tiles):
        r, c = divmod(i, cols)
        y, x = r * (tile + cap_h), c * tile
        h, w = img.shape[:2]
        s = tile / max(h, w)
        im = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                        interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        sheet[y:y + im.shape[0], x:x + im.shape[1]] = im
        for j, line in enumerate(lines[:3]):
            cv2.putText(sheet, line[:26], (x + 3, y + tile + 13 + 15 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (20, 20, 20), 1, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)


# ------------------------------------------------------------------ photos
def build_photo_set(tmdb, gallery, n_in: int = 800, n_out: int = 500, seed: int = 0) -> list[dict]:
    if PHOTO_SET.exists():
        return json.loads(PHOTO_SET.read_text())
    from .scene.data import SHOWS

    rng = random.Random(seed)
    people = gallery.people
    ids = [int(i) for i in gallery.ids]
    rng.shuffle(ids)
    cand = [i for i in ids if people[str(i)].get("n_photos_available", 0) > len(people[str(i)]["photos"])]
    cand = cand[: int(n_in * 1.1)]
    with ThreadPoolExecutor(16) as ex:
        raws = list(tqdm(ex.map(tmdb.person, cand), total=len(cand), desc="held-out photo lists"))
    items = []
    for pid, raw in zip(cand, raws):
        used = set(people[str(pid)]["photos"])
        held = sorted({im["file_path"] for im in (raw or {}).get("images", {}).get("profiles", [])} - used)
        if held and len(items) < n_in:
            items.append({"person_id": pid, "file_path": rng.choice(held), "in_gallery": True})

    shows = json.loads(SHOWS.read_text())
    sids = [s["id"] for s in shows["train"] + shows["unseen"]]
    with ThreadPoolExecutor(16) as ex:
        casts = list(tqdm(ex.map(tmdb.tv_cast, sids), total=len(sids), desc="show casts"))
    pool = {}
    for cast in casts:
        for c in cast:
            if (c.get("profile_path") and c.get("known_for_department") == "Acting" and not c.get("adult")
                    and c["id"] not in gallery.row):
                pool[c["id"]] = c["profile_path"]
    out_ids = sorted(pool)
    rng.shuffle(out_ids)
    items += [{"person_id": i, "file_path": pool[i], "in_gallery": False} for i in out_ids[:n_out]]

    def dl(it):
        return tmdb.download_image(it["file_path"], PHOTO_DIR / str(it["person_id"]) / it["file_path"].lstrip("/"))

    with ThreadPoolExecutor(16) as ex:
        ok = list(tqdm(ex.map(dl, items), total=len(items), desc="downloading photos"))
    items = [it for it, p in zip(items, ok) if p is not None]
    _save_json(PHOTO_SET, items)
    return items


def photo_features(items: list[dict], engine, refresh: bool = False):
    """Largest face in each photo: aligned crop + embedding. Photos with no face are dropped."""
    if PHOTO_FEATS.exists() and not refresh:
        with np.load(PHOTO_FEATS) as z:
            if int(z["n_items"]) == len(items):
                return z["item"], z["crops"], z["emb"]
    from .faces import read_image

    keep, crops = [], []
    for j, it in enumerate(tqdm(items, desc="photo faces")):
        try:
            img = read_image(PHOTO_DIR / str(it["person_id"]) / it["file_path"].lstrip("/"))
        except ValueError:
            continue
        faces = [f for f in engine.faces(img) if f.det_score >= 0.5]
        if faces:
            keep.append(j)
            crops.append(_align(img, faces[0].kps))
    crops = np.array(crops, np.uint8).reshape(-1, 112, 112, 3)
    emb = _embed_crops(engine, crops)
    item = np.array(keep, np.int64)
    np.savez_compressed(PHOTO_FEATS, n_items=len(items), item=item, crops=crops, emb=emb)
    return item, crops, emb


def degrade(crops: np.ndarray, kind: str, level, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty_like(crops)
    for i, c in enumerate(crops):
        if kind == "resolution":
            x = c if level >= 112 else cv2.resize(cv2.resize(c, (level, level), interpolation=cv2.INTER_AREA),
                                                  (112, 112), interpolation=cv2.INTER_LINEAR)
        elif kind == "blur":
            x = c if level == 0 else cv2.GaussianBlur(c, (0, 0), level)
        elif kind == "dark":
            x = c if level >= 1 else np.clip(c.astype(np.float32) * level + rng.normal(0, 3, c.shape), 0, 255)
        elif kind == "jpeg":
            x = cv2.imdecode(cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, int(level)])[1], cv2.IMREAD_COLOR)
        else:
            raise ValueError(kind)
        out[i] = x
    return out


def _open_set(s_in, correct_in, s_out) -> dict:
    """Identification rate (top-1 right and accepted) at the thresholds that let through 1/5/10%
    of out-of-gallery faces, plus the threshold that makes the most right decisions (classes
    weighted equally)."""
    res = {}
    for far in (0.01, 0.05, 0.10):
        t = float(np.quantile(s_out, 1 - far))
        res[f"far_{int(far * 100)}pct"] = {"threshold": _r(t), "identified": _r((correct_in & (s_in >= t)).mean())}
    taus = np.linspace(0.05, 0.7, 131)
    bal = [0.5 * (correct_in & (s_in >= t)).mean() + 0.5 * (s_out < t).mean() for t in taus]
    b = int(np.argmax(bal))
    res["best_balanced"] = {"threshold": _r(taus[b]), "balanced_acc": _r(bal[b]),
                            "identified": _r((correct_in & (s_in >= taus[b])).mean()),
                            "false_accept": _r((s_out >= taus[b]).mean())}
    return res


def eval_photos(tmdb, gallery, engine, refresh: bool = False) -> dict:
    items = build_photo_set(tmdb, gallery)
    item, crops, emb = photo_features(items, engine, refresh)
    pid = np.array([items[j]["person_id"] for j in item])
    in_g = np.array([items[j]["in_gallery"] for j in item])
    true_row = np.array([gallery.row.get(int(p), -1) for p in pid])

    # drop held-out photos that are copies of a template photo (same image uploaded twice)
    dup = np.zeros(len(item), bool)
    for i in np.flatnonzero(in_g):
        own = gallery.photo_emb[gallery.photo_owner == true_row[i]]
        dup[i] = len(own) > 0 and float((own @ emb[i]).max()) > 0.95
    sel = ~dup
    pid, in_g, true_row, crops, emb, item = pid[sel], in_g[sel], true_row[sel], crops[sel], emb[sel], item[sel]

    def run(e):
        rows, sc = _top_k(e, gallery.templates)
        top1 = rows[:, 0] == true_row
        top5 = (rows == true_row[:, None]).any(1)
        return rows, sc, top1, top5

    rows, sc, top1, top5 = run(emb)
    s1 = sc[:, 0]
    out = {
        "n_in_gallery": int(in_g.sum()), "n_out_of_gallery": int((~in_g).sum()),
        "duplicates_dropped": int(dup.sum()),
        "top1": _r(top1[in_g].mean()), "top5": _r(top5[in_g].mean()),
        "mean_score_right": _r(s1[in_g & top1].mean()), "mean_score_out": _r(s1[~in_g].mean()),
        "open_set": _open_set(s1[in_g], top1[in_g], s1[~in_g]),
    }
    from .match import DEFAULT_THRESHOLD

    t_bal = DEFAULT_THRESHOLD  # degradations are scored at the app's unknown threshold
    out["degradation_threshold"] = t_bal

    # wrong matches: same gender as the right actor? (look-alikes vs noise)
    wrong = np.flatnonzero(in_g & ~top1)
    g = gallery.people
    same_gender = [g[str(int(p))].get("gender") == g[str(int(gallery.ids[r]))].get("gender")
                   for p, r in zip(pid[wrong], rows[wrong, 0])]
    out["wrong_same_gender"] = _r(np.mean(same_gender)) if same_gender else None

    deg = {}
    for kind, levels in DEGRADE.items():
        deg[kind] = {}
        for lv in levels:
            e = _embed_crops(engine, degrade(crops, kind, lv))
            _, sc_d, t1, t5 = run(e)
            s = sc_d[:, 0]
            deg[kind][str(lv)] = {"top1": _r(t1[in_g].mean()), "top5": _r(t5[in_g].mean()),
                                  "identified_at_threshold": _r((t1 & (s >= t_bal))[in_g].mean()),
                                  "false_accept_at_threshold": _r((s >= t_bal)[~in_g].mean())}
    out["degradations"] = deg

    # failure sheet: misidentified held-out photos, query crop | photo of the actor it matched
    tiles = []
    for i in wrong[:24]:
        r = rows[i, 0]
        tiles.append((crops[i], [f"is {g[str(int(pid[i]))]['name']}", f"-> {g[str(int(gallery.ids[r]))]['name']}",
                                 f"score {sc[i, 0]:.2f} (right {float(emb[i] @ gallery.templates[true_row[i]]):.2f})"]))
    _contact_sheet(tiles, EVAL_DIR / "failures_photos.jpg")
    return out


# ------------------------------------------------------------------ frames
def _frame_items() -> list[dict]:
    from .scene.data import MANIFEST

    return [it for it in json.loads(MANIFEST.read_text()) if it["split"] in ("val", "test", "unseen")]


def frame_features(items: list[dict], engine, refresh: bool = False) -> dict:
    paths = np.array([it["path"] for it in items])
    if FRAME_FEATS.exists() and not refresh:
        with np.load(FRAME_FEATS) as z:
            if np.array_equal(z["paths"], paths):
                return dict(z)
    from .faces import read_image
    from .scene.data import SCENE_DIR

    cols = {k: [] for k in ("owner", "bbox", "kps", "det", "size", "emb", "blur", "bright")}
    for j, it in enumerate(tqdm(items, desc="frame faces")):
        img = read_image(SCENE_DIR / it["path"])
        for f in engine.faces(img):
            crop = _align(img, f.kps)
            grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            for k, v in (("owner", j), ("bbox", f.bbox), ("kps", f.kps), ("det", f.det_score), ("size", f.size),
                         ("emb", f.embedding), ("blur", cv2.Laplacian(grey[16:96, 16:96], cv2.CV_64F).var()),
                         ("bright", grey[16:96, 16:96].mean())):
                cols[k].append(v)
    z = {"paths": paths, "owner": np.array(cols["owner"], np.int64),
         "bbox": np.array(cols["bbox"], np.float32).reshape(-1, 4), "kps": np.array(cols["kps"], np.float32).reshape(-1, 5, 2),
         "det": np.array(cols["det"], np.float32), "size": np.array(cols["size"], np.float32),
         "emb": np.array(cols["emb"], np.float32).reshape(-1, 512), "blur": np.array(cols["blur"], np.float32),
         "bright": np.array(cols["bright"], np.float32)}
    FRAME_FEATS.parent.mkdir(parents=True, exist_ok=True)
    np.savez(FRAME_FEATS, **z)
    return z


def episode_credits(tmdb, items: list[dict]) -> dict[str, list[int]]:
    """Everyone credited in each frame's episode (cast + guest stars)."""
    cache = json.loads(CREDITS.read_text()) if CREDITS.exists() else {}
    todo = sorted({f"{it['key']}|{it['episode']}" for it in items if it.get("episode")} - set(cache))

    def get(k):
        key, ep = k.split("|")
        m = re.fullmatch(r"s(\d+)e(\d+)", ep)
        if not m:
            return k, []
        d = tmdb.get(f"/tv/{key.split(':')[1]}/season/{int(m[1])}/episode/{int(m[2])}/credits")
        return k, sorted({c["id"] for c in d.get("cast", []) + d.get("guest_stars", [])})

    with ThreadPoolExecutor(16) as ex:
        for k, ids in tqdm(ex.map(get, todo), total=len(todo), desc="episode credits"):
            cache[k] = ids
    _save_json(CREDITS, cache)
    return cache


def _bin_table(values, bins, mask, consistent, accepted) -> dict:
    out = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = mask & (values >= lo) & (values < hi)
        name = f"{lo:g}-{hi:g}" if hi < 1000 else f"{lo:g}+"
        out[name] = {"faces": int(m.sum()), "precision_all": _r(consistent[m].mean()) if m.any() else None,
                     "accepted": _r(accepted[m].mean()) if m.any() else None,
                     "precision_accepted": _r(consistent[m & accepted].mean()) if (m & accepted).any() else None}
    return out


def eval_frames(tmdb, gallery, engine, refresh: bool = False) -> dict:
    from .scene.data import SCENE_DIR
    from .show_eval import CACHE as SHOW_CACHE

    items = _frame_items()
    z = frame_features(items, engine, refresh)
    credits = episode_credits(tmdb, items)
    owner = z["owner"]
    frame_group = np.array([it["split"] for it in items])
    group = frame_group[owner]
    cred = [set(credits.get(f"{it['key']}|{it.get('episode')}", [])) for it in items]
    gal_ids = set(int(i) for i in gallery.ids)
    answerable_frame = np.array([bool(c & gal_ids) for c in cred])
    has_credits = np.array([bool(c) for c in cred])
    rows, sc = _top_k(z["emb"], gallery.templates)
    pids = gallery.ids[rows]
    consistent = np.array([int(p) in cred[o] for p, o in zip(pids[:, 0], owner)])
    consistent5 = np.array([any(int(p) in cred[o] for p in ps) for ps, o in zip(pids, owner)])
    s1 = sc[:, 0]
    yaw = np.array([_yaw(k) for k in z["kps"]])
    base = has_credits[owner]
    chance = float(np.mean([len(c & gal_ids) / len(gal_ids) for c, a in zip(cred, has_credits) if a]))

    def curve(mask):
        taus = np.round(np.arange(0.10, 0.62, 0.02), 2)
        return {str(t): {"precision": _r(consistent[mask & (s1 >= t)].mean()) if (mask & (s1 >= t)).any() else None,
                         "accepted": _r((s1 >= t)[mask].mean())} for t in taus}

    val, test, unseen = (base & (group == g) for g in ("val", "test", "unseen"))
    taus = np.arange(0.10, 0.70, 0.005)
    chosen = {}
    for target in PRECISION_TARGETS:
        ok = [t for t in taus if (val & (s1 >= t)).sum() >= 50 and consistent[val & (s1 >= t)].mean() >= target]
        t = float(min(ok)) if ok else None
        chosen[str(target)] = {"threshold": _r(t, 3)}
        for name, m in (("val", val), ("test", test), ("unseen", unseen)):
            if t is not None:
                chosen[str(target)][name] = {"precision": _r(consistent[m & (s1 >= t)].mean()),
                                             "accepted": _r((s1 >= t)[m].mean()),
                                             "answerable_frames_accepted": _r((s1 >= t)[m & answerable_frame[owner]].mean())}
    t_use = chosen[str(PRECISION_TARGETS[0])]["threshold"] or 0.3
    accepted = s1 >= t_use

    out = {
        "frames": {g: int((frame_group == g).sum()) for g in ("val", "test", "unseen")},
        "faces": {g: int((base & (group == g)).sum()) for g in ("val", "test", "unseen")},
        "chance_precision": _r(chance, 5),
        "test": {"precision_top1_all": _r(consistent[test].mean()), "top5_has_credited": _r(consistent5[test].mean()),
                 "answerable_frames_precision_top1": _r(consistent[test & answerable_frame[owner]].mean())},
        "unseen": {"precision_top1_all": _r(consistent[unseen].mean()), "top5_has_credited": _r(consistent5[unseen].mean())},
        "thresholds": chosen, "threshold_used": _r(t_use, 3),
        "curve_test": curve(test),
        "by_size_test": _bin_table(z["size"], SIZE_BINS, test, consistent, accepted),
        "by_yaw_test": _bin_table(yaw, YAW_BINS, test, consistent, accepted),
    }
    # blur / brightness by test-set quartile
    for name, v in (("blur", z["blur"]), ("brightness", z["bright"])):
        q = np.quantile(v[test], [0, 0.25, 0.5, 0.75]).tolist() + [1e9]
        out[f"by_{name}_test"] = _bin_table(v, q, test, consistent, accepted)

    # hubs: gallery actors that are the top match for many faces they can't be (not credited)
    wrong = test & ~consistent & accepted
    hub = Counter(int(p) for p in pids[wrong, 0])
    allc = Counter(int(p) for p in pids[test, 0])
    g = gallery.people
    out["hubs_test"] = [{"name": g[str(p)]["name"], "wrong_accepted": n, "top1_total": allc[p]}
                        for p, n in hub.most_common(10)]
    out["confident_wrong_share_top10_hubs"] = _r(sum(n for _, n in hub.most_common(10)) / max(1, wrong.sum()))

    # show context (faces + scene) re-ranking, test frames: an upper bound (see docstring)
    out["reranked_test"] = _rerank(items, z, gallery, cred, test, s1, consistent, owner, SHOW_CACHE)

    # failure sheet: confident (accepted) test matches to someone not credited in the episode
    from .faces import read_image

    rng = np.random.default_rng(0)
    pick = rng.permutation(np.flatnonzero(wrong))[:36]
    tiles = []
    for i in sorted(pick, key=lambda i: -s1[i]):
        it = items[owner[i]]
        img = read_image(SCENE_DIR / it["path"])
        x1, y1, x2, y2 = z["bbox"][i]
        m = 0.3 * (x2 - x1)
        crop = img[int(max(0, y1 - m)):int(y2 + m), int(max(0, x1 - m)):int(x2 + m)]
        show = next((s["name"] for s in _shows() if s["key"] == it["key"]), it["key"])
        tiles.append((crop, [f"-> {g[str(int(pids[i, 0]))]['name']}", f"{s1[i]:.2f}  {int(z['size'][i])}px",
                             f"{show} {it['episode']}"]))
    _contact_sheet(tiles, EVAL_DIR / "failures_frames.jpg")
    return out


def _shows() -> list[dict]:
    from .scene.data import SHOWS

    s = json.loads(SHOWS.read_text())
    return s["train"] + s["unseen"]


def _rerank(items, z, gallery, cred, test, s1, consistent, owner, show_cache) -> dict | None:
    from .match import FaceResult
    from .scene.infer import SceneClassifier
    from .shows import ShowIndex, infer_shows, scene_evidence

    if not show_cache.exists():
        return None
    with np.load(show_cache) as c:
        by_path = {p: i for i, p in enumerate(c["paths"])}
        probs = c["probs"]
    clf = SceneClassifier()
    index = ShowIndex(gallery, extra_titles=clf.titles())
    after = consistent.copy()
    frames = np.unique(owner[test])
    for j in tqdm(frames, desc="re-ranking (test)"):
        idx = np.flatnonzero(owner == j)
        res = [FaceResult(z["bbox"][i].tolist(), float(z["det"][i]), float(z["size"][i]),
                          scores=gallery.scores(z["emb"][i])) for i in idx]
        for r in res:
            r.matches = gallery.top_k(r.scores, 5)
        p = by_path.get(items[j]["path"])
        scene = scene_evidence(index, probs[p], clf.keys, clf.class_prior) if p is not None else None
        infer_shows(res, index, scene=scene)
        for i, r in zip(idx, res):
            after[i] = r.matches[0].person_id in cred[j]
    return {"precision_top1_all_before": _r(consistent[test].mean()), "precision_top1_all_after": _r(after[test].mean()),
            "by_size_after": _bin_table(z["size"], SIZE_BINS, test, after, np.ones_like(after))}


# ------------------------------------------------------------------ hand-labeled test set
def eval_testset(gallery, engine, root: Path | None = None) -> dict | None:
    from .faces import read_image
    from .match import FaceResult
    from .scene.infer import MODEL_DIR, SceneClassifier
    from .shows import ShowIndex, infer_shows, scene_evidence

    root = root or (config.ROOT / "testset")
    f = root / "labels.json"
    if not f.exists():
        return None
    recs = [r for r in json.loads(f.read_text())["images"].values()
            if any(x["status"] in ("actor", "extra") for x in r["faces"])]
    if not recs:
        return None
    clf = SceneClassifier() if (MODEL_DIR / "model.onnx").exists() else None
    index = ShowIndex(gallery, extra_titles=clf.titles() if clf else None)
    rows = []
    for rec in tqdm(recs, desc="labeled screenshots"):
        img = read_image(root / "images" / rec["file"])
        faces = {tuple(np.round(x.bbox, 1)): x for x in engine.faces(img)}
        labeled = [x for x in rec["faces"] if x["status"] in ("actor", "extra")]
        res = []
        for x in labeled:  # re-embed the labeled box: nearest detection to it
            b = np.array(x["bbox"])
            best = min(faces.values(), key=lambda d: np.abs(d.bbox - b).sum(), default=None)
            if best is None:
                continue
            s = gallery.scores(best.embedding)
            res.append((x, FaceResult(x["bbox"], best.det_score, best.size, gallery.top_k(s, 5), scores=s)))
        before = [[m.person_id for m in r.matches] for _, r in res]
        scene = None
        if clf:
            scene = scene_evidence(index, clf.probs(img, [r.bbox for _, r in res]), clf.keys, clf.class_prior)
        infer_shows([r for _, r in res], index, scene=scene)
        for (x, r), b in zip(res, before):
            rows.append({"person_id": x["person_id"] if x["status"] == "actor" else None,
                         "in_gallery": x["person_id"] in gallery.row if x["status"] == "actor" else False,
                         "tags": x.get("tags", []), "size": r.size, "s1": float(r.scores.max()),
                         "top5_before": b, "top5_after": [m.person_id for m in r.matches]})
    known = [r for r in rows if r["in_gallery"]]
    unknown = [r for r in rows if not r["in_gallery"]]

    def acc(rs, key, k):
        return _r(np.mean([r["person_id"] in r[key][:k] for r in rs])) if rs else None

    out = {"faces": len(rows), "in_gallery": len(known), "not_in_gallery_or_extra": len(unknown),
           "top1": acc(known, "top5_before", 1), "top5": acc(known, "top5_before", 5),
           "top1_with_show": acc(known, "top5_after", 1), "top5_with_show": acc(known, "top5_after", 5)}
    from .match import DEFAULT_THRESHOLD

    out["unknown_rejected"] = _r(np.mean([r["s1"] < DEFAULT_THRESHOLD for r in unknown])) if unknown else None
    out["by_tag"] = {t: {"faces": len(rs), "top1": acc(rs, "top5_before", 1), "top1_with_show": acc(rs, "top5_after", 1)}
                     for t in sorted({t for r in known for t in r["tags"]})
                     for rs in [[r for r in known if t in r["tags"]]]}
    return out


# ------------------------------------------------------------------ entry point
def evaluate(parts=("photos", "frames", "testset"), refresh: bool = False) -> dict:
    from .faces import FaceEngine
    from .match import Gallery
    from .tmdb import TMDb

    gallery = Gallery()
    out = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    tmdb = TMDb() if {"photos", "frames"} & set(parts) else None
    if "photos" in parts:
        out["photos"] = eval_photos(tmdb, gallery, FaceEngine(det_size=320), refresh)
        _save_json(RESULTS, out)
    if "frames" in parts:
        out["frames"] = eval_frames(tmdb, gallery, FaceEngine(), refresh)
        _save_json(RESULTS, out)
    if "testset" in parts:
        out["testset"] = eval_testset(gallery, FaceEngine(det_size=960))
        _save_json(RESULTS, out)
    return out
