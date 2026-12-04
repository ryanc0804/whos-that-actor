"""Evaluate show inference (faces, scene, both) on the scene dataset's held-out frames (step 5).

Every frame is a TMDb still or backdrop of a known show, so the right title is known even though
the faces aren't labeled. Three ways of naming the show, all on the same title prior:

    faces   step 4 alone: the cast credits of each face's likely actors
    scene   the scene classifier alone, as a likelihood ratio (shows.scene_evidence)
    both    step 5: faces and scene together

SCENE_ALPHA is chosen on the val frames plus half of the unseen shows, weighted equally (a real
screenshot may well come from a show, or a movie, that the classifier never saw), by the mean log
probability of the right answer: the true title, or "none of these" when no gallery actor is
credited in it and the classifier doesn't know it. Results are reported on the test frames and
the other half of the unseen shows.

Faces (SCRFD + ArcFace) and the classifier's output are computed once and cached in
data/scene/show_eval_cache.npz.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
from tqdm import tqdm

from .faces import FaceEngine, read_image
from .match import FaceResult, Gallery
from .scene.data import MANIFEST, SCENE_DIR
from .scene.infer import SceneClassifier
from .shows import P_OTHER, ShowIndex, _logsumexp, face_evidence

CACHE = SCENE_DIR / "show_eval_cache.npz"
RESULTS = SCENE_DIR / "show_eval.json"
ALPHAS = (0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.99)
GROUPS = ("val", "unseen_tune", "test", "unseen_test")


def _group(it: dict) -> str:
    if it["split"] != "unseen":
        return it["split"]
    return ("unseen_tune", "unseen_test")[int(hashlib.md5(it["key"].encode()).hexdigest(), 16) % 2]


def _features(items: list[dict], clf: SceneClassifier, refresh: bool = False):
    """Per frame: face embeddings (flattened, with owner frame and size) and the classifier's probs."""
    paths = np.array([it["path"] for it in items])
    if CACHE.exists() and not refresh:
        with np.load(CACHE) as z:
            if np.array_equal(z["paths"], paths) and z["probs"].shape[1] == len(clf.keys):
                return z["emb"], z["owner"], z["size"], z["probs"]
    engine = FaceEngine()
    emb, owner, size = [], [], []
    probs = np.zeros((len(items), len(clf.keys)), np.float32)
    for j, it in enumerate(tqdm(items, desc="faces + scene")):
        img = read_image(SCENE_DIR / it["path"])
        faces = engine.faces(img)
        probs[j] = clf.probs(img, [f.bbox.tolist() for f in faces])
        for f in faces:
            emb.append(f.embedding)
            owner.append(j)
            size.append(f.size)
    emb = np.array(emb, np.float32).reshape(-1, 512)
    owner, size = np.array(owner, np.int64), np.array(size, np.float32)
    np.savez(CACHE, paths=paths, emb=emb, owner=owner, size=size, probs=probs)
    return emb, owner, size, probs


def evaluate(alphas=ALPHAS, refresh: bool = False) -> dict:
    items = [it for it in json.loads(MANIFEST.read_text()) if it["split"] in ("val", "test", "unseen")]
    clf = SceneClassifier()
    emb, owner, size, probs = _features(items, clf, refresh)
    gallery = Gallery()
    index = ShowIndex(gallery, extra_titles=clf.titles())
    cls_t = index.title_index(clf.keys)
    ratio = probs / clf.class_prior
    log_t0 = float(np.log(P_OTHER))
    prior = np.log1p(-P_OTHER) + index.log_prior
    starts = np.searchsorted(owner, np.arange(len(items) + 1))

    methods = ["faces"] + [f"scene@{a}" for a in alphas] + [f"both@{a}" for a in alphas]
    rec = {m: np.zeros((len(items), 4)) for m in methods}  # top-1 hit, top-3 hit, log P(answer), max P(title)
    for j, it in enumerate(tqdm(items, desc="scoring")):
        faces = [FaceResult([0, 0, 0, 0], 1.0, float(size[r]), scores=gallery.scores(emb[r]))
                 for r in range(starts[j], starts[j + 1])]
        lp_faces = prior.copy()
        for *_, llr in face_evidence(faces, index):
            lp_faces += llr
        target = index.keys.get(it["key"])  # None: nothing knows this title, the answer is "none"

        def score(lp):
            z = np.logaddexp(_logsumexp(lp), log_t0)
            conf = float(np.exp(lp.max() - z))
            if target is None:
                return 0.0, 0.0, log_t0 - z, conf
            rank = int((lp > lp[target]).sum())
            return float(rank == 0), float(rank < 3), float(lp[target] - z), conf

        rec["faces"][j] = score(lp_faces)
        for a in alphas:
            s = np.log((1 - a) + a * ratio[j])
            lp = prior.copy()
            lp[cls_t] += s
            rec[f"scene@{a}"][j] = score(lp)
            lp = lp_faces.copy()
            lp[cls_t] += s
            rec[f"both@{a}"][j] = score(lp)

    group = np.array([_group(it) for it in items])
    n_faces = np.diff(starts)
    known = np.array([index.keys.get(it["key"]) is not None for it in items])

    def summary(m: str, mask: np.ndarray) -> dict:
        r = rec[m][mask]
        conf = r[:, 3] >= 0.5
        return {"n": int(mask.sum()), "top1": round(float(r[:, 0].mean()), 4), "top3": round(float(r[:, 1].mean()), 4),
                "loglik": round(float(r[:, 2].mean()), 4), "confident": round(float(conf.mean()), 4),
                "confident_acc": round(float(r[conf, 0].mean()), 4) if conf.any() else None}

    tune = {a: 0.5 * rec[f"both@{a}"][group == "val", 2].mean() + 0.5 * rec[f"both@{a}"][group == "unseen_tune", 2].mean()
            for a in alphas}
    best = max(tune, key=tune.get)
    report = {"faces": "faces", "scene": f"scene@{best}", "both": f"both@{best}"}
    out = {
        "alpha": best,
        "tuning_loglik": {str(a): round(float(v), 4) for a, v in tune.items()},
        "titles_in_index": len(index),
        "frames": {g: int((group == g).sum()) for g in GROUPS},
        "frames_with_answerable_title": {g: round(float(known[group == g].mean()), 4) for g in GROUPS},
        "classifier_argmax_top1_test": round(float(
            (np.array(clf.keys)[probs[group == "test"].argmax(1)] == np.array([it["key"] for it in items])[group == "test"]).mean()), 4),
        "results": {g: {name: summary(m, group == g) for name, m in report.items()} for g in GROUPS},
        "test_by_faces": {b: {name: summary(m, (group == "test") & sel) for name, m in report.items()}
                          for b, sel in (("0", n_faces == 0), ("1", n_faces == 1), ("2+", n_faces >= 2))},
        "unseen_test_by_faces": {b: {name: summary(m, (group == "unseen_test") & sel) for name, m in report.items()}
                                 for b, sel in (("0", n_faces == 0), ("1", n_faces == 1), ("2+", n_faces >= 2))},
        "alpha_sweep_test_top1": {str(a): round(float(rec[f"both@{a}"][group == "test", 0].mean()), 4) for a in alphas},
        "alpha_sweep_unseen_test_confident_wrong": {
            str(a): round(float(((rec[f"both@{a}"][:, 3] >= 0.5) & (rec[f"both@{a}"][:, 0] == 0))[group == "unseen_test"].mean()), 4)
            for a in alphas},
    }
    RESULTS.write_text(json.dumps(out, indent=1))
    return out


PRIOR_POWERS = (0.5, 1.0, 1.5, 2.0, 3.0)
P_OTHERS = (0.5, 0.3, 0.2, 0.1, 0.05, 0.02)
PRIOR_RESULTS = SCENE_DIR / "show_eval_prior.json"


def tune_prior(alpha: float | None = None) -> dict:
    """Grid over PRIOR_POWER (how much popular titles are favored) and P_OTHER (prior of "none of
    these"), faces + scene at SCENE_ALPHA, chosen like alpha: mean log P(right answer) on val and
    unseen_tune, weighted equally. Neither changes which trained show the scene prefers, so this
    is mostly calibration; PRIOR_POWER also trades popular titles against obscure ones."""
    from .shows import SCENE_ALPHA

    alpha = SCENE_ALPHA if alpha is None else alpha
    items = [it for it in json.loads(MANIFEST.read_text()) if it["split"] in ("val", "test", "unseen")]
    clf = SceneClassifier()
    emb, owner, size, probs = _features(items, clf)
    gallery = Gallery()
    index = ShowIndex(gallery, extra_titles=clf.titles())
    cls_t = index.title_index(clf.keys)
    ratio = probs / clf.class_prior
    pop = np.log1p(np.array([m["popularity"] for m in index.meta]))
    lps = [pp * pop - _logsumexp(pp * pop) for pp in PRIOR_POWERS]
    starts = np.searchsorted(owner, np.arange(len(items) + 1))
    # per config and frame: top-1 hit, log P(answer), max P(title)
    rec = np.zeros((len(PRIOR_POWERS), len(P_OTHERS), len(items), 3))
    po = np.array(P_OTHERS)
    for j, it in enumerate(tqdm(items, desc="prior grid")):
        faces = [FaceResult([0, 0, 0, 0], 1.0, float(size[r]), scores=gallery.scores(emb[r]))
                 for r in range(starts[j], starts[j + 1])]
        base = np.zeros(len(index))
        for *_, llr in face_evidence(faces, index):
            base += llr
        base[cls_t] += np.log((1 - alpha) + alpha * ratio[j])
        target = index.keys.get(it["key"])
        for a, lp0 in enumerate(lps):
            lp = lp0 + base
            lse, top = _logsumexp(lp), int(lp.argmax())
            z = np.logaddexp(np.log1p(-po) + lse, np.log(po))
            ans = (np.log1p(-po) + lp[target] - z) if target is not None else (np.log(po) - z)
            rec[a, :, j, 0] = float(target is not None and top == target)
            rec[a, :, j, 1] = ans
            rec[a, :, j, 2] = np.exp(np.log1p(-po) + lp[top] - z)

    group = np.array([_group(it) for it in items])
    tune = 0.5 * rec[:, :, group == "val", 1].mean(-1) + 0.5 * rec[:, :, group == "unseen_tune", 1].mean(-1)
    a, b = np.unravel_index(np.argmax(tune), tune.shape)

    def summary(a, b, g):
        r = rec[a, b, group == g]
        conf = r[:, 2] >= 0.5
        return {"top1": round(float(r[:, 0].mean()), 4), "loglik": round(float(r[:, 1].mean()), 4),
                "confident": round(float(conf.mean()), 4),
                "confident_acc": round(float(r[conf, 0].mean()), 4) if conf.any() else None}

    from .shows import P_OTHER, PRIOR_POWER

    cur = (PRIOR_POWERS.index(PRIOR_POWER), P_OTHERS.index(P_OTHER))
    out = {"alpha": alpha, "prior_power": PRIOR_POWERS[a], "p_other": P_OTHERS[b],
           "tuning_loglik": {f"{pp}/{p}": round(float(tune[i, k]), 4)
                             for i, pp in enumerate(PRIOR_POWERS) for k, p in enumerate(P_OTHERS)},
           "chosen": {g: summary(a, b, g) for g in GROUPS},
           "current": {g: summary(*cur, g) for g in GROUPS}}
    PRIOR_RESULTS.write_text(json.dumps(out, indent=1))
    return out
