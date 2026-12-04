"""Evaluate show inference (faces, scene, both) on the scene dataset's held-out frames (step 5).

Every frame is a TMDb episode still of a known show (val, test and unseen hold no backdrops), so
the right title is known even though the faces aren't labeled. Three ways of naming the show, all
on the same title prior:

    faces   step 4 alone: the cast credits of each face's likely actors
    scene   the scene classifier alone, as a likelihood ratio (shows.scene_evidence)
    both    step 5: faces and scene together

SCENE_ALPHA is chosen on the val frames plus half of the unseen shows, weighted equally (a real
screenshot may well come from a show, or a movie, that the classifier never saw), by the mean log
probability of the right answer: the true title, or "none of these" when no gallery actor is
credited in it and the classifier doesn't know it. Results are reported on the test frames and
the other half of the unseen shows. The chosen value is reported, not written anywhere: it is
copied into shows.SCENE_ALPHA by hand. tune_prior() does the same for PRIOR_POWER and P_OTHER.

The posterior is computed here directly from shows.face_evidence and the scene likelihood ratio
(the same formula as shows.infer_shows, without the per-face re-ranking), so that all alphas can
be scored from one pass over the cached features.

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
    """Evaluation group of a frame: its split, with the unseen shows divided in two halves.

    An unseen show goes to unseen_tune or unseen_test by the parity of the MD5 of its key, so
    every frame of one show lands in the same half and the split is the same on every run.

    Args:
        it: manifest record (needs "split" and "key").

    Returns:
        "val", "test", "unseen_tune" or "unseen_test".
    """
    if it["split"] != "unseen":
        return it["split"]
    return ("unseen_tune", "unseen_test")[int(hashlib.md5(it["key"].encode()).hexdigest(), 16) % 2]


def _features(items: list[dict], clf: SceneClassifier, refresh: bool = False):
    """Per frame: face embeddings (flattened, with owner frame and size) and the classifier's probs.

    The cache is reused if it was made for the same frames (same paths, same order) and a
    classifier with the same number of classes.

    Args:
        items: manifest records of the frames to evaluate.
        clf: the scene classifier.
        refresh: recompute even if the cache matches.

    Returns:
        (emb, owner, size, probs) for the F faces found in all N frames:
            emb: (F, 512) float32 ArcFace embeddings, L2-normalized.
            owner: (F,) int64 index of the frame each face is in. Non-decreasing, because faces
                are appended frame by frame (evaluate() relies on this).
            size: (F,) float32 face size (shorter box side, px).
            probs: (N, C) float32 calibrated P(show) per frame, faces greyed out.
    """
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
        # the classifier masks the detected faces, as in the app
        probs[j] = clf.probs(img, [f.bbox.tolist() for f in faces])
        for f in faces:
            emb.append(f.embedding)
            owner.append(j)
            size.append(f.size)
    emb = np.array(emb, np.float32).reshape(-1, 512)  # reshape keeps (0, 512) if no faces at all
    owner, size = np.array(owner, np.int64), np.array(size, np.float32)
    np.savez(CACHE, paths=paths, emb=emb, owner=owner, size=size, probs=probs)
    return emb, owner, size, probs


def evaluate(alphas=ALPHAS, refresh: bool = False) -> dict:
    """Compare faces / scene / both on the held-out frames and choose SCENE_ALPHA (`wta show-eval`).

    For every frame and every method, the posterior over the index's titles plus "none of these"
    is computed and scored: is the right title ranked first, in the top 3, what log probability
    does the right answer get, and how confident is the top guess.

    Args:
        alphas: SCENE_ALPHA values to try (weight of the scene likelihood ratio).
        refresh: recompute the cached faces and classifier output.

    Returns:
        The results dict, also written to RESULTS: the chosen alpha, the tuning log-likelihood of
        each alpha, frame counts, per group the faces / scene / both summaries (see summary()),
        test and unseen_test broken down by number of faces, and alpha sweeps of test top-1 and
        of confident mistakes on unseen_test.
    """
    # ---- features, gallery, title index
    items = [it for it in json.loads(MANIFEST.read_text()) if it["split"] in ("val", "test", "unseen")]
    clf = SceneClassifier()
    emb, owner, size, probs = _features(items, clf, refresh)
    gallery = Gallery()
    index = ShowIndex(gallery, extra_titles=clf.titles())
    # index positions of the classifier's shows (never -1: they were added as extra_titles)
    cls_t = index.title_index(clf.keys)
    ratio = probs / clf.class_prior  # (N, C): p_s / q_s, the scene's likelihood ratio before mixing
    # log prior of "none of these" (t0) and of each title, which share the remaining 1 - P_OTHER
    log_t0 = float(np.log(P_OTHER))
    prior = np.log1p(-P_OTHER) + index.log_prior
    # owner is sorted, so the faces of frame j are rows starts[j]:starts[j + 1] (empty if it has none)
    starts = np.searchsorted(owner, np.arange(len(items) + 1))

    # ---- score every frame with every method
    methods = ["faces"] + [f"scene@{a}" for a in alphas] + [f"both@{a}" for a in alphas]
    rec = {m: np.zeros((len(items), 4)) for m in methods}  # top-1 hit, top-3 hit, log P(answer), max P(title)
    for j, it in enumerate(tqdm(items, desc="scoring")):
        # face_evidence only needs each face's score vector; the box and detection score are dummies
        faces = [FaceResult([0, 0, 0, 0], 1.0, float(size[r]), scores=gallery.scores(emb[r]))
                 for r in range(starts[j], starts[j + 1])]
        # unnormalized log posterior from the faces: prior + sum over faces of log LR_i(t)
        lp_faces = prior.copy()
        for *_, llr in face_evidence(faces, index):
            lp_faces += llr
        target = index.keys.get(it["key"])  # None: nothing knows this title, the answer is "none"

        def score(lp):
            """Score one unnormalized log posterior over the index titles.

            Args:
                lp: (T,) log prior + log likelihood ratios, aligned with index.meta.

            Returns:
                (top-1 hit, top-3 hit, log P(right answer), max P(title)). Ties with the target
                count in its favor. When the title isn't in the index the right answer is
                "none of these": no top-k hit is possible and its log probability is scored.
            """
            # normalizer over all titles plus t0
            z = np.logaddexp(_logsumexp(lp), log_t0)
            conf = float(np.exp(lp.max() - z))
            if target is None:
                return 0.0, 0.0, log_t0 - z, conf
            rank = int((lp > lp[target]).sum())  # titles strictly more probable than the right one
            return float(rank == 0), float(rank < 3), float(lp[target] - z), conf

        rec["faces"][j] = score(lp_faces)
        for a in alphas:
            # log LR_scene(s) = log((1 - a) + a p_s / q_s) for the trained shows, 0 for other titles
            s = np.log((1 - a) + a * ratio[j])
            lp = prior.copy()
            lp[cls_t] += s
            rec[f"scene@{a}"][j] = score(lp)
            lp = lp_faces.copy()
            lp[cls_t] += s
            rec[f"both@{a}"][j] = score(lp)

    group = np.array([_group(it) for it in items])
    n_faces = np.diff(starts)  # faces per frame
    known = np.array([index.keys.get(it["key"]) is not None for it in items])

    def summary(m: str, mask: np.ndarray) -> dict:
        """Summarize one method over a set of frames.

        Args:
            m: method name, a key of rec ("faces", "scene@<a>" or "both@<a>").
            mask: (N,) bool, the frames to include.

        Returns:
            n (frames), top1 and top3 (fraction of frames with the right title ranked first /
            in the top 3), loglik (mean log P(right answer)), confident (fraction of frames whose
            top title has P >= 0.5) and confident_acc (top-1 among those; None if there are none).
        """
        r = rec[m][mask]
        conf = r[:, 3] >= 0.5
        return {"n": int(mask.sum()), "top1": round(float(r[:, 0].mean()), 4), "top3": round(float(r[:, 1].mean()), 4),
                "loglik": round(float(r[:, 2].mean()), 4), "confident": round(float(conf.mean()), 4),
                "confident_acc": round(float(r[conf, 0].mean()), 4) if conf.any() else None}

    # ---- choose alpha: mean log P(right answer) of "both", val and unseen_tune weighted equally
    #      (unseen_tune has far fewer frames, but shows the classifier never saw matter as much)
    tune = {a: 0.5 * rec[f"both@{a}"][group == "val", 2].mean() + 0.5 * rec[f"both@{a}"][group == "unseen_tune", 2].mean()
            for a in alphas}
    best = max(tune, key=tune.get)
    report = {"faces": "faces", "scene": f"scene@{best}", "both": f"both@{best}"}
    # ---- results; "answerable" = the title is in the index, so ranking it first is possible
    out = {
        "alpha": best,
        "tuning_loglik": {str(a): round(float(v), 4) for a, v in tune.items()},
        "titles_in_index": len(index),
        "frames": {g: int((group == g).sum()) for g in GROUPS},
        "frames_with_answerable_title": {g: round(float(known[group == g].mean()), 4) for g in GROUPS},
        # the classifier's own argmax on test (no prior, no faces), for comparison with "scene"
        "classifier_argmax_top1_test": round(float(
            (np.array(clf.keys)[probs[group == "test"].argmax(1)] == np.array([it["key"] for it in items])[group == "test"]).mean()), 4),
        "results": {g: {name: summary(m, group == g) for name, m in report.items()} for g in GROUPS},
        "test_by_faces": {b: {name: summary(m, (group == "test") & sel) for name, m in report.items()}
                          for b, sel in (("0", n_faces == 0), ("1", n_faces == 1), ("2+", n_faces >= 2))},
        "unseen_test_by_faces": {b: {name: summary(m, (group == "unseen_test") & sel) for name, m in report.items()}
                                 for b, sel in (("0", n_faces == 0), ("1", n_faces == 1), ("2+", n_faces >= 2))},
        "alpha_sweep_test_top1": {str(a): round(float(rec[f"both@{a}"][group == "test", 0].mean()), 4) for a in alphas},
        # fraction of unseen_test frames whose top title has P >= 0.5 and is wrong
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
    """Grid over PRIOR_POWER and P_OTHER for faces + scene (`wta show-eval --tune-prior`).

    PRIOR_POWER sets how much popular titles are favored (prior(t) proportional to
    (1 + popularity)^power) and P_OTHER is the prior of "none of these". Faces + scene at
    SCENE_ALPHA, chosen like alpha: mean log P(right answer) on val and unseen_tune, weighted
    equally. Neither changes which trained show the scene prefers, so this is mostly
    calibration; PRIOR_POWER also trades popular titles against obscure ones. (On TMDb stills
    every frame's title is in the index, so P_OTHER keeps scoring better as it falls; see the
    note on P_OTHER in shows.py.)

    Args:
        alpha: scene weight to use; None for the current shows.SCENE_ALPHA.

    Returns:
        The results dict, also written to PRIOR_RESULTS: alpha, the chosen prior_power and
        p_other, the tuning log-likelihood of every pair ("power/p_other"), and per group the
        top1 / loglik / confident / confident_acc of the chosen and of the current settings.

    Raises:
        ValueError: if the current shows.PRIOR_POWER or shows.P_OTHER is not on the grid.
    """
    from .shows import SCENE_ALPHA

    # ---- same features and index as evaluate()
    alpha = SCENE_ALPHA if alpha is None else alpha
    items = [it for it in json.loads(MANIFEST.read_text()) if it["split"] in ("val", "test", "unseen")]
    clf = SceneClassifier()
    emb, owner, size, probs = _features(items, clf)
    gallery = Gallery()
    index = ShowIndex(gallery, extra_titles=clf.titles())
    cls_t = index.title_index(clf.keys)
    ratio = probs / clf.class_prior
    # normalized log prior per power: log((1 + pop)^pp / sum_t (1 + pop_t)^pp), as in ShowIndex
    pop = np.log1p(np.array([m["popularity"] for m in index.meta]))
    lps = [pp * pop - _logsumexp(pp * pop) for pp in PRIOR_POWERS]
    starts = np.searchsorted(owner, np.arange(len(items) + 1))  # face rows of each frame, see evaluate()
    # per config and frame: top-1 hit, log P(answer), max P(title)
    rec = np.zeros((len(PRIOR_POWERS), len(P_OTHERS), len(items), 3))
    po = np.array(P_OTHERS)
    for j, it in enumerate(tqdm(items, desc="prior grid")):
        # the evidence doesn't depend on the prior: sum of face log LRs + scene log LR, once per frame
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
            # all P_OTHER values at once (arrays over po): P(t) = (1 - po) e^lp[t] / Z and
            # P(none) = po / Z, with Z = (1 - po) sum_t e^lp[t] + po
            z = np.logaddexp(np.log1p(-po) + lse, np.log(po))
            ans = (np.log1p(-po) + lp[target] - z) if target is not None else (np.log(po) - z)
            # P_OTHER scales every title alike, so the top title (and the hit) is the same for all po
            rec[a, :, j, 0] = float(target is not None and top == target)
            rec[a, :, j, 1] = ans
            rec[a, :, j, 2] = np.exp(np.log1p(-po) + lp[top] - z)

    # ---- choose the (power, p_other) pair with the best mean log P(answer) on val + unseen_tune
    group = np.array([_group(it) for it in items])
    tune = 0.5 * rec[:, :, group == "val", 1].mean(-1) + 0.5 * rec[:, :, group == "unseen_tune", 1].mean(-1)
    a, b = np.unravel_index(np.argmax(tune), tune.shape)

    def summary(a, b, g):
        """Summarize one grid point over one group of frames.

        Args:
            a: index into PRIOR_POWERS.
            b: index into P_OTHERS.
            g: group name (see _group).

        Returns:
            top1, loglik (mean log P(right answer)), confident (fraction with max P(title) >= 0.5)
            and confident_acc (top-1 among those; None if there are none).
        """
        r = rec[a, b, group == g]
        conf = r[:, 2] >= 0.5
        return {"top1": round(float(r[:, 0].mean()), 4), "loglik": round(float(r[:, 1].mean()), 4),
                "confident": round(float(conf.mean()), 4),
                "confident_acc": round(float(r[conf, 0].mean()), 4) if conf.any() else None}

    from .shows import P_OTHER, PRIOR_POWER

    # grid position of the settings currently in shows.py, to report them next to the chosen ones
    cur = (PRIOR_POWERS.index(PRIOR_POWER), P_OTHERS.index(P_OTHER))
    out = {"alpha": alpha, "prior_power": PRIOR_POWERS[a], "p_other": P_OTHERS[b],
           "tuning_loglik": {f"{pp}/{p}": round(float(tune[i, k]), 4)
                             for i, pp in enumerate(PRIOR_POWERS) for k, p in enumerate(P_OTHERS)},
           "chosen": {g: summary(a, b, g) for g in GROUPS},
           "current": {g: summary(*cur, g) for g in GROUPS}}
    PRIOR_RESULTS.write_text(json.dumps(out, indent=1))
    return out
