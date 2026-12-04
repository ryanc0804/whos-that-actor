"""Figures for report/main.tex, from the saved training metrics and evaluation results.

    uv run --with matplotlib python report/make_figures.py

Needs data/ (scene model runs, data/scene/show_eval*.json, data/eval/eval.json) and network access
for the example stills (TMDb image CDN).

Each function below makes one figure and saves it to report/figures/:

    training.pdf     scene-classifier training loss and validation top-1 per epoch, three runs
    alpha.pdf        show inference vs. the scene weight SCENE_ALPHA (`wta show-eval`)
    threshold.pdf    precision vs. faces accepted as the unknown threshold moves (`wta eval`, frames)
    degradation.pdf  face matching on held-out photos under lower resolution and blur (`wta eval`, photos)
    conditions.pdf   faces accepted and their precision by face size and sharpness (`wta eval`, frames)
    confusion.pdf    the scene classifier's confusion among its most confused shows
    examples.jpg     the web app's pipeline run on three TMDb episode stills
    failures.jpg     the first two rows of the frame failure contact sheet
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import requests  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

# categorical slots 1-3 (validated as a set), text inks, recessive grid
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# one shared style for every figure: small type for a two-column paper, light grid, no top/right spines
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
    "lines.markersize": 5, "savefig.bbox": "tight", "savefig.dpi": 200,
})


def pct_axis(ax, lo=0, hi=1):
    """Set an axis's y range to [lo, hi] (fractions) and label its ticks as whole percentages.

    Args:
        ax: The matplotlib Axes.
        lo: Lower y limit, as a fraction (0.3 = 30%).
        hi: Upper y limit, as a fraction.
    """
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def training_curves():
    """training.pdf: training loss and validation top-1 per epoch for three scene-classifier runs.

    Reads the "history" list of data/scene/<run>/metrics.json written by `wta scene-train`.
    """
    # (run folder under data/scene, legend label, color)
    runs = [("model_v1_baseline", "ConvNeXt-T", BLUE), ("model_v2_reg", "ConvNeXt-T + regularization", ORANGE),
            ("model_v3_swag", "RegNetY-16GF (SWAG)", AQUA)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.6))
    # left panel: training loss; right panel: validation top-1 accuracy
    for d, name, c in runs:
        h = json.loads((DATA / "scene" / d / "metrics.json").read_text())["history"]
        ep = [x["epoch"] for x in h]
        a.plot(ep, [x["train_loss"] for x in h], color=c, marker="o", label=name)
        b.plot(ep, [x["val_top1"] for x in h], color=c, marker="o", label=name)
    a.set(xlabel="epoch", ylabel="training loss", title="Training loss")
    b.set(xlabel="epoch", ylabel="val top-1", title="Validation top-1 (200 shows)")
    pct_axis(b, 0, 0.5)
    b.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "training.pdf")


def alpha_sweep():
    """alpha.pdf: how the scene weight SCENE_ALPHA trades accuracy against confident mistakes.

    Left: test frames whose true show is ranked first by faces + scene, per alpha, against the faces-only
    baseline (dashed). Right: frames of unseen shows (not among the classifier's classes) that get a
    confident (>= 50%) wrong answer. The dotted line marks the alpha chosen by `wta show-eval`.
    Reads data/scene/show_eval.json.
    """
    s = json.loads((DATA / "scene" / "show_eval.json").read_text())
    # alphas are stored as string keys; the two sweeps share the same keys in the same order
    al = [float(a) for a in s["alpha_sweep_test_top1"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.4))
    # left: top-1 on test vs alpha, with the faces-only result as a reference line
    a.plot(al, list(s["alpha_sweep_test_top1"].values()), color=BLUE, marker="o")
    a.axhline(s["results"]["test"]["faces"]["top1"], color=INK2, lw=1, ls="--")
    a.text(0.02, s["results"]["test"]["faces"]["top1"] + 0.015, "faces only", color=INK2, fontsize=8)
    a.set(xlabel="scene weight α", title="Right show first (test)")
    pct_axis(a, 0.5, 0.85)
    # right: confident and wrong on unseen shows vs alpha
    b.plot(al, list(s["alpha_sweep_unseen_test_confident_wrong"].values()), color=ORANGE, marker="o")
    b.set(xlabel="scene weight α", title="Confident (≥50%) and wrong (unseen shows)")
    pct_axis(b, 0, 0.08)
    # the chosen alpha on both panels
    for ax in (a, b):
        ax.axvline(s["alpha"], color=INK2, lw=1, ls=":")
    fig.tight_layout()
    fig.savefig(OUT / "alpha.pdf")


def threshold_curve():
    """threshold.pdf: precision and share of faces accepted as the unknown threshold τ varies.

    On the test TMDb stills: "accepted" is the share of faces whose best cosine is >= τ, and
    "precision" the share of those whose top match is credited in the episode. The dotted line marks
    the app's threshold (match.DEFAULT_THRESHOLD = 0.30). Reads eval.json["frames"]["curve_test"].
    """
    f = json.loads((DATA / "eval" / "eval.json").read_text())["frames"]
    c = f["curve_test"]
    # thresholds are the dict's string keys
    t = [float(x) for x in c]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.plot(t, [v["precision"] for v in c.values()], color=BLUE, label="precision (credited)")
    ax.plot(t, [v["accepted"] for v in c.values()], color=ORANGE, label="faces accepted")
    ax.axvline(0.30, color=INK2, lw=1, ls=":")
    ax.text(0.305, 0.06, "τ = 0.30", color=INK2, fontsize=8)
    ax.set(xlabel="unknown threshold τ (cosine)", title="TMDb stills, test faces")
    pct_axis(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.14), fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "threshold.pdf")


def degradations():
    """degradation.pdf: matching accuracy on held-out photos as the face is degraded.

    Two panels, lower resolution and Gaussian blur of the aligned 112 px face, each with top-5, top-1,
    and top-1 with the score above the unknown threshold, for gallery actors only. Reads
    eval.json["photos"]["degradations"].
    """
    p = json.loads((DATA / "eval" / "eval.json").read_text())["photos"]["degradations"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.5))
    for ax, kind, xl in ((axes[0], "resolution", "face resolution (px)"), (axes[1], "blur", "Gaussian blur σ (px at 112)")):
        # degradation level (string key) -> {top1, top5, identified_at_threshold, ...}
        d = p[kind]
        x = [float(k) for k in d]
        ax.plot(x, [v["top5"] for v in d.values()], color=AQUA, marker="o", label="top-5")
        ax.plot(x, [v["top1"] for v in d.values()], color=BLUE, marker="o", label="top-1")
        ax.plot(x, [v["identified_at_threshold"] for v in d.values()], color=ORANGE, marker="o",
                label="top-1 and above τ")
        ax.set(xlabel=xl, title=f"Held-out photos: {kind}")
        if kind == "resolution":
            # resolutions from 112 down to 16 px: log2 axis, plain tick labels, lowest resolution on the right
            ax.set_xscale("log", base=2)
            ax.set_xticks(x, [str(int(v)) for v in x])
            ax.minorticks_off()
            ax.invert_xaxis()
        pct_axis(ax, 0.4, 1.02)
    axes[1].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "degradation.pdf")


def by_condition():
    """conditions.pdf: on test TMDb stills, faces accepted and their precision by face size and sharpness.

    "accepted" is the share of faces in the bin whose best cosine reaches the threshold `wta eval`
    used (eval.json["frames"]["threshold_used"]); "precision of accepted" is the share of those whose
    top match is credited in the episode. Sharpness bins are test-set quartiles of the Laplacian
    variance of the aligned face, lowest (blurriest) first. Reads eval.json["frames"]["by_size_test"]
    and ["by_blur_test"].
    """
    f = json.loads((DATA / "eval" / "eval.json").read_text())["frames"]
    # the size panel is wider: it has 6 bins against the sharpness panel's 4
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.5), gridspec_kw={"width_ratios": [6, 4]})
    for ax, key, title, labels in (
            (axes[0], "by_size_test", "By face size (px)", None),
            (axes[1], "by_blur_test", "By sharpness (quartile)", ["blurriest", "2", "3", "sharpest"])):
        d = f[key]
        # size bins keep their own names ("20-28", ...); the quartile bounds are replaced by labels
        names = labels or list(d)
        x = np.arange(len(d))
        w = 0.38
        # two bars per bin, side by side with a small gap
        ax.bar(x - w / 2 - 0.01, [v["accepted"] for v in d.values()], w, color=BLUE, label="accepted (≥ τ)")
        ax.bar(x + w / 2 + 0.01, [v["precision_accepted"] for v in d.values()], w, color=ORANGE,
               label="precision of accepted")
        ax.set_xticks(x, names)
        ax.set_title(title)
        pct_axis(ax)
    # one legend for both panels, above them
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=2, fontsize=8, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(OUT / "conditions.pdf")


def confusion():
    """Scene classifier on test frames, for the shows in its most confused pairs.

    The shows are those named in metrics.json["most_confused"] (the training run's most frequent
    true -> predicted test errors), at most 12. Row r is true show r: the share of its test frames
    predicted as each of the selected shows, plus an "other show" column for everything else. The
    predictions are the argmax of the cached classifier probabilities from `wta show-eval`
    (show_eval_cache.npz), which are aligned with the manifest's val/test/unseen frames.

    Returns:
        The most_confused list from metrics.json ({true, pred, n} per pair), for printing.
    """
    meta = json.loads((DATA / "scene" / "model" / "classes.json").read_text())
    keys, names = meta["keys"], meta["names"]
    m = json.loads((DATA / "scene" / "model" / "metrics.json").read_text())
    # the frames show_eval cached, in the same order (the assert checks the cache matches)
    items = [it for it in json.loads((DATA / "scene" / "manifest.json").read_text())
             if it["split"] in ("val", "test", "unseen")]
    with np.load(DATA / "scene" / "show_eval_cache.npz") as z:
        assert len(z["paths"]) == len(items)
        probs = z["probs"]
    # true and predicted class index of every test frame
    test = [i for i, it in enumerate(items) if it["split"] == "test"]
    true = np.array([keys.index(items[i]["key"]) for i in test])
    pred = probs[test].argmax(1)
    # the shows to show: every show named in a most-confused pair, in order, without repeats
    pairs = m["most_confused"]
    show = []
    for pr in pairs:
        for nm in (pr.get("true"), pr.get("pred")):
            if nm in names and names.index(nm) not in show:
                show.append(names.index(nm))
    show = show[:12]
    k = len(show)
    # row-normalized confusion matrix; the last column counts predictions outside the selected shows
    mat = np.zeros((k, k + 1))
    for r, c in enumerate(show):
        sel = pred[true == c]
        for j, c2 in enumerate(show):
            mat[r, j] = (sel == c2).sum()
        mat[r, k] = len(sel) - mat[r, :k].sum()
        mat[r] /= max(1, len(sel))
    fig, ax = plt.subplots(figsize=(6.4, 5))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
    # truncate long show names so the tick labels fit
    short = [names[c] if len(names[c]) <= 22 else names[c][:21] + "…" for c in show]
    ax.set_xticks(range(k + 1), short + ["other show"], rotation=50, ha="right")
    ax.set_yticks(range(k), short)
    ax.set(xlabel="predicted", ylabel="true show")
    ax.grid(False)
    # print the percentage in every cell of at least 5%, white on dark cells
    for r in range(k):
        for j in range(k + 1):
            if mat[r, j] >= 0.05:
                ax.text(j, r, f"{mat[r, j]:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if mat[r, j] > 0.5 else INK)
    fig.colorbar(im, ax=ax, fraction=0.035, format=matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.tight_layout()
    fig.savefig(OUT / "confusion.pdf")
    return pairs


def examples():
    """The app's output on example episode stills (TMDb), the same pipeline as `wta serve`.

    Downloads three stills from the TMDb image CDN, runs server.Pipeline on each (faces, scene and
    show inference), and draws every face box with its top name and probability (orange: probably
    not in the gallery, aqua otherwise), with the true and the guessed show as the panel title.
    Saves examples.jpg.
    """
    from wta.app.server import Pipeline

    # loads the gallery and all models once
    pipe = Pipeline()
    # (TMDb still path, true show)
    stills = [("/uLES7sRpy7Ih6Kr6XCaYj1GyfTw.jpg", "Stranger Things"), ("/hD2bwij7FnieuFboMdDXYPqdam.jpg", "Lost"),
              ("/5Byt6LUXNGsGhBr66tZyxQ3Dm8G.jpg", "How I Met Your Mother")]
    fig, axes = plt.subplots(1, len(stills), figsize=(7.2, 1.9))
    for ax, (fp, truth) in zip(axes, stills):
        # download the 780 px wide still and decode it to BGR (small enough that the app would not downscale it)
        raw = requests.get("https://image.tmdb.org/t/p/w780" + fp, timeout=30).content
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        res = pipe.run(img)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        # one box + label per face: the top match's posterior, or its cosine if not re-ranked
        for f in res["faces"]:
            x1, y1, x2, y2 = f["bbox"]
            col = ORANGE if f["unknown"] else AQUA
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=col, lw=1.2))
            m = f["matches"][0]
            lab = "unknown?" if f["unknown"] else m["name"]
            pr = m["prob"] if m["prob"] is not None else m["score"]
            ax.text(x1, y1 - 4, f"{lab} {pr:.0%}", color="white", fontsize=5.5,
                    bbox={"facecolor": "#000000cc", "pad": 1, "lw": 0})
        # the most likely title and its probability
        t = res["titles"][0] if res["titles"] else None
        guess = f"{t['title']} {t['prob']:.0%}" if t else "no guess"
        ax.set_title(f"true: {truth}\nguess: {guess}", fontsize=7, color=INK)
        ax.axis("off")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(OUT / "examples.jpg", dpi=250)


def failures():
    """failures.jpg: the first two rows of data/eval/failures_frames.jpg (`wta eval`).

    That contact sheet shows confident test-frame matches to someone not credited in the episode;
    each row is a 160 px face tile plus a 48 px caption (evaluate._contact_sheet).
    """
    img = cv2.imread(str(DATA / "eval" / "failures_frames.jpg"))
    cv2.imwrite(str(OUT / "failures.jpg"), img[: 2 * (160 + 48)])


if __name__ == "__main__":
    # make every figure; examples() needs the network and loads the full app pipeline
    training_curves()
    alpha_sweep()
    threshold_curve()
    degradations()
    by_condition()
    print("most confused:", confusion())
    examples()
    failures()
    print("figures in", OUT)
