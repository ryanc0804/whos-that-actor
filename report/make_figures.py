"""Figures for report/main.tex, from the saved training metrics and evaluation results.

    uv run --with matplotlib python report/make_figures.py

Needs data/ (scene model runs, data/scene/show_eval*.json, data/eval/eval.json) and network access
for the example stills (TMDb image CDN).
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
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
    "lines.markersize": 5, "savefig.bbox": "tight", "savefig.dpi": 200,
})


def pct_axis(ax, lo=0, hi=1):
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def training_curves():
    runs = [("model_v1_baseline", "ConvNeXt-T", BLUE), ("model_v2_reg", "ConvNeXt-T + regularization", ORANGE),
            ("model_v3_swag", "RegNetY-16GF (SWAG)", AQUA)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.6))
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
    s = json.loads((DATA / "scene" / "show_eval.json").read_text())
    al = [float(a) for a in s["alpha_sweep_test_top1"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.4))
    a.plot(al, list(s["alpha_sweep_test_top1"].values()), color=BLUE, marker="o")
    a.axhline(s["results"]["test"]["faces"]["top1"], color=INK2, lw=1, ls="--")
    a.text(0.02, s["results"]["test"]["faces"]["top1"] + 0.015, "faces only", color=INK2, fontsize=8)
    a.set(xlabel="scene weight α", title="Right show first (test)")
    pct_axis(a, 0.3, 0.7)
    b.plot(al, list(s["alpha_sweep_unseen_test_confident_wrong"].values()), color=ORANGE, marker="o")
    b.set(xlabel="scene weight α", title="Confident (≥50%) and wrong (unseen shows)")
    pct_axis(b, 0, 0.08)
    for ax in (a, b):
        ax.axvline(s["alpha"], color=INK2, lw=1, ls=":")
    fig.tight_layout()
    fig.savefig(OUT / "alpha.pdf")


def threshold_curve():
    f = json.loads((DATA / "eval" / "eval.json").read_text())["frames"]
    c = f["curve_test"]
    t = [float(x) for x in c]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.plot(t, [v["precision"] for v in c.values()], color=BLUE, label="precision (credited)")
    ax.plot(t, [v["accepted"] for v in c.values()], color=ORANGE, label="faces accepted")
    ax.axvline(0.30, color=INK2, lw=1, ls=":")
    ax.text(0.305, 0.06, "τ = 0.30", color=INK2, fontsize=8)
    ax.set(xlabel="unknown threshold τ (cosine)", title="TMDb stills, test faces")
    pct_axis(ax)
    ax.legend(loc="center right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "threshold.pdf")


def degradations():
    p = json.loads((DATA / "eval" / "eval.json").read_text())["photos"]["degradations"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.5))
    for ax, kind, xl in ((axes[0], "resolution", "face resolution (px)"), (axes[1], "blur", "Gaussian blur σ (px at 112)")):
        d = p[kind]
        x = [float(k) for k in d]
        ax.plot(x, [v["top5"] for v in d.values()], color=AQUA, marker="o", label="top-5")
        ax.plot(x, [v["top1"] for v in d.values()], color=BLUE, marker="o", label="top-1")
        ax.plot(x, [v["identified_at_threshold"] for v in d.values()], color=ORANGE, marker="o",
                label="top-1 and above τ")
        ax.set(xlabel=xl, title=f"Held-out photos: {kind}")
        if kind == "resolution":
            ax.set_xscale("log", base=2)
            ax.set_xticks(x, [str(int(v)) for v in x])
            ax.minorticks_off()
            ax.invert_xaxis()
        pct_axis(ax, 0.4, 1.02)
    axes[1].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "degradation.pdf")


def by_condition():
    f = json.loads((DATA / "eval" / "eval.json").read_text())["frames"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.5), gridspec_kw={"width_ratios": [6, 4]})
    for ax, key, title, labels in (
            (axes[0], "by_size_test", "By face size (px)", None),
            (axes[1], "by_blur_test", "By sharpness (quartile)", ["blurriest", "2", "3", "sharpest"])):
        d = f[key]
        names = labels or list(d)
        x = np.arange(len(d))
        w = 0.38
        ax.bar(x - w / 2 - 0.01, [v["accepted"] for v in d.values()], w, color=BLUE, label="accepted (≥ τ)")
        ax.bar(x + w / 2 + 0.01, [v["precision_accepted"] for v in d.values()], w, color=ORANGE,
               label="precision of accepted")
        ax.set_xticks(x, names)
        ax.set_title(title)
        pct_axis(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=2, fontsize=8, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(OUT / "conditions.pdf")


def confusion():
    """Scene classifier on test frames, for the shows in its most confused pairs."""
    meta = json.loads((DATA / "scene" / "model" / "classes.json").read_text())
    keys, names = meta["keys"], meta["names"]
    m = json.loads((DATA / "scene" / "model" / "metrics.json").read_text())
    items = [it for it in json.loads((DATA / "scene" / "manifest.json").read_text())
             if it["split"] in ("val", "test", "unseen")]
    with np.load(DATA / "scene" / "show_eval_cache.npz") as z:
        assert len(z["paths"]) == len(items)
        probs = z["probs"]
    test = [i for i, it in enumerate(items) if it["split"] == "test"]
    true = np.array([keys.index(items[i]["key"]) for i in test])
    pred = probs[test].argmax(1)
    pairs = m["most_confused"]
    show = []
    for pr in pairs:
        for nm in (pr.get("true"), pr.get("pred")):
            if nm in names and names.index(nm) not in show:
                show.append(names.index(nm))
    show = show[:12]
    k = len(show)
    mat = np.zeros((k, k + 1))
    for r, c in enumerate(show):
        sel = pred[true == c]
        for j, c2 in enumerate(show):
            mat[r, j] = (sel == c2).sum()
        mat[r, k] = len(sel) - mat[r, :k].sum()
        mat[r] /= max(1, len(sel))
    fig, ax = plt.subplots(figsize=(6.4, 5))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
    short = [names[c] if len(names[c]) <= 22 else names[c][:21] + "…" for c in show]
    ax.set_xticks(range(k + 1), short + ["other show"], rotation=50, ha="right")
    ax.set_yticks(range(k), short)
    ax.set(xlabel="predicted", ylabel="true show")
    ax.grid(False)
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
    """The app's output on example episode stills (TMDb), the same pipeline as `wta serve`."""
    from wta.app.server import Pipeline

    pipe = Pipeline()
    stills = [("/uLES7sRpy7Ih6Kr6XCaYj1GyfTw.jpg", "Stranger Things"), ("/hD2bwij7FnieuFboMdDXYPqdam.jpg", "Lost"),
              ("/5Byt6LUXNGsGhBr66tZyxQ3Dm8G.jpg", "How I Met Your Mother")]
    fig, axes = plt.subplots(1, len(stills), figsize=(7.2, 1.9))
    for ax, (fp, truth) in zip(axes, stills):
        raw = requests.get("https://image.tmdb.org/t/p/w780" + fp, timeout=30).content
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        res = pipe.run(img)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        for f in res["faces"]:
            x1, y1, x2, y2 = f["bbox"]
            col = ORANGE if f["unknown"] else AQUA
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=col, lw=1.2))
            m = f["matches"][0]
            lab = "unknown?" if f["unknown"] else m["name"]
            pr = m["prob"] if m["prob"] is not None else m["score"]
            ax.text(x1, y1 - 4, f"{lab} {pr:.0%}", color="white", fontsize=5.5,
                    bbox={"facecolor": "#000000cc", "pad": 1, "lw": 0})
        t = res["titles"][0] if res["titles"] else None
        guess = f"{t['title']} {t['prob']:.0%}" if t else "no guess"
        ax.set_title(f"true: {truth}\nguess: {guess}", fontsize=7, color=INK)
        ax.axis("off")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(OUT / "examples.jpg", dpi=250)


def failures():
    img = cv2.imread(str(DATA / "eval" / "failures_frames.jpg"))
    cv2.imwrite(str(OUT / "failures.jpg"), img[: 2 * (160 + 48)])


if __name__ == "__main__":
    training_curves()
    alpha_sweep()
    threshold_curve()
    degradations()
    by_condition()
    print("most confused:", confusion())
    examples()
    failures()
    print("figures in", OUT)
