"""Tests of the scene classifier's data splits, preprocessing and calibration helpers."""

import numpy as np
import pytest

from wta.scene.common import INPUT_HW, MEAN, mask_faces, to_input
from wta.scene.data import dhash, drop_near_duplicates, episode_split


def test_episode_split_is_deterministic_and_keeps_episodes_together():
    """episode_split gives the same split for the same episode, puts backdrops in train, and splits
    1,000 episodes about 70 / 15 / 15."""
    assert episode_split("tv:1", "s1e1") == episode_split("tv:1", "s1e1")
    assert episode_split("tv:1", None) == "train"  # backdrops
    splits = [episode_split("tv:1", f"s{s}e{e}") for s in range(1, 21) for e in range(1, 51)]
    frac = {sp: splits.count(sp) / len(splits) for sp in ("train", "val", "test")}
    assert abs(frac["train"] - 0.70) < 0.05 and abs(frac["val"] - 0.15) < 0.04 and abs(frac["test"] - 0.15) < 0.04


def test_near_duplicates_of_train_frames_are_dropped():
    """A slightly perturbed copy of a train frame is marked "dup"; an unrelated frame keeps its split."""
    rng = np.random.default_rng(0)
    a = (rng.random((252, 448, 3)) * 255).astype(np.uint8)
    b = (rng.random((252, 448, 3)) * 255).astype(np.uint8)
    a_recompressed = np.clip(a.astype(int) + rng.integers(-3, 4, a.shape), 0, 255).astype(np.uint8)
    items = [{"split": "train", "dhash": dhash(a)},
             {"split": "test", "dhash": dhash(a_recompressed)},  # same frame, slightly different pixels
             {"split": "val", "dhash": dhash(b)}]
    assert drop_near_duplicates(items) == 1
    assert [it["split"] for it in items] == ["train", "dup", "val"]


def test_mask_faces_fills_padded_box_only():
    """mask_faces fills the box plus its 25% padding with the mean color, nothing else, leaves the
    input unchanged, and gives the same result for normalized and pixel boxes."""
    img = np.zeros((100, 200, 3), np.uint8)
    out = mask_faces(img, [[0.25, 0.4, 0.35, 0.6]])  # 20x20 px box at x=50..70, y=40..60
    fill = (MEAN * 255).astype(np.uint8)
    assert (out[50, 60] == fill).all()
    assert (out[37, 47] == fill).all()  # inside the 25% padding
    assert (out[50, 100] == 0).all() and (out[10, 10] == 0).all()
    assert (img == 0).all()  # input untouched
    px = mask_faces(img, [[50, 40, 70, 60]], normalized=False)
    assert (px == out).all()


def test_to_input_shape_and_normalization():
    """to_input returns a float32 (3, 224, 384) array normalized with the ImageNet mean and std."""
    x = to_input(np.full((252, 448, 3), 128, np.uint8))
    assert x.shape == (3, *INPUT_HW) and x.dtype == np.float32
    assert abs(float(x[0].mean()) - (128 / 255 - 0.485) / 0.229) < 1e-3


def test_temperature_and_auroc():
    """auroc is 1 / 0 for perfectly separated / reversed scores, and fit_temperature recovers the
    factor by which logits were made overconfident. Skipped without torch (the `train` extra)."""
    torch = pytest.importorskip("torch")  # train extra only
    from wta.scene.train import auroc, fit_temperature

    assert auroc(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == 1.0
    assert auroc(np.array([0.1]), np.array([0.9])) == 0.0
    # overconfident logits (scaled by 5) should get a temperature near 5
    rng = np.random.default_rng(0)
    true_logits = rng.normal(size=(4000, 10))
    # labels drawn from softmax(true_logits), so true_logits are calibrated and T = 5 undoes the scaling
    y = np.array([rng.choice(10, p=np.exp(l) / np.exp(l).sum()) for l in true_logits])
    t = fit_temperature((true_logits * 5).astype(np.float32), y)
    assert 4.0 < t < 6.0
    assert torch is not None
