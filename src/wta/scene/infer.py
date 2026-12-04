"""Run the trained scene classifier (ONNX, so no torch needed).

The model folder (data/scene/model/, written by train.py) holds model.onnx and classes.json: the
show keys, names, years and TMDb popularity, the temperature fit on val, whether faces were
masked in training, and how many training frames each show had. The web app, the CLI
(`wta identify`, `wta scene`) and the evaluations (show_eval.py, evaluate.py) all go through
SceneClassifier.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .common import mask_faces, to_input
from .data import SCENE_DIR

MODEL_DIR = SCENE_DIR / "model"


@dataclass
class ShowProb:
    """One show and the classifier's probability for it (an entry of SceneClassifier.top_k).

    Attributes:
        key: class key, "tv:<TMDb id>".
        name: show name.
        year: first-air year, or None if TMDb has no date.
        prob: calibrated P(show | frame).
    """

    key: str
    name: str
    year: int | None
    prob: float


class SceneClassifier:
    """The exported scene -> show classifier, run with onnxruntime.

    Attributes:
        keys: class keys ("tv:<id>"), in the model's output order. names, years: aligned with keys.
        temperature: logits are divided by this before the softmax (temperature scaling, fit on val).
        mask: whether faces were greyed out in training; if so, probs() greys them out too.
        class_prior: (C,) float64, fraction of the training frames that came from each show
            (q_s in shows.py; uniform if classes.json has no counts).
        popularity: TMDb popularity of each show, for the title prior in shows.ShowIndex.
        sess: the onnxruntime InferenceSession (CUDA if available, else CPU).
    """

    def __init__(self, model_dir: Path = MODEL_DIR):
        """Load classes.json and model.onnx from model_dir.

        Args:
            model_dir: folder written by train.train() or train.export_dir().

        Raises:
            FileNotFoundError: if classes.json is missing (onnxruntime raises its own error if
                model.onnx is).
        """
        import onnxruntime as ort

        from ..faces import _providers

        meta = json.loads((model_dir / "classes.json").read_text())
        self.keys, self.names, self.years = meta["keys"], meta["names"], meta["years"]
        self.temperature = float(meta["temperature"])
        self.mask = bool(meta["mask_faces"])
        n = len(self.keys)
        # older model folders have no train_counts / popularity: fall back to uniform / 0
        counts = np.asarray(meta.get("train_counts") or [1] * n, np.float64)
        self.class_prior = counts / counts.sum()  # how often each show was seen in training
        self.popularity = meta.get("popularity") or [0.0] * n
        self.sess = ort.InferenceSession(str(model_dir / "model.onnx"), providers=_providers())

    def titles(self) -> list[dict]:
        """The trained shows, as shows.ShowIndex extra_titles.

        Returns:
            One dict per show with "key", "title", "year" and "popularity", so the index
            contains every trained show even when no gallery actor is credited in it.
        """
        return [{"key": k, "title": n, "year": y, "popularity": p}
                for k, n, y, p in zip(self.keys, self.names, self.years, self.popularity)]

    def probs(self, img_bgr: np.ndarray, face_boxes_px: list | None = None) -> np.ndarray:
        """Calibrated P(show) over the trained shows.

        Args:
            img_bgr: (H, W, 3) uint8 BGR frame (as read by faces.read_image), any size.
            face_boxes_px: [x1, y1, x2, y2] pixel boxes of the detected faces (they are greyed
                out, as in training). Ignored if the model was trained without masking.

        Returns:
            (C,) float32 array summing to 1, aligned with self.keys.
        """
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if self.mask and face_boxes_px:
            img = mask_faces(img, face_boxes_px, normalized=False)
        # batch of one (1, 3, 224, 384) -> logits (1, C) -> (C,), divided by the temperature
        logits = self.sess.run(None, {"image": to_input(img)[None]})[0][0] / self.temperature
        # softmax; subtracting the max avoids overflow in exp
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def top_k(self, probs: np.ndarray, k: int = 5) -> list[ShowProb]:
        """The k most probable shows.

        Args:
            probs: (C,) output of probs().
            k: how many shows to return.

        Returns:
            ShowProb list, most probable first.
        """
        return [ShowProb(self.keys[i], self.names[i], self.years[i], float(probs[i])) for i in np.argsort(-probs)[:k]]
