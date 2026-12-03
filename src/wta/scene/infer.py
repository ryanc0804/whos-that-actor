"""Run the trained scene classifier (ONNX, so no torch needed)."""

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
    key: str
    name: str
    year: int | None
    prob: float


class SceneClassifier:
    def __init__(self, model_dir: Path = MODEL_DIR):
        import onnxruntime as ort

        from ..faces import _providers

        meta = json.loads((model_dir / "classes.json").read_text())
        self.keys, self.names, self.years = meta["keys"], meta["names"], meta["years"]
        self.temperature = float(meta["temperature"])
        self.mask = bool(meta["mask_faces"])
        n = len(self.keys)
        counts = np.asarray(meta.get("train_counts") or [1] * n, np.float64)
        self.class_prior = counts / counts.sum()  # how often each show was seen in training
        self.popularity = meta.get("popularity") or [0.0] * n
        self.sess = ort.InferenceSession(str(model_dir / "model.onnx"), providers=_providers())

    def titles(self) -> list[dict]:
        """The trained shows, as shows.ShowIndex extra_titles."""
        return [{"key": k, "title": n, "year": y, "popularity": p}
                for k, n, y, p in zip(self.keys, self.names, self.years, self.popularity)]

    def probs(self, img_bgr: np.ndarray, face_boxes_px: list | None = None) -> np.ndarray:
        """Calibrated P(show) over the trained shows. face_boxes_px: [x1, y1, x2, y2] pixel boxes
        of the detected faces (they are greyed out, as in training)."""
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if self.mask and face_boxes_px:
            img = mask_faces(img, face_boxes_px, normalized=False)
        logits = self.sess.run(None, {"image": to_input(img)[None]})[0][0] / self.temperature
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def top_k(self, probs: np.ndarray, k: int = 5) -> list[ShowProb]:
        return [ShowProb(self.keys[i], self.names[i], self.years[i], float(probs[i])) for i in np.argsort(-probs)[:k]]
