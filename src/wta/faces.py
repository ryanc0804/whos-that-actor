"""Face detection + ArcFace embeddings via pretrained InsightFace models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config


@dataclass
class Face:
    bbox: np.ndarray  # x1, y1, x2, y2 in image pixels
    kps: np.ndarray  # 5 landmarks (eyes, nose, mouth corners)
    det_score: float
    embedding: np.ndarray  # 512-d, L2-normalized

    @property
    def size(self) -> float:
        """Shorter side of the box, in pixels: a rough face-resolution measure."""
        x1, y1, x2, y2 = self.bbox
        return float(min(x2 - x1, y2 - y1))


def _providers() -> list[str]:
    import onnxruntime as ort

    available = ort.get_available_providers()
    return [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]


class FaceEngine:
    def __init__(self, det_size: int = 640, det_thresh: float = 0.5, model: str = config.FACE_MODEL):
        from insightface.app import FaceAnalysis

        providers = _providers()
        self.app = FaceAnalysis(
            name=model,
            allowed_modules=["detection", "recognition"],
            providers=providers,
        )
        ctx = 0 if providers[0] == "CUDAExecutionProvider" else -1
        self.app.prepare(ctx_id=ctx, det_size=(det_size, det_size), det_thresh=det_thresh)

    def faces(self, img_bgr: np.ndarray) -> list[Face]:
        out = []
        for f in self.app.get(img_bgr):
            out.append(Face(f.bbox.astype(np.float32), f.kps.astype(np.float32), float(f.det_score),
                            f.normed_embedding.astype(np.float32)))
        out.sort(key=lambda f: f.size, reverse=True)
        return out


def read_image(path: str | Path) -> np.ndarray:
    """Read an image as BGR (what InsightFace expects). Handles non-ASCII paths."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"could not decode image: {path}")
    return img
