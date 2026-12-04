"""Face detection + ArcFace embeddings via pretrained InsightFace models.

The "buffalo_l" pack (config.FACE_MODEL) runs two ONNX models: SCRFD-10G finds faces and five
landmarks, then each face is aligned to 112x112 with a similarity transform and ArcFace (ResNet-50,
WebFace600K) maps it to a 512-d unit vector. Two faces of the same person have high cosine similarity,
which is what the gallery matching in match.py relies on. Models run on the GPU through ONNX Runtime's
CUDA provider when it is usable, otherwise on the CPU.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config


@dataclass
class Face:
    """One detected face.

    Attributes:
        bbox: (4,) float32 box [x1, y1, x2, y2] in image pixels.
        kps: (5, 2) float32 landmark coordinates in pixels (two eyes, nose tip, two mouth corners),
            used by InsightFace to align the face before embedding it.
        det_score: SCRFD detection confidence in [0, 1].
        embedding: (512,) float32 ArcFace embedding, L2-normalized, so a dot product of two embeddings
            is their cosine similarity.
    """

    bbox: np.ndarray  # x1, y1, x2, y2 in image pixels
    kps: np.ndarray  # 5 landmarks (eyes, nose, mouth corners)
    det_score: float
    embedding: np.ndarray  # 512-d, L2-normalized

    @property
    def size(self) -> float:
        """Shorter side of the box, in pixels: a rough face-resolution measure.

        Used to sort faces (largest first), to skip tiny faces, and to filter gallery photos.
        """
        x1, y1, x2, y2 = self.bbox
        return float(min(x2 - x1, y2 - y1))


def _cuda_libs_present() -> bool:
    """Check whether a CUDA runtime is available to ONNX Runtime.

    Either the nvidia-* pip wheels (`uv sync --extra gpu`, which install the `nvidia` namespace
    package) or a system CUDA install (detected through the CUDA_PATH environment variable).

    Returns:
        True if either is found. This only checks that the libraries exist, not that they load.
    """
    import importlib.util

    return importlib.util.find_spec("nvidia") is not None or bool(os.environ.get("CUDA_PATH"))


def _providers() -> list[str]:
    """Choose the ONNX Runtime execution providers, in priority order.

    Set WTA_DEVICE=cpu to force the CPU. Also used by scene.infer.SceneClassifier.

    Returns:
        ["CUDAExecutionProvider", "CPUExecutionProvider"] when the installed onnxruntime has the CUDA
        provider and the CUDA libraries are present, else ["CPUExecutionProvider"].
    """
    import onnxruntime as ort

    cpu = ["CPUExecutionProvider"]
    if os.environ.get("WTA_DEVICE", "").lower() == "cpu":
        return cpu
    if "CUDAExecutionProvider" not in ort.get_available_providers() or not _cuda_libs_present():
        return cpu  # onnxruntime-gpu without CUDA: skip the provider instead of logging DLL errors
    # the pip CUDA/cuDNN wheels aren't on the DLL search path until preloaded
    if hasattr(ort, "preload_dlls"):  # only in newer onnxruntime releases
        try:
            ort.preload_dlls()
        except Exception:
            pass  # best effort: a system CUDA install may still be found the normal way
    return ["CUDAExecutionProvider", *cpu]


class FaceEngine:
    """Face detector + embedder: a thin wrapper around InsightFace's FaceAnalysis.

    Loading the models is slow compared with running them, so callers create one engine and reuse it
    for every image.

    Attributes:
        app: the prepared insightface.app.FaceAnalysis instance.
    """

    def __init__(self, det_size: int = 640, det_thresh: float = 0.5, model: str = config.FACE_MODEL):
        """Load the detection and recognition models.

        Args:
            det_size: side of the square detector input; the image is resized to fit inside
                det_size x det_size. Larger finds smaller faces but is slower (gallery.embed uses 320
                for profile photos; the labeler and test-set evaluation use 960 so small background
                faces in 1080p frames are still found).
            det_thresh: minimum SCRFD confidence for a detection to be kept.
            model: InsightFace model pack name (downloaded to ~/.insightface on first use).
        """
        from insightface.app import FaceAnalysis

        providers = _providers()
        # load only what we use: the pack also has landmark and gender/age models
        self.app = FaceAnalysis(
            name=model,
            allowed_modules=["detection", "recognition"],
            providers=providers,
        )
        # InsightFace's device convention: ctx_id 0 = first GPU, -1 = CPU
        ctx = 0 if providers[0] == "CUDAExecutionProvider" else -1
        self.app.prepare(ctx_id=ctx, det_size=(det_size, det_size), det_thresh=det_thresh)

    def faces(self, img_bgr: np.ndarray) -> list[Face]:
        """Detect and embed every face in an image.

        Args:
            img_bgr: (H, W, 3) uint8 image in BGR channel order (as returned by read_image / OpenCV).

        Returns:
            One Face per detection, largest (by Face.size) first. Empty if no face was found.
        """
        out = []
        # app.get detects, aligns each face with its 5 landmarks, and runs ArcFace on the aligned crop
        for f in self.app.get(img_bgr):
            out.append(Face(f.bbox.astype(np.float32), f.kps.astype(np.float32), float(f.det_score),
                            f.normed_embedding.astype(np.float32)))
        # largest first, so callers that list or print faces show the most prominent ones first
        out.sort(key=lambda f: f.size, reverse=True)
        return out


def read_image(path: str | Path) -> np.ndarray:
    """Read an image as BGR (what InsightFace expects). Handles non-ASCII paths.

    cv2.imread cannot open paths with non-ASCII characters on Windows, so the file is read into memory
    with numpy and decoded from the byte buffer instead.

    Args:
        path: image file (any format OpenCV can decode: JPEG, PNG, WebP, ...).

    Returns:
        (H, W, 3) uint8 BGR image.

    Raises:
        ValueError: if the file cannot be decoded as an image.
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)  # always 3-channel BGR (grey/alpha are converted)
    if img is None:
        raise ValueError(f"could not decode image: {path}")
    return img
