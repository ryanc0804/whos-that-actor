"""Preprocessing shared by training and inference (numpy/cv2 only, so inference needs no torch)."""

from __future__ import annotations

import cv2
import numpy as np

INPUT_HW = (224, 384)  # height, width: roughly 16:9
MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet, RGB
STD = np.array([0.229, 0.224, 0.225], np.float32)
FACE_PAD = 0.25  # grow each face box by this fraction on every side (hair, jaw)


def mask_faces(img_rgb: np.ndarray, boxes: list, normalized: bool = True, pad: float = FACE_PAD) -> np.ndarray:
    """Fill face boxes with the mean color so the classifier can't lean on who is in the frame.
    boxes: [x1, y1, x2, y2], as fractions of width/height (normalized) or in pixels."""
    if not boxes:
        return img_rgb
    out = img_rgb.copy()
    h, w = out.shape[:2]
    fill = (MEAN * 255).astype(np.uint8)
    for b in boxes:
        x1, y1, x2, y2 = (np.array(b) * [w, h, w, h]) if normalized else np.array(b, float)
        bw, bh = x2 - x1, y2 - y1
        x1, x2 = int(max(0, x1 - pad * bw)), int(min(w, x2 + pad * bw))
        y1, y2 = int(max(0, y1 - pad * bh)), int(min(h, y2 + pad * bh))
        out[y1:y2, x1:x2] = fill
    return out


def to_input(img_rgb: np.ndarray) -> np.ndarray:
    """Resize the whole frame to INPUT_HW and normalize: float32 CHW."""
    x = cv2.resize(img_rgb, INPUT_HW[::-1], interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)
