"""Preprocessing shared by training and inference (numpy/cv2 only, so inference needs no torch).

Training (train.Frames) and inference (infer.SceneClassifier) must prepare frames the same way,
so both use the two functions here: mask_faces() greys out the faces, and to_input() turns a
frame into the network's input tensor.
"""

from __future__ import annotations

import cv2
import numpy as np

INPUT_HW = (224, 384)  # height, width: roughly 16:9
MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet, RGB
STD = np.array([0.229, 0.224, 0.225], np.float32)
FACE_PAD = 0.25  # grow each face box by this fraction on every side (hair, jaw)


def mask_faces(img_rgb: np.ndarray, boxes: list, normalized: bool = True, pad: float = FACE_PAD) -> np.ndarray:
    """Fill face boxes with the mean color so the classifier can't lean on who is in the frame.

    Each box is grown by `pad` times its width (left and right) and its height (top and bottom),
    clipped to the image, and filled with the ImageNet mean color. That color normalizes to about
    0 in to_input(), so a masked region gives the network no signal rather than a black patch.

    Args:
        img_rgb: (H, W, 3) uint8 RGB image. Not modified.
        boxes: face boxes [x1, y1, x2, y2], as fractions of width/height (normalized) or in pixels.
        normalized: True if the boxes are fractions of the image size (as stored in the scene
            manifest), False if they are pixel coordinates (as from FaceEngine).
        pad: fraction of the box width/height added on every side.

    Returns:
        (H, W, 3) uint8 RGB image with the padded boxes filled: a copy, or `img_rgb` itself
        when there are no boxes.
    """
    if not boxes:
        return img_rgb
    out = img_rgb.copy()
    h, w = out.shape[:2]
    fill = (MEAN * 255).astype(np.uint8)
    for b in boxes:
        # box in pixels (float), then grown by pad on each side and clipped to the image
        x1, y1, x2, y2 = (np.array(b) * [w, h, w, h]) if normalized else np.array(b, float)
        bw, bh = x2 - x1, y2 - y1
        x1, x2 = int(max(0, x1 - pad * bw)), int(min(w, x2 + pad * bw))
        y1, y2 = int(max(0, y1 - pad * bh)), int(min(h, y2 + pad * bh))
        out[y1:y2, x1:x2] = fill
    return out


def to_input(img_rgb: np.ndarray) -> np.ndarray:
    """Resize the whole frame to INPUT_HW and normalize: float32 CHW.

    The frame is not cropped: all of it is kept (squashed slightly if its aspect ratio isn't
    384:224), since any part of the set can be the telling one. This is the evaluation and
    inference transform; training uses random crops instead (train.Frames).

    Args:
        img_rgb: (H, W, 3) uint8 RGB image of any size.

    Returns:
        (3, 224, 384) float32 array, (pixel / 255 - MEAN) / STD per channel.
    """
    # cv2.resize takes (width, height), hence INPUT_HW reversed
    x = cv2.resize(img_rgb, INPUT_HW[::-1], interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)
