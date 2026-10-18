"""Face detection (YuNet) and identity embeddings (SFace) via cv2.dnn."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from glyphforge.models import model_path

# OpenCV's published cosine threshold for "same identity" with SFace.
SFACE_SAME_IDENTITY_COSINE = 0.363


@dataclass(frozen=True)
class Face:
    box: tuple[float, float, float, float]  # x, y, w, h
    right_eye: tuple[float, float]  # subject's right eye (image left)
    left_eye: tuple[float, float]
    nose: tuple[float, float]
    mouth_right: tuple[float, float]
    mouth_left: tuple[float, float]
    score: float
    raw: np.ndarray  # the 15-value YuNet row, needed by SFace alignment

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.box
        return x + w / 2, y + h / 2


@lru_cache(maxsize=1)
def _detector_model() -> str:
    return str(model_path("yunet"))


DETECT_LONG_EDGE = 640


def detect_faces(image_rgb: np.ndarray, score_threshold: float = 0.6) -> list[Face]:
    """Detect faces, largest first.

    Detection runs at a 640 px long edge: at 1400 px YuNet misses large faces
    (measured on data/eval: Van Gogh's 520 px face is found at 640, not at 1400).
    Boxes under 2% of the long edge are dropped as texture false positives.
    """
    h, w = image_rgb.shape[:2]
    scale = DETECT_LONG_EDGE / max(h, w)
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    if scale != 1.0:
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        bgr = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=interp)
    detector = cv2.FaceDetectorYN.create(_detector_model(), "", (bgr.shape[1], bgr.shape[0]), score_threshold, 0.3, 50)
    _, rows = detector.detect(bgr)
    faces: list[Face] = []
    if rows is None:
        return faces
    for row in rows:
        row = row.astype(np.float32).copy()
        row[:14] /= scale
        if max(row[2], row[3]) < 0.02 * max(h, w):
            continue
        pts = row[4:14].reshape(5, 2)
        faces.append(
            Face(
                box=tuple(float(v) for v in row[:4]),
                right_eye=tuple(pts[0]),
                left_eye=tuple(pts[1]),
                nose=tuple(pts[2]),
                mouth_right=tuple(pts[3]),
                mouth_left=tuple(pts[4]),
                score=float(row[14]),
                raw=row,
            )
        )
    faces.sort(key=lambda f: f.box[2] * f.box[3], reverse=True)
    return faces


@lru_cache(maxsize=1)
def _recognizer():
    return cv2.FaceRecognizerSF.create(str(model_path("sface")), "")


def face_embedding(image_rgb: np.ndarray, face: Face) -> np.ndarray:
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    recognizer = _recognizer()
    return recognizer.feature(recognizer.alignCrop(bgr, face.raw)).copy()


def embedding_cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(_recognizer().match(a, b, cv2.FaceRecognizerSF_FR_COSINE))


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0
