"""Image similarity for the T2 gate. Definitions fixed on 2026-12-10, before they were measured.

* Target: the source photo's luminance inside the engine's subject mask, black outside. This is
  what a portrait of light text on black is trying to reproduce.
* Every comparison is made at viewing blur (Gaussian sigma = face width / 30) with the region
  resized so the face is 64 px wide, as in ``metrics.tone_metrics``. Regions are the face and
  head boxes of ``metrics.face_regions``.
* ``blur_r``: Pearson correlation, head box. Higher is better.
* ``face_mae``: mean absolute grey-level error in the face box after the best gain (>= 0) and
  offset from render to target, so overall ink brightness is not scored. Lower is better.
* ``ssim``: SSIM after mean and standard deviation matching, head box. Higher is better.
* ``edge``: Pearson correlation of Sobel gradient magnitude, head box. Higher is better.

A render region with blurred standard deviation under 1 grey level carries no picture and scores
0 for ``blur_r``, ``ssim`` and ``edge``.
"""

from __future__ import annotations

import cv2
import numpy as np

from glyphforge.gate.metrics import tone_metrics

HIGHER_IS_BETTER = {"blur_r": True, "face_mae": False, "ssim": True, "edge": True}
Box = tuple[int, int, int, int]


def target_image(source_l: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask > 0, source_l, 0.0).astype(np.float64)


def _view(image: np.ndarray, region: Box, face_w: float) -> np.ndarray:
    x0, y0, x1, y1 = region
    blurred = cv2.GaussianBlur(image.astype(np.float64), (0, 0), max(1.0, face_w / 30.0))[y0:y1, x0:x1]
    scale = 64.0 / max(face_w, 1.0)
    size = (max(8, round((x1 - x0) * scale)), max(8, round((y1 - y0) * scale)))
    return cv2.resize(blurred, size, interpolation=cv2.INTER_AREA)


def _gradient(image: np.ndarray) -> np.ndarray:
    return np.hypot(cv2.Sobel(image, cv2.CV_64F, 1, 0), cv2.Sobel(image, cv2.CV_64F, 0, 1))


def _fitted_mae(target: np.ndarray, render: np.ndarray) -> float:
    variance = float(render.var())
    covariance = float(((render - render.mean()) * (target - target.mean())).mean())
    gain = max(0.0, covariance / variance) if variance > 1e-9 else 0.0
    return float(np.abs(target - (gain * (render - render.mean()) + target.mean())).mean())


def similarity(target_l: np.ndarray, render_l: np.ndarray, regions: dict[str, Box], face_w: float) -> dict[str, float]:
    tone = tone_metrics(target_l, render_l, regions["head"], face_w)
    target_head = _view(target_l, regions["head"], face_w)
    render_head = _view(render_l, regions["head"], face_w)
    edge = 0.0
    if render_head.std() >= 1.0 and target_head.std() > 1e-6:
        edge = float(np.corrcoef(_gradient(target_head).ravel(), _gradient(render_head).ravel())[0, 1])
    return {
        "blur_r": tone["tone_r"],
        "face_mae": _fitted_mae(_view(target_l, regions["face"], face_w), _view(render_l, regions["face"], face_w)),
        "ssim": tone["tone_ssim"],
        "edge": edge,
    }
