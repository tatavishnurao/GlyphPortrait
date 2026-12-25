"""Tone-driven density (T7): lane spacing from tone, glyph level corrected by the measured tone error.

The render is light text on black, so its brightness after a viewing blur is ink coverage times fill. That
product is hard to predict from glyph metrics (stroke width, antialiasing, gaps between lanes), so it is
measured: lay out, rasterize, blur, compare with the target tone, correct the tone the layout uses, repeat.

* Spacing: lanes are ``spacing`` apart in bright areas and up to ``1 + DARK_WIDENING`` times that in dark
  areas, so the lane count is an output of the photo, not a constant.
* Error: after fitting render = a * target + b inside the mask (the gate's metrics ignore gain and offset),
  the RMS of target - (render - b) / a. ``loops`` correction passes are run; each pass's error is reported.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

LINES_ON_LONG_EDGE = 230  # lane spacing = long edge / 230 (6.1 px on the 1400 px canvas)
DARK_WIDENING = 0.5
LOOPS = 2


def separation_map(spacing: np.ndarray | float, tone_smooth: np.ndarray, widening: float = DARK_WIDENING) -> np.ndarray:
    """Lane separation: ``spacing`` at full brightness, ``(1 + widening) * spacing`` at black."""
    return (np.asarray(spacing, np.float32) * (1.0 + widening * (1.0 - tone_smooth))).astype(np.float32)


def linear_target(luma: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Source luminance stretched linearly (1st to 99th percentile inside the mask), 0 outside."""
    inside = mask > 0
    values = luma[inside] if inside.any() else luma.ravel()
    lo, hi = np.percentile(values, [1, 99])
    return np.clip((luma.astype(np.float32) - lo) / max(hi - lo, 1.0), 0, 1) * inside


@dataclass
class ToneFit:
    tone: np.ndarray  # tone the final layout used
    errors: list[float]  # RMS tone error before each correction and after the last


def tone_error(target_blur: np.ndarray, render_blur: np.ndarray, inside: np.ndarray) -> tuple[float, np.ndarray]:
    t, r = target_blur[inside], render_blur[inside]
    if t.std() < 1e-6 or r.std() < 1e-6:
        return float(np.sqrt(np.mean((t - t.mean()) ** 2))), np.zeros_like(target_blur)
    a, b = np.polyfit(t, r, 1)
    a = a if abs(a) > 1e-6 else 1e-6
    err = target_blur - (render_blur - b) / a
    return float(np.sqrt(np.mean(err[inside] ** 2))), err


def fit_tone(
    layout: Callable[[np.ndarray], object],
    render: Callable[[object], np.ndarray],
    target: np.ndarray,
    start: np.ndarray,
    mask: np.ndarray,
    sigma: float,
    loops: int = LOOPS,
) -> tuple[object, ToneFit]:
    """Run ``loops`` correction passes. ``render`` returns luminance on the same grid as ``target``."""
    inside = mask > 0
    if not inside.any():  # nothing to fit, e.g. a subject too thin to have a body region
        return layout(start), ToneFit(tone=start, errors=[])
    target_blur = cv2.GaussianBlur(target.astype(np.float32) * inside, (0, 0), sigma)
    tone = start.astype(np.float32)
    result = layout(tone)
    errors = []
    for _ in range(loops):
        rms, err = tone_error(target_blur, cv2.GaussianBlur(render(result).astype(np.float32), (0, 0), sigma), inside)
        errors.append(rms)
        tone = np.clip(tone + err, 0, 1) * inside
        result = layout(tone)
    errors.append(
        tone_error(target_blur, cv2.GaussianBlur(render(result).astype(np.float32), (0, 0), sigma), inside)[0]
    )
    return result, ToneFit(tone=tone, errors=errors)
