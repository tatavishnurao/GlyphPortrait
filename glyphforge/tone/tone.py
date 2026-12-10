"""Tone: source luminance -> how much light each glyph should carry.

The portrait is light text on black, so local brightness ~= ink coverage x
fill brightness. Three levers carry it, all driven by the same tone value:

* weight: Barlow Condensed from Light (300) to Black (900);
* size: glyph size relative to the local line spacing;
* density: line spacing widens in dark areas (set in the pipeline);

plus fill brightness. Tone is quantized into ``LEVELS`` steps so runs of
characters share one <tspan>.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

LEVELS = 8
WEIGHTS = (300, 300, 400, 600, 700, 800, 900, 900)


@dataclass(frozen=True)
class ToneLevel:
    weight: int
    size_factor: float  # font size / base line spacing
    fill: float  # 0..1 brightness multiplier


def tone_levels(size_min: float = 0.62, size_max: float = 1.22, fill_min: float = 0.32) -> list[ToneLevel]:
    out = []
    for i in range(LEVELS):
        u = i / (LEVELS - 1)
        out.append(
            ToneLevel(
                weight=WEIGHTS[i], size_factor=size_min + (size_max - size_min) * u, fill=fill_min + (1 - fill_min) * u
            )
        )
    return out


ENGINE_MIN_WEIGHT = 600


def engine_levels() -> list[ToneLevel]:
    """The engine's levels (T7): tone mostly in fill, so dark text keeps a legible size and weight.

    Size stays within 0.95-1.10 of the lane spacing and weight at SemiBold or heavier; fill runs 0.15-1.
    The halftone controls keep ``tone_levels()``.
    """
    return [
        ToneLevel(weight=max(lv.weight, ENGINE_MIN_WEIGHT), size_factor=lv.size_factor, fill=lv.fill)
        for lv in tone_levels(size_min=0.95, size_max=1.10, fill_min=0.15)
    ]


def level_for(t: float) -> int:
    return int(min(LEVELS - 1, max(0, t * LEVELS)))


def tone_map(
    rgb: np.ndarray, mask: np.ndarray, clahe_tile_px: float, gamma: float = 1.0, reference: np.ndarray | None = None
) -> np.ndarray:
    """Tone in [0, 1]: luminance stretched, then local contrast (CLAHE).

    The stretch range comes from ``reference`` (the face, when one is found)
    so skin uses the full range of weights even beside a white shirt.
    """
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    inside = (reference > 0) if reference is not None and (reference > 0).any() else mask > 0
    values = luma[inside] if inside.any() else luma.ravel()
    lo, hi = np.percentile(values, 1), np.percentile(values, 99)
    stretched = np.clip((luma - lo) / max(hi - lo, 1.0), 0, 1)
    tiles = max(2, int(round(max(rgb.shape[:2]) / max(clahe_tile_px, 8))))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(tiles, tiles))
    local = clahe.apply((stretched * 255).astype(np.uint8)).astype(np.float32) / 255.0
    tone = 0.5 * stretched + 0.5 * local
    return np.clip(tone, 0, 1) ** gamma
