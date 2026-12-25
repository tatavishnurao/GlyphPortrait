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


MAX_HUES = 12  # base hues of a photo-coloured render
HUE_MERGE = 0.05  # colours closer than this (in 0..1 RGB) share a base hue


def blurred_hue(rgb: np.ndarray, mask: np.ndarray, sigma: float, shape: tuple[int, int]) -> np.ndarray:
    """The subject's colour on a grid of ``shape``, blurred over ``sigma`` grid cells, largest channel scaled to 1.

    ``rgb`` and ``mask`` are full size. The mask is applied before the photo is shrunk, and both the shrinking and
    the blur are normalised by it, so a pixel outside the subject has no weight at all. Zero where no subject is near.
    """
    size = shape[1], shape[0]
    inside = (mask > 0).astype(np.float32)
    total = cv2.resize(rgb.astype(np.float32) * inside[..., None], size, interpolation=cv2.INTER_AREA)
    share = cv2.resize(inside, size, interpolation=cv2.INTER_AREA)
    total, share = (cv2.GaussianBlur(v, (0, 0), sigma) for v in (total, share))
    colour = total / np.maximum(share, 1e-6)[..., None] + 1.0  # + 1: pure black becomes neutral, not an arbitrary hue
    return colour / colour.max(axis=2, keepdims=True) * (share > 1e-6)[..., None]


def base_hues(hue: np.ndarray, mask: np.ndarray, count: int = MAX_HUES) -> tuple[np.ndarray, np.ndarray]:
    """At most ``count`` colours that stand for ``hue`` inside the mask, and each pixel's index into them.

    Deterministic k-means: the start is the most common colour, then whichever colour is furthest from those taken.
    """
    index = np.zeros(hue.shape[:2], np.int32)
    inside = mask > 0
    if not inside.any():
        return np.ones((1, 3), np.float32), index
    steps = np.round(hue[inside] * 63).astype(np.int64)
    codes, member, weight = np.unique(steps @ (4096, 64, 1), return_inverse=True, return_counts=True)
    colours = np.column_stack([codes // 4096, codes // 64 % 64, codes % 64]) / 63.0
    centres = colours[[int(weight.argmax())]]

    def distances() -> np.ndarray:
        return np.linalg.norm(colours[:, None] - centres[None], axis=2)

    while len(centres) < count:
        nearest = distances().min(axis=1)
        if nearest.max() < HUE_MERGE:
            break
        centres = np.vstack([centres, colours[int(nearest.argmax())]])
    for _ in range(12):
        label = distances().argmin(axis=1)
        for k in range(len(centres)):
            if (label == k).any():
                centres[k] = np.average(colours[label == k], axis=0, weights=weight[label == k])
    index[inside] = distances().argmin(axis=1)[member.ravel()]
    return (centres / centres.max(axis=1, keepdims=True)).astype(np.float32), index
