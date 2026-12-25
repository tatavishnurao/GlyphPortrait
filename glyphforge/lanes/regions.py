"""The two regions text is laid in: a band along the subject's boundary, and the body inside it (T11)."""

from __future__ import annotations

import math

import cv2
import numpy as np

MODES = ("outline", "body", "both")
OUTLINE_SPACINGS = 3.0  # width of the outline band, in lane spacings (about three lanes)


def split_mask(mask: np.ndarray, band_px: float) -> tuple[np.ndarray, np.ndarray]:
    """(outline, body): mask pixels within ``band_px`` of the subject's boundary, and the rest.

    The edge of a hole is a boundary. The canvas edge is not: a figure cropped by the photo has no outline there.
    """
    inside = np.asarray(mask) > 0
    if not inside.any() or inside.all():
        return np.zeros(inside.shape, bool), inside.copy()
    pad = math.ceil(band_px) + 2  # continue the figure past the canvas edge, further than the band reaches
    padded = np.pad(inside.astype(np.uint8), pad, mode="edge")
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[pad:-pad, pad:-pad]
    outline = inside & (distance <= band_px)
    return outline, inside & ~outline
