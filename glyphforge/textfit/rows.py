"""Straight rows of text for ``--design rows``.

The layout is that of the masked halftone in ``baselines/halftone.py``: the same row pitch and the same rows. It is a
copy on purpose. That file is the frozen control of the evaluation and must not change with the product.
"""

from __future__ import annotations

import numpy as np

from glyphforge.lanes.trace import Streamline
from glyphforge.svg.fonts import BUNDLED_FAMILY
from glyphforge.svg.parse import font_for
from glyphforge.textfit.hero import NAME_WEIGHT, Band

ROWS_ON_LONG_EDGE = 100
KEYWORD_SIZES = (28.0, 21.0)  # largest and smallest, on a 1400 px canvas; row text is at most 17 px


def _segments(inside: np.ndarray, min_length: float) -> list[tuple[float, float]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[False], inside, [False]]).astype(np.int8)))
    return [(float(a), float(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_length]


def ink_beyond_capitals(text: str, size: float) -> float:
    """How far the text's accents or tails reach past plain capitals, in pixels; 0 for plain capitals."""
    font = font_for(BUNDLED_FAMILY, NAME_WEIGHT, size)
    _, top, _, bottom = font.getbbox(text, anchor="ls")
    extra = max(font.getbbox("H", anchor="ls")[1] - top, bottom)
    return float(extra) if extra > 0.05 * size else 0.0  # round letters pass the line by a hair


def straight_rows(mask: np.ndarray, pitch: float, large: list[tuple[Band, str]]) -> list[Streamline]:
    """Level lanes inside ``mask`` (canvas pixels), one ``pitch`` apart, cut where large text (band, words) is."""
    half_heights = [0.4 * band.size + ink_beyond_capitals(text, band.size) for band, text in large]
    height, width = mask.shape
    lanes = []
    for y in np.arange(pitch / 2, height, pitch):
        inside = mask[min(height - 1, int(y))] > 0
        for (band, _), half_height in zip(large, half_heights):
            if abs(y - band.cy) < half_height + 0.5 * pitch:
                reach = band.width / 2 + 0.4 * band.size
                inside = inside.copy()
                inside[max(0, int(band.cx - reach)) : max(0, int(np.ceil(band.cx + reach)))] = False
        for x0, x1 in _segments(inside, min_length=2 * pitch):
            lanes.append(Streamline(points=np.array([[x0, y], [x1, y]]), separation=pitch))
    return lanes
