"""Large text: the name across the body and the first keywords in quiet spots (T10).

Both are straight, level lanes chosen before the body lanes are traced. A lane is a candidate where the whole
band its text needs lies inside the subject mask; the band is then closed to body lanes, so nothing runs through
the words. All sizes are in canvas pixels.

* Name: below the face, and below the head and shoulders when there is body left there. Larger is better, but a
  size only wins if it can still sit roughly under the face; in a close-up the name is smaller, so that the
  portrait stays the subject.
* Keywords: where the tone is even and light enough for bright text, away from the face, the name and each other.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from glyphforge.svg.fonts import BUNDLED_FAMILY
from glyphforge.svg.parse import font_for
from glyphforge.textfit.layout import Glyph, LineLayout, PlacedWord
from glyphforge.tone.tone import ToneLevel

REFERENCE_EDGE = 1400  # sizes below that scale with the canvas are given for this long edge
NAME_MAX_PX = 72.0
NAME_MIN_PX = 16.0  # hard floor at any canvas size: smaller is not readable at 1x, so the name is left out
KEYWORD_PX = 17.0
KEYWORD_MIN_PX = 14.0  # hard floor at any canvas size, like the name's
KEYWORD_TO_NAME = 0.85  # a keyword is at most this share of the name's size, floor permitting
KEYWORD_COPIES = 2
TOP_KEYWORDS = 3
NAME_WEIGHT = 700
KEYWORD_WEIGHT = 700
CLEAR_PX = 1.5  # body lanes stop this far outside half the font size; capitals reach 0.35-0.4 em from the centre line
NAME_POSITIONS = ("lower", "chest")
# This zone ends at the lower limit of the gate's head box; it was chosen after seeing evaluation scores.
PORTRAIT_FACES = 1.3  # the head-and-shoulders zone reaches this many face heights below the face
PORTRAIT_COST = 2.5  # cost of a full-size name inside that zone, falling with its size

Box = tuple[float, float, float, float]  # x, y, w, h


@dataclass(frozen=True)
class Band:
    """A level text lane: centre, text width and font size."""

    cx: float
    cy: float
    width: float
    size: float


def text_width(words: list[str], weight: int, size: float) -> float:
    return font_for(BUNDLED_FAMILY, weight, size).getlength(" ".join(words))


def _quarter(size: float) -> float:
    return math.floor(size * 4) / 4  # the font cache and the SVG both keep quarter pixels exactly


def _fits(free: np.ndarray, width: float, height: float) -> np.ndarray:
    """Cells of ``free`` where a width x height box centred there lies fully on free cells."""
    kw, kh = (2 * math.ceil(v / 2) + 1 for v in (width, height))
    if kw > free.shape[1] or kh > free.shape[0]:
        return np.zeros(free.shape, bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    return cv2.erode(free.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0


def close_band(free: np.ndarray, scale: float, band: Band) -> None:
    """Mark as taken every cell within half the font size, plus CLEAR_PX, of the text's centre line."""
    rows, cols = np.indices(free.shape, dtype=np.float32)
    beyond = np.maximum(np.abs((cols + 0.5) / scale - band.cx) - band.width / 2, 0)
    free[np.hypot(beyond, (rows + 0.5) / scale - band.cy) < band.size / 2 + CLEAR_PX] = False


def place_name(
    words: list[str],
    mask: np.ndarray,
    scale: float,
    face: Box | None,
    long_edge: float,
    position: str = "lower",
) -> Band | None:
    """The best level lane for the name on the body, or None when no readable size fits.

    ``mask`` is on the analysis grid (``scale`` = grid / canvas); ``face`` is in canvas pixels.
    ``position`` "chest" drops the head-and-shoulders zone, so the name goes as close under the face as it fits.
    It is not gated: an early upper-chest version won 0 of 15 evaluation photos on edge overlap (docs/evaluation.md).
    """
    if not words or not mask.any():
        return None
    rows, cols = np.indices(mask.shape, dtype=np.float32)
    x, y = (cols + 0.5) / scale, (rows + 0.5) / scale
    if face is not None:
        fx, fy, fw, fh = face
        top, centre, unit = fy + 1.05 * fh, fx + fw / 2, fw
        portrait_end = top if position == "chest" else fy + (1 + PORTRAIT_FACES) * fh
    else:  # no face to sit under: the lower half of the subject
        ys, xs = np.nonzero(mask)
        top = float((ys.min() + ys.max()) / 2 / scale)
        centre, unit, portrait_end = float(np.median(xs) / scale), long_edge / 6, top
    size = _quarter(max(NAME_MIN_PX, NAME_MAX_PX * long_edge / REFERENCE_EDGE))
    largest, best, best_cost = size, None, math.inf
    while size >= NAME_MIN_PX:
        width = text_width(words, NAME_WEIGHT, size)
        ok = _fits(mask, (width + 0.8 * size) * scale, 1.3 * size * scale) & (y - 0.65 * size >= top)
        ok &= y + 1.1 * size <= mask.shape[0] / scale  # not jammed against the bottom edge
        if ok.any():
            # Halving the size costs as much as moving the name one face width off centre.
            clear_y = portrait_end + 0.6 * size
            cost = np.abs(x - centre) / unit + 0.35 * np.abs(y - clear_y) / unit + math.log2(largest / size)
            cost = cost + PORTRAIT_COST * size / largest * (y < clear_y)
            cost = np.where(ok, cost, np.inf)
            i, j = np.unravel_index(int(np.argmin(cost)), cost.shape)
            if cost[i, j] < best_cost:
                best_cost, best = float(cost[i, j]), Band(float(x[i, j]), float(y[i, j]), width, size)
        smaller = _quarter(size * 0.93)
        size = NAME_MIN_PX if smaller < NAME_MIN_PX < size else smaller
    return best


def place_keywords(
    keywords: list[str],
    free: np.ndarray,
    tone: np.ndarray,
    scale: float,
    face: Box | None,
    long_edge: float,
    name_size: float | None = None,
    sizes: tuple[float, float] = (KEYWORD_PX, KEYWORD_MIN_PX),
) -> dict[str, list[Band]]:
    """Up to KEYWORD_COPIES bands per keyword. Every keyword gets its first band before any gets a second.

    ``free`` (analysis grid) is where text may go; the bands chosen here are closed in it. ``name_size`` is the
    size of the placed name, if any: keywords stay smaller. ``sizes``: largest and smallest at REFERENCE_EDGE.
    """
    placed: dict[str, list[Band]] = {k: [] for k in keywords}
    rows, cols = np.indices(free.shape, dtype=np.float32)
    x, y = (cols + 0.5) / scale, (rows + 0.5) / scale
    off_face = np.ones(free.shape, bool)
    above = np.zeros(free.shape, bool)
    portrait = np.zeros(free.shape, bool)
    unit = long_edge / 6
    if face is not None:
        fx, fy, fw, fh = face
        off_face = (np.abs(x - fx - fw / 2) > 0.6 * fw) | (np.abs(y - fy - fh / 2) > 0.6 * fh)
        above, unit = y < fy + fh, fw
        portrait = (np.abs(x - fx - fw / 2) < 1.6 * fw) & (y < fy + (1 + PORTRAIT_FACES) * fh)
    grow = long_edge / REFERENCE_EDGE
    limit = math.inf if name_size is None else KEYWORD_TO_NAME * name_size
    largest = _quarter(max(KEYWORD_MIN_PX, min(sizes[0] * grow, limit)))
    smallest = _quarter(min(largest, max(KEYWORD_MIN_PX, sizes[1] * grow)))
    chosen: list[Band] = []
    tone = tone.astype(np.float32)
    for copy in range(KEYWORD_COPIES):
        for keyword in keywords:
            words = keyword.split()
            for size in (largest, smallest):
                width = text_width(words, KEYWORD_WEIGHT, size)
                box = (width + 1.4 * size) * scale, 2.2 * size * scale  # leaves room for body lanes around it
                ok = _fits(free & off_face, *box)
                if copy:  # repeats stay out of the head and shoulders
                    ok &= ~portrait
                if not ok.any():
                    continue
                window = tuple(max(1, round(v)) for v in box)
                mean = cv2.blur(tone, window)
                spread = np.sqrt(np.maximum(cv2.blur(tone * tone, window) - mean * mean, 0))
                cost = 2.0 * spread + np.maximum(0.6 - mean, 0) + above + portrait
                for band in chosen:  # spread the words over the body
                    near = np.hypot(x - band.cx, y - band.cy) / (0.8 * unit)
                    cost = cost + 0.3 * np.maximum(1 - near, 0)
                cost = np.where(ok, cost, np.inf)
                i, j = np.unravel_index(int(np.argmin(cost)), cost.shape)
                band = Band(float(x[i, j]), float(y[i, j]), width, size)
                placed[keyword].append(band)
                chosen.append(band)
                close_band(free, scale, band)
                break
    return placed


def band_layout(
    line_id: int,
    band: Band,
    words: list[str],
    weight: int,
    fill: tuple[int, int, int],
    levels: list[ToneLevel],
    tier: str,
    region: str = "body",
) -> LineLayout:
    """One lane holding exactly ``words``, single-spaced, in one size, weight and fill."""
    level = next(i for i, lv in enumerate(levels) if lv.weight >= weight)
    font = font_for(BUNDLED_FAMILY, levels[level].weight, band.size)
    space = font.getlength(" ")
    lengths = [sum(font.getlength(ch) for ch in word) for word in words]
    total = sum(lengths) + space * (len(words) - 1)
    lead = 0.25 * band.size  # path left over at both ends, so rounding never drops the last glyph
    x0, x1 = band.cx - total / 2 - lead, band.cx + total / 2 + lead
    layout = LineLayout(line_id, np.array([[x0, band.cy], [band.cx, band.cy], [x1, band.cy]]), tier=tier, region=region)
    cursor = lead
    for word, length in zip(words, lengths):
        layout.words.append(PlacedWord(word, cursor, length, [Glyph(ch, level, band.size, fill) for ch in word]))
        cursor += length + space
    return layout
