"""Place words along streamlines, glyph by glyph, with tone-driven type.

Each glyph's tone is sampled where it will sit, which picks its weight, size
and fill. Words are kept whole: a word that would overrun the line is swapped
for a shorter one from the list, or the line ends. Every word is written at
an absolute ``startOffset``, so font-metric differences between renderers
cannot accumulate along a line.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from glyphforge.svg.parse import font_for
from glyphforge.svg.fonts import BUNDLED_FAMILY
from glyphforge.tone.tone import ToneLevel, level_for
from glyphforge.lanes.trace import Streamline


@dataclass(frozen=True)
class Glyph:
    char: str
    level: int
    size: float
    fill: tuple[int, int, int]


@dataclass(frozen=True)
class PlacedWord:
    text: str
    offset: float
    length: float
    glyphs: list[Glyph]


@dataclass
class LineLayout:
    line_id: int
    points: np.ndarray
    words: list[PlacedWord] = field(default_factory=list)
    tier: str = "body"  # "name", "keyword" or "body"
    region: str = "body"  # "outline" or "body"; name and keyword lanes may cross, theirs is that of their centre


class _Advance:
    """Cached glyph advances for the bundled family."""

    def __init__(self) -> None:
        self.cache: dict[tuple[str, int, int], float] = {}

    def __call__(self, char: str, weight: int, size: float) -> float:
        key = (char, weight, int(round(size * 8)))
        if key not in self.cache:
            self.cache[key] = font_for(BUNDLED_FAMILY, weight, key[2] / 8).getlength(char)
        return self.cache[key]


def layout_text(
    lines: list[Streamline],
    words: list[str],
    tone_at: Callable[[float, float], float],
    base_at: Callable[[float, float], float],
    color_at: Callable[[float, float, float], tuple[int, int, int]],
    levels: list[ToneLevel],
    min_font_px: float = 3.0,
    min_tone: Callable[[Streamline], float] = lambda line: 0.0,
) -> list[LineLayout]:
    advance = _Advance()
    out: list[LineLayout] = []
    first_use = {word: i for i, word in reversed(list(enumerate(words)))}  # a stream may repeat its words
    shortest = sorted(sorted(first_use.values()), key=lambda i: len(words[i]))[:4]
    k = 0  # position in the word stream, continuous across lines
    for line_id, line in enumerate(lines):
        pts = line.points
        arc = line.arc
        if pts[-1][0] < pts[0][0]:  # runs right to left: read it from the other end, so text is upright
            pts, arc = pts[::-1], arc[-1] - arc[::-1]
        total = float(arc[-1])
        floor = min_tone(line)

        def point(s: float) -> tuple[float, float]:
            return float(np.interp(s, arc, pts[:, 0])), float(np.interp(s, arc, pts[:, 1]))

        layout = LineLayout(line_id=line_id, points=pts, region=line.region)
        cursor = 0.15 * line.separation
        while cursor < total:
            placed = None
            # Try the next words in order, then the shortest words, so short
            # fill lines still carry text instead of staying empty.
            order = [(k + a) % len(words) for a in range(min(len(words), 6))]
            order += [i for i in shortest if i not in order]
            for attempt, wi in enumerate(order):
                word = words[wi]
                glyphs: list[Glyph] = []
                s = cursor
                current = -1
                for ch in word:
                    x, y = point(min(s, total))
                    level = level_for(max(tone_at(x, y), floor))
                    # Within a word, ignore one-step flicker so runs (tspans) stay long.
                    if current >= 0 and abs(level - current) < 2:
                        level = current
                    current = level
                    lv = levels[level]
                    size = max(min_font_px, round(base_at(x, y) * lv.size_factor * 2) / 2)
                    adv = advance(ch, lv.weight, size)
                    gx, gy = point(min(s + adv / 2, total))
                    glyphs.append(Glyph(ch, level, size, color_at(gx, gy, lv.fill)))
                    s += adv
                if s <= total - 0.1 * line.separation:
                    placed = PlacedWord(word, cursor, s - cursor, glyphs)
                    if attempt < 6:
                        k += attempt + 1
                    break
            if placed is None:
                break
            layout.words.append(placed)
            last = placed.glyphs[-1]
            # Exactly one space glyph, matching what the SVG writer emits.
            cursor += placed.length + advance(" ", levels[last.level].weight, last.size)
        if layout.words:
            out.append(layout)
    return out
