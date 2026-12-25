"""The 1x amendment (data/DECISIONS.md, 2026-12-25): name and top 3 keywords readable at 1x.

Added after the CP1 holdout result was seen. It sits beside the frozen win rule and does not change it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from glyphforge.gate.ocr import _recognizer, normalize_word, rectify_word
from glyphforge.keywords.parser import parse_words
from glyphforge.svg.parse import parse_svg_text
from glyphforge.svg.raster import rasterize_svg

TOP_KEYWORDS = 3


def required_words(name: str, keywords: str) -> list[str]:
    """Every word of the name, then every word of the first three keywords that are not name words."""
    name_words = [normalize_word(w) for w in name.split() if normalize_word(w)]
    top: list[list[str]] = []
    for phrase in parse_words(keywords):
        words = [normalize_word(w) for w in phrase.split() if normalize_word(w)]
        if words and not set(words) <= set(name_words):
            top.append(words)
        if len(top) == TOP_KEYWORDS:
            break
    return list(dict.fromkeys(name_words + [w for words in top for w in words]))


def words_read_at_1x(svg_path: Path, words: list[str]) -> set[str]:
    """The words (as given) that the gate's recognizer reads exactly from at least one placement."""
    wanted = {normalize_word(w): w for w in words}
    raster = rasterize_svg(svg_path, zoom=1.0)
    model = _recognizer()
    found: set[str] = set()
    for run in parse_svg_text(svg_path):
        for word in run.words:
            target = normalize_word(word.text)
            if target not in wanted or wanted[target] in found:
                continue
            crop = rectify_word(raster, 1.0, run, word.s0, word.s1, word.font_size, word.font_family, word.font_weight)
            if normalize_word(model.recognize(crop)) == target:
                found.add(wanted[target])
    return found


def set_verdict(readable: dict[str, bool], photo_ids: list[str]) -> dict[str, Any]:
    """More than half of all photos in the set must be readable; a photo without a result is not."""
    count = sum(bool(readable.get(i, False)) for i in photo_ids)
    return {"readable": count, "photos": len(photo_ids), "passed": count > len(photo_ids) / 2}
