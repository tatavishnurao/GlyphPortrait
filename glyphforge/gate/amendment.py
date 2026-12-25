"""The 1x amendments (data/DECISIONS.md, 2026-12-25): name and top 3 keywords readable at 1x.

Both were added after the CP1 holdout result was seen. They sit beside the frozen win rule and do not change it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from glyphforge.gate.ocr import _recognizer, normalize_word, rectify_word
from glyphforge.keywords.parser import parse_words
from glyphforge.svg.parse import PlacedWord, TextRun, parse_svg_text
from glyphforge.svg.raster import rasterize_svg

TOP_KEYWORDS = 3
Box = tuple[float, float, float, float]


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


def _read(raster: np.ndarray, run: TextRun, word: PlacedWord) -> str:
    crop = rectify_word(raster, 1.0, run, word.s0, word.s1, word.font_size, word.font_family, word.font_weight)
    return normalize_word(_recognizer().recognize(crop))


def _on_the_body(run: TextRun, words: list[PlacedWord], face: Box, mask: np.ndarray) -> bool:
    """Centre line inside the mask; an em-high band around it below the face box and inside the canvas."""
    h, w = mask.shape
    along = np.append(np.arange(words[0].s0, words[-1].s1, 1.0), words[-1].s1)
    x, y = np.interp(along, run.arc, run.points[:, 0]), np.interp(along, run.arc, run.points[:, 1])
    half = max(word.font_size for word in words) / 2
    if x.min() < 0 or x.max() >= w or y.min() - half < 0 or y.max() + half > h:
        return False
    if y.min() - half < face[1] + face[3]:
        return False
    return bool(mask[y.astype(int), x.astype(int)].all())


def name_read_at_1x(svg_path: Path, name: str, face: Box | None, mask: np.ndarray) -> bool:
    """Second amendment: some placement has the whole name in order on one lane, on the body, read exactly.

    ``face`` is the detected face box (x, y, w, h) and ``mask`` the subject mask, both at canvas size.
    """
    wanted = [normalize_word(w) for w in name.split() if normalize_word(w)]
    if face is None or not wanted:
        return False
    raster = rasterize_svg(svg_path, zoom=1.0)
    for run in parse_svg_text(svg_path):
        texts = [normalize_word(word.text) for word in run.words]
        for i in range(len(texts) - len(wanted) + 1):
            words = run.words[i : i + len(wanted)]
            if texts[i : i + len(wanted)] != wanted or not _on_the_body(run, words, face, mask > 0):
                continue
            if all(_read(raster, run, word) == target for word, target in zip(words, wanted)):
                return True
    return False


def photo_readability(source_path: Path, svg_path: Path, mask_path: Path, name: str, keywords: str) -> dict[str, Any]:
    """Both conditions for one photo. The face is found on the source at canvas size, as the gate does."""
    from PIL import Image

    from glyphforge.prep.faces import detect_faces

    h, w = rasterize_svg(svg_path, zoom=1.0).shape[:2]
    source = np.array(Image.open(source_path).convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
    mask = np.array(Image.open(mask_path).convert("L").resize((w, h), Image.Resampling.NEAREST)) > 127
    faces = detect_faces(source)
    name_words = {normalize_word(word) for word in name.split()}
    top = [word for word in required_words(name, keywords) if word not in name_words]
    read = words_read_at_1x(svg_path, top)
    name_ok = name_read_at_1x(svg_path, name, faces[0].box if faces else None, mask)
    return {
        "name": name_ok,
        "keywords": {word: word in read for word in top},
        "readable": name_ok and len(read) == len(top),
    }


def words_read_at_1x(svg_path: Path, words: list[str]) -> set[str]:
    """The words (as given) that the gate's recognizer reads exactly from at least one placement."""
    wanted = {normalize_word(w): w for w in words}
    raster = rasterize_svg(svg_path, zoom=1.0)
    found: set[str] = set()
    for run in parse_svg_text(svg_path):
        for word in run.words:
            target = normalize_word(word.text)
            if target not in wanted or wanted[target] in found:
                continue
            if _read(raster, run, word) == target:
                found.add(wanted[target])
    return found


def set_verdict(readable: dict[str, bool], photo_ids: list[str]) -> dict[str, Any]:
    """More than half of all photos in the set must be readable; a photo without a result is not."""
    count = sum(bool(readable.get(i, False)) for i in photo_ids)
    return {"readable": count, "photos": len(photo_ids), "passed": count > len(photo_ids) / 2}
