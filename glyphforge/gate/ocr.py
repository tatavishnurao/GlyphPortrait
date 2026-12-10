"""Read words back off a rendered portrait.

Each word's arc-length interval comes from the SVG (see svgtext). The strip
of pixels around that interval is straightened along the path and handed to
OpenCV's CRNN recognizer, a lowercase 0-9a-z model. This measures whether the
glyphs are legible where the SVG says they are; it does not test whether an
OCR engine could find the text unaided.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from glyphforge.svg.parse import TextRun, font_for
from glyphforge.models import model_path

_VOCAB = list("0123456789abcdefghijklmnopqrstuvwxyz")


@lru_cache(maxsize=1)
def _recognizer() -> cv2.dnn.TextRecognitionModel:
    model = cv2.dnn.TextRecognitionModel(str(model_path("crnn_en")))
    model.setDecodeType("CTC-greedy")
    model.setVocabulary(_VOCAB)
    model.setInputParams(scale=1 / 127.5, size=(100, 32), mean=(127.5, 127.5, 127.5))
    return model


def normalize_word(text: str) -> str:
    return re.sub(r"[^0-9a-z]", "", text.lower())


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def rectify_word(
    raster: np.ndarray, zoom: float, run: TextRun, s0: float, s1: float, font_size: float, family: str, weight: int
) -> np.ndarray:
    """Sample the pixels under a word into an upright strip, dark text on white."""
    font = font_for(family, weight, font_size)
    ascent, descent = font.getmetrics()
    if run.baseline == "central":
        half = (ascent + descent) / 2
        top, bottom = half, half
    else:
        top, bottom = ascent, descent
    pad = 0.15 * font_size
    step = 1.0 / zoom
    us = np.arange(s0 - pad, s1 + pad, step)
    vs = np.arange(top + pad * 0.5, -(bottom + pad * 0.5), -step)  # top row first
    if len(us) < 2 or len(vs) < 2:
        return np.full((32, 100, 3), 255, np.uint8)
    xs = np.interp(us, run.arc, run.points[:, 0])
    ys = np.interp(us, run.arc, run.points[:, 1])
    eps = max(1.0, font_size * 0.25)
    tx = np.interp(us + eps, run.arc, run.points[:, 0]) - np.interp(us - eps, run.arc, run.points[:, 0])
    ty = np.interp(us + eps, run.arc, run.points[:, 1]) - np.interp(us - eps, run.arc, run.points[:, 1])
    norm = np.maximum(np.hypot(tx, ty), 1e-9)
    tx, ty = tx / norm, ty / norm
    upx, upy = ty, -tx  # y grows downward; "up" is the left-hand normal
    map_x = (xs[None, :] + vs[:, None] * upx[None, :]) * zoom
    map_y = (ys[None, :] + vs[:, None] * upy[None, :]) * zoom
    strip = cv2.remap(
        raster, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR, borderValue=(0, 0, 0)
    )
    gray = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)
    gray = 255 - cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


@dataclass(frozen=True)
class OcrResult:
    sampled: int
    exact: int
    char_accuracy: float

    @property
    def word_recovery(self) -> float:
        return self.exact / self.sampled if self.sampled else 0.0


def ocr_words(
    raster: np.ndarray, zoom: float, runs: list[TextRun], max_words: int = 300, seed: int = 0, region=None
) -> OcrResult:
    """OCR a deterministic sample of words. ``region`` optionally filters by word centre (x, y)."""
    candidates = []
    for run in runs:
        for word in run.words:
            target = normalize_word(word.text)
            if not target:
                continue
            if region is not None:
                mid = (word.s0 + word.s1) / 2
                cx = float(np.interp(mid, run.arc, run.points[:, 0]))
                cy = float(np.interp(mid, run.arc, run.points[:, 1]))
                if not region(cx, cy):
                    continue
            candidates.append((run, word, target))
    if not candidates:
        return OcrResult(0, 0, 0.0)
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(candidates), size=min(max_words, len(candidates)), replace=False)
    model = _recognizer()
    exact = 0
    char_scores = []
    for idx in sorted(picks):
        run, word, target = candidates[idx]
        crop = rectify_word(raster, zoom, run, word.s0, word.s1, word.font_size, word.font_family, word.font_weight)
        got = normalize_word(model.recognize(crop))
        exact += int(got == target)
        char_scores.append(max(0.0, 1.0 - levenshtein(got, target) / len(target)))
    return OcrResult(len(picks), exact, float(np.mean(char_scores)))
