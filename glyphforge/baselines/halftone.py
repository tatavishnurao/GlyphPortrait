"""Naive halftone control (T1): the engine's words and canvas, set in straight rows.

Two controls. Same canvas, same word stream, same tone levels, same text layout and SVG writer as the
engine. What it leaves out is what the engine is meant to add: no orientation field, no
streamlines. The plain halftone also has no subject mask and no face detection. The masked
halftone keeps its rows inside the engine's subject mask, and comparing it with the
plain halftone isolates the mask. Tone is plain source luminance in both.

Comparing it with the engine does not isolate the field: the engine also has 230 lines on the long side
(100 rows here), its own tone levels and a tone correction loop. See docs/evaluation.md, "Straight rows as
fine as the engine's lines".
The engine has to beat this to show that its structure does any work.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from glyphforge.lanes.trace import Streamline
from glyphforge.pipeline import MONO_FILL, RenderOptions, load_canvas, subject_mask, word_stream
from glyphforge.prep.faces import detect_faces
from glyphforge.svg.raster import rasterize_svg, save_png
from glyphforge.svg.write import write_svg
from glyphforge.textfit.layout import LineLayout, layout_text
from glyphforge.tone.tone import tone_levels

LONG_EDGE = 1400
ROWS_ON_LONG_EDGE = 100  # row pitch = long side / 100, 14 px on the 1400 px canvas


@dataclass(frozen=True)
class HalftoneResult:
    svg_path: Path
    png_path: Path
    lines: list[LineLayout]


def _row_segments(y: float, width: int, mask: np.ndarray | None, min_length: float) -> list[tuple[float, float]]:
    """The whole row, or the stretches of it that lie inside the mask."""
    if mask is None:
        return [(0.0, float(width))]
    inside = mask[min(mask.shape[0] - 1, int(y))] > 0
    edges = np.flatnonzero(np.diff(np.concatenate([[False], inside, [False]]).astype(np.int8)))
    return [(float(a), float(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_length]


def _render(rgb: np.ndarray, words: list[str], mask: np.ndarray | None, out_dir: Path, name: str) -> HalftoneResult:
    height, width = rgb.shape[:2]
    luma = (rgb @ np.array([0.299, 0.587, 0.114])) / 255.0
    pitch = max(width, height) / ROWS_ON_LONG_EDGE

    def tone_at(x: float, y: float) -> float:
        return float(luma[min(height - 1, int(y)), min(width - 1, int(x))])

    def color_at(x: float, y: float, fill: float) -> tuple[int, int, int]:
        return tuple(int(round(c * fill)) for c in MONO_FILL)

    rows = [
        Streamline(points=np.array([[x0, y], [x1, y]]), separation=pitch)
        for y in np.arange(pitch / 2, height, pitch)
        for x0, x1 in _row_segments(y, width, mask, min_length=2 * pitch)
    ]
    levels = tone_levels()
    lines = layout_text(rows, words, tone_at, lambda x, y: pitch, color_at, levels)
    svg_path = write_svg(
        lines, levels, (width, height), Path(out_dir) / f"{name}.svg", title=f"GlyphPortrait {name} baseline"
    )
    png_path = save_png(rasterize_svg(svg_path), Path(out_dir) / f"{name}.png")
    return HalftoneResult(svg_path=svg_path, png_path=png_path, lines=lines)


def render_halftone(
    image_path: Path, words_text: str, out_dir: Path, long_edge: int = LONG_EDGE, uppercase: bool = True
) -> HalftoneResult:
    rgb = load_canvas(Path(image_path), long_edge)
    return _render(rgb, word_stream(words_text, uppercase), None, out_dir, "halftone")


def engine_mask(image_path: Path, long_edge: int = LONG_EDGE, allow_download: bool = True) -> np.ndarray:
    """The mask the engine would use for this photo at this canvas size (it raises where the engine would)."""
    rgb = load_canvas(Path(image_path), long_edge)
    options = RenderOptions(long_edge=long_edge, allow_download=allow_download)
    return subject_mask(rgb, detect_faces(rgb), options)[0]


def render_masked_halftone(
    image_path: Path, words_text: str, out_dir: Path, long_edge: int = LONG_EDGE, uppercase: bool = True
) -> HalftoneResult:
    rgb = load_canvas(Path(image_path), long_edge)
    mask = engine_mask(image_path, long_edge)
    return _render(rgb, word_stream(words_text, uppercase), mask, out_dir, "masked_halftone")
