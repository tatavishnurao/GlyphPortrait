"""Naive halftone control (T1): the engine's words and canvas, set in straight rows.

Same canvas, same word stream, same tone levels, same text layout and SVG writer as the
engine. What it leaves out is what the engine is meant to add: no orientation field, no
streamlines, no subject mask and no face detection. Tone is plain source luminance.
The engine has to beat this to show that its structure does any work.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from glyphforge.lanes.trace import Streamline
from glyphforge.pipeline import MONO_FILL, load_canvas, word_stream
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


def render_halftone(
    image_path: Path, words_text: str, out_dir: Path, long_edge: int = LONG_EDGE, uppercase: bool = True
) -> HalftoneResult:
    rgb = load_canvas(Path(image_path), long_edge)
    words = word_stream(words_text, uppercase)
    height, width = rgb.shape[:2]
    luma = (rgb @ np.array([0.299, 0.587, 0.114])) / 255.0
    pitch = max(width, height) / ROWS_ON_LONG_EDGE

    def tone_at(x: float, y: float) -> float:
        return float(luma[min(height - 1, int(y)), min(width - 1, int(x))])

    def color_at(x: float, y: float, fill: float) -> tuple[int, int, int]:
        return tuple(int(round(c * fill)) for c in MONO_FILL)

    rows = [
        Streamline(points=np.array([[0.0, y], [float(width), y]]), separation=pitch)
        for y in np.arange(pitch / 2, height, pitch)
    ]
    levels = tone_levels()
    lines = layout_text(rows, words, tone_at, lambda x, y: pitch, color_at, levels)
    svg_path = write_svg(
        lines, levels, (width, height), Path(out_dir) / "halftone.svg", title="GlyphPortrait halftone baseline"
    )
    png_path = save_png(rasterize_svg(svg_path), Path(out_dir) / "halftone.png")
    return HalftoneResult(svg_path=svg_path, png_path=png_path, lines=lines)
