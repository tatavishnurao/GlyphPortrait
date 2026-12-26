"""Text is drawn, parsed and cropped at the widths it was laid out with.

Tuning attempt 3 broke this: it sized letters in 1/8 px steps while widths are measured in 1/4 px steps. The layout and
the parser still agreed with each other but not with the renderer, and the OCR crops cut into the next word.
"""

import numpy as np
import pytest

from glyphforge.gate.ocr import ocr_words
from glyphforge.lanes.trace import Streamline
from glyphforge.svg.parse import parse_svg_text
from glyphforge.svg.raster import rasterize_svg
from glyphforge.svg.write import write_svg
from glyphforge.textfit.layout import layout_text
from glyphforge.tone.tone import engine_levels

ZOOM = 8
WORDS = ["PORTRAIT", "LIGHT", "SHADOW", "MEMORY", "VOICE", "COURAGE", "HISTORY", "HEART"]
LENGTHS = range(150, 400, 7)
TONES = (0.3, 0.6, 1.0)  # three weights


@pytest.fixture(scope="module")
def drawn(tmp_path_factory):
    """Lanes of many lengths, one under the other."""
    lanes = [
        Streamline(np.array([[10.0, 12.0 + 12 * i], [10.0 + n, 12.0 + 12 * i]]), 6.1) for i, n in enumerate(LENGTHS)
    ]
    layouts = layout_text(
        lanes,
        WORDS,
        lambda x, y: TONES[int(y // 12) % 3],
        lambda x, y: 5.0 + 0.37 * (int(y // 12) % 9),  # many letter sizes
        lambda x, y, f: (255, 255, 255),
        engine_levels(),
    )
    size = (430, 12 * len(lanes) + 24)
    svg = write_svg(layouts, engine_levels(), size, tmp_path_factory.mktemp("lanes") / "l.svg", embed_fonts=False)
    return layouts, parse_svg_text(svg), rasterize_svg(svg, zoom=ZOOM)


def test_the_parser_finds_every_word_where_it_was_laid_out(drawn):
    layouts, runs, _ = drawn
    for layout, run in zip(layouts, runs, strict=True):
        assert [w.text for w in run.words] == [w.text for w in layout.words]
        for word, placed in zip(run.words, layout.words):
            assert word.s0 == pytest.approx(placed.offset, abs=0.01)
            assert word.s1 == pytest.approx(placed.offset + placed.length, abs=0.01)


def test_the_renderer_draws_every_word_inside_its_interval(drawn):
    """Letters have a small side bearing, so the ink ends at most 0.12 em inside the interval and never far outside."""
    _, runs, raster = drawn
    for run in runs:
        y = run.points[0, 1]
        columns = raster[int((y - 5) * ZOOM) : int((y + 5) * ZOOM)].max(axis=(0, 2)) > 60
        for word in run.words:
            x0, x1 = run.points[0, 0] + word.s0, run.points[0, 0] + word.s1
            middle = columns[int((x0 - 0.5) * ZOOM) : int((x1 + 0.5) * ZOOM)]
            ink = np.flatnonzero(middle) / ZOOM + int((x0 - 0.5) * ZOOM) / ZOOM
            assert -0.35 <= ink[0] - x0 <= 0.12 * word.font_size + 0.35, (word.text, word.font_size)
            assert -0.35 <= x1 - ink[-1] <= 0.12 * word.font_size + 0.35, (word.text, word.font_size)


def test_the_ocr_crops_hold_the_whole_word(drawn):
    _, runs, raster = drawn
    assert ocr_words(raster, ZOOM, runs).word_recovery >= 0.95


def test_the_lanes_use_many_letter_sizes(drawn):
    assert len({word.font_size for run in drawn[1] for word in run.words}) >= 6
