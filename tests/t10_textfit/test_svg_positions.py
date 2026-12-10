import numpy as np

from glyphforge.svg.parse import parse_svg_text
from glyphforge.textfit.layout import layout_text
from glyphforge.svg.write import write_svg
from glyphforge.tone.tone import tone_levels
from glyphforge.lanes.trace import Streamline


def test_svg_word_positions_match_layout(tmp_path):
    pts = np.column_stack([np.linspace(10, 590, 60), 50 + 10 * np.sin(np.linspace(0, 2, 60))])
    lines = [Streamline(points=pts, separation=12.0)]
    levels = tone_levels()
    tones = iter(np.linspace(0, 1, 400))

    def tone_at(x, y):  # varies along the line, so several weights/sizes appear
        return float(next(tones, 1.0))

    layouts = layout_text(
        lines,
        ["LIGHT", "SHADOW", "HOPE", "MEMORY"],
        tone_at,
        lambda x, y: 12.0,
        lambda x, y, f: (255, 255, 255),
        levels,
    )
    svg = write_svg(layouts, levels, (600, 100), tmp_path / "t.svg", embed_fonts=False)
    runs = parse_svg_text(svg)
    assert len(runs) == 1
    placed = layouts[0].words
    parsed = runs[0].words
    assert [w.text for w in parsed] == [w.text for w in placed]
    for a, b in zip(placed, parsed):
        assert abs(a.offset - b.s0) < 0.05
        assert abs((a.offset + a.length) - b.s1) < 0.05
