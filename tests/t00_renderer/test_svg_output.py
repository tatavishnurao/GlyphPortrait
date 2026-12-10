import numpy as np

from glyphforge.textfit.layout import layout_text
from glyphforge.svg.write import write_svg
from glyphforge.tone.tone import tone_levels
from glyphforge.lanes.trace import Streamline


def test_svg_output_is_byte_reproducible(tmp_path):
    # Embedded font subsets used to carry a fresh timestamp, so identical
    # renders differed byte for byte.
    pts = np.column_stack([np.linspace(10, 300, 30), np.full(30, 40.0)])
    levels = tone_levels()
    layouts = layout_text(
        [Streamline(points=pts, separation=12.0)],
        ["LIGHT", "HOPE"],
        lambda x, y: 0.5,
        lambda x, y: 12.0,
        lambda x, y, f: (255, 255, 255),
        levels,
    )
    a = write_svg(layouts, levels, (320, 80), tmp_path / "a.svg").read_bytes()
    b = write_svg(layouts, levels, (320, 80), tmp_path / "b.svg").read_bytes()
    assert a == b


def test_wash_is_an_embedded_image_under_the_text(tmp_path):
    import cv2

    ok, png = cv2.imencode(".png", np.full((4, 6, 3), 40, np.uint8))
    pts = np.column_stack([np.linspace(10, 200, 20), np.full(20, 30.0)])
    levels = tone_levels()
    layouts = layout_text(
        [Streamline(points=pts, separation=12.0)],
        ["HOPE"],
        lambda x, y: 0.5,
        lambda x, y: 12.0,
        lambda x, y, f: (255, 255, 255),
        levels,
    )
    svg = write_svg(
        layouts, levels, (220, 60), tmp_path / "w.svg", embed_fonts=False, wash_png=png.tobytes()
    ).read_text()
    assert svg.index("<image") < svg.index("<textPath"), "wash must sit below the text"
    assert "<image" not in write_svg(layouts, levels, (220, 60), tmp_path / "n.svg", embed_fonts=False).read_text()
