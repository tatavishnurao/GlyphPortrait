"""Text is centred on its lane, as the OCR crop and the subject mask assume.

resvg ignores dominant-baseline on a group, so the writer sets it on every tspan. Without it the ink sat about
0.35 em above the lane, in the engine's body text and in both halftone controls.
"""

import numpy as np
from PIL import Image

from glyphforge.baselines.halftone import render_halftone
from glyphforge.lanes.trace import Streamline
from glyphforge.svg.parse import parse_svg_text
from glyphforge.svg.raster import rasterize_svg
from glyphforge.svg.write import write_svg
from glyphforge.textfit.layout import layout_text
from glyphforge.tone.tone import engine_levels

ZOOM = 4


def ink_centre(raster, y0, y1):
    """Middle of the inked rows between y0 and y1, in canvas px."""
    rows = np.flatnonzero(raster[int(y0 * ZOOM) : int(y1 * ZOOM)].max(axis=(1, 2)) > 60)
    return y0 + (rows[0] + rows[-1] + 1) / 2 / ZOOM


def test_engine_body_text_is_centred_on_its_lane(tmp_path):
    lane = Streamline(np.array([[10.0, 50.0], [390.0, 50.0]]), 20.0)
    layouts = layout_text(
        [lane],
        ["HEART", "LIGHT"],
        lambda x, y: 1.0,
        lambda x, y: 20.0,
        lambda x, y, f: (255, 255, 255),
        engine_levels(),
    )
    size = layouts[0].words[0].glyphs[0].size
    svg = write_svg(layouts, engine_levels(), (400, 100), tmp_path / "lane.svg", embed_fonts=False)
    assert abs(ink_centre(rasterize_svg(svg, zoom=ZOOM), 10, 90) - 50) <= 0.1 * size


def test_halftone_text_is_centred_on_its_row(tmp_path):
    photo = tmp_path / "white.png"
    Image.new("RGB", (1400, 420), "white").save(photo)
    svg = render_halftone(photo, "heart, light, hope", tmp_path / "out").svg_path
    run = parse_svg_text(svg)[10]
    y, size = float(run.points[0, 1]), run.words[0].font_size
    raster = rasterize_svg(svg, zoom=ZOOM)
    band = raster.max(axis=2).max(axis=1)  # brightest pixel per row of the image
    # Rows of capitals are separated by dark gaps: walk out from the lane to both edges of its own ink.
    top = bottom = int(y * ZOOM)
    while band[top - 1] > 60:
        top -= 1
    while band[bottom + 1] > 60:
        bottom += 1
    assert abs((top + bottom + 1) / 2 / ZOOM - y) <= 0.1 * size
