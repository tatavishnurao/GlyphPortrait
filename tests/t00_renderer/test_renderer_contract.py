"""T0 renderer contract: text on a curve, errors that must not be silent, byte and pixel stability."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from glyphforge.svg.raster import rasterize_svg, save_png

FIXTURES = Path(__file__).parent / "fixtures"

CURVE_SVG = """<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="300" height="300" viewBox="0 0 300 300">
<rect width="300" height="300" fill="#000"/>
<defs><path id="ring" d="M 150 90 A 60 60 0 1 1 149.9 90"/></defs>
<text font-family="GlyphPortrait Barlow" font-size="28" font-weight="700" fill="#fff"><textPath href="#ring">MMMMMMMMMMMMMMMM</textPath></text>
</svg>
"""


def _bright(rgb: np.ndarray) -> np.ndarray:
    return rgb.mean(axis=2) > 128


def test_text_on_a_curve_stays_on_the_curve():
    rgb = rasterize_svg(CURVE_SVG)
    ys, xs = np.nonzero(_bright(rgb))
    assert len(xs) > 500, "no text rendered"
    radius = np.hypot(xs - 150, ys - 150)
    on_ring = np.mean((radius > 35) & (radius < 85))
    assert on_ring > 0.95, f"only {on_ring:.1%} of text pixels sit on the ring"
    quadrants = {(x >= 150, y >= 150) for x, y in zip(xs, ys)}
    assert len(quadrants) >= 3, "text does not wrap around the curve"


def test_missing_font_is_an_error():
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="80"><text x="5" y="50" font-family="NoSuchFontXYZ" font-size="30">HELLO</text></svg>'
    with pytest.raises(ValueError):
        rasterize_svg(svg)


def test_duplicate_ids_are_an_error():
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><rect id="a" width="5" height="5"/><rect id="a" width="5" height="5"/></svg>'
    with pytest.raises(ValueError):
        rasterize_svg(svg)


def test_malformed_xml_is_an_error():
    with pytest.raises(ValueError):
        rasterize_svg('<svg xmlns="http://www.w3.org/2000/svg"><rect></svg>')


def test_same_svg_gives_byte_identical_png(tmp_path):
    a = save_png(rasterize_svg(CURVE_SVG), tmp_path / "a.png")
    b = save_png(rasterize_svg(CURVE_SVG), tmp_path / "b.png")
    assert hashlib.sha256(a.read_bytes()).hexdigest() == hashlib.sha256(b.read_bytes()).hexdigest()


def test_golden_fixture_matches_with_zero_pixel_diff():
    got = rasterize_svg(FIXTURES / "curve_text.svg")
    want = np.array(Image.open(FIXTURES / "curve_text.png").convert("RGB"))
    assert got.shape == want.shape
    assert int(np.abs(got.astype(int) - want.astype(int)).sum()) == 0
