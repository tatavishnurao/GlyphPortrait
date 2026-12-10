"""T0b: rendering depends only on the bundled font files, never on the machine's fonts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import glyphforge.svg.raster as raster
from glyphforge.baselines.lanes.config import CanvasConfig, MicrographyStyleConfig, PipelineConfig
from glyphforge.baselines.lanes.pipeline import run_pipeline
from glyphforge.baselines.lanes.profiles import profile_from_prompt
from glyphforge.svg.fonts import BUNDLED_FAMILY

CURVE = Path(__file__).parent / "fixtures" / "curve_text.svg"
SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="60"><rect width="200" height="60" fill="#000"/>{}</svg>'


@pytest.fixture(scope="module")
def baseline_out(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("baseline")
    rgb = np.zeros((480, 480, 3), dtype=np.uint8)
    rgb[70:410, 150:330] = (220, 155, 100)
    rgb[290:440, 120:360] = (210, 30, 24)
    Image.fromarray(rgb, "RGB").save(root / "person.png")
    config = PipelineConfig(canvas=CanvasConfig(long_edge=480), style=MicrographyStyleConfig(min_lane_length_px=60))
    run_pipeline(root / "person.png", profile_from_prompt("Subject, Hero, Legacy, Focus"), root / "out", config=config)
    return root / "out"


def _png(svg: Path, out: Path, system_fonts: bool) -> bytes:
    return raster.save_png(raster.rasterize_svg(svg, system_fonts=system_fonts), out).read_bytes()


@pytest.mark.parametrize("name", ["current_best.svg", "lane_overlay.svg"])
def test_baseline_png_bytes_do_not_depend_on_system_fonts(baseline_out, name, tmp_path):
    off = _png(baseline_out / name, tmp_path / "off.png", system_fonts=False)
    on = _png(baseline_out / name, tmp_path / "on.png", system_fonts=True)
    assert off == on


def test_fixture_png_bytes_do_not_depend_on_system_fonts(tmp_path):
    assert _png(CURVE, tmp_path / "off.png", False) == _png(CURVE, tmp_path / "on.png", True)


@pytest.mark.parametrize("name", ["current_best.svg", "lane_overlay.svg"])
def test_baseline_svgs_name_only_the_bundled_family(baseline_out, name):
    text = (baseline_out / name).read_text(encoding="utf-8")
    assert f'font-family="{BUNDLED_FAMILY}"' in text
    assert "DejaVu" not in text and "sans-serif" not in text


def test_system_fonts_are_not_loaded_by_default(monkeypatch):
    monkeypatch.setattr(raster, "check_svg", lambda text: None)  # reach resvg with a system family
    svg = SVG.format('<text x="5" y="45" font-family="DejaVu Sans" font-size="36" fill="#fff">Hello</text>')
    if raster.rasterize_svg(svg, system_fonts=True).max() == 0:
        pytest.skip("DejaVu Sans is not installed, so system-font loading cannot be observed")
    assert raster.rasterize_svg(svg).max() == 0


@pytest.mark.parametrize("attr", ['font-family="sans-serif"', 'font-family="DejaVu Sans, sans-serif"', ""])
def test_text_that_would_not_draw_with_bundled_fonts_is_an_error(attr):
    svg = SVG.format(f'<text x="5" y="45" {attr} font-size="36" fill="#fff">Hello</text>')
    with pytest.raises(raster.SvgError):
        raster.rasterize_svg(svg)
