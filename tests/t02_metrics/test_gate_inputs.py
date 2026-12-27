"""T2: legibility, SVG validity, the shared subject mask, and the sealed-set guard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from glyphforge.baselines.halftone import engine_mask, render_masked_halftone
from glyphforge.gate.metrics import evaluate_svg, svg_valid
from glyphforge.gate.ocr import ocr_words
from glyphforge.pipeline import RenderOptions, render_portrait
from glyphforge.svg.parse import parse_svg_text
from glyphforge.svg.raster import rasterize_svg
from scripts.evaluate import check_sealed, scoring_mask

PHOTO = Path(__file__).resolve().parents[2] / "data" / "eval" / "images" / "frederick_douglass.jpg"
WORDS = "light, shadow, memory, voice, courage"


def _word_svg(path: Path, size: float) -> Path:
    paths = "".join(f'<path id="l{i}" d="M 10 {30 + 50 * i} L 590 {30 + 50 * i}"/>' for i in range(6))
    text = "".join(f'<text><textPath href="#l{i}">LIGHT SHADOW MEMORY VOICE</textPath></text>' for i in range(6))
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="600" height="320"><defs>{paths}</defs>'
        f'<rect width="600" height="320" fill="#000"/><g font-family="GlyphPortrait Barlow" font-size="{size}" '
        f'font-weight="700" fill="#fff">{text}</g></svg>',
        encoding="utf-8",
    )
    return path


def test_readable_x_height_beats_unreadable(tmp_path):
    recovery = {}
    for size in (34.0, 4.0):
        svg = _word_svg(tmp_path / f"s{size}.svg", size)
        recovery[size] = ocr_words(rasterize_svg(svg), 1.0, parse_svg_text(svg)).word_recovery
    assert recovery[34.0] > 0.8
    assert recovery[4.0] < 0.2


def test_svg_validity_flags_duplicate_ids(tmp_path):
    good = _word_svg(tmp_path / "good.svg", 20)
    bad = tmp_path / "bad.svg"
    bad.write_text(good.read_text(encoding="utf-8").replace('id="l1"', 'id="l0"'), encoding="utf-8")
    assert svg_valid(good) is True
    assert svg_valid(bad) is False


def test_masked_halftone_sets_text_only_inside_the_engine_mask(tmp_path):
    mask = engine_mask(PHOTO)
    result = render_masked_halftone(PHOTO, WORDS, tmp_path)
    assert result.lines
    for line in result.lines:
        (x0, y), (x1, _) = line.points
        row = mask[min(mask.shape[0] - 1, int(y))]
        assert row[int(x0) : int(x1)].all(), f"row at y={y:.0f} leaves the mask"
    outside = rasterize_svg(result.svg_path)[:, :, 0][mask == 0]
    assert (outside > 40).mean() < 0.01


def test_scoring_mask_is_the_mask_the_engine_used(tmp_path):
    render_portrait(PHOTO, WORDS, tmp_path / "engine", RenderOptions(seed=7, write_png=False))
    scored = scoring_mask(PHOTO, tmp_path / "scored")
    engine = np.array(Image.open(tmp_path / "engine" / "mask.png"))
    assert np.array_equal(np.array(Image.open(scored)), engine)


def test_evaluate_svg_reports_target_metrics_only_with_a_mask(tmp_path):
    result = render_masked_halftone(PHOTO, WORDS, tmp_path)
    with_mask = evaluate_svg(PHOTO, result.svg_path, ocr_max_words=20, subject_mask=scoring_mask(PHOTO, tmp_path))
    without = evaluate_svg(PHOTO, result.svg_path, ocr_max_words=20)
    keys = {"target_blur_r", "target_face_mae", "target_ssim", "target_edge"}
    assert keys <= set(with_mask)
    assert not keys & set(without)
    assert with_mask["svg_valid"] is True


def test_sealed_set_refuses_the_engine_until_the_final_report():
    with pytest.raises(SystemExit, match="sealed set"):
        check_sealed("sealed", "streamlines", final_report=False)
    for engine in ("halftone", "masked-halftone", "lanes"):
        check_sealed("sealed", engine, final_report=False)
    check_sealed("sealed", "streamlines", final_report=True)
    check_sealed("holdout", "streamlines", final_report=False)
