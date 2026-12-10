"""Tone-driven density (T7) on synthetic tone images, with straight lanes and with traced lanes."""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from glyphforge.field.field import build_field
from glyphforge.lanes.trace import Streamline, TraceParams, trace_streamlines
from glyphforge.svg.raster import rasterize_svg
from glyphforge.svg.write import write_svg
from glyphforge.textfit.layout import layout_text
from glyphforge.tone.budget import fit_tone, linear_target, separation_map
from glyphforge.tone.tone import engine_levels

W, H, SPACING = 360, 240, 6.0
WORDS = "PORTRAIT LIGHT SHADOW MEMORY VOICE COURAGE VISION GRACE HISTORY WONDER".split()
LEVELS = engine_levels()
SIGMA = 2 * SPACING
FULL = np.ones((H, W), bool)


def rows() -> list[Streamline]:
    return [Streamline(np.array([[0.0, y], [float(W), y]]), SPACING) for y in np.arange(SPACING / 2, H, SPACING)]


def layout_for(lanes):
    def layout(tone: np.ndarray):
        def sample(x: float, y: float) -> float:
            return float(tone[min(H - 1, max(0, int(y))), min(W - 1, max(0, int(x)))])

        return layout_text(lanes, WORDS, sample, lambda x, y: SPACING, lambda x, y, f: (int(246 * f),) * 3, LEVELS)

    return layout


def render(layouts) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        svg = write_svg(layouts, LEVELS, (W, H), Path(tmp) / "t.svg", embed_fonts=False)
        return cv2.cvtColor(rasterize_svg(svg), cv2.COLOR_RGB2GRAY).astype(np.float32)


def draw(luma: np.ndarray, lanes=None):
    target = linear_target(luma, FULL)
    layouts, fit = fit_tone(layout_for(lanes or rows()), render, target, target, FULL, SIGMA)
    return cv2.GaussianBlur(render(layouts), (0, 0), SIGMA), fit


def column_means(img: np.ndarray) -> np.ndarray:
    margin = int(3 * SIGMA)
    return img[margin:-margin, :].mean(axis=0)


def test_gradient_ramp_ink_rises_with_tone():
    ramp = np.tile(np.linspace(0, 255, W, dtype=np.float32), (H, 1))
    blurred, fit = draw(ramp)
    cols = column_means(blurred)[int(3 * SIGMA) : -int(3 * SIGMA)]
    bins = cols[: len(cols) // 10 * 10].reshape(10, -1).mean(axis=1)
    assert np.all(np.diff(bins) > 0), bins  # brighter source, more light ink, in every tenth of the ramp
    assert bins[-1] > 4 * bins[0]


def test_flat_gray_is_even():
    gray = np.full((H, W), 128, np.float32)
    gray[0, 0], gray[-1, -1] = 0, 255  # fix the stretch so mid-gray maps to mid-tone
    blurred, _ = draw(gray)
    m = int(3 * SIGMA)
    inner = blurred[m:-m, m:-m]
    assert inner.mean() > 10
    assert inner.std() / inner.mean() < 0.15


def test_hard_black_white_edge_stays_where_it_is():
    edge = np.zeros((H, W), np.float32)
    edge[:, W // 2 :] = 255
    blurred, _ = draw(edge)
    cols = column_means(blurred)
    assert abs(int(np.argmax(np.diff(cols))) - W // 2) <= SPACING
    assert cols[W // 2 + int(3 * SIGMA) :].mean() > 5 * max(cols[: W // 2 - int(3 * SIGMA)].mean(), 1.0)


def test_correction_lowers_tone_error():
    rng = np.random.default_rng(0)
    blobs = cv2.GaussianBlur(rng.uniform(0, 255, (H, W)).astype(np.float32), (0, 0), 20)
    _, fit = draw(blobs)
    assert fit.errors[-1] < fit.errors[0]


def test_lane_count_follows_darkness():
    """Two photos that differ only in mean darkness get different lane counts; the darker one fewer."""
    stripes = np.tile((128 + 60 * np.sin(np.arange(H) / 9.0))[:, None], (1, W)).astype(np.float32)
    field = build_field(stripes, FULL, 1.0, detail_px=SPACING)
    counts = []
    for mean_tone in (0.25, 0.85):
        tone = np.full((H, W), mean_tone, np.float32)
        sep = separation_map(SPACING, tone)
        seeds = [(float(x), float(y)) for y in range(4, H, 12) for x in range(4, W, 12)]
        counts.append(len(trace_streamlines(field, FULL, sep, seeds, TraceParams())))
    assert counts[0] < counts[1], counts


@pytest.mark.parametrize("tone, expected", [(0.0, 1.5), (1.0, 1.0)])
def test_separation_widens_in_the_dark(tone, expected):
    assert separation_map(4.0, np.full((2, 2), tone, np.float32))[0, 0] == pytest.approx(4.0 * expected)
