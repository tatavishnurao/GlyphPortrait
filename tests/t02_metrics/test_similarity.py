"""T2: what each similarity metric does on images whose ranking is known."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from glyphforge.baselines.halftone import engine_mask
from glyphforge.gate.controls import noise_image, shuffled_copy
from glyphforge.gate.metrics import _luma, face_regions
from glyphforge.gate.similarity import HIGHER_IS_BETTER, similarity, target_image
from glyphforge.pipeline import load_canvas
from glyphforge.prep.faces import detect_faces

PHOTO = Path(__file__).resolve().parents[2] / "data" / "eval" / "images" / "frederick_douglass.jpg"


@pytest.fixture(scope="module")
def case():
    rgb = load_canvas(PHOTO, 1400)
    face = detect_faces(rgb)[0]
    target = target_image(_luma(rgb), engine_mask(PHOTO))
    regions = face_regions(face, rgb.shape[1], rgb.shape[0])

    def score(render: np.ndarray) -> dict[str, float]:
        return similarity(target, render, regions, face.box[2])

    return target, score


def _better(metric: str, a: float, b: float) -> bool:
    return a > b if HIGHER_IS_BETTER[metric] else a < b


def test_identical_images_score_perfectly(case):
    target, score = case
    got = score(target.copy())
    assert got["blur_r"] == pytest.approx(1.0)
    assert got["ssim"] == pytest.approx(1.0)
    assert got["edge"] == pytest.approx(1.0)
    assert got["face_mae"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("metric", list(HIGHER_IS_BETTER))
def test_more_blur_scores_worse(case, metric):
    target, score = case
    light = score(cv2.GaussianBlur(target, (0, 0), 8))[metric]
    heavy = score(cv2.GaussianBlur(target, (0, 0), 32))[metric]
    assert _better(metric, score(target)[metric], light)
    assert _better(metric, light, heavy)


@pytest.mark.parametrize("metric", list(HIGHER_IS_BETTER))
def test_photo_beats_shuffled_and_noise(case, metric):
    target, score = case
    assert _better(metric, score(target)[metric], score(shuffled_copy(target))[metric])
    assert _better(metric, score(target)[metric], score(noise_image(target.shape))[metric])


def test_brightness_scaling_is_not_scored(case):
    target, score = case
    dimmed = score(target * 0.4 + 10)
    assert dimmed["face_mae"] == pytest.approx(0.0, abs=0.05)
    assert dimmed["ssim"] == pytest.approx(1.0, abs=0.01)


def test_blank_render_gets_no_credit(case):
    target, score = case
    blank = score(np.zeros_like(target))
    assert blank["blur_r"] == blank["ssim"] == blank["edge"] == 0.0
    assert blank["face_mae"] > 20


def test_shuffled_copy_keeps_the_pixels_and_moves_them(case):
    target, _ = case
    shuffled = shuffled_copy(target)
    assert np.array_equal(np.sort(shuffled, axis=None), np.sort(target, axis=None))
    assert not np.array_equal(shuffled, target)
    assert np.array_equal(shuffled, shuffled_copy(target))
