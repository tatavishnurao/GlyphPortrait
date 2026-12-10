"""The win rule from data/DECISIONS.md, on hand-made numbers."""

import pytest

from glyphforge.gate.freeze import DECIDING, verdict

# Better values for each deciding metric (face MAE is lower-is-better).
BASE = {
    "target_face_mae": 20.0,
    "target_edge": 0.5,
    "target_blur_r": 0.5,
    "target_ssim": 0.5,
    "ocr_word_recovery_z4": 0.7,
}
GOOD = {
    "target_face_mae": 10.0,
    "target_edge": 0.9,
    "target_blur_r": 0.9,
    "target_ssim": 0.9,
    "ocr_word_recovery_z4": 0.8,
}


def summary(rows, **extra):
    return {"per_image": [{"id": str(i), **row} for i, row in enumerate(rows)], **extra}


def judge(engine_rows, **extra):
    return verdict(summary(engine_rows, **extra), summary([BASE] * len(engine_rows)))


def test_better_everywhere_passes_and_equal_does_not():
    assert judge([GOOD] * 5)["passed"]
    assert not judge([BASE] * 5)["passed"]


@pytest.mark.parametrize("key", DECIDING)
def test_each_deciding_metric_can_fail_the_engine(key):
    assert not judge([{**GOOD, key: BASE[key]}] * 5)["passed"]


def test_a_better_mean_without_a_majority_fails():
    huge = {**GOOD, "target_edge": 5.0}
    slightly_worse = {**GOOD, "target_edge": 0.49}
    result = judge([huge, huge, slightly_worse, slightly_worse])
    assert result["metrics"]["target_edge"]["engine_mean"] > BASE["target_edge"]
    assert result["metrics"]["target_edge"]["wins"] == 2
    assert not result["passed"]


def test_a_majority_without_a_better_mean_fails():
    awful = {**GOOD, "target_face_mae": 200.0}
    result = judge([GOOD, GOOD, awful])
    assert result["metrics"]["target_face_mae"]["wins"] == 2
    assert not result["passed"]


def test_ssim_neither_passes_nor_fails_the_engine():
    assert judge([{**GOOD, "target_ssim": 0.0}] * 3)["passed"]
    assert not judge([{**BASE, "target_ssim": 1.0}] * 3)["passed"]


def test_less_legible_text_fails_even_when_the_pictures_are_better():
    assert not judge([{**GOOD, "ocr_word_recovery_z4": 0.69}] * 3)["passed"]


def test_a_photo_the_engine_cannot_render_fails_the_set():
    assert not judge([GOOD, GOOD, GOOD, {"error": "boom"}])["passed"]


def test_washed_results_are_refused():
    with pytest.raises(ValueError, match="source-derived"):
        judge([GOOD] * 3, source_derived=True, wash=0.3)
