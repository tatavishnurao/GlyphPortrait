"""The outline stays visible on dark clothing; the chest name position and the ungated label."""

import cv2
import numpy as np
import pytest

from glyphforge import pipeline
from glyphforge.pipeline import OUTLINE_MIN_TONE, RenderOptions
from glyphforge.textfit.hero import place_name
from glyphforge.tone.budget import fit_tone
from glyphforge.tone.tone import engine_levels, level_for
from scripts.evaluate import is_gated, photo_name, start_at

PHOTO = "plain"
FACE = (400.0, 200.0, 200.0, 240.0)


def lane_levels(result, region):
    return [
        g.level
        for q in result.layouts
        if q.tier == "body" and q.region == region
        for word in q.words
        for g in word.glyphs
    ]


@pytest.mark.parametrize("mode", ["outline", "both"])
def test_outline_text_is_never_darker_than_the_floor(render, mode):
    floor = level_for(OUTLINE_MIN_TONE)
    assert engine_levels()[floor].fill >= 0.35
    levels = lane_levels(render(PHOTO, mode, "mono"), "outline")
    assert min(levels) == floor


def test_the_floor_applies_to_the_outline_only(render):
    assert min(lane_levels(render(PHOTO, "both", "mono"), "body")) == 0


def test_chest_position_puts_the_name_in_the_shoulders_and_the_default_does_not():
    mask = np.zeros((700, 500), bool)
    mask[50:, 25:475] = True
    default = place_name(["MAE", "JEMISON"], mask, 0.5, FACE, 1400)
    chest = place_name(["MAE", "JEMISON"], mask, 0.5, FACE, 1400, position="chest")
    assert default.cy - default.size / 2 >= 200 + 2.3 * 240
    assert 440 <= chest.cy - chest.size / 2 and chest.cy < 200 + 2.3 * 240
    assert chest.size == default.size


def test_unknown_name_position_is_refused():
    with pytest.raises(ValueError, match="lower, chest"):
        RenderOptions(name_position="hat")


def test_only_the_default_render_is_labelled_gated():
    default = ("streamlines", True, "both", "mono", "lower", 0.0)
    assert is_gated(*default)
    for place, other in enumerate(("masked-halftone", False, "outline", "photo", "chest", 0.3)):
        assert not is_gated(*default[:place], other, *default[place + 1 :])
    assert not is_gated("streamlines", True, "body", "mono", "lower", 0.0)


def test_a_photo_without_a_name_gets_none():
    assert photo_name({"a": "Mae Jemison", "b": None}, "a") == "Mae Jemison"
    assert photo_name({"a": "Mae Jemison", "b": None}, "b") == photo_name({}, "a") == ""


def test_the_pipeline_uses_the_name_position(render):
    lower, chest = (
        next(q for q in render(PHOTO, "both", "mono", name="MAE JEMISON", **extra).layouts if q.tier == "name")
        for extra in ({}, {"name_position": "chest"})
    )
    assert chest.points[:, 1].mean() < lower.points[:, 1].mean()


def test_the_tone_target_is_raised_in_the_outline_only(fresh_render, monkeypatch):
    seen = {}

    def keep_target(layout, render, target, *args, **options):
        seen["target"] = target
        return fit_tone(layout, render, target, *args, **options)

    monkeypatch.setattr(pipeline, "fit_tone", keep_target)
    mask = fresh_render(PHOTO, "both", "mono").mask > 0
    target = seen["target"]
    inside = cv2.resize(mask.astype(np.uint8), target.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    raised = target >= OUTLINE_MIN_TONE - 1e-6
    distance = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
    assert raised[inside & (distance <= 2)].mean() > 0.9  # not 1: no outline runs along the photo's edge
    assert target[inside & (distance > 40)].min() < 0.05


def test_the_word_list_can_start_elsewhere():
    assert start_at("a, b, c, d", 0) == "a, b, c, d"
    assert start_at("a, b, c, d", 3) == "d, a, b, c"
    assert not is_gated("streamlines", True, "both", "mono", "lower", 0.0, start_word=5)
