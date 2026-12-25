"""The outline stays visible on dark clothing; the chest name position and the ungated label."""

import numpy as np
import pytest

from glyphforge.pipeline import OUTLINE_MIN_TONE, RenderOptions
from glyphforge.textfit.hero import place_name
from glyphforge.tone.tone import engine_levels, level_for
from scripts.evaluate import is_gated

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
    assert is_gated("both", "mono", "lower", 0.0)
    for other in (
        ("outline", "mono", "lower", 0.0),
        ("body", "mono", "lower", 0.0),
        ("both", "photo", "lower", 0.0),
        ("both", "mono", "chest", 0.0),
        ("both", "mono", "lower", 0.3),
    ):
        assert not is_gated(*other)
