"""Glyph fit along one lane: reading direction, lanes too short for text, words too long for the lane."""

import numpy as np
import pytest

from glyphforge.lanes.trace import Streamline
from glyphforge.svg.parse import parse_svg_text
from glyphforge.svg.write import write_svg
from glyphforge.textfit.layout import LineLayout, layout_text
from glyphforge.tone.tone import engine_levels

LEVELS = engine_levels()
WORDS = ["LIGHT", "SHADOW", "HOPE", "MEMORY"]
LONG = "INCOMPREHENSIBILITIES"  # about 100 px at 12 px type


def straight(x0, x1, y=50.0, n=40):
    return np.column_stack([np.linspace(x0, x1, n), np.full(n, y)])


def arch(x0, x1, n=80):
    x = np.linspace(x0, x1, n)
    return np.column_stack([x, 90 - 60 * np.sin(np.pi * (x - 10) / 580)])


def place(*lanes, words=WORDS, tone_at=lambda x, y: 0.6):
    lines = [Streamline(points=np.asarray(p, float), separation=12.0) for p in lanes]
    return layout_text(lines, words, tone_at, lambda x, y: 12.0, lambda x, y, f: (255, 255, 255), LEVELS)


def described(layout):
    return [(w.text, round(w.offset, 3), round(w.length, 3), [g.level for g in w.glyphs]) for w in layout.words]


@pytest.mark.parametrize("shape", [straight, arch])
def test_right_to_left_lane_is_flipped_upright(shape):
    (flipped,) = place(shape(590, 10))
    np.testing.assert_allclose(flipped.points, shape(590, 10)[::-1])
    (reference,) = place(shape(10, 590))
    assert described(flipped) == described(reference)


def test_left_to_right_lane_is_not_flipped():
    (layout,) = place(arch(10, 590))
    np.testing.assert_allclose(layout.points, arch(10, 590))


def test_flipped_lane_takes_its_tone_from_where_each_glyph_lands():
    (layout,) = place(straight(590, 10), tone_at=lambda x, y: x / 600)
    assert layout.words[0].glyphs[0].level == 0
    assert layout.words[-1].glyphs[-1].level >= 6


def test_words_of_a_flipped_lane_read_left_to_right_in_the_svg(tmp_path):
    svg = write_svg(place(arch(590, 10)), LEVELS, (600, 120), tmp_path / "flip.svg", embed_fonts=False)
    (run,) = parse_svg_text(svg)
    starts = [float(np.interp(w.s0, run.arc, run.points[:, 0])) for w in run.words]
    assert [w.text for w in run.words[:4]] == WORDS
    assert starts[0] < 20
    assert starts == sorted(starts)
    assert (np.diff(run.points[:, 0]) > 0).all()


@pytest.mark.parametrize("length", [0.0, 1.0, 8.0])
@pytest.mark.parametrize("direction", [1, -1])
def test_a_lane_too_short_for_any_word_is_left_out(length, direction):
    short = straight(100, 100 + direction * length, n=2)
    assert place(short) == []
    layouts = place(short, straight(10, 300, y=80))
    assert [layout.line_id for layout in layouts] == [1]
    assert layouts[0].words[0].text == "LIGHT"  # the short lane used up no words


def test_a_word_longer_than_the_lane_is_skipped_and_the_others_are_placed():
    (layout,) = place(straight(10, 90), words=[LONG, "HOPE", "GRACE"])
    assert [w.text for w in layout.words[:2]] == ["HOPE", "GRACE"]
    for word in layout.words:
        assert "".join(g.char for g in word.glyphs) == word.text
        assert word.offset + word.length <= 80
    # The same word is used where it does fit.
    (wide,) = place(straight(10, 590), words=[LONG, "HOPE", "GRACE"])
    assert wide.words[0].text == LONG


def test_a_short_word_far_down_the_list_is_still_found():
    (layout,) = place(straight(10, 60), words=[LONG + "ABCDEFGHIJ"[i] for i in range(10)] + ["HOPE"])
    assert {w.text for w in layout.words} == {"HOPE"}


def test_no_word_fits_no_layout():
    assert place(straight(10, 60), words=[LONG]) == []


def test_layouts_are_body_tier_unless_told_otherwise():
    assert LineLayout(line_id=0, points=straight(0, 10)).tier == "body"
    assert {layout.tier for layout in place(straight(10, 300), straight(10, 300, y=80))} == {"body"}
