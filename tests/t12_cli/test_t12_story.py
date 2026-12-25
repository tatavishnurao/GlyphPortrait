"""Prose is read as a story: single words in the lanes, never whole sentences drawn as large keywords."""

import cv2
import numpy as np
import pytest

from glyphforge.pipeline import RenderOptions
from glyphforge.prep import segment
from glyphforge.render import render, split_text
from glyphforge.words.profile import build_profile, main_words
from tests.t12_cli import t12_helpers as h

STORY = (
    "Marie Curie studied radiation in a cold shed in Paris. Radiation made her famous, and the radiation harmed her."
)


@pytest.mark.parametrize(
    "text, keywords, story",
    [
        ("hope, light\nkind heart; brave", "hope, light\nkind heart; brave", ""),
        (STORY, "", STORY),
        (f"hope, light\n{STORY}", "hope, light", STORY),
        ("one two three four five", "one two three four five", ""),
        ("one two three four five six", "", "one two three four five six"),
    ],
)
def test_lines_with_long_phrases_are_the_story(text, keywords, story):
    assert split_text(text) == (keywords, story)


def test_main_words_come_from_the_story_when_there_are_no_keywords():
    assert main_words(build_profile(story=STORY), 1) == ["RADIATION"]
    assert main_words(build_profile(keywords="hope, light", story=STORY), 3) == ["HOPE", "LIGHT"]


def test_a_story_is_drawn_word_by_word(tmp_path):
    result = render(h.photo_path(h.PHOTO), STORY, tmp_path / "s.svg", options=RenderOptions(tone_loops=0))
    large = [" ".join(w.text for w in q.words) for q in result.layouts if q.tier == "keyword"]
    assert "RADIATION" in large and all(len(text.split()) == 1 for text in large)
    drawn = {w.text for q in result.layouts for w in q.words}
    assert {"RADIATION", "PARIS", "SHED"} <= drawn and not {"THE", "AND", "HER"} & drawn


@pytest.mark.parametrize("label, value", [(cv2.GC_FGD, 255), (cv2.GC_BGD, 0)])
def test_a_one_sided_person_map_does_not_stop_the_render(label, value):
    rgb = np.random.default_rng(0).integers(0, 255, (120, 100, 3), np.uint8)
    mask = segment._grabcut(rgb, np.full(rgb.shape[:2], label, np.uint8))
    assert (mask == value).all()
