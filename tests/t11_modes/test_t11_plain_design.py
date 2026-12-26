"""The plain design: small words only, as the engine drew them before the large name, keywords and outline band."""

import pytest

from glyphforge.pipeline import RenderOptions, render_portrait
from scripts.evaluate import check_fill, is_gated
from tests.t12_cli import t12_helpers as h

WORDS = "portrait, light, shadow, memory, voice, courage"


@pytest.fixture(scope="module")
def renders(tmp_path_factory):
    out = tmp_path_factory.mktemp("plain")
    return {
        design: render_portrait(
            h.photo_path(h.PHOTO), WORDS, out / design, RenderOptions(name="Ada Lovelace", design=design, tone_loops=0)
        )
        for design in ("named", "plain")
    }


def test_plain_has_small_text_only(renders):
    tiers = {design: {q.tier for q in result.layouts} for design, result in renders.items()}
    assert tiers == {"named": {"body", "keyword", "name"}, "plain": {"body"}}
    assert {q.region for q in renders["plain"].layouts} == {"body"}


def test_the_name_is_still_among_the_words(renders):
    drawn = {word.text for q in renders["plain"].layouts for word in q.words}
    assert {"ADA", "LOVELACE", "PORTRAIT"} <= drawn


def test_the_report_says_why_there_is_no_name(renders):
    report = renders["plain"].report
    assert report["design"] == "plain" and report["tiers"]["name"]["reason"] == "the plain design has no large name"


@pytest.mark.parametrize("mode", ["outline", "body"])
def test_plain_has_no_outline_band_to_select(mode):
    with pytest.raises(ValueError, match="needs the named design"):
        RenderOptions(design="plain", mode=mode)


def test_plain_is_not_gated_and_not_for_the_controls():
    assert is_gated("streamlines", True, "both", "mono", "lower", 0.0)
    assert not is_gated("streamlines", True, "both", "mono", "lower", 0.0, design="plain")
    with pytest.raises(SystemExit):
        check_fill("masked-halftone", "both", "mono", "lower", "plain")
