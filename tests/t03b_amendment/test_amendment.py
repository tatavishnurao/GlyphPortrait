"""The 1x amendment in data/DECISIONS.md: name and top 3 keywords read at 1x on most eval photos."""

import json
from pathlib import Path

import pytest

from glyphforge.gate.amendment import required_words, set_verdict, words_read_at_1x
from glyphforge.svg.fonts import BUNDLED_FAMILY

ROOT = Path(__file__).resolve().parents[2]


def svg(tmp_path, words, size):
    text = " ".join(words * 3)
    path = tmp_path / f"{size}.svg"
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="400">'
        f'<defs><path id="p" d="M10 100L890 100"/><path id="q" d="M10 250L890 250"/></defs>'
        f'<rect width="900" height="400" fill="#000"/>'
        f'<g font-family="{BUNDLED_FAMILY}" font-weight="600" font-size="{size}" fill="#fff" dominant-baseline="central">'
        f'<text><textPath href="#p">{text}</textPath></text><text><textPath href="#q">{text}</textPath></text></g></svg>',
        encoding="utf-8",
    )
    return path


def test_large_words_are_read_and_lane_sized_words_are_not(tmp_path):
    words = ["LINCOLN", "PORTRAIT", "SHADOW"]
    assert words_read_at_1x(svg(tmp_path, words, 20), words) == set(words)
    assert words_read_at_1x(svg(tmp_path, words, 6), words) == set()


def test_required_words_are_the_name_and_three_keywords():
    assert required_words("Abraham Lincoln", "portrait, light, shadow, memory") == [
        "abraham",
        "lincoln",
        "portrait",
        "light",
        "shadow",
    ]
    assert required_words("Light", "portrait, light, shadow, memory") == ["light", "portrait", "shadow", "memory"]


def test_every_eval_photo_has_a_name():
    names = json.loads((ROOT / "data" / "eval" / "names.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "data" / "eval" / "manifest.json").read_text(encoding="utf-8"))
    # names.json is part of the freeze, so it keeps the names of photos removed after it.
    assert set(names) == {e["id"] for e in manifest["images"] + manifest["removed_images"]}
    assert all(name.strip() for name in names.values())


@pytest.mark.parametrize("readable, passed", [(8, True), (7, False)])
def test_majority_is_more_than_half(readable, passed):
    ids = [str(i) for i in range(15)]
    assert set_verdict({i: int(i) < readable for i in ids}, ids)["passed"] is passed


def test_a_photo_without_a_result_is_not_readable():
    ids = ["a", "b", "c", "d"]
    assert set_verdict({"a": True, "b": True}, ids) == {"readable": 2, "photos": 4, "passed": False}
