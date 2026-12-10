"""T1: the naive halftone control uses the engine's words and canvas, and no orientation field."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from glyphforge.baselines.halftone import render_halftone
from glyphforge.svg.parse import parse_svg_text
from glyphforge.svg.raster import check_svg

HOLDOUT = Path(__file__).resolve().parents[2] / "data" / "holdout"
PHOTOS = json.loads((HOLDOUT / "manifest.json").read_text(encoding="utf-8"))["images"]
WORDS = "light, shadow, memory, voice, courage"


def _photo(tmp_path: Path, rgb: np.ndarray, name: str = "in.png") -> Path:
    Image.fromarray(rgb.astype(np.uint8), "RGB").save(tmp_path / name)
    return tmp_path / name


def _flat(tmp_path: Path, value: int) -> Path:
    return _photo(tmp_path, np.full((600, 480, 3), value), f"flat{value}.png")


def _words_in(svg: Path) -> list[str]:
    return [word.text for run in parse_svg_text(svg) for word in run.words]


def _brightness(png: Path) -> np.ndarray:
    return np.array(Image.open(png).convert("L"), dtype=np.float64)


def test_empty_word_list_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no words"):
        render_halftone(_flat(tmp_path, 128), " , \n ", tmp_path / "out")


def test_one_word_is_the_only_word_used(tmp_path):
    result = render_halftone(_flat(tmp_path, 200), "hope", tmp_path / "out")
    words = _words_in(result.svg_path)
    assert len(words) > 50
    assert set(words) == {"HOPE"}


def test_all_white_and_all_black_photos_give_valid_svg(tmp_path):
    white = render_halftone(_flat(tmp_path, 255), WORDS, tmp_path / "white")
    black = render_halftone(_flat(tmp_path, 0), WORDS, tmp_path / "black")
    for result in (white, black):
        check_svg(result.svg_path.read_text(encoding="utf-8"))
        assert _words_in(result.svg_path)
    assert _brightness(white.png_path).mean() > 3 * _brightness(black.png_path).mean()


def test_ink_follows_the_photo_brightness(tmp_path):
    ramp = np.repeat(np.tile(np.linspace(0, 255, 600), (480, 1))[:, :, None], 3, axis=2)
    ink = _brightness(render_halftone(_photo(tmp_path, ramp), WORDS, tmp_path / "out").png_path)
    thirds = [ink[:, 0:200].mean(), ink[:, 200:400].mean(), ink[:, 400:600].mean()]
    assert thirds[0] < thirds[1] < thirds[2]


def test_rows_are_straight_and_horizontal(tmp_path):
    result = render_halftone(_flat(tmp_path, 180), WORDS, tmp_path / "out")
    runs = parse_svg_text(result.svg_path)
    assert len(runs) > 20
    for line in result.lines:
        assert len(line.points) == 2
        assert line.points[0][1] == line.points[1][1]


def test_canvas_matches_the_engine_canvas(tmp_path):
    big = _photo(tmp_path, np.full((1000, 2000, 3), 128))
    result = render_halftone(big, WORDS, tmp_path / "out")
    assert Image.open(result.png_path).size == (1400, 700)
    assert 'viewBox="0 0 1400 700"' in result.svg_path.read_text(encoding="utf-8")


def test_same_inputs_give_the_same_bytes(tmp_path):
    photo = HOLDOUT / PHOTOS[0]["file"]
    a = render_halftone(photo, WORDS, tmp_path / "a")
    b = render_halftone(photo, WORDS, tmp_path / "b")
    assert a.svg_path.read_bytes() == b.svg_path.read_bytes()
    assert a.png_path.read_bytes() == b.png_path.read_bytes()


@pytest.mark.parametrize("entry", PHOTOS, ids=lambda e: e["id"])
def test_every_holdout_photo_gives_a_valid_svg(entry, tmp_path):
    result = render_halftone(HOLDOUT / entry["file"], WORDS, tmp_path)
    check_svg(result.svg_path.read_text(encoding="utf-8"))
    words = _words_in(result.svg_path)
    assert len(words) > 200
    assert set(words) <= {"LIGHT", "SHADOW", "MEMORY", "VOICE", "COURAGE"}
