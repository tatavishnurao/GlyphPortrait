"""Bugs that no other test noticed when the test audit of 2026-12-26 planted them."""

import base64
import io
import json
import re
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fontTools.ttLib import TTFont
from PIL import Image

from glyphforge import app, cli, pipeline
from glyphforge.lanes.trace import Streamline
from glyphforge.prep.faces import detect_faces
from glyphforge.render import InputError, render
from glyphforge.textfit.hero import place_name
from glyphforge.textfit.layout import layout_text
from glyphforge.tone.tone import engine_levels
from glyphforge.words.profile import main_words
from glyphforge.words.profile import build_profile
from scripts import evaluate
from tests.t12_cli import t12_helpers as h

FAST = pipeline.RenderOptions(tone_loops=0)


def engine_input(photo, tmp_path):
    with h.probe(fast=True) as seen:
        render(photo, h.TEXT, tmp_path / f"{photo.stem}.svg", options=FAST)
    return seen.photos[-1].astype(float)


def test_a_photo_larger_than_the_working_size_is_cropped_in_the_same_place(tmp_path):
    photo = h.photo_path(h.PHOTO)
    image = Image.open(photo).convert("RGB")
    double = tmp_path / "double.png"
    image.resize((2 * image.width, 2 * image.height), Image.Resampling.LANCZOS).save(double)
    small, large = engine_input(photo, tmp_path), engine_input(double, tmp_path)
    assert small.shape == large.shape
    (dx, dy), match = cv2.phaseCorrelate(small.mean(axis=2), large.mean(axis=2))
    assert abs(dx) < 3 and abs(dy) < 3 and match > 0.5, (dx, dy, match)


@pytest.mark.parametrize("mode", ["outline", "body"])
def test_choices_that_do_not_go_together_are_one_error_line(mode, tmp_path, capsys):
    words = tmp_path / "w.txt"
    words.write_text("light")
    assert (
        cli.main(["render", str(h.photo_path(h.PHOTO)), "--text", str(words), "--design", "plain", "--mode", mode]) == 2
    )
    err = capsys.readouterr().err
    assert err.startswith("error: ") and err.count("\n") == 1 and "needs the named design" in err
    with pytest.raises(InputError, match="needs the named design"):
        app.generate(str(h.photo_path(h.PHOTO)), "light", mode=mode, design="plain")


def test_the_design_reaches_the_engine_from_both_sides(tmp_path, monkeypatch):
    seen = []

    def fake(*_, options, **__):
        seen.append(options.design)
        return SimpleNamespace(svg_path="s", png_path=None, report={"notes": []})

    monkeypatch.setattr(cli, "render", fake)
    monkeypatch.setattr(app, "render", fake)
    words = tmp_path / "w.txt"
    words.write_text("light")
    assert cli.main(["render", "p.jpg", "--text", str(words), "--design", "plain"]) == 0
    app.generate("p.jpg", "light", design="plain")
    assert seen == ["plain", "plain"]


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    """A plain render, and the guides that its direction field got."""
    guides, build = [], pipeline.build_field

    def spy(*args, **kwargs):
        guides.extend(kwargs["guides"])
        return build(*args, **kwargs)

    pipeline.build_field = spy
    try:
        out = tmp_path_factory.mktemp("plain")
        options = pipeline.RenderOptions(tone_loops=0, design="plain")
        result = pipeline.render_portrait(h.photo_path(h.PHOTO), h.TEXT, out, options)
    finally:
        pipeline.build_field = build
    return SimpleNamespace(result=result, guides=guides, out=out)


def test_eye_guides_lie_on_the_eyes_of_the_analysis_grid(plain):
    rgb = pipeline.load_canvas(h.photo_path(h.PHOTO), 1400)
    x, y, w, height = np.array(detect_faces(rgb)[0].box) * pipeline.ANALYSIS_LONG_EDGE / max(rgb.shape[:2])
    assert len(plain.guides) > 2
    for points, *_ in plain.guides[:-1]:  # the last one is the jaw, which may leave the face box
        cx, cy = np.asarray(points).mean(axis=0)
        assert x < cx < x + w and y < cy < y + height


def test_the_plain_design_fills_the_person_up_to_the_edge(plain):
    mask = np.array(Image.open(plain.out / "mask.png").convert("L")) > 0
    near_text = np.ones(mask.shape, np.uint8)
    for line in plain.result.layouts:
        cv2.polylines(near_text, [np.round(line.points).astype(np.int32)], False, 0)
    distance = cv2.distanceTransform(near_text, cv2.DIST_L2, 5)
    inner = cv2.distanceTransform(np.pad(mask, 1, mode="edge").astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    edge = mask & (inner < 1400 / pipeline.LINES_ON_LONG_EDGE * 2)
    assert (distance[edge] < 10).mean() > 0.75


def test_every_embedded_font_has_a_space(plain):
    svg = plain.result.svg_path.read_text(encoding="utf-8")
    fonts = [TTFont(io.BytesIO(base64.b64decode(d))) for d in re.findall(r"base64,([^)]+)\)", svg)]
    assert fonts and all(32 in font.getBestCmap() for font in fonts)


def test_a_letter_gets_the_colour_of_its_own_place():
    lane = Streamline(np.array([[10.0, 90.0], [200.0, 90.0]]), 6.1)
    lines = layout_text(
        [lane], ["LIGHT"], lambda x, y: 1.0, lambda x, y: 6.1, lambda x, y, f: (int(x), int(y), 0), engine_levels()
    )
    letters = [g for word in lines[0].words for g in word.glyphs]
    assert {g.fill[1] for g in letters} == {90}
    assert [g.fill[0] for g in letters] == sorted({g.fill[0] for g in letters})


@pytest.mark.parametrize("position", ["lower", "chest"])
def test_the_name_is_centred_under_the_face(position):
    band = place_name(["ADA"], np.ones((700, 500), bool), 0.5, (400.0, 200.0, 200.0, 240.0), 1400, position)
    assert abs(band.cx - 500) <= 2


def test_the_first_sentence_of_a_story_counts_more():
    assert main_words(build_profile(story="Harbour life stayed calm. Then a storm met another storm."), 1) == [
        "HARBOUR"
    ]


@pytest.fixture
def scored(tmp_path, monkeypatch):
    """evaluate.py on two fake photos with rendering and scoring stubbed. Returns a function: options -> result file."""
    (tmp_path / "manifest.json").write_text(json.dumps({"images": [{"id": i, "file": f"{i}.jpg"} for i in "ab"]}))
    (tmp_path / "names.json").write_text(json.dumps({"a": "Ada", "b": "Bob"}))

    def draw(image, out_dir, seed):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "portrait.svg").write_text("<svg/>")
        return out_dir / "portrait.svg"

    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    monkeypatch.setitem(evaluate.SETS, "public", tmp_path)
    monkeypatch.setitem(evaluate.ENGINES, "streamlines", draw)
    monkeypatch.setattr(evaluate, "evaluate_svg", lambda *_, **__: {"ocr_word_recovery_z4": 1.0})
    monkeypatch.setattr(evaluate, "scoring_mask", lambda *_: None)
    for name in ("WORDS", "NAME", "WASH", "DESIGN", "MODE", "COLOR", "NAME_POSITION"):
        monkeypatch.setattr(evaluate, name, getattr(evaluate, name))

    def run(*options):
        monkeypatch.setattr(
            sys, "argv", ["evaluate.py", "--engine", "streamlines", "--tag", "t", "--no-report", *options]
        )
        evaluate.main()
        return json.loads((tmp_path / "results" / "streamlines_t.json").read_text())

    (tmp_path / "results").mkdir()
    return run


def test_a_result_file_is_labelled_gated_for_the_full_default_run_only(scored):
    assert scored("--names")["gated"] is True
    others = [["--design", "plain"], ["--start-word", "5"], ["--mode", "body"], ["--color", "photo"], ["--only", "a"]]
    for other in others:
        assert scored("--names", *other)["gated"] is False, other


def test_rescoring_with_another_style_is_refused(scored):
    scored("--names", "--design", "plain")
    with pytest.raises(SystemExit, match="design = 'plain'"):
        scored("--names", "--rescore")
    assert scored("--names", "--rescore", "--design", "plain")["gated"] is False


def test_rescoring_a_file_without_a_recorded_style_is_refused(scored, tmp_path):
    result = scored("--names")
    del result["design"]
    (tmp_path / "results" / "streamlines_t.json").write_text(json.dumps(result))
    with pytest.raises(SystemExit, match="does not record its style"):
        scored("--names", "--rescore")


def test_another_seed_is_not_gated_and_a_start_past_the_list_is_refused(scored):
    assert scored("--names", "--seed", "8")["gated"] is False
    with pytest.raises(SystemExit, match="--start-word"):
        scored("--names", "--start-word", "30")
