"""Defects found in review: file names, small canvases, odd photos, lost words, and the notes about them."""

import os
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import t12_helpers as h
from PIL import Image

from glyphforge import render
from glyphforge.canvas.fit import CanvasError
from glyphforge.prep.checks import PrepError, check_photo
from glyphforge.prep.faces import detect_faces
from glyphforge.tone.budget import linear_target


class Stop(Exception):
    """The render got as far as the engine."""


@pytest.fixture
def engine_input(monkeypatch, tmp_path):
    """engine_input(photo) -> (cropped photo, mask) that would reach the engine; the engine itself does not run."""
    seen = {}

    def engine(photo, text, out, options):
        seen["photo"] = np.array(Image.open(photo))
        seen["mask"] = np.array(Image.open(options.mask_path)) > 127
        raise Stop

    monkeypatch.setattr(render, "render_portrait", engine)

    def run(photo, text="word", **more):
        with pytest.raises(Stop):
            render.render(photo, text, tmp_path / "out.svg", **more)
        return seen["photo"], seen["mask"]

    return run


def one_error(run, *words: str) -> str:
    assert run.code == 2 and "Traceback" not in run.stderr
    assert run.stderr.startswith("error: ") and run.stderr.count("\n") == 1, run.stderr
    for word in words:
        assert word in run.stderr, run.stderr
    return run.stderr


# --- output names ---


@pytest.fixture
def png_photo(tmp_path, monkeypatch):
    """A PNG photo in the current folder, where the default output goes."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "me.png"
    Image.open(h.photo_path(h.PHOTO)).save(path)
    return path


def test_a_png_photo_works_with_the_default_name(png_photo, text_file, run_cli, tmp_path):
    before = png_photo.read_bytes()
    run = run_cli("render", "me.png", "--text", text_file, "--canvas", "400x500")
    assert run.code == 0, run.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["me-portrait.svg", "me.png"]
    run = run_cli("render", "me.png", "--text", text_file, "--canvas", "400x500", "--png")
    assert run.code == 0, run.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["me-portrait.png", "me-portrait.svg", "me.png"]
    assert png_photo.read_bytes() == before


def test_the_png_never_replaces_the_photo(png_photo, text_file, run_cli, tmp_path):
    before = png_photo.read_bytes()
    argv = ["render", "me.png", "--text", text_file, "--canvas", "400x500", "-o", tmp_path / "me.svg"]
    one_error(run_cli(*argv, "--png"), "replace your photo", "me.png")
    assert png_photo.read_bytes() == before and not (tmp_path / "me.svg").exists()
    run = run_cli(*argv)  # no PNG is written, so the name is fine
    assert run.code == 0, run.stderr
    assert png_photo.read_bytes() == before and (tmp_path / "me.svg").exists()


# --- canvas ---


@pytest.mark.parametrize("canvas", ["5x4", "8x10", "399x500", "500x399"])
def test_a_canvas_in_inches_is_refused(canvas, tmp_path):
    with pytest.raises(CanvasError, match="in pixels") as error:
        render.render(h.photo_path(h.PHOTO), "word", tmp_path / "out.svg", canvas=canvas)
    assert all(name in str(error.value) for name in h.presets())


@pytest.mark.parametrize("canvas", ["400x4000", "  4x5 ", " 400x400 "])
def test_canvases_at_the_limits_and_with_spaces(canvas, engine_input):
    photo, _ = engine_input(h.photo_path(h.PHOTO), canvas=canvas)
    assert max(photo.shape[:2]) == 1400


def test_a_canvas_over_the_shape_limit_is_refused(tmp_path):
    with pytest.raises(CanvasError, match="too narrow"):
        render.render(h.photo_path(h.PHOTO), "word", tmp_path / "out.svg", canvas="400x4001")


def test_the_help_says_pixels(capsys):
    from glyphforge.cli import main

    with pytest.raises(SystemExit):
        main(["render", "--help"])
    assert "WIDTHxHEIGHT in pixels" in " ".join(capsys.readouterr().out.split())


# --- photos ---


def test_a_16_bit_grey_photo_equals_its_8_bit_version(engine_input, tmp_path):
    grey = np.array(Image.open(h.photo_path(h.PHOTO)).convert("L"))
    Image.fromarray(grey).save(tmp_path / "8.png")
    Image.fromarray(grey.astype(np.uint16) * 257).save(tmp_path / "16.png")
    assert Image.open(tmp_path / "16.png").mode.startswith("I")
    eight, _ = engine_input(tmp_path / "8.png")
    sixteen, _ = engine_input(tmp_path / "16.png")
    assert np.array_equal(eight, sixteen)


def test_a_photo_stored_sideways_is_turned_upright(engine_input, tmp_path):
    upright = Image.open(h.photo_path(h.PHOTO)).convert("RGB")
    exif = Image.Exif()
    exif[274] = 6  # "turn a quarter clockwise to view"
    upright.transpose(Image.Transpose.ROTATE_90).save(tmp_path / "sideways.png", exif=exif)
    upright.save(tmp_path / "upright.png")
    turned, mask = engine_input(tmp_path / "sideways.png")
    expected, expected_mask = engine_input(tmp_path / "upright.png")
    assert np.array_equal(turned, expected) and np.array_equal(mask, expected_mask)


@pytest.mark.parametrize("size", [(1, 5000), (5000, 1), (1, 1), (3, 3)])
def test_tiny_and_thin_photos_are_one_error(size, run_cli, text_file, tmp_path):
    Image.effect_noise(size, 80).save(tmp_path / "thin.png")
    one_error(run_cli("render", tmp_path / "thin.png", "--text", text_file, "-o", tmp_path / "out.svg"))


def test_names_too_long_for_the_file_system(run_cli, text_file, tmp_path):
    long = "a" * 300
    one_error(run_cli("render", tmp_path / f"{long}.jpg", "--text", text_file, "-o", tmp_path / "out.svg"), "photo")
    out = tmp_path / f"{long}.svg"
    one_error(run_cli("render", h.photo_path(h.PHOTO), "--text", text_file, "-o", out), "cannot write the output")
    assert not list(tmp_path.iterdir())


def test_the_longest_allowed_output_name_works(run_cli, text_file, tmp_path):
    out = tmp_path / f"{'a' * 251}.svg"
    run = run_cli("render", h.photo_path(h.PHOTO), "--text", text_file, "--canvas", "400x500", "-o", out)
    assert run.code == 0 and [p.name for p in tmp_path.iterdir()] == [out.name], run.stderr


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="folder permissions do not bind here")
def test_a_photo_in_a_locked_folder(run_cli, text_file, tmp_path):
    folder = tmp_path / "locked"
    folder.mkdir()
    Image.open(h.photo_path(h.PHOTO)).save(folder / "me.jpg")
    folder.chmod(0)
    try:
        run = run_cli("render", folder / "me.jpg", "--text", text_file, "-o", tmp_path / "out.svg")
    finally:
        folder.chmod(0o700)
    one_error(run, "cannot open the photo", "Permission denied")


def test_a_failed_check_after_the_crop_keeps_its_own_message(monkeypatch, tmp_path):
    def engine(*_):
        raise PrepError("two people: found 2 faces.")

    monkeypatch.setattr(render, "render_portrait", engine)
    with pytest.raises(PrepError) as error:
        render.render(h.photo_path(h.PHOTO), "word", tmp_path / "out.svg", canvas="1x1")
    assert str(error.value) == "after cropping to canvas 1x1: two people: found 2 faces."


def test_hiding_a_false_face_leaves_the_person_and_their_edge_alone(engine_input, monkeypatch):
    """At 4x5 the helmet in this photo passes for a face. It is hidden; the engine's tone target must not move."""
    photo = h.photo_path("mae_jemison")
    hidden, mask = engine_input(photo)
    monkeypatch.setattr(render, "_hide_false_faces", lambda photo, mask, face: photo)
    plain, _ = engine_input(photo)
    assert len(detect_faces(plain)) == 2 and len(detect_faces(hidden)) == 1
    check_photo(hidden, detect_faces(hidden))

    changed = (hidden != plain).any(axis=2)
    distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    assert changed.any() and distance[changed].min() > 25

    def target(rgb):  # as the engine makes it
        size = round(rgb.shape[1] / 2), round(rgb.shape[0] / 2)
        luma = cv2.cvtColor(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        small = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        return linear_target(luma, small)

    assert np.array_equal(target(hidden), target(plain))


# --- notes ---


def notes(run) -> list[str]:
    assert run.code == 0, run.stderr
    return run.stderr.strip().splitlines()


def test_words_the_font_cannot_draw_are_counted(run_cli, tmp_path):
    text = tmp_path / "words.txt"
    text.write_text("light, 你好, “quoted” — café, Жук, 😀, light, 你好, caЖt", encoding="utf-8")
    argv = ["render", h.photo_path(h.PHOTO), "--text", text, "--canvas", "400x500", "-o", tmp_path / "out.svg"]
    (line,) = notes(run_cli(*argv))
    assert line.startswith("note: ") and re.search(r"\b4 \(你好, Жук, 😀 and 1 more\)", line), line


def test_a_name_that_is_not_drawn_is_reported(run_cli, text_file, tmp_path):
    argv = ["render", h.photo_path(h.PHOTO), "--text", text_file, "--canvas", "400x500", "-o", tmp_path / "out.svg"]
    (line,) = notes(run_cli(*argv, "--name", "Wolfeschlegelsteinhausenbergerdorff " * 8))
    assert line.startswith("note: the name was not drawn: ") and "no room" in line
    assert run_cli(*argv, "--name", "Ada").stderr == ""


@pytest.mark.parametrize("missing", [True, False])
def test_the_note_says_why_the_person_model_was_not_used(missing, run_cli, text_file, tmp_path, monkeypatch):
    from glyphforge.prep import segment

    def model(rgb, allow_download):  # not there, or it calls nearly everything a person and the mask gate refuses that
        prob = np.ones(rgb.shape[:2], np.float32)
        prob[: rgb.shape[0] // 20] = 0
        return None if missing else prob

    monkeypatch.setattr(segment, "_pphumanseg_prob", model)
    argv = ["render", h.photo_path(h.PHOTO), "--text", text_file, "--canvas", "400x500", "-o", tmp_path / "out.svg"]
    (line,) = notes(run_cli(*argv))
    assert ("missing (run: glyph setup)" in line) == missing
    assert ("failed on this photo" in line) == (not missing)


# --- web page ---


def test_a_failed_page_render_leaves_no_folder(monkeypatch, tmp_path):
    from glyphforge.app import generate

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with pytest.raises(render.InputError):
        generate(str(h.photo_path(h.PHOTO)), "  ")
    assert not list(Path(tmp_path).iterdir())
