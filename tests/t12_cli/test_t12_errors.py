"""User errors: exit code 2, one ``error:`` line, no traceback, nothing written."""

import subprocess
import sys

import numpy as np
import pytest
import t12_helpers as h
from PIL import Image

GOOD = object()


@pytest.fixture
def fails(run_cli, text_file, tmp_path):
    """Run the CLI with one bad input, check the failure contract, return the error line."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    def check(photo=GOOD, text=GOOD, *more) -> str:
        photo = h.photo_path(h.PHOTO) if photo is GOOD else photo
        text = text_file if text is GOOD else text
        kept = out_dir / "kept.svg"
        kept.write_text("an earlier portrait", encoding="utf-8")
        for output in (out_dir / "new.svg", kept):
            run = run_cli("render", photo, "--text", text, "--png", *more, "-o", output)
            assert run.code == 2
            assert "Traceback" not in run.stderr
            lines = run.stderr.strip().splitlines()
            assert len(lines) == 1 and lines[0].startswith("error: ") and len(lines[0]) > len("error: "), run.stderr
            assert [p.name for p in out_dir.iterdir()] == ["kept.svg"], "a failed run left files behind"
            assert kept.read_text(encoding="utf-8") == "an earlier portrait"
            assert not run.network
        return lines[0]

    return check


@pytest.fixture
def photo_file(tmp_path):
    def save(array) -> object:
        path = tmp_path / "made.png"
        Image.fromarray(np.uint8(array)).save(path)
        return path

    return save


def test_missing_photo(fails, tmp_path):
    assert "nobody.jpg" in fails(photo=tmp_path / "nobody.jpg")


def test_missing_text_file(fails, tmp_path):
    assert "no_story.txt" in fails(text=tmp_path / "no_story.txt")


def test_folders_instead_of_files(fails, tmp_path):
    fails(photo=tmp_path)
    fails(text=tmp_path)


@pytest.mark.parametrize("content", [b"", b"not an image at all"], ids=["empty", "text"])
def test_unreadable_image(fails, tmp_path, content):
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(content)
    assert "broken.jpg" in fails(broken)


def test_truncated_image(fails, tmp_path):
    cut = tmp_path / "cut.jpg"
    cut.write_bytes(h.photo_path(h.PHOTO).read_bytes()[:20_000])
    assert "cut.jpg" in fails(cut)


@pytest.mark.parametrize("canvas", ["5x4x3", "poster", "A3", "4:5", ""])
def test_unknown_canvas_lists_the_presets(fails, canvas):
    line = fails(GOOD, GOOD, "--canvas", canvas)
    missing = [name for name in h.presets() if name not in line.replace(",", " ").split()]
    assert not missing, line


@pytest.mark.parametrize("canvas", ["0x100", "100x0", "99999x99999", "5000x3", "3x5000"])
def test_impossible_canvas(fails, canvas):
    fails(GOOD, GOOD, "--canvas", canvas)


@pytest.mark.parametrize(
    "content", ["", "   ", " \n\t\r\n \u00a0 ", ", ; ,\n"], ids=["empty", "spaces", "blank", "commas"]
)
def test_empty_text(fails, tmp_path, content):
    empty = tmp_path / "empty.txt"
    empty.write_text(content, encoding="utf-8")
    fails(text=empty)


def test_text_that_is_not_utf8(fails, tmp_path):
    binary = tmp_path / "binary.txt"
    binary.write_bytes(b"\xff\xfe\x00\xd8 caf\xe9")
    fails(text=binary)


def test_two_people(fails, photo_file):
    left, right = (Image.open(h.photo_path(p)).convert("RGB").resize((560, 700)) for p in (h.PHOTO, h.SECOND_PERSON))
    assert "two people" in fails(photo_file(np.hstack([left, right])))


def test_no_person_flat_photo_and_small_person(fails, photo_file):
    ramp = np.linspace(0, 255, 800, dtype=np.uint8)
    assert "face" in fails(photo_file(np.repeat(np.tile(ramp, (1000, 1))[..., None], 3, axis=2)))
    assert "flat" in fails(photo_file(np.full((1000, 800, 3), 128)))
    person = np.array(Image.open(h.photo_path(h.PHOTO)).convert("RGB").resize((320, 400)))
    scene = np.full((1000, 1000, 3), 90, np.uint8)
    scene[600:, 340:660] = person
    fails(photo_file(scene))


def test_no_good_mask(fails, monkeypatch):
    """The mask gate's own error, whichever module asks for the mask."""
    from glyphforge.prep import segment

    monkeypatch.setattr(segment, "_grabcut", lambda rgb, *_: np.full(rgb.shape[:2], 255, np.uint8))
    assert "mask" in fails().lower()


def test_an_output_that_cannot_be_written_leaves_nothing(run_cli, text_file, tmp_path):
    """The PNG's name is taken by a folder: the SVG must not appear, or replace an older one, on its own."""
    (tmp_path / "out.png").mkdir()
    svg = tmp_path / "out.svg"
    svg.write_text("an earlier portrait", encoding="utf-8")
    photo = h.photo_path(h.PHOTO)
    run = run_cli("render", photo, "--text", text_file, "--canvas", "400x500", "--png", "-o", svg)
    assert run.code == 2 and run.stderr.startswith("error: "), run.stderr
    kept = svg.read_text(encoding="utf-8") == "an earlier portrait"
    assert kept, "the failed run replaced the older SVG"


def test_the_real_command_shows_no_traceback(tmp_path, text_file):
    out = tmp_path / "out.svg"
    command = [sys.executable, "-m", "glyphforge.cli", "render", str(tmp_path / "nobody.jpg"), "--text", str(text_file)]
    done = subprocess.run([*command, "-o", str(out)], capture_output=True, text=True, cwd=h.ROOT, timeout=60)
    assert done.returncode == 2
    assert done.stderr.startswith("error: ") and len(done.stderr.strip().splitlines()) == 1
    assert not out.exists()


def test_a_bug_is_not_reported_as_a_user_error(run_cli, text_file, tmp_path, monkeypatch):
    """Only known user errors become one line; a fault in the code must stay loud."""
    from glyphforge import pipeline

    def broken(*_, **__):
        raise KeyError("a bug")

    monkeypatch.setattr(pipeline, "tone_map", broken)
    with pytest.raises(KeyError):
        run_cli("render", h.photo_path(h.PHOTO), "--text", text_file, "-o", tmp_path / "out.svg")
    assert not (tmp_path / "out.svg").exists()
