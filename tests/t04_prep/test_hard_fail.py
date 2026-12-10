"""Each hard-fail case stops with its own message (T4)."""

import numpy as np
import pytest

from glyphforge.pipeline import RenderOptions, render_portrait
from glyphforge.prep.checks import PrepError, check_photo
from glyphforge.prep.faces import Face

W, H = 800, 1000


def face(x, y, size):
    cx, cy = x + size / 2, y + size / 2
    pt = (cx, cy)
    return Face((x, y, size, size), pt, pt, pt, pt, pt, 0.9, np.zeros(15, np.float32))


def photo(value=None):
    if value is not None:
        return np.full((H, W, 3), value, np.uint8)
    ramp = np.linspace(20, 230, W, dtype=np.float64)
    return np.repeat(np.repeat(ramp[None, :, None], H, 0), 3, 2).astype(np.uint8)


GOOD = face(300, 250, 200)


def test_a_normal_photo_passes():
    check_photo(photo(), [GOOD])


@pytest.mark.parametrize(
    "faces, message",
    [
        ([], "no face found"),
        ([GOOD, face(550, 300, 150)], "two people"),
        ([face(650, 200, 220)], "head cut off"),  # runs past the right edge
        ([face(300, -60, 200)], "head cut off"),  # runs past the top
        ([face(380, 400, 40)], "subject too small"),
    ],
    ids=["no face", "two people", "cut at side", "cut at top", "tiny subject"],
)
def test_each_case_has_its_own_message(faces, message):
    with pytest.raises(PrepError, match=message):
        check_photo(photo(), faces)


def test_flat_gray_photo():
    with pytest.raises(PrepError, match="flat photo"):
        check_photo(photo(128), [GOOD])


def test_a_small_face_in_the_background_is_not_a_second_person():
    check_photo(photo(), [GOOD, face(50, 50, 60)])


def test_the_engine_stops_before_segmenting(tmp_path, monkeypatch):
    from PIL import Image

    import glyphforge.pipeline as pipeline

    path = tmp_path / "gray.png"
    Image.fromarray(photo(128)).save(path)
    monkeypatch.setattr(pipeline, "subject_mask", lambda *a: pytest.fail("segmentation ran on a refused photo"))
    with pytest.raises(PrepError, match="flat photo"):
        render_portrait(path, "hope", tmp_path / "out", RenderOptions(write_png=False))
    assert not (tmp_path / "out").exists()
