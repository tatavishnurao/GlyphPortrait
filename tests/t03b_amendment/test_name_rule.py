"""The second amendment: the whole name on one lane, on the subject, below the face, on screen, read at 1x."""

import numpy as np
import pytest

from glyphforge.gate.amendment import name_read_at_1x
from glyphforge.svg.fonts import BUNDLED_FAMILY

W, H = 600, 500
FACE = (250.0, 60.0, 100.0, 120.0)  # x, y, w, h: ends at y = 180
NAME = "Abraham Lincoln"
MASK = np.zeros((H, W), bool)
MASK[40:, 100:500] = True


def read(tmp_path, lanes, size=28, mask=MASK, face=FACE):
    """``lanes``: (text, x, y) straight lanes."""
    defs = "".join(f'<path id="p{i}" d="M{x} {y}L{W + 200} {y}"/>' for i, (_, x, y) in enumerate(lanes))
    body = "".join(f'<text><textPath href="#p{i}">{t}</textPath></text>' for i, (t, _, _) in enumerate(lanes))
    path = tmp_path / "name.svg"
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><defs>{defs}</defs>'
        f'<rect width="{W}" height="{H}" fill="#000"/><g font-family="{BUNDLED_FAMILY}" font-weight="700" '
        f'font-size="{size}" fill="#fff" dominant-baseline="central">{body}</g></svg>',
        encoding="utf-8",
    )
    return name_read_at_1x(path, NAME, face, mask)


def test_a_name_across_the_chest_is_read(tmp_path):
    assert read(tmp_path, [("LIGHT ABRAHAM LINCOLN HOPE", 150, 300)])


@pytest.mark.parametrize(
    "lanes",
    [
        pytest.param([("ABRAHAM", 200, 300), ("LINCOLN", 200, 340)], id="split over two lanes"),
        pytest.param([("LINCOLN ABRAHAM", 200, 300)], id="wrong order"),
        pytest.param([("ABRAHAM HOPE LINCOLN", 150, 300)], id="another word between"),
        pytest.param([("ABRAHAM", 200, 300)], id="part of the name"),
        pytest.param([("ABRAHAM LINCOLN", 200, 120)], id="over the face"),
        pytest.param([("ABRAHAM LINCOLN", 200, 190)], id="top edge still in the face box"),
        pytest.param([("ABRAHAM LINCOLN", 40, 300)], id="starts off the subject"),
        pytest.param([("ABRAHAM LINCOLN", 200, H - 12)], id="cut by the canvas edge"),
    ],
)
def test_a_name_that_is_not_whole_or_not_on_the_body_does_not_count(tmp_path, lanes):
    assert not read(tmp_path, lanes)


def test_lane_sized_text_does_not_count(tmp_path):
    assert not read(tmp_path, [("ABRAHAM LINCOLN", 200, 300)], size=6)


def test_no_face_means_not_readable(tmp_path):
    assert not read(tmp_path, [("ABRAHAM LINCOLN", 200, 300)], face=None)


def test_a_hole_in_the_subject_under_the_name_does_not_count(tmp_path):
    mask = MASK.copy()
    mask[:, 260:264] = False
    assert not read(tmp_path, [("ABRAHAM LINCOLN", 200, 300)], mask=mask)


def test_one_good_placement_is_enough(tmp_path):
    assert read(tmp_path, [("ABRAHAM LINCOLN", 40, 250), ("ABRAHAM LINCOLN", 200, 320)])
