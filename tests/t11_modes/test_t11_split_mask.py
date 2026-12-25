"""T11: the outline band and the body are two disjoint parts of one subject mask."""

import cv2
import numpy as np
import pytest

BAND = 10


@pytest.fixture(scope="module")
def split_mask():
    from glyphforge.lanes.regions import split_mask

    return split_mask


def centred_square():
    mask = np.zeros((120, 160), np.uint8)
    mask[20:100, 40:120] = 255  # 80 x 80, clear of every canvas edge
    return mask


def ring():
    mask = np.zeros((201, 201), np.uint8)
    cv2.circle(mask, (100, 100), 90, 255, -1)
    cv2.circle(mask, (100, 100), 30, 0, -1)
    return mask


def blobs():
    rng = np.random.default_rng(3)
    return (cv2.GaussianBlur(rng.uniform(0, 1, (150, 220)), (0, 0), 9) > 0.5).astype(np.uint8)


@pytest.mark.parametrize("make", [centred_square, ring, blobs])
@pytest.mark.parametrize("band", [2.5, 10, 24])
def test_parts_are_disjoint_and_make_up_the_mask(split_mask, make, band):
    mask = make()
    outline, body = split_mask(mask, band)
    for part in (outline, body):
        assert part.dtype == bool and part.shape == mask.shape
    assert not (outline & body).any()
    assert np.array_equal(outline | body, mask > 0)


def test_band_has_the_requested_width(split_mask):
    outline, body = split_mask(centred_square(), BAND)
    assert abs(int(outline[60].sum()) - 2 * BAND) <= 2  # left and right side of the middle row
    assert abs(int(outline[:, 80].sum()) - 2 * BAND) <= 2
    assert body[60, 40 + BAND + 1 : 120 - BAND - 1].all()
    assert outline[60, 40 : 40 + BAND - 1].all()


def test_a_wider_band_only_adds_outline(split_mask):
    areas = [int(split_mask(centred_square(), b)[0].sum()) for b in (4, 8, 16)]
    # An 80 px square less its inner (80 - 2b) px square: 1216, 2304, 3840; one pixel of slack per side.
    assert areas == pytest.approx([1216, 2304, 3840], rel=0.27)
    assert areas[0] < areas[1] < areas[2]


def test_the_edge_of_a_hole_is_a_boundary(split_mask):
    outline, body = split_mask(ring(), BAND)
    row = outline[100]
    assert row[100 + 30 + 3 : 100 + 30 + BAND - 1].all()  # beside the hole
    assert row[190 - BAND + 2 : 190].all()  # beside the outer edge
    assert body[100, 100 + 30 + BAND + 2 : 190 - BAND - 1].all()  # between the two
    assert not outline[100, 100] and not body[100, 100]  # the hole is in neither


def test_the_canvas_edge_is_not_a_boundary(split_mask):
    mask = np.zeros((120, 160), np.uint8)
    mask[40:, 40:120] = 255  # runs off the bottom
    outline, body = split_mask(mask, BAND)
    assert body[-1, 40 + BAND + 1 : 120 - BAND - 1].all()
    assert outline[-1, 40 : 40 + BAND - 1].all()  # the sides still have a band down to the last row
    assert outline[40 : 40 + BAND - 1, 80].all()


def test_a_mask_that_fills_the_canvas_has_no_outline(split_mask):
    outline, body = split_mask(np.full((50, 70), 255, np.uint8), BAND)
    assert not outline.any()
    assert body.all()


def test_an_empty_mask_gives_two_empty_parts(split_mask):
    outline, body = split_mask(np.zeros((50, 70), np.uint8), BAND)
    assert not outline.any() and not body.any()


def test_a_thin_region_is_all_outline(split_mask):
    mask = np.zeros((120, 160), np.uint8)
    mask[50:66, 20:140] = 255  # 16 px thick, under two bands
    outline, body = split_mask(mask, BAND)
    assert int(outline.sum()) == 16 * 120
    assert not body.any()


def test_accepts_bool_and_leaves_the_input_alone(split_mask):
    mask = ring() > 0
    before = mask.copy()
    from_bool = split_mask(mask, BAND)
    from_uint8 = split_mask(ring(), BAND)
    assert np.array_equal(mask, before)
    assert all(np.array_equal(a, b) for a, b in zip(from_bool, from_uint8))
