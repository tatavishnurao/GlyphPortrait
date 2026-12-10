"""Orientation field against analytic directions on synthetic images (T8)."""

import numpy as np
import pytest

from glyphforge.field.field import build_field
from glyphforge.field.synthetic import (
    DETAIL_PX,
    angle_error_deg,
    disk_constant,
    disk_rings,
    disk_stripes,
    measure,
    rings,
    stripes,
)


@pytest.mark.parametrize("case", [rings(), stripes(30.0), stripes(-70.0), disk_rings()], ids=lambda c: c.name)
def test_field_follows_image_structure(case):
    m = measure(case)
    assert m["finite"]
    assert m["median_deg"] < 2.0 and m["p90_deg"] < 5.0, m


def test_constant_image_full_mask_gives_a_finite_unit_field():
    orient = build_field(np.full((120, 120), 128, np.float32), np.ones((120, 120), bool), 1.0, detail_px=DETAIL_PX)
    length = np.hypot(orient.c2, orient.s2)
    assert np.isfinite(length).all() and np.allclose(length, 1.0, atol=1e-3)


def test_disk_mask_boundary_sets_direction_on_a_flat_image():
    m = measure(disk_constant())
    assert m["median_deg"] < 5.0 and m["p90_deg"] < 15.0, m


def test_boundary_constraint_overrides_stripes_at_the_edge():
    ring = disk_stripes()
    flat = stripes(0.0)  # horizontal stripes everywhere
    assert measure(ring)["median_deg"] < 10.0
    orient = build_field(flat.luma.astype(np.float32), ring.mask, 1.0, detail_px=DETAIL_PX)
    # Away from the edge the stripes still decide.
    centre = np.zeros_like(ring.mask)
    centre[100:140, 100:140] = True
    assert np.median(angle_error_deg(orient.angle_map(), flat.truth)[centre]) < 5.0
