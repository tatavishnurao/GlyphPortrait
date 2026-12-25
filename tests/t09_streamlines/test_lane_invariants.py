"""T9: traced lanes stay in the mask they were traced on, keep their spacing and are not too short."""

import cv2
import numpy as np

from glyphforge.field.field import OrientationField
from glyphforge.lanes.trace import TraceParams, trace_streamlines
from glyphforge.tone.budget import separation_map

SEP = 10.0
PARAMS = TraceParams()


def field(shape, ring_centre=None, turn=np.pi / 2):
    """Horizontal, or at angle ``turn`` to the radius from ``ring_centre`` (pi / 2: rings, 0: spokes)."""
    if ring_centre is None:
        return OrientationField(c2=np.ones(shape, np.float32), s2=np.zeros(shape, np.float32), scale=1.0)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    theta = np.arctan2(yy - ring_centre[1], xx - ring_centre[0]) + turn
    return OrientationField(c2=np.cos(2 * theta).astype(np.float32), s2=np.sin(2 * theta).astype(np.float32), scale=1.0)


def run(mask, seeds=None, ring_centre=None, turn=np.pi / 2):
    if seeds is None:
        seeds = [(float(x), float(y)) for y in range(0, mask.shape[0], 8) for x in range(0, mask.shape[1], 8)]
    sep = np.full(mask.shape, SEP, np.float32)
    return trace_streamlines(field(mask.shape, ring_centre, turn), mask, sep, seeds, PARAMS)


def side_gap(a, b):
    """Closest approach of two lanes, leaving out where they are two halves of one line.

    A line is split where its reading direction flips; the halves then meet end to end, one step apart.
    """
    for end_a in (a[0], a[-1]):
        for end_b in (b[0], b[-1]):
            if np.hypot(*(end_a - end_b)) <= PARAMS.step_ratio * SEP + 0.01:
                a = a[np.hypot(*(a - end_a).T) > SEP]
                b = b[np.hypot(*(b - end_b).T) > SEP]
                return side_gap(a, b) if len(a) and len(b) else np.inf
    return np.hypot(*(a[:, None, :] - b[None, :, :]).transpose(2, 0, 1)).min()


def assert_invariants(lanes, mask):
    for lane in lanes:
        xy = lane.points.astype(int)
        assert mask[xy[:, 1], xy[:, 0]].all(), "a lane point is outside the mask"
        assert lane.length >= PARAMS.min_length_ratio * lane.separation
    for i, a in enumerate(lanes):
        for b in lanes[i + 1 :]:
            gap = side_gap(a.points, b.points)
            assert gap >= PARAMS.test_ratio * SEP - 0.01, gap


def disk(size=201, radius=83):
    mask = np.zeros((size, size), np.uint8)
    cv2.circle(mask, (size // 2, size // 2), radius, 255, -1)
    return mask


def test_disk_mask_with_straight_lanes():
    lanes = run(disk())
    assert len(lanes) >= 10
    assert_invariants(lanes, disk())


def test_disk_mask_with_curved_lanes():
    lanes = run(disk(), ring_centre=(100, 100))
    assert len(lanes) >= 10
    assert_invariants(lanes, disk())


def test_converging_lanes_stop_before_they_crowd():
    lanes = run(disk(), ring_centre=(100, 100), turn=0.0)
    assert len(lanes) >= 10
    assert_invariants(lanes, disk())


def test_thin_mask_holds_one_lane_inside():
    mask = np.zeros((101, 301), np.uint8)
    mask[47:52, 11:291] = 255  # narrower than one lane spacing, odd edges
    lanes = run(mask, seeds=[(float(x), 49.0) for x in range(11, 291, 7)])
    assert len(lanes) == 1
    assert_invariants(lanes, mask)


def test_two_nearby_seeds_give_one_lane():
    mask = np.zeros((101, 301), np.uint8)
    mask[47:52, 11:291] = 255
    assert len(run(mask, seeds=[(150.0, 49.0), (150.0, 50.0)])) == 1


def test_lane_under_the_minimum_length_is_dropped():
    short, long = np.zeros((101, 301), np.uint8), np.zeros((101, 301), np.uint8)
    short[40:60, 100:122] = 255  # 22 px, minimum is 3 * 10
    long[40:60, 100:150] = 255
    assert run(short) == []
    assert run(long)


def test_darker_tone_spaces_lanes_wider():
    tone = np.zeros((200, 400), np.float32)
    tone[:, 200:] = 1.0
    sep = separation_map(SEP, tone)
    mask = np.ones(tone.shape, np.uint8)
    counts = []
    for half in (slice(0, 200), slice(200, 400)):
        seeds = [(float(x), float(y)) for y in range(0, 200, 7) for x in range(0, 200, 7)]
        counts.append(len(trace_streamlines(field((200, 200)), mask[:, half], sep[:, half], seeds, PARAMS)))
    assert counts[0] < counts[1]
