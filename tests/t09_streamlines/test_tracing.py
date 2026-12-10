import numpy as np

from glyphforge.field.field import OrientationField
from glyphforge.lanes.trace import TraceParams, _Grid, trace_streamlines


def _horizontal_field(shape):
    # Doubled-angle form of theta = 0 everywhere: lines run left to right.
    return OrientationField(c2=np.ones(shape, np.float32), s2=np.zeros(shape, np.float32), scale=1.0)


def _grid_seeds(mask, step):
    return [
        (float(x), float(y)) for y in range(0, mask.shape[0], step) for x in range(0, mask.shape[1], step) if mask[y, x]
    ]


def _min_distance(points_a, points_b):
    a = np.vstack(points_a)[:, None, :]
    b = np.vstack(points_b)[None, :, :]
    return float(np.sqrt(((a - b) ** 2).sum(-1)).min())


def test_fill_pass_fills_a_gap_the_main_pass_leaves_empty():
    mask = np.zeros((120, 260), np.uint8)
    mask[10:110, 10:190] = 1  # wide region: 180 px lines
    mask[10:110, 215:245] = 1  # narrow island: 30 px lines
    sep = np.full(mask.shape, 10.0, np.float32)
    field = _horizontal_field(mask.shape)
    seeds = _grid_seeds(mask, 7)

    main = trace_streamlines(field, mask, sep, seeds, TraceParams(min_length_ratio=10.0))
    assert main, "main pass should trace the wide region"
    assert all(line.points[:, 0].max() < 200 for line in main), "island lines are too short for the main pass"

    fill = trace_streamlines(field, mask, sep, seeds, TraceParams(min_length_ratio=1.4), existing=main)
    island = [line for line in fill if line.points[:, 0].min() > 200]
    assert len(island) >= 5, "fill pass should put lines into the island"
    # Existing lines are respected, not returned again, and not crowded.
    assert not any(line.points[:, 0].min() < 200 and line.length > 150 for line in fill)
    near_main = [line.points for line in fill if line.points[:, 0].max() < 200]
    if near_main:
        assert _min_distance(near_main, [line.points for line in main]) >= 10.0 * TraceParams().test_ratio - 1.0


def test_lines_keep_their_separation():
    mask = np.zeros((100, 200), np.uint8)
    mask[5:95, 5:195] = 1
    sep = np.full(mask.shape, 12.0, np.float32)
    lines = trace_streamlines(_horizontal_field(mask.shape), mask, sep, _grid_seeds(mask, 9))
    ys = sorted(float(np.median(line.points[:, 1])) for line in lines)
    gaps = np.diff(ys)
    assert len(lines) >= 6
    assert gaps.min() >= 12.0 * TraceParams().test_ratio - 0.5
    assert gaps.max() <= 12.0 * 1.6, "no large holes between parallel lines"


def test_grid_remove_unblocks_discarded_samples():
    grid = _Grid(cell=5.0)
    pts = [(10.0, 10.0), (12.0, 10.0), (14.0, 10.0)]
    for idx, (x, y) in enumerate(pts):
        grid.add(x, y, line=3, idx=idx)
    assert grid.too_close(12.0, 12.0, radius=3.0)
    grid.remove(pts, line=3, drop={0, 1, 2})
    assert not grid.too_close(12.0, 12.0, radius=3.0)
