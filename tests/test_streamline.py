import math

import cv2
import numpy as np
import pytest

from glyphforge.evaluation.svgtext import parse_svg_text
from glyphforge.faces import Face
from glyphforge.semantic_micrography.preprocess import MaskQualityError
from glyphforge.streamline import segment
from glyphforge.streamline.field import OrientationField
from glyphforge.streamline.landmarks import detail_map, face_guides
from glyphforge.streamline.layout import layout_text
from glyphforge.streamline.svg import write_svg
from glyphforge.streamline.tone import tone_levels
from glyphforge.streamline.trace import Streamline, TraceParams, _Grid, trace_streamlines


def _horizontal_field(shape):
    # Doubled-angle form of theta = 0 everywhere: lines run left to right.
    return OrientationField(c2=np.ones(shape, np.float32), s2=np.zeros(shape, np.float32), scale=1.0)


def _grid_seeds(mask, step):
    return [(float(x), float(y)) for y in range(0, mask.shape[0], step) for x in range(0, mask.shape[1], step) if mask[y, x]]


def _min_distance(points_a, points_b):
    a = np.vstack(points_a)[:, None, :]
    b = np.vstack(points_b)[None, :, :]
    return float(np.sqrt(((a - b) ** 2).sum(-1)).min())


# --- gap fill -----------------------------------------------------------------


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


# --- eye handling ---------------------------------------------------------------


def _face():
    raw = np.zeros(15, np.float32)
    return Face(
        box=(100.0, 100.0, 200.0, 240.0),
        right_eye=(150.0, 180.0),
        left_eye=(250.0, 180.0),
        nose=(200.0, 230.0),
        mouth_right=(160.0, 285.0),
        mouth_left=(240.0, 285.0),
        score=0.9,
        raw=raw,
    )


def test_eye_guides_are_closed_rings_centred_on_each_eye():
    face = _face()
    luma = np.full((420, 400), 128, np.uint8)
    cv2.circle(luma, (200, 230), 150, 200, -1)
    guides = face_guides(face, luma)
    assert len(guides.eye_rings) == 2
    for ring, eye in zip(guides.eye_rings, (face.right_eye, face.left_eye)):
        cx, cy = ring.mean(axis=0)
        assert math.hypot(cx - eye[0], cy - eye[1]) < 1.0
        angles = np.sort(np.degrees(np.arctan2(ring[:, 1] - eye[1], ring[:, 0] - eye[0])))
        largest_gap = max(np.diff(angles).max(), 360 - (angles[-1] - angles[0]))
        assert largest_gap < 15, "ring must go all the way round the eye"


def test_detail_is_finest_at_the_eyes():
    face = _face()
    guides = face_guides(face, np.full((420, 400), 128, np.uint8))
    detail = detail_map((420, 400), 1.0, [guides])
    eye = detail[180, 150]
    cheek = detail[250, 130]
    outside = detail[20, 20]
    assert eye >= 0.95
    assert eye > cheek > outside
    assert outside < 0.05


# --- segmentation trimap and gate ---------------------------------------------


def test_trimap_only_lets_grabcut_change_a_thin_boundary_band():
    prob = np.zeros((200, 200), np.float32)
    cv2.circle(prob, (100, 100), 60, 1.0, -1)
    labels = segment.trimap(prob)
    assert labels[100, 100] == cv2.GC_FGD
    assert labels[5, 5] == cv2.GC_BGD
    assert labels[100, 100 + 59] == cv2.GC_PR_FGD
    assert labels[100, 100 + 61] == cv2.GC_PR_BGD
    band = np.isin(labels, [cv2.GC_PR_FGD, cv2.GC_PR_BGD])
    assert band.mean() < 0.08, "most pixels keep the network's decision"


def test_swallowed_background_fails_loudly(monkeypatch):
    rgb = np.zeros((120, 100, 3), np.uint8)
    full = np.full((120, 100), 255, np.uint8)
    monkeypatch.setattr(segment, "_candidates", lambda *a, **k: iter([("everything", lambda: full)]))
    with pytest.raises(MaskQualityError, match="background likely swallowed"):
        segment.segment_portrait(rgb, faces=[])


def test_first_passing_candidate_is_used(monkeypatch):
    rgb = np.zeros((120, 100, 3), np.uint8)
    full = np.full((120, 100), 255, np.uint8)
    good = np.zeros((120, 100), np.uint8)
    good[30:120, 30:70] = 255
    monkeypatch.setattr(segment, "_candidates", lambda *a, **k: iter([("bad", lambda: full), ("good", lambda: good)]))
    mask, source, quality = segment.segment_portrait(rgb, faces=[])
    assert source == "good"
    assert quality["mask_quality_status"] == "ok"
    assert any("bad:" in a for a in quality["mask_attempts"])


# --- layout <-> SVG agreement ---------------------------------------------------


def test_svg_word_positions_match_layout(tmp_path):
    pts = np.column_stack([np.linspace(10, 590, 60), 50 + 10 * np.sin(np.linspace(0, 2, 60))])
    lines = [Streamline(points=pts, separation=12.0)]
    levels = tone_levels()
    tones = iter(np.linspace(0, 1, 400))

    def tone_at(x, y):  # varies along the line, so several weights/sizes appear
        return float(next(tones, 1.0))

    layouts = layout_text(lines, ["LIGHT", "SHADOW", "HOPE", "MEMORY"], tone_at, lambda x, y: 12.0, lambda x, y, f: (255, 255, 255), levels)
    svg = write_svg(layouts, levels, (600, 100), tmp_path / "t.svg", embed_fonts=False)
    runs = parse_svg_text(svg)
    assert len(runs) == 1
    placed = layouts[0].words
    parsed = runs[0].words
    assert [w.text for w in parsed] == [w.text for w in placed]
    for a, b in zip(placed, parsed):
        assert abs(a.offset - b.s0) < 0.05
        assert abs((a.offset + a.length) - b.s1) < 0.05


def test_svg_output_is_byte_reproducible(tmp_path):
    # Embedded font subsets used to carry a fresh timestamp, so identical
    # renders differed byte for byte.
    pts = np.column_stack([np.linspace(10, 300, 30), np.full(30, 40.0)])
    levels = tone_levels()
    layouts = layout_text([Streamline(points=pts, separation=12.0)], ["LIGHT", "HOPE"], lambda x, y: 0.5, lambda x, y: 12.0, lambda x, y, f: (255, 255, 255), levels)
    a = write_svg(layouts, levels, (320, 80), tmp_path / "a.svg").read_bytes()
    b = write_svg(layouts, levels, (320, 80), tmp_path / "b.svg").read_bytes()
    assert a == b


def test_grabcut_is_deterministic():
    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)
    rgb[20:60, 20:60] = (200, 120, 80)
    init = np.full((80, 80), cv2.GC_PR_BGD, np.uint8)
    init[25:55, 25:55] = cv2.GC_FGD
    init[:5, :] = cv2.GC_BGD
    assert np.array_equal(segment._grabcut(rgb, init.copy()), segment._grabcut(rgb, init.copy()))


def test_wash_is_an_embedded_image_under_the_text(tmp_path):
    import cv2

    ok, png = cv2.imencode(".png", np.full((4, 6, 3), 40, np.uint8))
    pts = np.column_stack([np.linspace(10, 200, 20), np.full(20, 30.0)])
    levels = tone_levels()
    layouts = layout_text([Streamline(points=pts, separation=12.0)], ["HOPE"], lambda x, y: 0.5, lambda x, y: 12.0, lambda x, y, f: (255, 255, 255), levels)
    svg = write_svg(layouts, levels, (220, 60), tmp_path / "w.svg", embed_fonts=False, wash_png=png.tobytes()).read_text()
    assert svg.index("<image") < svg.index("<textPath"), "wash must sit below the text"
    assert "<image" not in write_svg(layouts, levels, (220, 60), tmp_path / "n.svg", embed_fonts=False).read_text()
