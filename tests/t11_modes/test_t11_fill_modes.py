"""T11: ``mode`` picks outline lanes, body lanes or both; each lane keeps to its own region."""

import re
import subprocess
import sys

import cv2
import numpy as np
import pytest
import t11_helpers as h

from glyphforge.pipeline import RenderOptions, render_portrait
from glyphforge.svg.parse import parse_svg_text

MODES = ["both", "outline", "body"]
# (photo's own mask?, color): the photo's outline and body renders use photo color, so all six pairs get rendered.
SYNTHETIC = {mode: ("plain", mode, "mono", {}) for mode in MODES}
OWN = {
    "both": ("plain", "both", "mono", {"own_mask": True}),
    "outline": ("plain", "outline", "photo", {"own_mask": True}),
    "body": ("plain", "body", "photo", {"own_mask": True}),
}


def get(render, cases, mode):
    photo, mode, color, extra = cases[mode]
    return render(photo, mode, color, **extra)


both_masks = pytest.mark.parametrize("cases", [SYNTHETIC, OWN], ids=["synthetic_mask", "eval_photo"])


def test_defaults_are_the_gated_ones():
    options = RenderOptions()
    assert (options.mode, options.color, options.wash) == ("both", "mono", 0.0)
    assert not hasattr(options, "style")


@pytest.mark.parametrize(
    "option, allowed", [("mode", ("outline", "body", "both")), ("color", ("mono", "photo"))], ids=["mode", "color"]
)
def test_unknown_value_is_refused_with_the_allowed_names(inputs, tmp_path, option, allowed):
    with pytest.raises(ValueError) as error:
        render_portrait(inputs.paths["plain"], h.WORDS, tmp_path, RenderOptions(**{option: "sideways"}))
    for name in allowed:
        assert re.search(rf"\b{name}\b", str(error.value)), error.value


@both_masks
@pytest.mark.parametrize("mode", MODES)
def test_only_the_lanes_of_the_mode_are_drawn(render, cases, mode):
    r = get(render, cases, mode)
    assert {q.region for q in r.layouts} <= {"outline", "body"}
    expected = {"outline", "body"} if mode == "both" else {mode}
    assert {q.region for q in h.region_lines(r)} == expected
    for region in expected:
        assert len(h.region_lines(r, region)) >= {"outline": 8, "body": 40}[region]


@both_masks
@pytest.mark.parametrize("mode", MODES)
def test_report_states_mode_color_and_lane_counts(render, cases, mode):
    r = get(render, cases, mode)
    assert r.report["mode"] == mode
    assert r.report["color"] == cases[mode][2]
    assert set(r.report["lanes"]) == {"outline", "body"}
    for region, count in r.report["lanes"].items():
        # The contract does not say whether name and keyword lanes are counted, so either is accepted.
        every = sum(q.region == region for q in r.layouts)
        assert len(h.region_lines(r, region)) <= count <= every


@both_masks
@pytest.mark.parametrize("mode", MODES)
def test_the_svg_draws_exactly_the_reported_lanes(render, cases, mode):
    r = get(render, cases, mode)
    runs = parse_svg_text(r.result.svg_path)
    assert len(runs) == len(r.layouts) == r.svg.count("<text ")
    drawn = sorted(np.round(run.points, 1).tolist() for run in runs)
    laid_out = sorted(np.round(q.points, 1).tolist() for q in r.layouts)
    for a, b in zip(drawn, laid_out):
        assert np.allclose(a, b, atol=0.11)


@both_masks
def test_outline_and_body_lanes_do_not_overlap(render, cases):
    r = get(render, cases, "both")
    dist = h.boundary_distance(r.mask)
    outline = np.concatenate([h.at(dist, q.points) for q in h.region_lines(r, "outline")])
    body = np.concatenate([h.at(dist, q.points) for q in h.region_lines(r, "body")])
    # Whatever the band's width: 2 px of tolerance on each side of the border, 1 px for pixel rounding.
    assert outline.max() - body.min() <= 5.0
    assert outline.max() >= 0.5 * h.SPACING  # the band holds at least a lane
    assert outline.max() <= 0.1 * h.LONG_EDGE  # and it is a band, not the figure


@both_masks
@pytest.mark.parametrize("mode", ["outline", "body"])
def test_no_ink_in_the_other_region(render, cases, mode):
    r = get(render, cases, mode)
    dist = h.boundary_distance(r.mask)
    lanes = np.concatenate([h.at(dist, q.points) for q in h.region_lines(r)])
    if mode == "outline":
        other = dist > lanes.max() + h.SPACING
    else:
        other = (dist > 0) & (dist < lanes.min() - h.SPACING)
    other = other.astype(np.uint8)
    for q in r.layouts:  # the name and the keywords may cross
        if h.tier(q) != "body":
            size = max(g.size for w in q.words for g in w.glyphs)
            cv2.polylines(other, [q.points.round().astype(np.int32)], False, 0, int(2 * size))
    assert other.sum() > 2000
    assert (r.raster.max(axis=2)[other > 0] > 8).sum() == 0


def test_outline_lanes_follow_the_boundary(render):
    lines = h.region_lines(render(*SYNTHETIC["outline"][:3]), "outline")
    mask = render(*SYNTHETIC["outline"][:3]).mask
    share = h.tangent_agreement(lines, mask)
    assert share >= 0.6, share  # directions unrelated to the boundary would give 20 / 90 = 0.22


def test_outline_lanes_follow_the_boundary_of_an_eval_photo(render):
    r = get(render, OWN, "outline")
    share = h.tangent_agreement(h.region_lines(r, "outline"), r.mask)
    assert share >= 0.5, share


def test_the_tangent_measure_tells_along_from_across():
    class Line:
        def __init__(self, points):
            self.points = np.array(points, float)

    mask = np.zeros((200, 200), np.uint8)
    mask[50:150, :] = 255
    assert h.tangent_agreement([Line([[10, 60], [190, 60]])], mask) == 1.0
    assert h.tangent_agreement([Line([[100, 55], [100, 90]])], mask) == 0.0


@pytest.mark.parametrize("mode", MODES)
def test_a_hole_in_the_mask_stays_empty(render, mode):
    r = get(render, SYNTHETIC, mode)
    x, y, radius = h.HOLE
    for q in h.region_lines(r):
        assert np.hypot(*(q.points - (x, y)).T).min() >= radius - 2
    yy, xx = np.mgrid[: r.mask.shape[0], : r.mask.shape[1]]
    hole = np.hypot(xx - x, yy - y) < radius - h.SPACING
    assert (r.raster.max(axis=2)[hole] > 8).sum() == 0


def test_outline_lanes_go_round_the_hole(render):
    r = get(render, SYNTHETIC, "outline")
    x, y, radius = h.HOLE
    points = np.concatenate([h.dense(q.points) for q in h.region_lines(r, "outline")]) - (x, y)
    near = points[np.hypot(*points.T) < radius + 2 * h.SPACING]
    sectors = np.unique((np.degrees(np.arctan2(near[:, 1], near[:, 0])) % 360 // 30).astype(int))
    assert len(sectors) >= 9, sectors  # of 12


def test_no_outline_along_the_bottom_crop(render):
    outline = np.concatenate([q.points for q in h.region_lines(get(render, SYNTHETIC, "both"), "outline")])
    body = np.concatenate([q.points for q in h.region_lines(get(render, SYNTHETIC, "both"), "body")])

    def bottom_middle(points):  # clear of the hole and of the torso's sides
        x, y = points.T
        return int(((y > h.LONG_EDGE - 4 * h.SPACING) & (np.abs(x - 320) < 100)).sum())

    assert bottom_middle(outline) == 0
    assert bottom_middle(body) >= 20


def test_same_input_gives_the_same_svg(render, fresh_render):
    assert fresh_render("red", "both", "photo").svg == render("red", "both", "photo").svg


def test_evaluate_script_takes_mode_and_color():
    script = [sys.executable, str(h.ROOT / "scripts" / "evaluate.py")]
    text = subprocess.run([*script, "--help"], capture_output=True, text=True, cwd=h.ROOT).stdout
    for option, allowed in (("--mode", {"outline", "body", "both"}), ("--color", {"mono", "photo"})):
        choices = re.search(option + r" \{([^}]*)\}", text)
        assert choices, f"evaluate.py has no {option} with choices"
        assert set(re.split(r"[,\s]+", choices.group(1))) == allowed
