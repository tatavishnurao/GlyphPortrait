"""Every canvas: exact output size, one scale on both axes, the whole person, and text only where the photo is."""

import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest
import t12_helpers as h
from PIL import Image

from glyphforge.canvas.fit import fit_canvas
from glyphforge.pipeline import load_canvas
from glyphforge.prep.faces import detect_faces
from glyphforge.prep.segment import segment_portrait

CUSTOM = {"1234x777": (1234, 777)}  # an odd size whose aspect is not a ratio of small numbers
CANVASES = {**h.presets(), **CUSTOM}
INK = 8  # grey level above the black background


def test_the_preset_file_has_the_agreed_presets():
    assert {"1x1", "4x5", "3x4", "2x3", "9x16", "16x9", "a4"} <= set(h.presets())


@pytest.mark.parametrize("canvas", CANVASES)
def test_canvas(canvas, draw):
    # 4x5 reuses the full default render; the others skip the tone passes, which do not move anything.
    case = draw(canvas, fast=canvas != "4x5")
    out_w, out_h = CANVASES[canvas]
    assert case.svg == case.expected_svg and case.png == case.expected_svg.with_suffix(".png")

    # Exact size, in the SVG's header and in the PNG's pixels.
    root = ET.parse(case.svg).getroot()
    assert (root.get("width"), root.get("height")) == (str(out_w), str(out_h))
    png = np.array(Image.open(case.png).convert("L"))
    assert png.shape == (out_h, out_w)

    # The view box is in engine pixels and has the canvas's aspect.
    x0, y0, view_w, view_h = (float(v) for v in root.get("viewBox").split())
    engine_h, engine_w = case.engine_input.shape[:2]
    assert (x0, y0) == (0, 0)
    assert abs(view_w - engine_w) <= 1 and abs(view_h - engine_h) <= 1
    assert root.get("preserveAspectRatio") in (None, "xMidYMid meet")
    assert out_w / view_w == pytest.approx(out_h / view_h, rel=1.1 / min(engine_w, engine_h))
    zoom = min(out_w / view_w, out_h / view_h)
    shift = np.array([out_w - view_w * zoom, out_h - view_h * zoom]) / 2

    # The photo is not stretched on its way into the engine: measured on image features, not on the code's numbers.
    source = load_canvas(case.photo, 1400)
    placed = h.measure_placement(source, case.engine_input)
    assert placed.inliers > 200
    sx, sy = placed.scales
    assert sx == pytest.approx(sy, rel=0.004), "the photo is stretched"
    assert placed.shear < 0.004

    # The crop is the canvas fit around the person, and the whole person is on the canvas.
    faces = detect_faces(source)
    mask, *_ = segment_portrait(source, faces, allow_download=False)
    subject = cv2.boundingRect(mask)
    fit = fit_canvas((source.shape[1], source.shape[0]), subject, (out_w, out_h), anchor_bottom=True)
    assert engine_w / fit.view_box[2] == pytest.approx(sx, rel=0.01)
    left, top, right, bottom = placed.box(*subject)
    assert left >= -2 and top >= -2 and right <= engine_w + 2 and bottom <= engine_h + 2
    left, top, *_ = placed.box(0, 0, 1, 1)
    slack = 0.01 * max(engine_w, engine_h)
    assert left == pytest.approx(-fit.view_box[0] * sx, abs=slack)
    assert top == pytest.approx(-fit.view_box[1] * sy, abs=slack)

    # Words: all inside the canvas, and none where the photo has run out.
    centres, sizes = h.word_centres(case.svg)
    assert len(centres) > 300
    photo = placed.box(0, 0, source.shape[1], source.shape[0])
    low, high = np.maximum(photo[:2], 0) - 2, np.minimum(photo[2:], (view_w, view_h)) + 2
    outside = ((centres < low) | (centres > high)).any(axis=1)
    assert not outside.any(), f"{outside.sum()} words in the padding or off the canvas"
    # On the person, too: a mask in the wrong place or at the wrong scale puts words on the background.
    to_photo = cv2.invertAffineTransform(placed.matrix)
    ix, iy = np.rint(centres @ to_photo[:, :2].T + to_photo[:, 2]).astype(int).T
    near = cv2.dilate(mask, np.ones((25, 25), np.uint8))
    on_person = near[np.clip(iy, 0, mask.shape[0] - 1), np.clip(ix, 0, mask.shape[1] - 1)] > 0
    assert on_person.mean() > 0.98

    # The PNG shows the same drawing: black padding, and ink exactly where the SVG's words are.
    margin = float(np.percentile(sizes, 90))
    keep = np.zeros(png.shape, bool)
    (px0, py0), (px1, py1) = (np.array(photo).reshape(2, 2) + [[-margin], [margin]]) * zoom + shift
    keep[max(0, int(py0)) : max(0, int(np.ceil(py1))), max(0, int(px0)) : max(0, int(np.ceil(px1)))] = True
    assert png[~keep].max(initial=0) == 0, "ink in the padding"
    ink_y, ink_x = np.nonzero(png > INK)
    words = centres * zoom + shift
    reach = 1.5 * sizes.max() * zoom + 6 * margin * zoom  # half a long word past the outermost word centre
    assert np.abs(np.array([ink_x.min(), ink_y.min()]) - words.min(axis=0)).max() < reach
    assert np.abs(np.array([ink_x.max(), ink_y.max()]) - words.max(axis=0)).max() < reach
    radius = max(1, int(0.5 * margin * zoom))
    near_ink = cv2.dilate((png > INK).astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8))
    hit = near_ink[tuple(np.clip(np.rint(words[:, ::-1]).astype(int), 0, np.array(png.shape) - 1).T)]
    assert hit.mean() > 0.99


def test_the_padding_cases_are_real(draw):
    """The padding checks mean nothing on canvases that the photo fills."""
    source = load_canvas(h.photo_path(h.PHOTO), 1400)
    wide = draw("16x9")
    left, _, right, _ = h.measure_placement(source, wide.engine_input).box(0, 0, source.shape[1], source.shape[0])
    engine_w = wide.engine_input.shape[1]
    assert left > 0.2 * engine_w and right < 0.8 * engine_w
    assert not wide.engine_input[:, : int(left) - 3].any(), "the padding is not plain background"
