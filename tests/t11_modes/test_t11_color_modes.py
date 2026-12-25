"""T11: photo color takes a blurred hue from the subject; mono is warm white only."""

import numpy as np
import pytest
import t11_helpers as h

from glyphforge.tone.tone import LEVELS

MAX_HUES = 16


def glyphs(r):
    return [g for q in r.layouts for w in q.words for g in w.glyphs]


def test_the_layout_and_the_svg_agree_on_fills(render):
    r = render("red", "both", "photo")
    assert h.svg_fills(r.svg) == {tuple(g.fill) for g in glyphs(r)}


def test_a_red_photo_gives_red_text(render):
    fills = np.array([g.fill for g in glyphs(render("red", "both", "photo"))], float)
    assert len(fills) > 2000
    red = (fills[:, 0] >= 1.5 * fills[:, 1]) & (fills[:, 0] >= 1.5 * fills[:, 2])
    assert red.mean() >= 0.9, red.mean()


def test_colour_from_outside_the_mask_does_not_bleed_in(render):
    """Everything outside the mask is green; the blur must not carry it into the outline lanes."""
    r = render("red", "both", "photo")
    fills = np.array([g.fill for q in h.region_lines(r, "outline") for w in q.words for g in w.glyphs], float)
    assert (fills[:, 1] > 0.6 * fills[:, 0]).mean() <= 0.01


def test_a_red_photo_in_mono_is_warm_white(render):
    fills = h.svg_fills(render("red", "both", "mono").svg)
    assert fills <= h.mono_fills()
    assert len(fills) >= 4  # several tone levels are in use


@pytest.mark.parametrize(
    "photo, mode, own_mask",
    [("red", "both", False), ("noise", "both", False), ("plain", "outline", True), ("plain", "body", True)],
)
def test_at_most_sixteen_base_hues(render, photo, mode, own_mask):
    r = render(photo, mode, "photo", own_mask=True) if own_mask else render(photo, mode, "photo")
    by_level = {}
    for g in glyphs(r):
        by_level.setdefault(g.level, set()).add(tuple(g.fill))
    # Within one tone level the scale is the same, so distinct fills are distinct base hues.
    assert max(len(fills) for fills in by_level.values()) <= MAX_HUES
    assert len(h.svg_fills(r.svg)) <= MAX_HUES * LEVELS


def test_photo_color_has_more_than_one_hue_where_the_photo_has(render):
    fills = np.array([g.fill for g in glyphs(render("plain", "body", "photo", own_mask=True))], float)
    ratio = fills[:, 0] / np.maximum(fills[:, 2], 1)
    assert np.percentile(ratio, 95) > 1.2  # the face
    assert np.percentile(ratio, 5) < 0.95  # the blue suit


def test_hue_is_blurred_over_stripes_narrower_than_the_blur(render, inputs):
    """Red and blue stripes two lane spacings wide must merge; an unblurred hue would follow them."""

    def contrast(rgb, sign):
        rgb = np.asarray(rgb, float)
        balance = (rgb[:, 0] - rgb[:, 2]) / np.maximum(rgb.max(axis=1), 1)
        return balance[sign > 0].mean() - balance[sign < 0].mean()

    r = render("stripes", "both", "photo")
    source, sign = inputs.arrays["stripes"], h.stripe_sign(inputs.mask.shape)
    points, fills = [], []
    for q in h.region_lines(r):
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(q.points, axis=0).T))])
        for w in q.words:
            for i, g in enumerate(w.glyphs):
                s = w.offset + w.length * (i + 0.5) / len(w.glyphs)
                points.append([np.interp(s, arc, q.points[:, 0]), np.interp(s, arc, q.points[:, 1])])
                fills.append(g.fill)
    points = np.array(points)
    below_head = h.at(inputs.recoloured, points) > 0
    points, fills = points[below_head], np.array(fills)[below_head]
    unblurred = contrast(h.at(source, points), h.at(sign, points))
    assert unblurred > 1.0  # the measure sees the stripes when the hue is not blurred
    assert abs(contrast(fills, h.at(sign, points))) <= 0.35 * unblurred


def test_the_background_stays_black_in_photo_color(render):
    r = render("red", "both", "photo")
    away = h.boundary_distance(255 - r.mask) > 2 * h.SPACING
    assert away.sum() > 50_000
    assert r.raster[away].max() == 0
