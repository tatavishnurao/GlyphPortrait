"""T11: no source pixel reaches the output, in any mode or color, while the wash is off.

Every detector is also run on a render with a planted leak and must report it.
"""

import numpy as np
import pytest
import t11_helpers as h

RENDERS = {
    "both-mono": ("noise", "both", "mono", {}),
    "outline-mono": ("plain", "outline", "mono", {}),
    "body-mono": ("plain", "body", "mono", {}),
    "both-photo": ("noise", "both", "photo", {}),
    "outline-photo": ("plain", "outline", "photo", {"own_mask": True}),
    "body-photo": ("plain", "body", "photo", {"own_mask": True}),
}
MONO = [name for name in RENDERS if name.endswith("mono")]
NOISE = ["both-mono", "both-photo"]
MAX_CORRELATION = 0.02
MAX_EXCESS_MATCHES = 0.001


def get(render, name):
    photo, mode, color, extra = RENDERS[name]
    return render(photo, mode, color, **extra)


def fill_margin(fills):
    """Three standard deviations of the difference of two chance rates."""
    return 3 * np.sqrt(0.5 / len(fills))


# --- the real renders -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", RENDERS)
def test_the_svg_holds_text_and_a_plain_background_only(render, name):
    r = get(render, name)
    assert h.structural_leaks(r.svg) == []
    assert r.svg.count(h.FONT_URI) >= 1  # fonts are embedded, so the data URI check had something to allow
    assert r.raster.max() > 100  # and the text itself is drawn


@pytest.mark.parametrize("name", MONO)
def test_mono_fills_are_tone_levels_only(render, name):
    assert h.svg_fills(get(render, name).svg) <= h.mono_fills()


@pytest.mark.parametrize("name", MONO)
def test_mono_pixels_are_shades_of_warm_white(render, name):
    pixels = get(render, name).raster.reshape(-1, 3).astype(float)
    shade = pixels[:, :1] / h.WARM_WHITE[0]
    assert np.abs(pixels - shade * h.WARM_WHITE).max() <= 3.0


@pytest.mark.parametrize("name", NOISE)
def test_random_pixel_colours_do_not_show_in_the_raster(render, inputs, name):
    raster, source = get(render, name).raster, inputs.arrays["noise"]
    assert raster.shape == source.shape
    assert abs(h.pixel_correlation(raster, source, inputs.recoloured)) <= MAX_CORRELATION
    assert h.excess_pixel_matches(raster, source, inputs.recoloured) <= MAX_EXCESS_MATCHES


@pytest.mark.parametrize("name", NOISE)
def test_random_pixel_colours_are_not_used_as_fills(render, inputs, name):
    fills = h.svg_fills(get(render, name).svg)
    control = h.pixel_noise(inputs.arrays["plain"], seed=2)
    assert h.excess_source_fills(fills, inputs.arrays["noise"], control) <= fill_margin(fills)


def test_the_photo_outside_the_mask_does_not_move_the_text(render, inputs):
    full = render("plain", "both", "mono")
    cut = render("black_outside", "both", "mono")
    near_mask = h.boundary_distance(255 - inputs.mask) <= h.SPACING
    inked = []
    for r in (full, cut):
        ink = r.raster.max(axis=2) > 8
        assert ink[~near_mask].sum() == 0
        cells = ink[: ink.shape[0] // 16 * 16, : ink.shape[1] // 16 * 16]
        inked.append(cells.reshape(cells.shape[0] // 16, 16, -1, 16).any(axis=(1, 3)))
    assert (inked[0] & inked[1]).sum() / (inked[0] | inked[1]).sum() >= 0.95


# --- planted leaks: the detectors can fail --------------------------------------------------------------------


@pytest.mark.parametrize("color", ["mono", "photo"])
def test_a_wash_is_reported(render, color):
    leaks = h.structural_leaks(render("plain", "both", color, wash=0.3).svg)
    assert leaks == ["<image>", "data URI that is not a font", "picture left after the text is removed"]


@pytest.mark.parametrize(
    "planted, expected",
    [
        ('<rect width="50" height="50" fill="#222222"/>', "picture left after the text is removed"),
        ("<defs><pattern/></defs>", "<pattern>"),
        ("<defs><filter/></defs>", "<filter>"),
        ("<foreignObject/>", "<foreignObject>"),
        ('<use href="http://example.com/p.svg#a"/>', "external reference http://example.com/p.svg#a"),
        (f"<desc>{h.FONT_URI}iVBORw0KGgo=</desc>", "font data URI that holds something else"),
    ],
)
def test_other_carriers_are_reported(planted, expected):
    page = '<svg xmlns="http://www.w3.org/2000/svg" width="90" height="90"><rect width="90" height="90"/>{}</svg>'
    assert h.structural_leaks(page.format("")) == []
    assert h.structural_leaks(page.format(planted)) == [expected]


@pytest.mark.parametrize("name", NOISE)
def test_a_faint_copy_of_the_photo_is_reported(render, inputs, name):
    raster, source = get(render, name).raster, inputs.arrays["noise"]
    leaked = np.clip(raster + 0.1 * source, 0, 255).astype(np.uint8)
    assert h.pixel_correlation(leaked, source, inputs.recoloured) > 5 * MAX_CORRELATION


def test_copied_pixels_are_reported(render, inputs):
    source = inputs.arrays["noise"]
    leaked = get(render, "both-mono").raster.copy()
    leaked[400:440, 200:240] = source[400:440, 200:240]  # under 1 % of the subject
    assert h.excess_pixel_matches(leaked, source, inputs.recoloured) > 2 * MAX_EXCESS_MATCHES


def test_fills_taken_from_pixels_are_reported(inputs):
    source, control = inputs.arrays["noise"], h.pixel_noise(inputs.arrays["plain"], seed=2)
    fills = {tuple(int(c) for c in source[y, x]) for y in range(300, 700, 50) for x in range(200, 440, 20)}
    assert h.excess_source_fills(fills, source, control) > 2 * fill_margin(fills)
