"""Canvas fit: exact output size, uniform scale, subject kept whole, loud errors."""

import pytest

from glyphforge.canvas.fit import MAX_PIXELS, CanvasError, fit_canvas, load_presets, output_size

PRESETS = load_presets()
IMAGE = (1200, 1600)
SUBJECTS = {
    "tall": (300.0, 200.0, 500.0, 1300.0),
    "wide": (50.0, 500.0, 1100.0, 760.0),
    "square": (200.0, 400.0, 800.0, 800.0),
}


@pytest.mark.parametrize("preset", sorted(PRESETS))
@pytest.mark.parametrize("shape", sorted(SUBJECTS))
def test_every_preset_and_subject_shape(preset, shape):
    fit = fit_canvas(IMAGE, SUBJECTS[shape], preset)
    assert fit.size == PRESETS[preset]
    bx, by, bw, bh = fit.view_box
    # One scale on both axes: the subject's aspect ratio is preserved exactly.
    assert fit.size[0] / bw == pytest.approx(fit.scale, rel=1e-12)
    assert fit.size[1] / bh == pytest.approx(fit.scale, rel=1e-12)
    x, y, w, h = SUBJECTS[shape]
    assert bx <= x and by <= y and bx + bw >= x + w and by + bh >= y + h
    # Padding is exactly the part of the view box outside the photo.
    left, top, right, bottom = fit.padding
    assert left == max(0.0, -bx) and top == max(0.0, -by)
    assert right == max(0.0, bx + bw - IMAGE[0]) and bottom == max(0.0, by + bh - IMAGE[1])


def test_crop_when_the_photo_has_room_pad_only_when_it_runs_out():
    inside = fit_canvas((3000, 3000), (700.0, 500.0, 1500.0, 1900.0), "4x5")
    assert inside.padding == (0.0, 0.0, 0.0, 0.0)
    edge = fit_canvas(IMAGE, SUBJECTS["wide"], "9x16")
    assert edge.padding[1] > 0 and edge.padding[3] > 0  # a tall canvas around a wide subject pads above and below


def test_small_subject_is_refused():
    with pytest.raises(CanvasError, match="short side"):
        fit_canvas(IMAGE, (500.0, 500.0, 300.0, 400.0), "4x5")  # 400 / 1200 = 33%
    fit_canvas(IMAGE, (500.0, 500.0, 300.0, 720.0), "4x5")  # exactly 60% is enough


def test_custom_size_over_the_cap_is_refused():
    assert output_size("2000x3000") == (2000, 3000)
    with pytest.raises(CanvasError, match="megapixel"):
        output_size("8000x5001")
    assert 8000 * 5001 > MAX_PIXELS
    with pytest.raises(CanvasError):
        output_size("0x100")
    with pytest.raises(CanvasError, match="unknown canvas"):
        output_size("poster")


def test_presets_are_under_the_cap():
    assert all(w * h <= MAX_PIXELS for w, h in PRESETS.values())
