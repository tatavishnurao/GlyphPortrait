"""Where the name and keywords go, on drawn bodies, and how large they are on a small canvas."""

import cv2
import numpy as np
import pytest

from glyphforge.pipeline import RenderOptions, render_portrait
from glyphforge.svg.raster import rasterize_svg
from glyphforge.svg.write import write_svg
from glyphforge.textfit.hero import Band, band_layout, place_keywords, place_name
from glyphforge.tone.tone import engine_levels
from tests.t10_textfit.test_word_tiers import photo_path, sizes, texts

W, H = 1000, 1400
SCALE = 0.5  # analysis grid / canvas
FACE = (400.0, 200.0, 200.0, 240.0)  # x, y, w, h
FACE_END = 440
SHOULDERS_END = 200 + 2.3 * 240  # 752: 1.3 face heights below the face
NAME = ["MAE", "JEMISON"]
KEYWORDS = ["PORTRAIT", "LIGHT", "SHADOW"]


def body(*boxes, height=H):
    """A mask on the analysis grid from (x0, y0, x1, y1) boxes in canvas pixels."""
    mask = np.zeros((int(height * SCALE), int(W * SCALE)), bool)
    for x0, y0, x1, y1 in boxes:
        mask[int(y0 * SCALE) : int(y1 * SCALE), int(x0 * SCALE) : int(x1 * SCALE)] = True
    return mask


def name_on(mask, face=FACE):
    return place_name(NAME, mask, SCALE, face, H)


def em_box(band):
    return band.cx - band.width / 2, band.cy - band.size / 2, band.cx + band.width / 2, band.cy + band.size / 2


def covered(mask, band):
    x0, y0, x1, y1 = (int(v * SCALE) for v in em_box(band))
    return bool(mask[y0 : y1 + 1, x0 : x1 + 1].all())


def test_name_goes_below_head_and_shoulders_even_if_it_is_smaller_there():
    # Wide shoulders would hold the largest size; the body under them only a smaller one.
    band = name_on(body((50, 100, 950, 740), (350, 740, 650, H)))
    assert em_box(band)[1] >= SHOULDERS_END
    assert 35 <= band.size <= 55


def test_name_is_still_placed_when_only_the_shoulders_are_visible():
    mask = body((50, 100, 950, 740))
    band = name_on(mask)
    assert em_box(band)[1] >= FACE_END and em_box(band)[3] <= 740
    assert covered(mask, band)


def test_a_hole_in_the_body_moves_the_name():
    mask = body((50, 100, 950, H))
    before = name_on(mask)
    mask[int(before.cy * SCALE) - 2 : int(before.cy * SCALE) + 3, int(before.cx * SCALE)] = False
    after = name_on(mask)
    assert not covered(mask, before)
    assert covered(mask, after)


def test_a_narrow_body_sends_the_name_to_where_it_is_wide():
    mask = body((460, 100, 540, 1000), (200, 1000, 800, H))
    band = name_on(mask)
    assert em_box(band)[1] >= 1000
    assert covered(mask, band)


def test_a_body_narrower_than_the_name_holds_no_name():
    assert name_on(body((460, 100, 540, H))) is None


def test_name_keeps_a_margin_to_the_bottom_edge():
    # The canvas ends inside the shoulders, so the name is pulled down towards the edge.
    height = 740
    band = name_on(body((50, 100, 950, height), height=height))
    assert height - em_box(band)[3] >= 0.6 * band.size - 1


def keywords_on(mask, tone):
    return place_keywords(KEYWORDS, mask.copy(), tone.astype(np.float32), SCALE, FACE, H, H / 230)


def test_keywords_stay_off_the_face_even_where_it_is_the_quietest_spot():
    mask = body((250, 100, 750, 430))  # head only: every spot is equally close to the portrait
    tone = np.indices(mask.shape).sum(axis=0) // 4 % 2  # busy everywhere ...
    x, y, w, h = (int(v * SCALE) for v in FACE)
    tone[y : y + h, x : x + w] = 1  # ... except for the face
    bands = [band for found in keywords_on(mask, tone).values() for band in found]
    assert bands
    for band in bands:
        x0, y0, x1, y1 = em_box(band)
        assert x1 <= FACE[0] or x0 >= FACE[0] + FACE[2] or y1 <= FACE[1] or y0 >= FACE[1] + FACE[3], band


def test_every_keyword_is_there_twice_when_there_is_room():
    mask = body((50, 100, 950, H))
    found = keywords_on(mask, np.full(mask.shape, 0.7))
    assert {k: len(bands) for k, bands in found.items()} == dict.fromkeys(KEYWORDS, 2)
    boxes = [em_box(band) for bands in found.values() for band in bands]
    for i, a in enumerate(boxes):
        for b in boxes[:i]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1], (a, b)


@pytest.mark.parametrize("tier, size", [("name", 60.0), ("keyword", 17.0)])
def test_large_letters_are_drawn_centred_on_their_lane(tmp_path, tier, size):
    levels = engine_levels()
    lane = band_layout(0, Band(300, 100, 250, size), ["HEMINE"], 700, (255, 255, 255), levels, tier)
    svg = write_svg([lane], levels, (600, 200), tmp_path / "lane.svg")
    zoom = 4
    ink = cv2.cvtColor(rasterize_svg(svg, zoom=zoom), cv2.COLOR_RGB2GRAY) > 127
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    assert abs((rows[0] + rows[-1] + 1) / 2 / zoom - 100) <= 0.1 * size
    assert abs((cols[0] + cols[-1] + 1) / 2 / zoom - 300) <= 0.1 * size


def small_render(out, name, words="portrait, light, shadow, memory"):
    return render_portrait(photo_path("frederick_douglass"), words, out, RenderOptions(name=name, long_edge=300))


@pytest.mark.parametrize("name", ["Light", "Grace Light"])
def test_a_keyword_that_is_a_name_word_gives_its_place_to_the_next(tmp_path, name):
    tiers = small_render(tmp_path, name).report["tiers"]
    assert list(tiers["keywords"]) == ["PORTRAIT", "SHADOW", "MEMORY"]


def test_keywords_are_smaller_than_the_name_on_a_small_canvas(tmp_path):
    layouts = small_render(tmp_path, "Mae", "sun, sky, sea").layouts
    name, keywords = ([line for line in layouts if line.tier == t] for t in ("name", "keyword"))
    assert texts(name) == ["MAE"] and keywords
    assert max(sizes(keywords)) < min(sizes(name))


def test_a_name_the_font_cannot_draw_is_reported_with_a_reason(tmp_path):
    result = small_render(tmp_path, "李小龍")
    assert [line for line in result.layouts if line.tier == "name"] == []
    row = result.report["tiers"]["name"]
    assert (row["placed"], row["font_px"]) == (False, None)
    assert isinstance(row["reason"], str) and row["reason"].strip()
