"""Hero name, keyword tier and body tier in the engine, on two evaluation photos."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageFont

from glyphforge.gate.amendment import photo_readability
from glyphforge.pipeline import RenderOptions, load_canvas, render_portrait
from glyphforge.prep.faces import detect_faces
from glyphforge.svg.fonts import BUNDLED_FAMILY, resolve_font_file
from glyphforge.words.profile import build_profile

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "data" / "eval"
KEYWORDS = (EVAL / "words.txt").read_text(encoding="utf-8")
TOP3 = ["PORTRAIT", "LIGHT", "SHADOW"]
PHOTOS = {"mae_jemison": "Mae Jemison", "frederick_douglass": "Frederick Douglass"}
READABLE_PX = 11  # the recognizer reads about 0.81 of words at this size and none at lane size
# About 280 characters: wider than the canvas at any readable size.
LONG_NAME = " ".join(["Maximiliana Wolfeschlegelsteinhausenbergerdorff Konstantinopolitanskaya"] * 4)


def photo_path(photo):
    return EVAL / "images" / f"{photo}.jpg"


def render(photo, name, out):
    result = render_portrait(photo_path(photo), KEYWORDS, out, RenderOptions(name=name))
    mask = np.array(Image.open(out / "mask.png")) > 127
    return SimpleNamespace(photo=photo, name=name, out=out, result=result, layouts=result.layouts, mask=mask)


@pytest.fixture(scope="module", params=list(PHOTOS))
def named(request, tmp_path_factory):
    return render(request.param, PHOTOS[request.param], tmp_path_factory.mktemp(request.param))


@pytest.fixture(scope="module")
def nameless(tmp_path_factory):
    return render("frederick_douglass", "", tmp_path_factory.mktemp("nameless"))


@pytest.fixture(scope="module")
def no_room(tmp_path_factory):
    return render("mae_jemison", LONG_NAME, tmp_path_factory.mktemp("no_room"))


def tier(rendered, name):
    return [layout for layout in rendered.layouts if layout.tier == name]


def sizes(layouts):
    return [g.size for layout in layouts for word in layout.words for g in word.glyphs]


def texts(layouts):
    return [word.text for layout in layouts for word in layout.words]


def on_lane(layout, s):
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(layout.points, axis=0).T))])
    assert np.max(s) <= arc[-1] + 0.05, "text runs past the end of its lane"
    return np.column_stack([np.interp(s, arc, layout.points[:, 0]), np.interp(s, arc, layout.points[:, 1])])


def centre_line(layout):
    """The lane under the text, from the first glyph to the last, every half pixel."""
    start, end = layout.words[0].offset, layout.words[-1].offset + layout.words[-1].length
    return on_lane(layout, np.append(np.arange(start, end, 0.5), end))


FONT = ImageFont.truetype(str(resolve_font_file(BUNDLED_FAMILY, 700)), 100)


def glyph_centres(layouts):
    """Glyph centres, from each word's own offset and length and the relative advances of its letters."""
    out = []
    for layout in layouts:
        s = []
        for word in layout.words:
            advance = np.array([FONT.getlength(g.char) * g.size for g in word.glyphs])
            s.extend(word.offset + (np.cumsum(advance) - advance / 2) * word.length / advance.sum())
        out.append(on_lane(layout, np.array(s)))
    return np.vstack(out)


def clearance(centres, layout):
    line = centre_line(layout)
    near = np.full(len(centres), np.inf)
    for chunk in np.array_split(line, max(1, len(line) // 100)):
        d = np.hypot(centres[:, None, 0] - chunk[None, :, 0], centres[:, None, 1] - chunk[None, :, 1])
        near = np.minimum(near, d.min(axis=1))
    return float(near.min())


def test_hero_is_one_lane_with_the_name_in_order(named):
    (hero,) = tier(named, "name")
    assert [w.text for w in hero.words] == named.name.upper().split()
    line = centre_line(hero)
    assert line[-1, 0] - line[0, 0] > 0.8 * len(line) * 0.5  # upright and mostly level


def test_hero_is_on_the_body_below_the_face_and_on_screen(named):
    (hero,) = tier(named, "name")
    half = max(sizes([hero])) / 2
    x, y = centre_line(hero).T
    h, w = named.mask.shape
    _, face_y, _, face_h = detect_faces(load_canvas(photo_path(named.photo), 1400))[0].box
    assert y.min() - half >= face_y + face_h
    assert x.min() >= 0 and x.max() < w and y.max() + half <= h
    assert named.mask[y.astype(int), x.astype(int)].all()


def test_top_three_keywords_have_their_own_larger_tier(named):
    keywords = tier(named, "keyword")
    assert set(texts(keywords)) == set(TOP3)
    body = sizes(tier(named, "body"))
    assert len(body) > 5000
    assert min(sizes(keywords)) > max(body)
    assert min(sizes(tier(named, "name"))) >= READABLE_PX > max(body)


def test_body_keeps_clear_of_hero_and_keywords(named):
    body = glyph_centres(tier(named, "body"))
    big = tier(named, "name") + tier(named, "keyword")
    assert len(big) >= 4
    for layout in big:
        # 0.5 px: rounding in the reconstructed glyph centres.
        assert clearance(body, layout) >= max(sizes([layout])) / 2 - 0.5, texts([layout])


def test_keywords_do_not_run_through_the_hero(named):
    (hero,) = tier(named, "name")
    assert clearance(glyph_centres(tier(named, "keyword")), hero) >= max(sizes([hero])) / 2 - 0.5


def test_body_uses_the_word_profile(named):
    profile = build_profile(name=named.name, keywords=KEYWORDS)
    stream = {w for unit in profile.stream for w in unit.split()}
    assert set(texts(tier(named, "body"))) == stream
    assert set(named.name.upper().split()) | {"PORTRAIT", "HEART"} <= stream


def test_report_gives_the_size_of_each_tier(named):
    tiers = named.result.report["tiers"]
    assert tiers["name"]["placed"] is True
    hero = sizes(tier(named, "name"))
    assert min(hero) - 0.5 <= tiers["name"]["font_px"] <= max(hero) + 0.5
    assert set(tiers["keywords"]) == set(TOP3)
    for word, font_px in tiers["keywords"].items():
        placed = sizes([layout for layout in tier(named, "keyword") if word in texts([layout])])
        assert min(placed) - 0.5 <= font_px <= max(placed) + 0.5, word


def test_name_and_keywords_are_readable_at_1x(named):
    row = photo_readability(
        photo_path(named.photo), named.result.svg_path, named.out / "mask.png", named.name, KEYWORDS
    )
    assert row == {"name": True, "keywords": {w.lower(): True for w in TOP3}, "readable": True}


def test_render_is_text_only(named):
    assert "<image" not in named.result.svg_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("named", ["mae_jemison"], indirect=True)
def test_same_seed_gives_the_same_svg(named, tmp_path):
    again = render(named.photo, named.name, tmp_path)
    assert again.result.svg_path.read_bytes() == named.result.svg_path.read_bytes()
    assert again.result.report["tiers"] == named.result.report["tiers"]


def test_no_name_no_hero_but_keywords_stay(nameless):
    assert tier(nameless, "name") == []
    assert nameless.result.report["tiers"]["name"] == {"placed": False, "font_px": None}
    assert set(texts(tier(nameless, "keyword"))) == set(TOP3)
    assert "DOUGLASS" not in texts(nameless.layouts)


def body_light(rendered, outside):
    """Mean brightness of the PNG on the subject, away from the large text of either render."""
    luma = np.array(Image.open(rendered.result.png_path).convert("L"), dtype=float)
    return float(luma[rendered.mask & outside].mean())


@pytest.mark.parametrize("named", ["frederick_douglass"], indirect=True)
def test_the_name_does_not_change_the_tone_of_the_rest_of_the_portrait(named, nameless):
    outside = np.ones(named.mask.shape, bool)
    for rendered in (named, nameless):
        for layout in tier(rendered, "name") + tier(rendered, "keyword"):
            line, size = centre_line(layout), max(sizes([layout]))
            (x0, y0), (x1, y1) = line.min(axis=0) - 1.5 * size, line.max(axis=0) + 1.5 * size
            outside[max(0, int(y0)) : int(y1), max(0, int(x0)) : int(x1)] = False
    assert outside[named.mask].mean() > 0.5
    # Measured 1.000; 1.087 when the tone loop counts the bright name as an error of the body text.
    ratio = body_light(named, outside) / body_light(nameless, outside)
    assert ratio == pytest.approx(1, abs=0.04)
    errors = named.result.report["tone_error_rms"]
    assert errors[-1] < errors[0]


def test_a_name_with_no_room_is_reported_and_the_render_succeeds(no_room):
    assert tier(no_room, "name") == []
    row = no_room.result.report["tiers"]["name"]
    assert (row["placed"], row["font_px"]) == (False, None)
    assert set(row) <= {"placed", "font_px", "reason"}
    assert no_room.result.png_path.exists()
    assert set(texts(tier(no_room, "keyword"))) == set(TOP3)
    assert len(texts(tier(no_room, "body"))) > 1000


def test_engine_does_not_import_the_gate():
    code = "import sys, glyphforge.pipeline; print([m for m in sys.modules if m.startswith('glyphforge.gate')])"
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
