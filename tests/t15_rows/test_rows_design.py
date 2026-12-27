"""--design rows: the masked halftone's straight rows, with a large name and large keywords. A product style, not gated."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from glyphforge import app, cli, pipeline
from glyphforge.baselines import halftone
from glyphforge.pipeline import RenderOptions, load_canvas, render_portrait
from glyphforge.prep.faces import detect_faces
from glyphforge.render import InputError, render
from glyphforge.svg.parse import parse_svg_text
from glyphforge.svg.raster import rasterize_svg
from glyphforge.svg.write import write_svg
from glyphforge.textfit.layout import _Advance
from glyphforge.words.profile import build_profile
from scripts.evaluate import is_gated
from tests.t12_cli import t12_helpers as h

PHOTO = h.photo_path(h.PHOTO)
NAME = "Ada Lovelace"


def draw(out, **options):
    result = render_portrait(PHOTO, h.TEXT, out, RenderOptions(design="rows", **options))
    return SimpleNamespace(result=result, layouts=result.layouts, out=out)


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    return draw(tmp_path_factory.mktemp("rows"), name=NAME)


@pytest.fixture(scope="module")
def outlined(tmp_path_factory):
    return draw(tmp_path_factory.mktemp("outlined"), name=NAME, outline=True)


@pytest.fixture(scope="module")
def face():
    return detect_faces(load_canvas(PHOTO, 1400))[0].box


def tier(drawn, name):
    return [q for q in drawn.layouts if q.tier == name]


def letters(lines):
    """(x, y, size, fill) of every letter, where x is the start of its word."""
    return [
        (q.points[0, 0] + w.offset, q.points[0, 1], g.size, g.fill) for q in lines for w in q.words for g in w.glyphs
    ]


def box(line):
    """What the line's text covers: x0, y0, x1, y1, with capitals reaching 0.4 em from the centre line."""
    size = max(g.size for w in line.words for g in w.glyphs)
    x, y = line.points[0]
    last = line.words[-1]
    return x + line.words[0].offset, y - 0.4 * size, x + last.offset + last.length, y + 0.4 * size


def in_face(line, face):
    x0, y0, x1, y1 = box(line)
    return x1 > face[0] and x0 < face[0] + face[2] and y1 > face[1] and y0 < face[1] + face[3]


def test_without_large_text_it_is_the_halftone(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "main_words", lambda *_: [])
    mine = draw(tmp_path / "rows")
    words = [w for unit in build_profile(keywords=h.TEXT).stream for w in unit.split()]
    mask = halftone.engine_mask(PHOTO)
    theirs = halftone._render(load_canvas(PHOTO, 1400), words, mask, tmp_path, "control")
    assert letters(mine.layouts) == letters(theirs.lines)


def test_body_text_is_level_and_the_rows_are_evenly_spaced(rows):
    body = tier(rows, "body")
    assert all(np.ptp(q.points[:, 1]) == 0 for q in body)
    steps = np.diff(sorted({q.points[0, 1] for q in body})) / 14.0
    assert np.allclose(steps, np.round(steps))


def test_the_name_is_drawn_once_whole_and_below_the_face(rows, face):
    (name,) = tier(rows, "name")
    assert [w.text for w in name.words] == ["ADA", "LOVELACE"]
    x0, y0, x1, y1 = box(name)
    assert y0 >= face[1] + face[3]
    mask = np.array(Image.open(rows.out / "mask.png").convert("L")) > 0
    assert mask[int(y0) : int(y1) + 1, int(x0) : int(x1) + 1].all()
    in_svg = [run for run in parse_svg_text(rows.result.svg_path) if [w.text for w in run.words] == ["ADA", "LOVELACE"]]
    assert len(in_svg) == 1 and in_svg[0].words[0].font_size >= 16


def test_nothing_is_written_over_the_large_text(rows):
    large = [box(q) for q in tier(rows, "name") + tier(rows, "keyword")]
    assert len(large) >= 4
    for x0, y0, x1, y1 in large:
        for q in tier(rows, "body"):
            a0, b0, a1, b1 = box(q)
            assert a1 <= x0 or a0 >= x1 or b1 <= y0 or b0 >= y1


def test_keywords_are_larger_than_the_text_around_them_and_off_the_face(rows, face):
    keywords = tier(rows, "keyword")
    assert {" ".join(w.text for w in q.words) for q in keywords} == set(
        pipeline.main_words(build_profile(keywords=h.TEXT), 3)
    )
    body = max(size for _, _, size, _ in letters(tier(rows, "body")))
    assert min(size for _, _, size, _ in letters(keywords)) >= 1.15 * body
    assert not any(in_face(q, face) for q in keywords)


def test_large_text_does_not_change_the_rows_across_the_face(rows, face, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "main_words", lambda *_: [])
    bare = draw(tmp_path / "bare")

    def across(drawn):
        return [q.points.tolist() for q in tier(drawn, "body") if in_face(q, face)]

    assert across(rows) == across(bare) and len(across(bare)) > 10


def test_the_outline_is_off_by_default_and_lights_the_edge_but_not_the_face(rows, outlined, face):
    assert RenderOptions().outline is False
    mask = np.array(Image.open(rows.out / "mask.png").convert("L")) > 0
    padded = np.pad(mask, 40, mode="edge").astype(np.uint8)
    depth = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[40:-40, 40:-40]
    advance = _Advance()

    def dimmest(drawn, wanted):
        """The darkest letter in a zone. A letter's brightness is chosen where it starts."""
        found = []
        for line in tier(drawn, "body"):
            y = int(line.points[0, 1])
            for word in line.words:
                x = line.points[0, 0] + word.offset
                level = None
                for g in word.glyphs:
                    i = min(mask.shape[1] - 1, int(x))
                    in_box = face[0] <= x <= face[0] + face[2] and face[1] <= y <= face[1] + face[3]
                    zone = "face" if in_box else "edge" if depth[y, i] < 11 else "inside" if depth[y, i] > 17 else ""
                    if zone == wanted and g.level != level:  # a letter may keep the level of the one before it
                        found.append(g.fill[0])
                    level = g.level
                    x += advance(g.char, pipeline.tone_levels()[g.level].weight, g.size)
        return min(found)

    assert dimmest(outlined, "edge") > 1.5 * dimmest(rows, "edge")
    assert dimmest(outlined, "inside") == dimmest(rows, "inside")
    assert dimmest(outlined, "face") == dimmest(rows, "face")


def test_the_svg_has_text_and_a_background_only(rows, outlined):
    for drawn in (rows, outlined):
        svg = drawn.result.svg_path.read_text(encoding="utf-8")
        assert not any(tag in svg for tag in ("<image", "<filter", "<pattern", "data:image"))


def test_the_report_names_the_design(rows):
    assert rows.result.report["design"] == "rows"
    assert rows.result.report["tiers"]["name"]["placed"] and rows.result.report["line_spacing_px"] == 14


@pytest.mark.parametrize(
    "options, message",
    [
        ({"design": "rows", "mode": "outline"}, "needs the named design"),
        ({"design": "rows", "mode": "body"}, "needs the named design"),
        ({"design": "named", "outline": True}, "needs the rows design"),
        ({"design": "plain", "outline": True}, "needs the rows design"),
    ],
)
def test_choices_that_do_not_go_together_are_refused(options, message):
    with pytest.raises(ValueError, match=message):
        RenderOptions(**options)


def test_it_is_not_gated():
    assert not is_gated("streamlines", True, "both", "mono", "lower", 0.0, design="rows")


@pytest.mark.parametrize("canvas", ["9x16", "16x9"])
def test_other_canvases_have_the_exact_size_and_the_name(canvas, tmp_path):
    result = render(
        PHOTO, h.TEXT, tmp_path / "r.svg", canvas=canvas, options=RenderOptions(design="rows", name=NAME), png=True
    )
    assert Image.open(result.png_path).size == tuple(h.presets()[canvas])
    assert sum(q.tier == "name" for q in result.layouts) == 1


def test_the_command_line_and_the_web_page_pass_the_choice_on(tmp_path, monkeypatch, capsys):
    seen = []

    def fake(*_, options, **__):
        seen.append((options.design, options.outline))
        return SimpleNamespace(svg_path="s", png_path=None, report={"notes": []})

    monkeypatch.setattr(cli, "render", fake)
    monkeypatch.setattr(app, "render", fake)
    words = tmp_path / "w.txt"
    words.write_text("light")
    command = ["render", "p.jpg", "--text", str(words), "--design"]
    assert cli.main([*command, "rows"]) == 0 and cli.main([*command, "rows", "--outline"]) == 0
    app.generate("p.jpg", "light", design="rows", outline=True)
    assert seen == [("rows", False), ("rows", True), ("rows", True)]
    capsys.readouterr()
    assert cli.main([*command, "plain", "--outline"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and err.count("\n") == 1
    with pytest.raises(InputError):
        app.generate("p.jpg", "light", outline=True)


@pytest.mark.parametrize("photo", ["abraham_lincoln", "mae_jemison", "frederick_douglass"])
def test_the_outline_never_changes_the_brightness_asked_for_in_the_face_box(photo, tmp_path, monkeypatch):
    tones = []
    real = pipeline.layout_text

    def spy(lines, words, tone_at, *rest, **more):
        tones.append(tone_at)
        return real(lines, words, tone_at, *rest, **more)

    monkeypatch.setattr(pipeline, "layout_text", spy)
    path = h.photo_path(photo)
    for outline in (False, True):
        options = RenderOptions(design="rows", outline=outline, write_png=False)
        render_portrait(path, h.TEXT, tmp_path / str(outline), options)
    x, y, w, ht = detect_faces(load_canvas(path, 1400))[0].box
    points = [(px, py) for px in np.linspace(x, x + w, 120) for py in np.linspace(y, y + ht, 120)]
    assert [tones[0](*p) for p in points] == [tones[-1](*p) for p in points]


def test_accents_and_tails_of_the_name_do_not_touch_the_rows(tmp_path):
    result = render_portrait(
        h.photo_path("kalpana_chawla"), h.TEXT, tmp_path, RenderOptions(design="rows", name="Jacques Çelik Édith")
    )

    def ink(lines, name):
        svg = write_svg(lines, pipeline.tone_levels(), tuple(result.report["canvas"]), tmp_path / f"{name}.svg")
        return rasterize_svg(svg).max(axis=2) > 40

    name = [q for q in result.layouts if q.tier == "name"]
    assert name
    assert not (ink(name, "n") & ink([q for q in result.layouts if q.tier == "body"], "b")).any()


def test_keywords_grow_with_the_rows(tmp_path):
    drawn = draw(tmp_path, line_scale=1.5, write_png=False)
    body = max(size for _, _, size, _ in letters(tier(drawn, "body")))
    assert tier(drawn, "keyword") and all(size >= 1.1 * body for _, _, size, _ in letters(tier(drawn, "keyword")))


def test_the_web_page_sends_its_fields_in_the_order_generate_takes_them(monkeypatch):
    sent = []

    class Field:
        """Stands in for every Gradio class; Gradio itself is an optional install."""

        def __init__(self, *_, label="", **__):
            self.label = label

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def click(self, _fn, inputs, _outputs):
            sent.extend(field.label for field in inputs)

    fake = ModuleType("gradio")
    fake.__getattr__ = lambda _name: Field
    monkeypatch.setitem(sys.modules, "gradio", fake)
    app.build_app()
    starts = {
        "canvas": "Canvas",
        "name": "Name (",
        "mode": "Fill",
        "color": "Color",
        "name_position": "Name position",
        "design": "Design",
        "outline": "Brighter edge",
    }
    assert list(inspect.signature(app.generate).parameters)[2 : 2 + len(starts)] == list(starts)
    expected = ["Photo", "Words", *starts.values()]
    assert len(sent) == len(expected) and all(label.startswith(start) for label, start in zip(sent, expected))
