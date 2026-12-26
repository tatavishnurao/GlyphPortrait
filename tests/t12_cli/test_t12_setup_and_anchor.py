"""``glyph setup``, the bottom anchor of the canvas fit, and the advice in the mask error."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest
import t12_helpers as h

from glyphforge import cli, models, render
from glyphforge.canvas.fit import fit_canvas, load_presets

IMAGE = (1200, 1600)
CUT = (200.0, 400.0, 800.0, 1200.0)  # reaches the photo's bottom edge
WHOLE = (200.0, 300.0, 800.0, 1200.0)  # ends 100 px above it


# --- glyph setup ---


@pytest.fixture
def zoo(monkeypatch, tmp_path):
    """An empty model folder and a fake download site. Returns (folder, urls fetched, files on the site)."""
    folder, fetched, site = tmp_path / "models", [], {}
    specs = {}
    for name, spec in models.MODELS.items():
        site[spec.url] = f"weights of {name}".encode()
        digest = hashlib.sha256(site[spec.url]).hexdigest()
        specs[name] = models.ModelSpec(spec.filename, spec.url, digest, spec.license)

    def download(url, target):
        fetched.append(url)
        Path(target).write_bytes(site[url])

    monkeypatch.setattr(models, "MODELS", specs)
    monkeypatch.setattr(cli, "MODELS", specs)
    monkeypatch.setattr(models, "_BUNDLED_DIR", tmp_path / "no-bundled-models")
    monkeypatch.setattr(models.urllib.request, "urlretrieve", download)
    monkeypatch.setenv("GLYPHPORTRAIT_MODEL_DIR", str(folder))
    monkeypatch.delenv("GLYPHPORTRAIT_OFFLINE", raising=False)
    return folder, fetched, site


def test_setup_fetches_only_what_render_needs_and_only_once(zoo, capsys):
    folder, fetched, _ = zoo
    assert cli.main(["setup"]) == 0
    first = capsys.readouterr().out
    needed = [models.MODELS[name] for name in ("yunet", "pphumanseg")]
    assert fetched == [spec.url for spec in needed]
    assert sorted(p.name for p in folder.iterdir()) == sorted(spec.filename for spec in needed)
    lines = first.splitlines()
    assert len(lines) == 2
    for line, spec in zip(lines, needed):
        assert spec.filename in line and " MB " in line and spec.license in line and str(folder / spec.filename) in line

    assert cli.main(["setup"]) == 0
    assert capsys.readouterr().out == first
    assert len(fetched) == 2, "the second run downloaded again"


def test_setup_all_fetches_every_model(monkeypatch, tmp_path, capsys):
    fetched = []

    def fake(name):
        fetched.append(name)
        path = tmp_path / name
        path.write_bytes(b"x")
        return path

    monkeypatch.setattr(cli, "model_path", fake)
    assert cli.main(["setup"]) == 0 and sorted(fetched) == ["pphumanseg", "yunet"]
    fetched.clear()
    assert cli.main(["setup", "--all"]) == 0 and sorted(fetched) == sorted(cli.MODELS)


def test_setup_refuses_a_file_with_the_wrong_hash(zoo, capsys):
    folder, _, site = zoo
    site[models.MODELS["yunet"].url] = b"something else"
    assert cli.main(["setup"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and err.count("\n") == 1 and "checksum" in err
    assert not list(folder.iterdir())


def test_setup_without_a_network_is_one_error_line(zoo, monkeypatch, capsys):
    def offline(*_):
        raise OSError("no route to host")

    monkeypatch.setattr(models.urllib.request, "urlretrieve", offline)
    assert cli.main(["setup"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and err.count("\n") == 1 and "no route to host" in err


def test_render_without_models_points_to_setup_and_downloads_nothing(zoo, capsys, tmp_path):
    _, fetched, _ = zoo
    svg = tmp_path / "out.svg"
    code = cli.main(["render", str(h.photo_path(h.PHOTO)), "--text", str(h.EVAL / "words.txt"), "-o", str(svg)])
    err = capsys.readouterr().err
    assert code == 2 and err.startswith("error: ") and err.count("\n") == 1 and "run: glyph setup" in err
    assert not fetched and not svg.exists()


# --- the bottom anchor ---


@pytest.mark.parametrize("canvas", sorted(load_presets()))
def test_a_cut_subject_runs_off_the_bottom(canvas):
    fit = fit_canvas(IMAGE, CUT, canvas, anchor_bottom=True)
    bx, by, bw, bh = fit.view_box
    x, y, w, height = CUT
    assert by + bh == pytest.approx(IMAGE[1])
    assert fit.padding[3] == pytest.approx(0.0, abs=1e-9)
    assert bx <= x and by <= y and bx + bw >= x + w  # still whole
    assert fit.size[0] / bw == pytest.approx(fit.size[1] / bh, rel=1e-12)  # still one scale


@pytest.mark.parametrize("canvas", sorted(load_presets()))
def test_the_anchor_changes_nothing_else(canvas):
    assert fit_canvas(IMAGE, WHOLE, canvas, anchor_bottom=True) == fit_canvas(IMAGE, WHOLE, canvas)
    # Without the anchor a cut subject keeps the T5 result, worked out here by hand: 8% of 1200 = 96 px on all sides.
    out_w, out_h = load_presets()[canvas]
    height = max(1200 + 2 * 96, (800 + 2 * 96) * out_h / out_w)
    top = 1600 - height if height <= 1600 else (1600 - height) / 2
    x, y, width, tall = fit_canvas(IMAGE, CUT, canvas).view_box
    assert (y, tall) == pytest.approx((top, height)) and width == pytest.approx(height * out_w / out_h)


@pytest.mark.parametrize("anchor", [False, True])
def test_a_subject_with_room_around_it_is_centred(anchor):
    # By hand: 8% of 1900 = 152 px of margin, so 1804 px wide, and 1804 * 5 / 4 = 2255 px high, around (1450, 1450).
    fit = fit_canvas((3000, 3000), (700.0, 500.0, 1500.0, 1900.0), "4x5", anchor_bottom=anchor)
    assert fit.view_box == pytest.approx((548.0, 322.5, 1804.0, 2255.0))


def test_the_default_still_pads_below():
    assert fit_canvas(IMAGE, CUT, "9x16").padding[3] > 0


@pytest.mark.parametrize("canvas", ["9x16", "a4", "2x3", "4x5"])  # 2x3 and a4 end part of a pixel after the photo
def test_the_engine_gets_a_person_that_reaches_the_canvas_edge(canvas, monkeypatch, tmp_path):
    """A gap of even one row would draw a false outline along the bottom."""

    class Stop(Exception):
        pass

    seen = {}

    def engine(photo, text, out, options):
        seen["photo"], seen["mask"] = (cv2.imread(str(p), 0) for p in (photo, options.mask_path))
        raise Stop

    monkeypatch.setattr(render, "render_portrait", engine)
    with pytest.raises(Stop):
        render.render(h.photo_path("mae_jemison"), "word", tmp_path / "out.svg", canvas=canvas)
    assert (seen["mask"][-1] > 127).mean() > 0.2
    assert seen["photo"][-1].any()
    assert not np.any(seen["mask"][0] > 127)


def test_an_object_that_passes_for_a_face_after_the_crop_is_hidden(monkeypatch, tmp_path):
    """At 4x5 the detector takes the helmet in this photo for a face larger than the real one."""
    from glyphforge.prep.checks import check_photo
    from glyphforge.prep.faces import detect_faces

    class Stop(Exception):
        pass

    seen = {}

    def engine(photo, text, out, options):
        seen["photo"] = cv2.cvtColor(cv2.imread(str(photo)), cv2.COLOR_BGR2RGB)
        seen["mask"] = cv2.imread(str(options.mask_path), 0) > 127
        raise Stop

    def crop():
        with pytest.raises(Stop):
            render.render(h.photo_path("mae_jemison"), "word", tmp_path / "out.svg", canvas="4x5")
        return seen["photo"], seen["mask"]

    monkeypatch.setattr(render, "render_portrait", engine)
    hidden, mask = crop()
    monkeypatch.setattr(render, "_hide_false_faces", lambda photo, mask, face: photo)
    plain, _ = crop()
    assert len(detect_faces(plain)) == 2, "the case is gone: choose another photo"
    faces = detect_faces(hidden)
    check_photo(hidden, faces)
    assert len(faces) == 1
    assert np.array_equal(hidden[mask], plain[mask]), "the person's own pixels changed"


# --- the mask error ---


def test_the_mask_error_gives_no_advice_that_glyph_cannot_follow(monkeypatch, capsys, tmp_path):
    """The real message, made by the real segmentation code with a mask gate that refuses everything."""
    from glyphforge.prep import segment

    real = segment.evaluate_portrait_mask

    def refuse(mask, boxes=None):
        return {**real(mask, boxes), "mask_quality_status": "warning", "mask_quality_warnings": ["refused"]}

    monkeypatch.setattr(segment, "evaluate_portrait_mask", refuse)
    svg = tmp_path / "out.svg"
    code = cli.main(["render", str(h.photo_path(h.PHOTO)), "--text", str(h.EVAL / "words.txt"), "-o", str(svg)])
    err = capsys.readouterr().err
    assert code == 2 and err.startswith("error: No subject mask passed") and err.count("\n") == 1
    assert "--mask" not in err and not svg.exists()
