"""What reaches the engine: the gated settings, no download request, and no network at all."""

from dataclasses import asdict

import pytest
import t12_helpers as h

from glyphforge.pipeline import RenderOptions

NOT_SETTINGS = {
    "mask_path",  # the mask made on the whole photo may be handed over
    "allow_mask_warnings",  # and it already passed the mask gate there
    "write_png",
}


def test_the_default_render_uses_the_gated_settings(default_render):
    """The frozen gate ran RenderOptions() on a 1400 px canvas; the product must not differ from what was measured."""
    gated = {**asdict(RenderOptions()), "allow_download": False}
    used = default_render.options[-1]
    assert {k: v for k, v in used.items() if k not in NOT_SETTINGS} == {
        k: v for k, v in gated.items() if k not in NOT_SETTINGS
    }
    assert used["wash"] == 0.0 and used["long_edge"] == 1400
    assert max(default_render.engine_input.shape[:2]) == 1400
    assert len(default_render.report["tone_error_rms"]) == RenderOptions().tone_loops + 1


def test_the_gated_canvas_holds_for_every_shape(draw):
    for canvas in ("16x9", "9x16"):
        assert max(draw(canvas).engine_input.shape[:2]) == 1400


def test_the_render_never_asks_for_a_download(default_render, draw):
    for case in (default_render, draw("16x9")):
        assert case.network == []
        assert case.downloads and not any(case.downloads)
        assert case.options[-1]["allow_download"] is False


def test_a_caller_cannot_switch_downloads_on(tmp_path):
    from glyphforge.prep.checks import PrepError
    from glyphforge.render import render

    class Stop(Exception):
        pass

    with h.no_network() as attempts, h.probe(fast=True) as seen, pytest.MonkeyPatch.context() as patch:
        from glyphforge.prep import segment

        def stop(rgb, allow_download):
            seen.downloads.append(allow_download)
            raise Stop

        patch.setattr(segment, "_pphumanseg_prob", stop)
        with pytest.raises((Stop, PrepError)):
            render(h.photo_path(h.PHOTO), h.TEXT, tmp_path / "o.svg", options=RenderOptions(allow_download=True))
    assert seen.downloads == [False] and not attempts


def test_without_the_person_model_it_falls_back_and_says_so(run_cli, text_file, tmp_path, monkeypatch):
    from glyphforge.models import MODELS, model_path

    face_model = model_path("yunet", download=False)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / MODELS["yunet"].filename).symlink_to(face_model)
    monkeypatch.setenv("GLYPHPORTRAIT_MODEL_DIR", str(tmp_path / "models"))
    svg = tmp_path / "out.svg"
    run = run_cli("render", h.photo_path(h.PHOTO), "--text", text_file, "-o", svg)
    assert run.network == [] and run.code == 0 and svg.exists(), run.stderr
    lines = run.stderr.strip().splitlines()
    assert len(lines) == 1 and "model" in lines[0] and not lines[0].startswith("error:"), run.stderr


def test_without_any_model_it_stops_and_downloads_nothing(run_cli, text_file, tmp_path, monkeypatch):
    from glyphforge.prep import faces

    monkeypatch.setenv("GLYPHPORTRAIT_MODEL_DIR", str(tmp_path / "no_models"))
    faces._detector_model.cache_clear()
    try:
        run = run_cli("render", h.photo_path(h.PHOTO), "--text", text_file, "-o", tmp_path / "out.svg")
    finally:
        faces._detector_model.cache_clear()
    assert run.network == []
    assert run.code == 2 and run.stderr.startswith("error: "), run.stderr
    assert not (tmp_path / "out.svg").exists() and not (tmp_path / "no_models").exists()
