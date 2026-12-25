"""``scripts/evaluate.py --names`` gives every arm the same words. Nothing is rendered here."""

import json
import sys
from types import SimpleNamespace

import pytest

import glyphforge.baselines.halftone as halftone
import glyphforge.pipeline as pipeline
from glyphforge.words.profile import build_profile
from scripts import evaluate

NAMES = {"first": "Ada Lovelace", "second": "Vincent van Gogh"}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run the script on a two-photo set; return (photo id, words text, name option) for each render."""
    set_dir = tmp_path / "set"
    set_dir.mkdir()
    images = [{"id": i, "file": f"{i}.jpg"} for i in NAMES]
    (set_dir / "manifest.json").write_text(json.dumps({"images": images}), encoding="utf-8")
    (set_dir / "names.json").write_text(json.dumps(NAMES), encoding="utf-8")
    calls = []

    def fake(image_path, words_text, out_dir, options=None, **kwargs):
        calls.append((image_path.stem, words_text, getattr(options, "name", None)))
        return SimpleNamespace(svg_path=out_dir / "portrait.svg")

    for module, function in [
        (pipeline, "render_portrait"),
        (halftone, "render_halftone"),
        (halftone, "render_masked_halftone"),
    ]:
        monkeypatch.setattr(module, function, fake)
        monkeypatch.setattr(evaluate, function, fake, raising=False)
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    monkeypatch.setitem(evaluate.SETS, "public", set_dir)
    monkeypatch.setattr(evaluate, "scoring_mask", lambda *a, **k: None)
    monkeypatch.setattr(evaluate, "evaluate_svg", lambda *a, **k: {})

    def go(engine, *extra):
        calls.clear()
        monkeypatch.setattr(sys, "argv", ["evaluate.py", "--engine", engine, "--tag", "t", "--no-report", *extra])
        evaluate.main()
        rows = json.loads((set_dir / "results" / f"{engine}_t.json").read_text(encoding="utf-8"))["per_image"]
        assert [r.get("error") for r in rows] == [None, None]
        return list(calls)

    return go


def test_engine_gets_each_photos_name_as_an_option(run):
    assert run("streamlines", "--names") == [(i, evaluate.WORDS, name) for i, name in NAMES.items()]


@pytest.mark.parametrize("engine", ["halftone", "masked-halftone"])
def test_halftones_get_the_name_in_front_of_the_words(run, engine):
    assert [c[:2] for c in run(engine, "--names")] == [(i, f"{n}, {evaluate.WORDS}") for i, n in NAMES.items()]


def test_all_arms_have_the_same_set_of_words(run):
    engine = {i: build_profile(name=name, keywords=text) for i, text, name in run("streamlines", "--names")}
    for arm in ("halftone", "masked-halftone"):
        for photo, text, _ in run(arm, "--names"):
            words = {w for unit in engine[photo].stream for w in unit.split()}
            assert set(pipeline.word_stream(text, uppercase=True)) == words, (arm, photo)


@pytest.mark.parametrize("engine", ["streamlines", "halftone", "masked-halftone"])
def test_without_the_flag_no_arm_gets_a_name(run, engine):
    assert [(i, text, name or "") for i, text, name in run(engine)] == [(i, evaluate.WORDS, "") for i in NAMES]
