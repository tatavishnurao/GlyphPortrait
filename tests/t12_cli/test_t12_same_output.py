"""One render function: the command line, the web page and a second run give the same bytes."""

import inspect
from pathlib import Path

import numpy as np
import pytest
import t12_helpers as h
from PIL import Image

CHOICES = {"name": "Ada Lovelace", "mode": "body", "color": "photo", "name_position": "chest"}


@pytest.fixture(scope="session")
def cli_default(shared, text_file):
    """The shortest real command, in its own process with another hash seed."""

    def make(work: Path) -> dict:
        svg = work / "cli.svg"
        run = h.cli_process(["render", str(h.photo_path(h.PHOTO)), "--text", str(text_file), "--png", "-o", str(svg)])
        return {**run, "svg": svg}

    return shared("cli_default", make)


def _generate(canvas: str, **choices: str) -> tuple[Path, Path]:
    from glyphforge.app import generate

    with h.no_network() as attempts:
        svg, png, *_ = generate(str(h.photo_path(h.PHOTO)), h.TEXT, canvas, **choices)
    assert not attempts
    return Path(svg), Path(png)


def test_the_default_command_equals_render(cli_default, default_render):
    assert cli_default["code"] == 0
    assert cli_default["svg"].read_bytes() == default_render.svg.read_bytes()
    assert cli_default["svg"].with_suffix(".png").read_bytes() == default_render.png.read_bytes()


def test_generate_with_the_defaults_uses_the_command_defaults(cli_default, monkeypatch):
    """Equal options are enough here: the test below compares the bytes. The render stops before the slow part."""
    from glyphforge import pipeline
    from glyphforge.app import generate

    class Stop(Exception):
        pass

    def stop(*_, **__):
        raise Stop

    monkeypatch.setattr(pipeline, "tone_map", stop)
    with h.probe() as seen, pytest.raises(Stop):
        generate(str(h.photo_path(h.PHOTO)), h.TEXT, "4x5", "", "both", "mono", "lower")
    ignored = {"mask_path", "write_png"}  # mask_path is a temporary file name
    command = {k: v for k, v in cli_default["options"][-1].items() if k not in ignored}
    assert {k: v for k, v in seen.options[-1].items() if k not in ignored} == command


def test_every_choice_reaches_the_engine_from_both_sides(text_file, tmp_path, run_cli):
    svg = tmp_path / "cli.svg"
    flags = [str(part) for key, value in CHOICES.items() for part in (f"--{key.replace('_', '-')}", value)]
    run = run_cli("render", h.photo_path(h.PHOTO), "--text", text_file, "--canvas", "1x1", *flags, "-o", svg)
    assert run.code == 0, run.stderr
    assert {**run.seen.options[-1], **CHOICES} == run.seen.options[-1]
    assert not svg.with_suffix(".png").exists(), "a PNG was written without --png"
    with h.probe(fast=True) as seen:
        web_svg, web_png = _generate("1x1", **CHOICES)
    assert {**seen.options[-1], **CHOICES} == seen.options[-1]
    assert web_svg.read_bytes() == svg.read_bytes()
    assert np.array(Image.open(web_png)).shape == (*h.presets()["1x1"][::-1], 3)


def test_signatures():
    from glyphforge.app import generate
    from glyphforge.cli import main
    from glyphforge.pipeline import RenderOptions
    from glyphforge.render import render

    wanted = ["photo_path", "text", "canvas", "name", "mode", "color", "name_position", "design"]
    assert list(inspect.signature(generate).parameters)[: len(wanted)] == wanted
    params = inspect.signature(render).parameters
    assert list(params) == ["photo", "text", "out_svg", "canvas", "options", "png"]
    assert params["canvas"].default == "4x5" and params["png"].default is False
    assert params["options"].default in (None, RenderOptions())
    assert list(inspect.signature(main).parameters) == ["argv"]
