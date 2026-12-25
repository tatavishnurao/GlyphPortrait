"""Shared renders for the folder. Each is made once for all pytest-xdist workers, with the network blocked."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import t12_helpers as h


@pytest.fixture(scope="session")
def shared(tmp_path_factory, request):
    base = tmp_path_factory.getbasetemp()
    folder = (base.parent if hasattr(request.config, "workerinput") else base) / "t12_shared"
    return lambda name, make: h.once(folder, name, make)


@pytest.fixture(scope="session")
def text_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("t12_text") / "story.txt"
    path.write_text(h.TEXT, encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def draw(shared):
    """draw(canvas, photo, fast) -> what render() returned and what reached the engine."""

    def make(work: Path, canvas: str, photo: str, fast: bool) -> SimpleNamespace:
        from glyphforge.render import render

        svg = work / "out.svg"
        with h.no_network() as attempts, h.probe(fast) as seen:
            result = render(h.photo_path(photo), h.TEXT, svg, canvas=canvas, png=True)
        return SimpleNamespace(
            canvas=canvas,
            photo=h.photo_path(photo),
            expected_svg=svg,
            svg=result.svg_path,
            png=result.png_path,
            report=result.report,
            network=attempts,
            options=seen.options,
            engine_input=seen.photos[-1],
            downloads=seen.downloads,
        )

    def draw(canvas: str, photo: str | None = None, fast: bool = True) -> SimpleNamespace:
        photo = photo or h.PRESET_PHOTOS.get(canvas, h.PHOTO)
        name = f"{canvas}_{photo}_{'fast' if fast else 'full'}"
        return shared(name, lambda work: make(work, canvas, photo, fast))

    return draw


@pytest.fixture(scope="session")
def default_render(draw):
    """The 4x5 portrait with no options at all, tone correction included: the gated engine."""
    return draw("4x5", fast=False)


@pytest.fixture
def run_cli(capsys):
    """Run the CLI in this process, network blocked. ``stderr`` is what the user sees on failure."""

    def run(*argv: object, fast: bool = True) -> SimpleNamespace:
        from glyphforge.cli import main

        capsys.readouterr()
        with h.no_network() as attempts, h.probe(fast) as seen:
            code = main([str(a) for a in argv])
        captured = capsys.readouterr()
        return SimpleNamespace(code=code, out=captured.out, stderr=captured.err, network=attempts, seen=seen)

    return run
