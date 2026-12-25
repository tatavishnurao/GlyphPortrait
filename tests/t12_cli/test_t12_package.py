"""Packaging, the lazy Gradio import, the local-only launcher, and one list of choices."""

import ast
import fnmatch
import runpy
import subprocess
import sys
from unittest.mock import MagicMock

import pytest
import t12_helpers as h

from glyphforge.lanes.regions import MODES
from glyphforge.pipeline import COLORS, RenderOptions
from glyphforge.textfit.hero import NAME_POSITIONS

CHOICES = {"--mode": MODES, "--color": COLORS, "--name-position": NAME_POSITIONS}


def _pyproject() -> dict:
    try:
        import tomllib
    except ImportError:  # Python 3.10: pytest brings tomli
        import tomli as tomllib
    return tomllib.loads((h.ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _shipped(path: str) -> bool:
    """True if a package-data pattern covers ``path`` (relative to the repo root)."""
    setuptools = _pyproject()["tool"]["setuptools"]
    for package, patterns in setuptools["package-data"].items():
        if package == "*":
            folders = [path.rsplit("/", 1)[0]]
        else:
            folders = [package.replace(".", "/")]
        for folder in folders:
            # setuptools globs do not cross folders, so compare part by part
            relative = path.removeprefix(f"{folder}/")
            for pattern in patterns:
                a, b = relative.split("/"), pattern.split("/")
                if relative != path and len(a) == len(b) and all(map(fnmatch.fnmatch, a, b)):
                    return True
    return False


def test_run_time_files_ship_in_the_wheel():
    assert not _shipped("glyphforge/pipeline.txt")
    needed = ["glyphforge/canvas/presets.yaml", "glyphforge/assets/fonts/GlyphPortraitBarlow-Bold.ttf"]
    assert all((h.ROOT / name).is_file() for name in needed)
    assert [name for name in needed if not _shipped(name)] == []


def test_console_script():
    assert _pyproject()["project"]["scripts"]["glyph"] == "glyphforge.cli:main"


def test_the_render_path_does_not_need_the_gate_folder():
    """The wheel lists only some gate files, so rendering must not read any."""
    code = (
        "import sys; import glyphforge.cli, glyphforge.app\n"
        "bad = [m for m in sys.modules if m.startswith(('glyphforge.gate', 'glyphforge.baselines', 'gradio', 'legacy'))]\n"
        "print(bad); sys.exit(bool(bad))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=h.ROOT, timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_app_module_imports_where_gradio_is_not_installed():
    code = (
        "import sys; sys.modules['gradio'] = None\n"  # makes 'import gradio' raise ImportError
        "from glyphforge.app import build_app, generate\n"
        "try:\n    build_app()\nexcept ImportError:\n    print('lazy')"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=h.ROOT, timeout=60)
    assert done.stdout.strip() == "lazy", done.stderr


def _parser_options() -> dict:
    """The options of ``glyph render``, from the parser the CLI really builds."""
    import argparse

    from glyphforge import cli

    built = []
    with pytest.MonkeyPatch.context() as patch:
        real = argparse.ArgumentParser.parse_args
        patch.setattr(
            argparse.ArgumentParser, "parse_args", lambda self, *a, **k: built.append(self) or real(self, *a, **k)
        )
        with pytest.raises(SystemExit):
            cli.main(["render", "--help"])
    commands = next(a for a in built[0]._actions if isinstance(a, argparse._SubParsersAction))
    return {flag: a for a in commands.choices["render"]._actions for flag in a.option_strings}


def test_the_choices_are_the_constants(capsys):
    options = _parser_options()
    capsys.readouterr()
    for flag, allowed in CHOICES.items():
        assert tuple(options[flag].choices) == tuple(allowed), flag
        assert options[flag].default == getattr(RenderOptions(), flag.strip("-").replace("-", "_"))
    assert options["--canvas"].default == "4x5"
    assert options["--text"].required


def test_no_second_list_of_choices():
    """The option values may appear as defaults, never together as a list that can go stale."""
    for name in ("glyphforge/cli.py", "glyphforge/app.py"):
        for node in ast.walk(ast.parse((h.ROOT / name).read_text(encoding="utf-8"))):
            if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
                values = {e.value for e in node.elts if isinstance(e, ast.Constant)}
                for allowed in (*CHOICES.values(), h.presets()):
                    assert len(values & set(allowed)) < 2, f"{name}:{node.lineno}"


def test_a_wrong_choice_is_refused(capsys, tmp_path, text_file):
    from glyphforge.cli import main

    for flag in CHOICES:
        argv = [
            "render",
            str(h.photo_path(h.PHOTO)),
            "--text",
            str(text_file),
            flag,
            "sideways",
            "-o",
            str(tmp_path / "o.svg"),
        ]
        try:
            code = main(argv)
        except SystemExit as stop:  # argparse
            code = stop.code
        assert code == 2 and not (tmp_path / "o.svg").exists()
        assert "sideways" in capsys.readouterr().err


@pytest.fixture
def launcher(monkeypatch):
    """Run the root app.py as a script against a stand-in for gradio; return the stand-in."""
    gradio = MagicMock(name="gradio")
    gradio.analytics_env = []
    monkeypatch.setitem(sys.modules, "gradio", gradio)
    monkeypatch.delenv("GRADIO_ANALYTICS_ENABLED", raising=False)
    monkeypatch.setenv("GRADIO_SERVER_NAME", "0.0.0.0")  # an explicit address must win over the environment
    monkeypatch.syspath_prepend(str(h.ROOT))
    with h.no_network() as attempts:
        runpy.run_path(str(h.ROOT / "app.py"), run_name="__main__")
    assert not attempts
    return gradio


def test_the_launcher_is_local_only_and_quiet(launcher):
    import os

    launches = [call for call in launcher.mock_calls if call[0].endswith("launch")]
    assert len(launches) == 1
    settings = launches[0].kwargs
    assert settings.get("server_name") == "127.0.0.1"
    assert not settings.get("share")
    blocks = [call.kwargs for name in ("Blocks", "Interface") for call in getattr(launcher, name).call_args_list]
    assert blocks
    off = os.environ.get("GRADIO_ANALYTICS_ENABLED", "").lower() in ("false", "0")
    assert off or all(kwargs.get("analytics_enabled") is False for kwargs in blocks), "analytics are on"


def test_the_page_offers_the_constants(launcher):
    calls = [call for call in launcher.mock_calls if call[0] in ("Dropdown", "Radio")]
    offered = [tuple(call.kwargs.get("choices") or call.args[0]) for call in calls]
    for allowed in (*CHOICES.values(), h.presets()):
        assert tuple(allowed) in offered, allowed
