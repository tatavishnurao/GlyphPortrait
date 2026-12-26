"""requirements.txt must mirror the core dependencies declared in pyproject.toml."""

from __future__ import annotations

import re
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10: pytest brings tomli
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]


def _name(spec: str) -> str:
    return re.split(r"[<>=!~\[ ]", spec.strip(), maxsplit=1)[0].lower()


def test_core_dependencies_match_requirements_txt():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    core = {_name(d) for d in data["project"]["dependencies"]}
    lines = [
        line
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    listed = {_name(line) for line in lines}
    assert core == listed, f"pyproject-only: {core - listed}; requirements-only: {listed - core}"


def test_exact_pins_match_requirements_txt():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pins = [d for d in data["project"]["dependencies"] if "==" in d]
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert pins and all(pin in lines for pin in pins)
