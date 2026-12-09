"""Engine code must not import the harness, the frozen baselines, legacy code or studies.

Engine modules are listed by prefix. The lint is strict-xfail while the layout still has
violations; the xfail is removed in the commit that removes the last one (strict=True makes
an unexpected pass an error).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "glyphforge"

ENGINE_PREFIXES = (
    "glyphforge.streamline",
    "glyphforge.faces",
    "glyphforge.raster",
    "glyphforge.fonts",
    "glyphforge.models",
    "glyphforge.keywords",
)
FORBIDDEN_FROM_ENGINE = (
    "glyphforge.evaluation",
    "glyphforge.semantic_micrography",
    "glyphforge.typography",
    "glyphforge.micrography",
    "glyphforge.recipes",
    "glyphforge.stylize",
    "studies",
    "scratch",
    "scripts",
)


def _module_name(path: Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.append(node.module)
    return out


def violations() -> list[str]:
    found: list[str] = []
    for path in sorted(PKG.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        name = _module_name(path)
        if not name.startswith(ENGINE_PREFIXES):
            continue
        for target in _imports(path):
            if target.startswith(FORBIDDEN_FROM_ENGINE):
                found.append(f"{name} -> {target}")
    return found


def test_engine_imports_no_forbidden_module_fixed_layout_check_is_in_place():
    # Sanity: the lint sees the engine modules at all.
    assert any(_module_name(p).startswith("glyphforge.streamline") for p in PKG.rglob("*.py"))


@pytest.mark.xfail(strict=True, reason="layout still has engine -> harness/baseline edges; removed when fixed")
def test_engine_has_no_forbidden_imports():
    assert violations() == []
