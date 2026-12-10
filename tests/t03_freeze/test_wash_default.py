"""The engine draws no source-derived wash unless asked (data/DECISIONS.md)."""

from glyphforge.pipeline import RenderOptions


def test_engine_default_has_no_wash():
    assert RenderOptions().wash == 0.0
