"""Font files shared by the layout engine, the rasterizer and the evaluator.

The bundled family is Barlow Condensed (SIL OFL 1.1) with kerning and
substitutions removed and renamed "GlyphPortrait Barlow" (see
scripts/build_fonts.py). With no kerning, every renderer advances glyphs by
the same widths, so layout, resvg output and OCR crops agree exactly.
"""

from __future__ import annotations

import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

FONT_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"
BUNDLED_FAMILY = "GlyphPortrait Barlow"
BUNDLED_WEIGHTS = {300: "Light", 400: "Regular", 600: "SemiBold", 700: "Bold", 800: "ExtraBold", 900: "Black"}

_SYSTEM_FAMILIES = {
    "dejavu sans": {
        400: "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        700: "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    },
    "liberation sans": {
        400: "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        700: "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    },
}


def bundled_font_files() -> list[Path]:
    return sorted(FONT_DIR.glob("*.ttf"))


def _css_pick(available: list[int], desired: int) -> int:
    """CSS Fonts 3 weight matching."""
    if desired in available:
        return desired
    below = sorted((w for w in available if w < desired), reverse=True)
    above = sorted(w for w in available if w > desired)
    if 400 <= desired <= 500:
        up_to_500 = [w for w in above if w <= 500]
        return (up_to_500 + below + [w for w in above if w > 500])[0]
    return (below + above)[0] if desired < 400 else (above + below)[0]


def _family_table(family: str) -> dict[int, Path]:
    key = family.strip().strip("'\"").lower()
    if key == BUNDLED_FAMILY.lower():
        return {
            w: FONT_DIR / f"GlyphPortraitBarlow-{name}.ttf"
            for w, name in BUNDLED_WEIGHTS.items()
            if (FONT_DIR / f"GlyphPortraitBarlow-{name}.ttf").exists()
        }
    table = {w: Path(p) for w, p in _SYSTEM_FAMILIES.get(key, {}).items() if Path(p).exists()}
    return table


def family_available(family: str) -> bool:
    """True if a font file for this family exists: bundled, or a known system family."""
    return bool(_family_table(family))


@lru_cache(maxsize=128)
def resolve_font_file(family_list: str, weight: int = 400) -> Path:
    """Resolve a CSS font-family list to a file, the way an SVG renderer would."""
    for family in family_list.split(","):
        table = _family_table(family)
        if table:
            return table[_css_pick(sorted(table), weight)]
    if shutil.which("fc-match"):
        style = "Bold" if weight >= 600 else "Regular"
        out = subprocess.run(["fc-match", "-f", "%{file}", f"sans-serif:style={style}"], capture_output=True, text=True)
        if out.returncode == 0 and Path(out.stdout).exists():
            return Path(out.stdout)
    fallback = _family_table(BUNDLED_FAMILY)
    if fallback:
        return fallback[_css_pick(sorted(fallback), weight)]
    raise FileNotFoundError(f"no font file for {family_list!r}")
