"""Rebuild the bundled metric-stable fonts from upstream Barlow Condensed (SIL OFL 1.1).

Kerning (GPOS) and substitutions (GSUB) are removed so that every renderer
(Pillow layout, resvg, browsers) advances glyphs by the same hmtx widths. The
family is renamed so a system-installed Barlow can never be picked instead.

    python scripts/build_fonts.py
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "glyphforge" / "assets" / "fonts"
UPSTREAM = "https://github.com/google/fonts/raw/main/ofl/barlowcondensed"
FAMILY = "GlyphPortrait Barlow"
WEIGHTS = ["Light", "Regular", "SemiBold", "Bold", "ExtraBold", "Black"]


def build(weight: str) -> Path:
    data = urllib.request.urlopen(f"{UPSTREAM}/BarlowCondensed-{weight}.ttf", timeout=60).read()
    src = OUT / f"_upstream-{weight}.ttf"
    src.write_bytes(data)
    font = TTFont(src)
    for table in ("GPOS", "GSUB", "kern", "DSIG"):
        if table in font:
            del font[table]
    names = font["name"]
    style = "Regular" if weight == "Regular" else weight
    for record in list(names.names):
        if record.nameID in (1, 16):
            record.string = FAMILY
        elif record.nameID == 4:
            record.string = f"{FAMILY} {style}"
        elif record.nameID == 6:
            record.string = f"GlyphPortraitBarlow-{weight}"
        elif record.nameID == 3:
            record.string = f"GlyphPortraitBarlow-{weight};metric-stable"
    out = OUT / f"GlyphPortraitBarlow-{weight}.ttf"
    font.save(out)
    src.unlink()
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "OFL.txt").write_bytes(urllib.request.urlopen(f"{UPSTREAM}/OFL.txt", timeout=60).read())
    for weight in WEIGHTS:
        print(build(weight).relative_to(ROOT))


if __name__ == "__main__":
    main()
