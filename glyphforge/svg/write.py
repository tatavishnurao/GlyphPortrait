"""Write the master SVG: real text on <textPath>, fonts optionally embedded.

One <text> per streamline. Name and keyword lanes repeat ``dominant-baseline`` on their <tspan>: resvg ignores the
inherited value and would draw the letters 0.35 em above the lane, off the band kept free for them. Words follow each other with a single space glyph,
and the bundled font has no kerning, so the renderer's sequential layout puts
every glyph exactly where layout.py measured it.
"""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path

from glyphforge.svg.fonts import BUNDLED_FAMILY, BUNDLED_WEIGHTS, FONT_DIR
from glyphforge.textfit.layout import LineLayout
from glyphforge.tone.tone import ToneLevel


def _path_d(points) -> str:
    head = f"M{points[0][0]:.1f} {points[0][1]:.1f}"
    return head + "".join(f"L{x:.1f} {y:.1f}" for x, y in points[1:])


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#%02x%02x%02x" % rgb


def _font_faces(layouts: list[LineLayout], levels: list[ToneLevel]) -> str:
    """@font-face rules with each used weight subset to the characters used."""
    from fontTools import subset
    from fontTools.ttLib import TTFont

    used: dict[int, set[str]] = {}
    for line in layouts:
        for word in line.words:
            for g in word.glyphs:
                used.setdefault(levels[g.level].weight, set()).add(g.char)
    rules = []
    for weight, chars in sorted(used.items()):
        font = TTFont(
            FONT_DIR / f"GlyphPortraitBarlow-{BUNDLED_WEIGHTS[weight]}.ttf", recalcTimestamp=False
        )  # fixed timestamp: keeps the SVG reproducible
        options = subset.Options()
        options.layout_features = []
        options.name_IDs = ["*"]
        options.hinting = False
        subsetter = subset.Subsetter(options)
        subsetter.populate(text="".join(sorted(chars)) + " ")
        subsetter.subset(font)
        buf = io.BytesIO()
        font.save(buf)
        data = base64.b64encode(buf.getvalue()).decode("ascii")
        rules.append(
            f"@font-face{{font-family:'{BUNDLED_FAMILY}';font-weight:{weight};"
            f"src:url(data:font/ttf;base64,{data}) format('truetype');}}"
        )
    return "\n".join(rules)


def line_runs(line: LineLayout) -> list[tuple[str, int, float, tuple[int, int, int]]]:
    """Merge a line's glyphs (and the spaces between words) into styled runs."""
    runs: list[list] = []
    for wi, word in enumerate(line.words):
        glyphs = list(word.glyphs)
        if wi + 1 < len(line.words):
            last = glyphs[-1]
            glyphs.append(type(last)(" ", last.level, last.size, last.fill))
        for g in glyphs:
            if runs and runs[-1][1:] == [g.level, g.size, g.fill]:
                runs[-1][0] += g.char
            else:
                runs.append([g.char, g.level, g.size, g.fill])
    return [tuple(r) for r in runs]


def write_svg(
    layouts: list[LineLayout],
    levels: list[ToneLevel],
    size: tuple[int, int],
    out_path: Path,
    background: str = "#000000",
    embed_fonts: bool = True,
    title: str = "GlyphPortrait",
    wash_png: bytes | None = None,
) -> Path:
    w, h = size
    defs = []
    body = []
    for line in layouts:
        defs.append(f'<path id="l{line.line_id}" d="{_path_d(line.points)}"/>')
        centred = "" if line.tier == "body" else ' dominant-baseline="central"'
        spans = "".join(
            f'<tspan{centred} font-size="{size_px:g}" font-weight="{levels[level].weight}" fill="{_hex(fill)}">{html.escape(text)}</tspan>'
            for text, level, size_px, fill in line_runs(line)
        )
        body.append(
            f'<text xml:space="preserve"><textPath href="#l{line.line_id}" startOffset="{line.words[0].offset:.2f}">{spans}</textPath></text>'
        )
    wash = (
        f'<image width="{w}" height="{h}" preserveAspectRatio="none" href="data:image/png;base64,{base64.b64encode(wash_png).decode("ascii")}"/>\n'
        if wash_png
        else ""
    )
    style = f"<style>{_font_faces(layouts, levels)}</style>" if embed_fonts else ""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        f"<title>{html.escape(title)}</title>\n"
        f"<defs>{style}\n" + "\n".join(defs) + "\n</defs>\n"
        f'<rect width="{w}" height="{h}" fill="{background}"/>\n'
        + wash
        + f'<g font-family="{BUNDLED_FAMILY}" dominant-baseline="central">\n'
        + "\n".join(body)
        + "\n</g>\n</svg>\n"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    return out_path
