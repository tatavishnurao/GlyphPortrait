"""Read SVG <textPath> runs back out of any engine's SVG.

The harness only trusts the SVG: path geometry, font attributes and text are
parsed from it, and word positions along each path are recomputed from the
same font files the rasterizer uses.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import ImageFont

from glyphforge.svg.fonts import resolve_font_file

SVG_NS = "{http://www.w3.org/2000/svg}"
XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
_INHERITED = (
    "font-family",
    "font-size",
    "font-weight",
    "letter-spacing",
    "text-anchor",
    "dominant-baseline",
    "fill",
    "opacity",
)


@dataclass(frozen=True)
class PlacedWord:
    text: str
    s0: float  # arc-length start along the path, px
    s1: float
    font_size: float
    font_family: str
    font_weight: int


@dataclass(frozen=True)
class TextRun:
    points: np.ndarray  # (N, 2) polyline
    arc: np.ndarray  # (N,) cumulative arc length
    words: list[PlacedWord]
    baseline: str  # "alphabetic" or "central"

    @property
    def length(self) -> float:
        return float(self.arc[-1]) if len(self.arc) else 0.0


_PATH_TOKEN = re.compile(r"[MLZmlz]|-?\d*\.?\d+(?:[eE][-+]?\d+)?")


def parse_polyline(d: str) -> tuple[np.ndarray, bool]:
    """Parse the M/L/Z subset both engines emit. Other commands are rejected loudly."""
    tokens = _PATH_TOKEN.findall(d)
    if re.search(r"[A-KN-Ya-kn-y]", re.sub(r"[eE][-+]?\d", "", d)):
        raise ValueError(f"unsupported path command in {d[:60]!r}")
    pts: list[tuple[float, float]] = []
    closed = False
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in "MLml":
            i += 1
            continue
        if tok in "Zz":
            closed = True
            i += 1
            continue
        pts.append((float(tokens[i]), float(tokens[i + 1])))
        i += 2
    if closed and pts:
        pts.append(pts[0])
    return np.array(pts, dtype=np.float64).reshape(-1, 2), closed


def _arc(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.zeros(0)
    seg = np.hypot(*np.diff(points, axis=0).T)
    return np.concatenate([[0.0], np.cumsum(seg)])


def _num(value: str | None, default: float) -> float:
    if value is None:
        return default
    match = re.match(r"\s*(-?\d*\.?\d+)", value)
    return float(match.group(1)) if match else default


def _weight(value: str | None) -> int:
    if value is None or value == "normal":
        return 400
    if value == "bold":
        return 700
    return int(_num(value, 400))


@lru_cache(maxsize=256)
def _font(family: str, weight: int, size_q: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(resolve_font_file(family, weight)), size=max(1, size_q) / 4)


def font_for(family: str, weight: int, size: float) -> ImageFont.FreeTypeFont:
    return _font(family, weight, int(round(size * 4)))


def _segments(node: ET.Element, style: dict[str, str]) -> list[tuple[str, dict[str, str]]]:
    """Flatten a textPath's character data into (text, effective style) pieces."""
    out: list[tuple[str, dict[str, str]]] = []
    if node.text:
        out.append((node.text, style))
    for child in node:
        if child.tag == f"{SVG_NS}tspan":
            child_style = {**style, **{k: v for k, v in child.attrib.items() if k in _INHERITED}}
            out.extend(_segments(child, child_style))
        if child.tail:
            out.append((child.tail, style))
    return out


def parse_svg_text(svg_path: Path) -> list[TextRun]:
    root = ET.parse(svg_path).getroot()
    paths: dict[str, tuple[np.ndarray, bool]] = {}
    for el in root.iter(f"{SVG_NS}path"):
        if "id" in el.attrib:
            paths[el.attrib["id"]] = parse_polyline(el.attrib["d"])

    runs: list[TextRun] = []

    def walk(el: ET.Element, style: dict[str, str]) -> None:
        style = {**style, **{k: v for k, v in el.attrib.items() if k in _INHERITED}}
        if el.tag == f"{SVG_NS}text":
            for tp in el.iter(f"{SVG_NS}textPath"):
                run = _run_from_textpath(
                    tp, {**style, **{k: v for k, v in tp.attrib.items() if k in _INHERITED}}, paths
                )
                if run is not None:
                    runs.append(run)
            return
        for child in el:
            walk(child, style)

    walk(root, {})
    return runs


def _run_from_textpath(
    tp: ET.Element, style: dict[str, str], paths: dict[str, tuple[np.ndarray, bool]]
) -> TextRun | None:
    href = tp.attrib.get("href") or tp.attrib.get(XLINK_HREF) or ""
    if href.lstrip("#") not in paths:
        return None
    points, _ = paths[href.lstrip("#")]
    if len(points) < 2:
        return None
    arc = _arc(points)
    pieces = _segments(tp, style)
    # Lay out characters exactly like an SVG renderer: advance + letter-spacing per glyph.
    chars: list[tuple[str, float, float, str, int]] = []  # char, x0, x1, family, weight -> size via tuple below
    sizes: list[float] = []
    cursor = 0.0
    for text, st in pieces:
        family = st.get("font-family", "sans-serif")
        weight = _weight(st.get("font-weight"))
        size = _num(st.get("font-size"), 16.0)
        spacing = _num(st.get("letter-spacing"), 0.0)
        font = font_for(family, weight, size)
        for idx, ch in enumerate(text):
            # getlength on the prefix keeps kerning consistent with shaped text.
            before = font.getlength(text[:idx])
            after = font.getlength(text[: idx + 1])
            adv = after - before
            chars.append((ch, cursor, cursor + adv, family, weight))
            sizes.append(size)
            cursor += adv + spacing
    total = cursor
    anchor = style.get("text-anchor", "start")
    start_attr = tp.attrib.get("startOffset", "0")
    start = arc[-1] * float(start_attr[:-1]) / 100.0 if start_attr.endswith("%") else _num(start_attr, 0.0)
    if anchor == "middle":
        start -= total / 2
    elif anchor == "end":
        start -= total

    words: list[PlacedWord] = []
    current: list[int] = []
    for idx, (ch, *_rest) in enumerate(chars + [(" ", 0, 0, "", 0)]):
        if ch.isspace():
            if current:
                a, b = current[0], current[-1]
                word = "".join(chars[i][0] for i in current)
                s0, s1 = start + chars[a][1], start + chars[b][2]
                # Glyphs past either end of the path are not drawn by SVG renderers.
                if s0 >= 0 and s1 <= arc[-1]:
                    words.append(PlacedWord(word, s0, s1, max(sizes[a : b + 1]), chars[a][3], chars[a][4]))
                current = []
            continue
        current.append(idx)
    baseline = "central" if style.get("dominant-baseline") in ("central", "middle") else "alphabetic"
    return TextRun(points=points, arc=arc, words=words, baseline=baseline)


def resample(points: np.ndarray, step: float) -> np.ndarray:
    arc = _arc(points)
    if len(arc) < 2 or arc[-1] <= step:
        return points
    us = np.arange(0.0, arc[-1], step)
    return np.column_stack([np.interp(us, arc, points[:, 0]), np.interp(us, arc, points[:, 1])])


def turning_curvature(points: np.ndarray, step: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-vertex curvature (turn angle / mean adjacent segment length) and vertex arc positions.

    With ``step`` the path is first resampled at that arc spacing, which makes the
    result independent of how finely an engine happened to write its polyline.
    """
    if step is not None:
        points = resample(points, step)
    if len(points) < 3:
        return np.zeros(0), np.zeros(0)
    d = np.diff(points, axis=0)
    seg = np.hypot(d[:, 0], d[:, 1])
    keep = seg > 1e-6
    d, seg = d[keep], seg[keep]
    if len(d) < 2:
        return np.zeros(0), np.zeros(0)
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = np.abs((np.diff(ang) + math.pi) % (2 * math.pi) - math.pi)
    kappa = turn / np.maximum((seg[:-1] + seg[1:]) / 2, 1e-6)
    pos = np.cumsum(seg)[:-1]
    return kappa, pos
