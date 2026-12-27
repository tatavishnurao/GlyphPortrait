"""Shared inputs, geometry measures and leak detectors for the T11 tests.

The leak detectors return what they find instead of asserting, so the tests can also apply them to renders with a
planted leak and show that they are able to fail.
"""

import base64
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from glyphforge.svg.raster import rasterize_svg
from glyphforge.tone.tone import engine_levels

ROOT = Path(__file__).resolve().parents[2]
PHOTO = ROOT / "data" / "eval" / "images" / "kalpana_chawla.jpg"
WORDS = (ROOT / "data" / "eval" / "words.txt").read_text(encoding="utf-8")
LONG_EDGE = 800
LINE_SCALE = 1.6
SPACING = LONG_EDGE / 230 * LINE_SCALE  # 5.57 canvas px
WARM_WHITE = (246, 240, 228)
HOLE = (330, 620, 45)  # x, y, radius of the hole in the synthetic mask
LUMA = np.array([0.299, 0.587, 0.114])

SVG = "{http://www.w3.org/2000/svg}"
FORBIDDEN = {"image", "pattern", "filter", "foreignObject", "feImage"}
FONT_URI = "data:font/ttf;base64,"


# --- inputs ---------------------------------------------------------------------------------------------------


def head_box(shape):
    """The head keeps its own colours in the recoloured photos, or the face detector finds nobody."""
    box = np.zeros(shape, bool)
    box[:330, 170:460] = True
    return box


def synthetic_mask(shape):
    """A head and a torso that runs off the bottom edge, with a round hole in the torso."""
    mask = np.zeros(shape, np.uint8)
    cv2.ellipse(mask, (312, 165), (120, 145), 0, 0, 360, 255, -1)
    cv2.ellipse(mask, (320, 640), (240, 350), 0, 0, 360, 255, -1)
    cv2.circle(mask, HOLE[:2], HOLE[2], 0, -1)
    return mask


def blue_suit(rgb):
    """The photo with red and blue swapped below the head: the orange suit turns blue, the face stays warm."""
    return np.where(head_box(rgb.shape[:2])[..., None], rgb, rgb[..., ::-1])


def red_inside_green_outside(rgb, mask):
    luma = np.clip((rgb @ LUMA) * 1.2, 0, 255)[..., None]
    red, green = luma * (1.0, 0.35, 0.3), luma * (0.3, 1.0, 0.35)
    return np.where(mask[..., None] > 0, red, green).astype(np.uint8)


def equal_luma_chroma(rgb, u, v):
    """The photo below the head with chroma set by ``u`` and ``v`` (-1 to 1), which leaves the luma as it is."""
    luma = 60 + (rgb @ LUMA) * (110 / 255)
    amp = 0.9 * np.minimum(luma, 255 - luma)
    r, b = luma + amp * u, luma + amp * v
    g = luma - amp * (0.299 * u + 0.114 * v) / 0.587
    recoloured = np.clip(np.round(np.stack([r, g, b], axis=2)), 0, 255).astype(np.uint8)
    return np.where(head_box(rgb.shape[:2])[..., None], rgb, recoloured)


def pixel_noise(rgb, seed):
    """Every pixel below the head gets its own random colour, so any copied pixel is recognisable."""
    rng = np.random.default_rng(seed)
    return equal_luma_chroma(rgb, rng.uniform(-1, 1, rgb.shape[:2]), rng.uniform(-1, 1, rgb.shape[:2]))


def stripe_sign(shape):
    """+1 / -1 in vertical stripes two lane spacings wide (period four spacings)."""
    return np.tile(np.where((np.arange(shape[1]) // (2 * SPACING)) % 2 == 0, 1.0, -1.0), (shape[0], 1))


# --- geometry -------------------------------------------------------------------------------------------------


def tier(line):
    return getattr(line, "tier", "body")


def region_lines(result, region=None):
    """Lanes that must keep to their region: all but the name and keyword lanes."""
    return [q for q in result.layouts if tier(q) == "body" and region in (None, q.region)]


def glyph_marks(lines):
    """(centres, fills): where each glyph sits on the canvas, and its (r, g, b) fill."""
    centres, fills = [], []
    for q in lines:
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(q.points, axis=0).T))])
        for w in q.words:
            s = w.offset + w.length * (np.arange(len(w.glyphs)) + 0.5) / len(w.glyphs)
            centres.append(np.column_stack([np.interp(s, arc, q.points[:, 0]), np.interp(s, arc, q.points[:, 1])]))
            fills += [g.fill for g in w.glyphs]
    return np.concatenate(centres), np.array(fills, float)


def cell_hues(lines, cell=16):
    """Mean fill, scaled to a largest channel of 1, in each ``cell`` px square that holds text."""
    centres, fills = glyph_marks(lines)
    hue = fills / fills.max(axis=1, keepdims=True)
    keys = [tuple(k) for k in (centres // cell).astype(int)]
    grouped = {}
    for key, value in zip(keys, hue):
        grouped.setdefault(key, []).append(value)
    return {key: np.mean(values, axis=0) for key, values in grouped.items()}


def boundary_distance(mask):
    """Distance of each mask pixel to the nearest pixel outside the subject. The canvas edge does not count."""
    padded = np.pad((mask > 0).astype(np.uint8), 400, mode="edge")
    return cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[400:-400, 400:-400]


def at(array, points):
    x = np.clip(points[:, 0].astype(int), 0, array.shape[1] - 1)
    y = np.clip(points[:, 1].astype(int), 0, array.shape[0] - 1)
    return array[y, x]


def dense(points, step=1.0):
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    s = np.arange(0.0, arc[-1], step)
    return np.column_stack([np.interp(s, arc, points[:, 0]), np.interp(s, arc, points[:, 1])])


def tangent_agreement(lines, mask, degrees=20.0):
    """Share of the lanes' length that runs within ``degrees`` of the nearest boundary's tangent."""
    dist = cv2.GaussianBlur(boundary_distance(mask), (0, 0), 3.0)
    gx, gy = cv2.Sobel(dist, cv2.CV_32F, 1, 0), cv2.Sobel(dist, cv2.CV_32F, 0, 1)
    good = total = 0
    for line in lines:
        pts = dense(line.points, 2.0)
        if len(pts) < 2:
            continue
        step, mid = np.diff(pts, axis=0), (pts[1:] + pts[:-1]) / 2
        normal = np.column_stack([at(gx, mid), at(gy, mid)])
        sine = np.abs((step * normal).sum(1)) / np.maximum(np.hypot(*step.T) * np.hypot(*normal.T), 1e-9)
        good += int((sine <= np.sin(np.radians(degrees))).sum())
        total += len(sine)
    return good / total


# --- SVG and leak detectors -----------------------------------------------------------------------------------


def svg_fills(svg_text):
    """Every fill used by text, as (r, g, b)."""
    root = ET.fromstring(svg_text)
    fills = {
        el.get("fill")
        for text in root.iter(f"{SVG}text")
        for el in text.iter()
        if el.get("fill") is not None and "".join(el.itertext()).strip()
    }
    return {tuple(int(f[i : i + 2], 16) for i in (1, 3, 5)) for f in fills}


def mono_fills():
    return {tuple(int(round(c * lv.fill)) for c in WARM_WHITE) for lv in engine_levels()}


def without_text(svg_text):
    ET.register_namespace("", SVG[1:-1])
    root = ET.fromstring(svg_text)
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag == f"{SVG}text":
                parent.remove(child)
    return ET.tostring(root, encoding="unicode")


def structural_leaks(svg_text):
    """Names of everything in the SVG, other than text, that could carry picture content."""
    found = []
    root = ET.fromstring(svg_text)
    found += sorted({f"<{el.tag.split('}')[-1]}>" for el in root.iter()} & {f"<{t}>" for t in FORBIDDEN})
    if len(re.findall(r"data:", svg_text)) != svg_text.count(FONT_URI):
        found.append("data URI that is not a font")
    for payload in re.findall(re.escape(FONT_URI) + r"([A-Za-z0-9+/=]+)", svg_text):
        if base64.b64decode(payload)[:4] != b"\x00\x01\x00\x00":
            found.append("font data URI that holds something else")
    for el in root.iter():
        for key, value in el.attrib.items():
            if key.split("}")[-1] == "href" and not value.startswith(("#", "data:")):
                found.append(f"external reference {value[:40]}")
    if np.ptp(rasterize_svg(without_text(svg_text)).reshape(-1, 3), axis=0).max() > 0:
        found.append("picture left after the text is removed")
    return found


def _fine_chroma(rgb):
    chroma = rgb[..., 0].astype(np.float32) - rgb[..., 1]
    return chroma - cv2.GaussianBlur(chroma, (0, 0), 2.0)


def pixel_correlation(raster, source, mask):
    """Correlation of pixel-scale colour in the render with that of the source. By chance: about 0 +- 0.002."""
    inside = mask > 0
    a, b = _fine_chroma(raster)[inside], _fine_chroma(source)[inside]
    return 0.0 if a.std() < 1e-6 else float(np.corrcoef(a, b)[0, 1])


def excess_pixel_matches(raster, source, mask):
    """Share of render pixels equal to the source pixel in the same place, less the share at a shifted place."""
    inside = mask > 0
    shifted = np.roll(source, (37, 53), axis=(0, 1))
    return float((raster == source).all(2)[inside].mean() - (raster == shifted).all(2)[inside].mean())


def _codes(rgb):
    rgb = np.asarray(rgb, dtype=np.int64).reshape(-1, 3)
    return np.unique(rgb[:, 0] << 16 | rgb[:, 1] << 8 | rgb[:, 2])


def excess_source_fills(fills, source, control):
    """Share of fills that are a colour of ``source``, less the share that are a colour of ``control``.

    ``control`` is the same photo with different noise, so it gives the chance rate.
    """
    codes = _codes(sorted(fills))
    return float(np.isin(codes, _codes(source)).mean() - np.isin(codes, _codes(control)).mean())
