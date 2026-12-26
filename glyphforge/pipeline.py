"""Photo -> readable-text portrait (SVG master + PNG preview).

Stages: load -> face landmarks -> subject mask (gated) -> tone map ->
orientation field -> places for the name and top keywords -> evenly spaced
streamlines around them, in the outline band and then in the body -> glyph
layout -> SVG -> PNG. ``mode`` picks which of the two regions is drawn.
"""

from __future__ import annotations

import json
import math
import tempfile
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from glyphforge.prep.checks import check_photo
from glyphforge.prep.faces import Face, detect_faces
from glyphforge.keywords.parser import parse_words
from glyphforge.svg.raster import rasterize_svg, save_png
from glyphforge.prep.quality import evaluate_portrait_mask
from glyphforge.field.field import build_field
from glyphforge.field.landmarks import FaceGuides, detail_map, face_guides
from glyphforge.textfit.hero import (
    NAME_POSITIONS,
    KEYWORD_WEIGHT,
    NAME_WEIGHT,
    TOP_KEYWORDS,
    Band,
    band_layout,
    close_band,
    place_keywords,
    place_name,
)
from glyphforge.textfit.rows import KEYWORD_SIZES, ROWS_ON_LONG_EDGE, straight_rows
from glyphforge.textfit.layout import LineLayout, layout_text
from glyphforge.prep.segment import segment_portrait
from glyphforge.svg.write import write_svg
from glyphforge.tone.budget import LINES_ON_LONG_EDGE, LOOPS, fit_tone, linear_target, separation_map
from glyphforge.tone.tone import base_hues, blurred_hue, engine_levels, tone_levels, tone_map
from glyphforge.lanes.regions import MODES, OUTLINE_SPACINGS, split_mask
from glyphforge.lanes.trace import Streamline, TraceParams, trace_streamlines
from glyphforge.words.profile import build_profile, main_words

ANALYSIS_LONG_EDGE = 700
MONO_FILL = (246, 240, 228)
# The name and keywords follow the photo's tone, but never go darker than this.
TIER_FILL_MIN = {"name": 0.55, "keyword": 0.45}
COLORS = ("mono", "photo")
DESIGNS = ("named", "plain", "rows")
OUTLINE_MIN_TONE = 0.25  # the outline is drawn at least this bright, so it shows on dark clothing; picked by eye
ROW_OUTLINE_TONE = 0.45  # the same for the rows design, whose dark letters are also thin and small; picked by eye
HUE_BLUR_SPACINGS = 3.0  # sigma of the hue blur for photo color, in lane spacings


@dataclass(frozen=True)
class RenderOptions:
    name: str = ""  # drawn once, large, across the body; empty = no name lane
    story: str = ""  # prose; its content words are ranked and drawn after the keywords
    long_edge: int = 1400
    seed: int = 7
    # "named" (large name and keywords, outline band), "plain" (small words only) or "rows" (straight rows, large name
    # and keywords); only "named" is gated
    design: str = "named"
    outline: bool = False  # rows only: letters along the subject's edge, off the face, are never dark
    mode: str = "both"  # lanes drawn: "outline" (band along the boundary), "body" (the rest) or "both"
    color: str = "mono"  # "mono" (warm white) or "photo" (blurred hue of the subject, a few base hues)
    name_position: str = "lower"  # "lower" (under the head and shoulders) or "chest" (right under the face; ungated)
    line_scale: float = 1.0  # >1 = coarser lines, bigger text
    tone_loops: int = LOOPS  # tone-error correction passes (T7); 0 = lay out once
    mask_path: Path | None = None
    allow_mask_warnings: bool = False
    allow_download: bool = True
    embed_fonts: bool = True
    uppercase: bool = True
    write_png: bool = True
    background: str = "#000000"
    eye_style: str = "arcs"  # "arcs" (open lid arcs) | "rings" (closed ellipses); arcs led on P2.4 and tone r
    gap_fill: bool = True
    face_boost: float = 0.0  # 0 = off; >0 raises tone in the face zone (heavier, larger, brighter text)
    wash: float = 0.0  # 0 = off. >0 draws a blurred image of the source under the text: source-derived, excluded from the gate (data/DECISIONS.md)

    def __post_init__(self) -> None:
        for option, allowed in (
            ("design", DESIGNS),
            ("mode", MODES),
            ("color", COLORS),
            ("name_position", NAME_POSITIONS),
        ):
            if getattr(self, option) not in allowed:
                raise ValueError(f"{option} must be one of {', '.join(allowed)}; got {getattr(self, option)!r}")
        if self.design != "named" and self.mode != "both":
            raise ValueError(f"mode {self.mode!r} needs the named design: the {self.design} design has no outline band")
        if self.outline and self.design != "rows":
            raise ValueError("outline needs the rows design")


@dataclass
class RenderResult:
    svg_path: Path
    png_path: Path | None
    layouts: list[LineLayout]
    report: dict[str, Any] = field(default_factory=dict)


def load_canvas(path: Path, long_edge: int) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    scale = min(1.0, long_edge / max(image.size))
    if scale < 1.0:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
    return np.array(image)


def word_stream(text: str, uppercase: bool) -> list[str]:
    words = []
    for phrase in parse_words(text):
        for w in phrase.split():
            w = w.strip()
            if w:
                words.append(w.upper() if uppercase else w)
    if not words:
        raise ValueError("no words given")
    return words


def _seeds(mask_a: np.ndarray, scale: float, faces: list[Face], spacing_px: float) -> list[tuple[float, float]]:
    """Seeds in priority order: facial features first, then a grid outward from the face."""
    seeds: list[tuple[float, float]] = []
    for f in faces[:1]:
        seeds += [
            f.nose,
            f.right_eye,
            f.left_eye,
            ((f.mouth_left[0] + f.mouth_right[0]) / 2, (f.mouth_left[1] + f.mouth_right[1]) / 2 + 0.1 * f.box[3]),
        ]
    ys, xs = np.nonzero(mask_a)
    if xs.size == 0:
        return seeds
    step = max(2, int(spacing_px * scale))
    grid = [
        (x / scale, y / scale)
        for y in range(0, mask_a.shape[0], step)
        for x in range(0, mask_a.shape[1], step)
        if mask_a[y, x]
    ]
    cx, cy = faces[0].center if faces else (float(xs.mean() / scale), float(ys.mean() / scale))
    grid.sort(key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
    return seeds + grid


def _smooth_line(points: np.ndarray, step: float) -> np.ndarray:
    if len(points) < 5:
        return points
    k = np.array([1, 2, 3, 2, 1], dtype=np.float64)
    k /= k.sum()
    pad = np.vstack([points[:1].repeat(2, 0), points, points[-1:].repeat(2, 0)])
    sm = np.column_stack([np.convolve(pad[:, 0], k, "valid"), np.convolve(pad[:, 1], k, "valid")])
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(sm, axis=0).T))])
    us = np.append(np.arange(0.0, arc[-1], step), arc[-1])
    return np.column_stack([np.interp(us, arc, sm[:, 0]), np.interp(us, arc, sm[:, 1])])


def _wash_png(tone_smooth: np.ndarray, mask_a: np.ndarray, opts: RenderOptions, rgb_a: np.ndarray) -> bytes:
    """Faint blurred tone image drawn under the text (analysis resolution, scaled up by the SVG)."""
    soft = cv2.GaussianBlur(mask_a.astype(np.float32), (0, 0), 3.0)
    level = np.clip(tone_smooth, 0, 1) * soft * opts.wash
    if opts.color == "photo":
        hue = cv2.GaussianBlur(rgb_a, (0, 0), 6.0).astype(np.float32)
        hue = hue / np.maximum(hue.max(axis=2, keepdims=True), 1.0)
    else:
        hue = np.broadcast_to(np.array(MONO_FILL, np.float32) / 255.0, rgb_a.shape)
    rgb = np.clip(hue * level[..., None] * 255.0, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return buf.tobytes()


def subject_mask(rgb: np.ndarray, faces: list[Face], opts: RenderOptions) -> tuple[np.ndarray, str, dict]:
    """The engine's subject mask: a gated manual mask if given, else the segmentation candidates.

    Controls that must use "the same mask as the engine" call this function.
    """
    if opts.mask_path is not None:
        h, w = rgb.shape[:2]
        manual = np.array(Image.open(opts.mask_path).convert("L").resize((w, h), Image.Resampling.NEAREST))
        mask = (manual > 127).astype(np.uint8) * 255
        quality = evaluate_portrait_mask(mask, [f.box for f in faces])
        if quality["mask_quality_warnings"] and not opts.allow_mask_warnings:
            from glyphforge.prep.quality import MaskQualityError

            raise MaskQualityError(
                "Manual mask failed the quality gate: " + "; ".join(quality["mask_quality_warnings"])
            )
        return mask, "manual", quality
    return segment_portrait(rgb, faces, allow_download=opts.allow_download)


def render_portrait(
    image_path: Path, words_text: str, out_dir: Path, options: RenderOptions | None = None
) -> RenderResult:
    opts = options or RenderOptions()
    timings: dict[str, float] = {}
    t0 = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal t0
        now = time.perf_counter()
        timings[name] = round(now - t0, 3)
        t0 = now

    rgb = load_canvas(Path(image_path), opts.long_edge)
    h, w = rgb.shape[:2]
    profile = build_profile(name=opts.name, keywords=words_text, story=opts.story, uppercase=opts.uppercase)
    words = [word for unit in profile.stream for word in unit.split()]
    faces = detect_faces(rgb)
    check_photo(rgb, faces)
    lap("load_and_faces")

    mask, mask_source, quality = subject_mask(rgb, faces, opts)
    lap("segment")

    # Analysis grid.
    scale = min(1.0, ANALYSIS_LONG_EDGE / max(h, w))
    aw, ah = round(w * scale), round(h * scale)
    rgb_a = cv2.resize(rgb, (aw, ah), interpolation=cv2.INTER_AREA)
    mask_a = cv2.resize(mask, (aw, ah), interpolation=cv2.INTER_NEAREST) > 0
    luma_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2GRAY).astype(np.float32)

    face = faces[0] if faces else None
    face_w = face.box[2] if face else max(h, w) / 6
    d_face = max(4.0, face_w / 40.0) * opts.line_scale
    d_body = max(5.5, face_w / 22.0) * opts.line_scale
    guides: list[FaceGuides] = (
        [face_guides(face, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), opts.eye_style)] if face else []
    )
    detail = detail_map((ah, aw), scale, guides) if guides else np.zeros((ah, aw), np.float32)
    # Lane spacing (T7): one spacing for the whole canvas; text size scales from it.
    rows = opts.design == "rows"
    spacing = max(h, w) / (ROWS_ON_LONG_EDGE if rows else LINES_ON_LONG_EDGE) * opts.line_scale
    base = np.full((ah, aw), spacing, np.float32)

    reference = None
    if face is not None:
        reference = np.zeros((ah, aw), np.uint8)
        fx, fy, fw_, fh_ = (v * scale for v in face.box)
        cv2.ellipse(
            reference, (int(fx + fw_ / 2), int(fy + fh_ * 0.55)), (int(fw_ * 0.45), int(fh_ * 0.5)), 0, 0, 360, 255, -1
        )
        reference &= mask_a.astype(np.uint8) * 255
    tone = tone_map(rgb_a, mask_a.astype(np.uint8), clahe_tile_px=max(16.0, face_w * scale / 3), reference=reference)
    if opts.face_boost > 0 and guides:
        # Gamma < 1 where the face is: monotonic, so light/shadow order is kept.
        zone = np.clip(detail / max(float(detail.max()), 1e-6), 0, 1)
        tone = tone ** (1.0 - opts.face_boost * zone)
    tone_smooth = cv2.GaussianBlur(tone, (0, 0), max(1.0, float(np.median(base)) * scale))
    separation = separation_map(base, tone_smooth)
    lap("tone")

    field_guides = []
    for g in guides:
        ed = g.eye_distance * scale
        for ring in g.eye_rings:
            field_guides.append((ring * scale, opts.eye_style == "rings", 0.22 * ed, 1.0))
        field_guides.append((g.mouth * scale, True, 0.18 * ed, 1.0))
        field_guides.append((g.jaw * scale, False, 0.2 * ed, 1.0))
    orient = build_field(luma_a, mask_a, scale, detail_px=float(np.median(base)) * scale, guides=field_guides)
    lap("field")

    # Large text first: body lanes are then traced around it.
    free = mask_a.copy()
    face_box = face.box if face else None
    name_words = profile.name[0].split() if profile.name else []
    plain = opts.design == "plain"
    name_band = None if plain else place_name(name_words, mask_a, scale, face_box, max(h, w), opts.name_position)
    if name_band is not None:
        close_band(free, scale, name_band)
    name_tier: dict[str, Any] = {"placed": name_band is not None, "font_px": name_band.size if name_band else None}
    if opts.name.strip() and name_band is None:
        name_tier["reason"] = (
            "the plain design has no large name"
            if plain
            else "no room on the body for the name at a readable size"
            if name_words
            else "the font has no letters for this name"
        )
    keyword_bands = place_keywords(
        [] if plain else main_words(profile, TOP_KEYWORDS),
        free,
        tone_smooth,
        scale,
        face_box,
        max(h, w),
        name_size=name_band.size if name_band else None,
        **({"sizes": tuple(size * opts.line_scale for size in KEYWORD_SIZES)} if rows else {}),
    )
    barrier = mask_a & ~free
    lap("large_text")

    outline_a, body_a = split_mask(mask_a, OUTLINE_SPACINGS * spacing * scale)
    if plain or rows:
        outline_a, body_a = np.zeros_like(mask_a), mask_a
    drawn = {"outline": outline_a, "body": body_a, "both": mask_a}[opts.mode]
    lines: list[Streamline] = []
    # The outline comes first and does not depend on the mode; body lanes keep their distance from it.
    for region, region_mask in () if rows else (("outline", outline_a), ("body", body_a)):
        passes = [(_seeds(region_mask, scale, faces, spacing_px=d_body * 2.5), TraceParams())]
        # Fill pass: holes left at field singularities (eye corners, nose tip,
        # ends of lines) read as dark patches. Short lines that hold one short
        # word are allowed here, seeded on a fine grid.
        if opts.gap_fill:
            fill = TraceParams(min_length_ratio=1.4, max_curvature_x_size=0.5)
            passes.append((_seeds(region_mask, scale, [], spacing_px=d_face), fill))
        for seeds, params in passes:
            traced = trace_streamlines(
                orient, region_mask, separation.astype(np.float32), seeds, params, barrier, existing=lines
            )
            lines += [replace(s, region=region) for s in traced]
        if opts.mode == region:
            break
    lines = [s for s in lines if opts.mode in ("both", s.region)]
    lines = [replace(s, points=_smooth_line(s.points, step=max(2.0, s.separation * 0.4))) for s in lines]
    lines.sort(key=lambda s: (round(float(s.points[:, 1].mean()) / max(d_body, 1)), float(s.points[:, 0].mean())))
    if rows:
        large_words = [(name_band, " ".join(name_words))] if name_band is not None else []
        large_words += [(band, keyword) for keyword, bands in keyword_bands.items() for band in bands]
        lines = straight_rows(mask, spacing, large_words)
    lap("trace")

    levels = tone_levels() if rows else engine_levels()

    def sample(arr: np.ndarray, x: float, y: float) -> float:
        i = min(ah - 1, max(0, int(y * scale)))
        j = min(aw - 1, max(0, int(x * scale)))
        return float(arr[i, j])

    if opts.color == "photo":
        hues, hue_index = base_hues(blurred_hue(rgb, mask, HUE_BLUR_SPACINGS * spacing * scale, (ah, aw)), mask_a)
        hues = hues * 255.0

        def color_at(x: float, y: float, fill: float) -> tuple[int, int, int]:
            return tuple(int(round(float(c) * fill)) for c in hues[int(sample(hue_index, x, y))])
    else:

        def color_at(x: float, y: float, fill: float) -> tuple[int, int, int]:
            return tuple(int(round(c * fill)) for c in MONO_FILL)

    def large(band: Band, text: list[str], weight: int, tier: str, line_id: int) -> LineLayout:
        i = slice(max(0, int((band.cy - band.size / 2) * scale)), int((band.cy + band.size / 2) * scale) + 1)
        j = slice(max(0, int((band.cx - band.width / 2) * scale)), int((band.cx + band.width / 2) * scale) + 1)
        wanted = TIER_FILL_MIN[tier] + (1 - TIER_FILL_MIN[tier]) * float(tone_smooth[i, j].mean())
        fill = min((lv.fill for lv in levels if lv.fill >= TIER_FILL_MIN[tier]), key=lambda f: abs(f - wanted))
        region = "outline" if sample(outline_a, band.cx, band.cy) else "body"
        return band_layout(line_id, band, text, weight, color_at(band.cx, band.cy, fill), levels, tier, region)

    large_text = [(name_band, name_words, NAME_WEIGHT, "name")] if name_band is not None else []
    large_text += [(b, k.split(), KEYWORD_WEIGHT, "keyword") for k, bands in keyword_bands.items() for b in bands]
    tier_layouts = [large(*item, line_id=len(lines) + n) for n, item in enumerate(large_text)]

    # Rows take the photo's brightness as it is, at full size, like the halftone they come from: no correction passes.
    luma = (rgb @ np.array([0.299, 0.587, 0.114])) / 255.0
    lit = np.zeros((h, w), bool)
    if opts.outline:
        lit = split_mask(mask, spacing)[0]
        if face is not None:
            fx, fy, fw_, fh_ = face.box
            down = slice(max(0, math.floor(fy)), math.ceil(fy + fh_) + 1)
            lit[down, max(0, math.floor(fx)) : math.ceil(fx + fw_) + 1] = False

    def row_tone(x: float, y: float) -> float:
        i, j = min(h - 1, int(y)), min(w - 1, int(x))
        return max(float(luma[i, j]), ROW_OUTLINE_TONE if lit[i, j] else 0.0)

    def layout(tone_used: np.ndarray) -> list[LineLayout]:
        body = layout_text(
            lines,
            words,
            row_tone if rows else lambda x, y: sample(tone_used, x, y),
            lambda x, y: sample(base, x, y),
            color_at,
            levels,
            min_tone=lambda line: OUTLINE_MIN_TONE if line.region == "outline" else 0.0,
        )
        return body + tier_layouts

    def render_small(candidate: list[LineLayout]) -> np.ndarray:
        with tempfile.TemporaryDirectory() as tmp:
            svg = write_svg(
                candidate, levels, (w, h), Path(tmp) / "fit.svg", background=opts.background, embed_fonts=False
            )
            small = cv2.cvtColor(rasterize_svg(svg, zoom=scale), cv2.COLOR_RGB2GRAY).astype(np.float32)
        small = cv2.resize(small, (aw, ah), interpolation=cv2.INTER_AREA)
        if body_only.any() and barrier.any():
            # No body lane can change the light inside a closed band. Left in, the bright name would dominate the
            # gain fit and the loop would darken the whole portrait, so the bands count as already on target.
            gain, offset = np.polyfit(target_soft[body_only], cv2.GaussianBlur(small, (0, 0), sigma)[body_only], 1)
            small[barrier] = np.maximum(gain * target[barrier] + offset, 0)
        return small * drawn

    # A region that is not drawn is dark in the target too, like the background, so it cannot pull the fit.
    # The outline's minimum brightness is part of the target, or the loop would keep correcting for it.
    target = linear_target(luma_a, mask_a)
    target = np.where(outline_a, np.maximum(target, OUTLINE_MIN_TONE), target).astype(np.float32) * drawn
    sigma = max(1.0, spacing * scale)
    target_soft = cv2.GaussianBlur(target.astype(np.float32), (0, 0), sigma)
    near_bands = cv2.dilate(barrier.astype(np.uint8), np.ones((2 * int(2 * sigma) + 1,) * 2, np.uint8)) > 0
    body_only = drawn & ~near_bands
    layouts, tone_fit = fit_tone(layout, render_small, target, tone, drawn, sigma, loops=0 if rows else opts.tone_loops)
    if not layouts:
        raise ValueError(f"nothing to draw: mode {opts.mode!r} has no room for text on this subject")
    lap("layout")

    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(out_dir / "mask.png")
    wash_png = _wash_png(tone_smooth, mask_a, opts, rgb_a) if opts.wash > 0 else None
    svg_path = write_svg(
        layouts,
        levels,
        (w, h),
        out_dir / "portrait.svg",
        background=opts.background,
        embed_fonts=opts.embed_fonts,
        wash_png=wash_png,
    )
    lap("svg")
    png_path = None
    if opts.write_png:
        png_path = save_png(rasterize_svg(svg_path), out_dir / "portrait.png")
        lap("png")

    word_count = sum(len(line.words) for line in layouts)
    report: dict[str, Any] = {
        "input": str(image_path),
        "canvas": [w, h],
        "design": opts.design,
        "mode": opts.mode,
        "color": opts.color,
        "name_position": opts.name_position,
        "lanes": {  # without the name and keyword lanes, which are drawn in every mode
            region: sum(q.region == region and q.tier == "body" for q in layouts) for region in ("outline", "body")
        },
        "faces_detected": len(faces),
        "mask_source": mask_source,
        "mask_quality": quality,
        "line_spacing_px": round(spacing, 2),
        "tone_error_rms": [round(e, 4) for e in tone_fit.errors],
        "tiers": {
            "name": name_tier,
            "keywords": {k: (max(b.size for b in bands) if bands else None) for k, bands in keyword_bands.items()},
        },
        "streamlines": len(lines),
        "text_lines": len(layouts),
        "words": word_count,
        "glyphs": sum(len(wd.glyphs) for line in layouts for wd in line.words),
        "timings_seconds": timings,
        "total_seconds": round(sum(timings.values()), 3),
        "options": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(opts).items()},
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return RenderResult(svg_path=svg_path, png_path=png_path, layouts=layouts, report=report)
