"""Fit a subject onto an output canvas: crop around it, pad where the photo runs out, never stretch.

A pure function of the image size, the subject box and the canvas. The result is a view box in source
pixels (it may extend past the photo; that part is padding) and one uniform scale to the output size.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

PRESETS_FILE = Path(__file__).with_name("presets.yaml")
MAX_PIXELS = 40_000_000
MIN_SUBJECT_SHARE = 0.60  # subject's long side vs the photo's short side
MARGIN = 0.08  # room around the subject, as a share of its long side

_LINE = re.compile(r"^([A-Za-z0-9_-]+):\s*(\d+)x(\d+)\s*$")


class CanvasError(ValueError):
    """The canvas or the subject cannot give a print-quality fit."""


def load_presets(path: Path = PRESETS_FILE) -> dict[str, tuple[int, int]]:
    presets: dict[str, tuple[int, int]] = {}
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        match = _LINE.match(line)
        if not match:
            raise CanvasError(f"{path.name}:{number}: expected 'name: WIDTHxHEIGHT', got {raw!r}")
        presets[match[1]] = (int(match[2]), int(match[3]))
    return presets


def output_size(canvas: str) -> tuple[int, int]:
    """A preset name or a custom 'WIDTHxHEIGHT'."""
    presets = load_presets()
    if canvas in presets:
        size = presets[canvas]
    else:
        match = re.fullmatch(r"(\d+)x(\d+)", canvas.strip())
        if not match:
            raise CanvasError(f"unknown canvas {canvas!r}; presets: {', '.join(presets)} or WIDTHxHEIGHT")
        size = (int(match[1]), int(match[2]))
    if size[0] < 1 or size[1] < 1:
        raise CanvasError(f"canvas {size[0]}x{size[1]} is empty")
    if size[0] * size[1] > MAX_PIXELS:
        raise CanvasError(f"canvas {size[0]}x{size[1]} is over the {MAX_PIXELS // 1_000_000} megapixel cap")
    return size


@dataclass(frozen=True)
class CanvasFit:
    view_box: tuple[float, float, float, float]  # x, y, w, h in source pixels
    padding: tuple[float, float, float, float]  # left, top, right, bottom, source pixels outside the photo
    size: tuple[int, int]  # output pixels
    scale: float  # output pixels per source pixel, the same on both axes


def _place(start: float, length: float, limit: float) -> float:
    """Shift a span of ``length`` that starts at ``start`` inside [0, limit] when it fits; centre it when not."""
    if length >= limit:
        return (limit - length) / 2
    return min(max(start, 0.0), limit - length)


def fit_canvas(
    image_size: tuple[int, int],
    subject_box: tuple[float, float, float, float],
    canvas: str | tuple[int, int],
    anchor_bottom: bool = False,
) -> CanvasFit:
    """``subject_box`` is (x, y, w, h) in source pixels.

    With ``anchor_bottom``, a subject cut off by the photo's bottom edge also runs off the bottom of the canvas:
    the view box ends where the photo ends, and all vertical padding is above the subject.
    """
    out_w, out_h = output_size(canvas) if isinstance(canvas, str) else output_size(f"{canvas[0]}x{canvas[1]}")
    img_w, img_h = image_size
    x, y, w, h = subject_box
    if w <= 0 or h <= 0:
        raise CanvasError("subject box is empty")
    if max(w, h) < MIN_SUBJECT_SHARE * min(img_w, img_h):
        raise CanvasError(
            f"subject is {max(w, h) / min(img_w, img_h):.0%} of the photo's short side; "
            f"at least {MIN_SUBJECT_SHARE:.0%} is needed. Crop the photo closer to the person."
        )
    pad = MARGIN * max(w, h)
    anchored = anchor_bottom and y + h >= img_h - 1
    need_w, need_h = w + 2 * pad, h + (pad if anchored else 2 * pad)
    aspect = out_w / out_h
    box_w, box_h = (need_w, need_w / aspect) if need_w / need_h >= aspect else (need_h * aspect, need_h)
    cx, cy = x + w / 2, y + h / 2
    bx = _place(cx - box_w / 2, box_w, img_w)
    by = img_h - box_h if anchored else _place(cy - box_h / 2, box_h, img_h)
    padding = (max(0.0, -bx), max(0.0, -by), max(0.0, bx + box_w - img_w), max(0.0, by + box_h - img_h))
    return CanvasFit(view_box=(bx, by, box_w, box_h), padding=padding, size=(out_w, out_h), scale=out_w / box_w)
