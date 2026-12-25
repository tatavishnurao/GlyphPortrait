"""One photo and some text in, one print-size portrait out. The command line and the web page both call ``render``.

Steps: find the person in the whole photo, choose the part of the photo that fits the canvas (crop and pad, never
stretch), run the engine on that part, then give the SVG the exact output size. Nothing is downloaded here.
"""

from __future__ import annotations

import importlib.util
import math
import os
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from glyphforge.canvas.fit import CanvasError, CanvasFit, fit_canvas, output_size
from glyphforge.models import ModelUnavailable, model_path
from glyphforge.pipeline import RenderOptions, RenderResult, render_portrait, subject_mask
from glyphforge.prep.checks import PrepError, check_photo
from glyphforge.prep.faces import Face, detect_faces
from glyphforge.prep.quality import MaskQualityError
from glyphforge.svg.raster import rasterize_svg, save_png
from glyphforge.words.profile import build_profile

MAX_ASPECT = 10  # a narrower canvas leaves no room to draw a face


class InputError(ValueError):
    """The photo, the text or the output path cannot be used; the message says why."""


# Problems the user can fix. Callers show the message; anything else is a bug and keeps its traceback.
USER_ERRORS = (InputError, PrepError, CanvasError, MaskQualityError, ModelUnavailable)


def _open_photo(path: Path) -> Image.Image:
    if not path.is_file():
        raise InputError(f"photo not found: {path}")
    try:
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")  # phone photos are often stored sideways
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise InputError(f"cannot read the photo {path}: use a JPEG or PNG file ({exc})") from exc


def _check_text(text: str, name: str) -> None:
    if not text.strip():
        raise InputError("the text is empty: give some words to draw")
    try:
        build_profile(name=name, keywords=text)
    except ValueError as exc:
        raise InputError(str(exc)) from exc


def _png_path(photo: Path, out_svg: Path) -> Path:
    if out_svg.suffix.lower() != ".svg":
        raise InputError(f"the output file must end in .svg: {out_svg}")
    png = out_svg.with_suffix(".png")
    if png.exists() and png.samefile(photo):
        raise InputError(f"the PNG would replace your photo {photo}: choose another output name")
    return png


def _check_models(options: RenderOptions) -> None:
    """Stop before the engine would download a model."""
    try:
        model_path("yunet", download=False)
    except ModelUnavailable as exc:
        raise ModelUnavailable("the face detection model is missing; run: glyph setup") from exc
    if options.mask_path is None and importlib.util.find_spec("rembg") and importlib.util.find_spec("onnxruntime"):
        home = os.environ.get("U2NET_HOME") or Path(os.environ.get("XDG_DATA_HOME", "~")) / ".u2net"
        if not (Path(home).expanduser() / "u2net.onnx").is_file():
            raise ModelUnavailable("rembg is installed but its model is not: run 'rembg d u2net' once")


def _find_person(rgb: np.ndarray, faces: list[Face], options: RenderOptions) -> tuple[np.ndarray, str, dict]:
    try:
        return subject_mask(rgb, faces, options)
    except MaskQualityError as exc:
        reason = str(exc).split(" Pass --mask")[0]  # that advice is for other tools: ``glyph`` has no such option
        raise MaskQualityError(f"{reason} Use a photo where the person stands out from the background.") from exc


def _to_canvas(
    image: Image.Image, photo_size: tuple[int, int], fit: CanvasFit, scale: float, size: tuple[int, int], method: int
) -> Image.Image:
    """The view box of ``image`` at ``scale`` engine pixels per photo pixel. Black where the photo runs out."""
    left, top = fit.view_box[:2]
    # Whole canvas pixels that the photo covers, and the part of the photo under them.
    x0, y0 = max(0, math.ceil(-left * scale)), max(0, math.ceil(-top * scale))
    x1 = min(size[0], math.floor((photo_size[0] - left) * scale))
    y1 = min(size[1], math.floor((photo_size[1] - top) * scale))
    kx, ky = image.width / photo_size[0], image.height / photo_size[1]  # a mask is smaller than the photo
    box = (
        max(0.0, (x0 / scale + left) * kx),
        max(0.0, (y0 / scale + top) * ky),
        min(float(image.width), (x1 / scale + left) * kx),
        min(float(image.height), (y1 / scale + top) * ky),
    )
    canvas = Image.new(image.mode, size)
    canvas.paste(image.resize((x1 - x0, y1 - y0), method, box=box), (x0, y0))
    # The canvas can end part of a pixel after the photo. Repeat the photo's last line there, so that a person who
    # runs off the photo also runs off the canvas and gets no false outline along the edge.
    if x1 == size[0] - 1:
        canvas.paste(canvas.crop((x1 - 1, 0, x1, size[1])), (x1, 0))
    if y1 == size[1] - 1:
        canvas.paste(canvas.crop((0, y1 - 1, size[0], y1)), (0, y1))
    return canvas


def _hide_false_faces(photo: Image.Image, mask: Image.Image, face: tuple[float, float]) -> Image.Image:
    """Black out the background under any "face" that is not the person's; ``face`` is the centre of the real one.

    The engine looks for faces again in the cropped photo, and at the new scale an object can pass for one: the
    helmet in data/eval/images/mae_jemison.jpg does at 4x5. The person's own pixels are never changed.
    """
    rgb, background = np.array(photo), np.array(mask) <= 127
    for x, y, w, h in (found.box for found in detect_faces(rgb)):
        if not (x <= face[0] <= x + w and y <= face[1] <= y + h):
            box = np.s_[max(0, int(y)) : math.ceil(y + h), max(0, int(x)) : math.ceil(x + w)]
            rgb[box][background[box]] = 0
    return Image.fromarray(rgb)


def _set_output_size(svg: str, engine: tuple[int, int], view: tuple[float, float], out: tuple[int, int]) -> str:
    """Give the engine's SVG the exact output size. The view box has the same aspect, so nothing is stretched."""
    old = f'width="{engine[0]}" height="{engine[1]}" viewBox="0 0 {engine[0]} {engine[1]}"'
    if old not in svg:
        raise RuntimeError("the engine's SVG header has changed")
    return svg.replace(old, f'width="{out[0]}" height="{out[1]}" viewBox="0 0 {view[0]:.10g} {view[1]:.10g}"', 1)


def _write_all(files: list[tuple[Path, Path]]) -> None:
    """Copy each (source, target). Both are copied next to their targets first, so a failure replaces neither."""
    parts = [target.with_name(target.name + ".part") for _, target in files]
    try:
        for (source, target), part in zip(files, parts):
            if target.is_dir():
                raise IsADirectoryError(f"{target} is a folder")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, part)
        for (_, target), part in zip(files, parts):
            part.replace(target)
    except OSError as exc:
        for part in parts:
            if part.is_file():
                part.unlink()
        raise InputError(f"cannot write the output: {exc}") from exc


def _notes(report: dict) -> list[str]:
    """What the user should know about a finished render."""
    notes = []
    if report["mask_source"] == "face_grabcut":
        missing = "pphumanseg+grabcut: unavailable" in report["mask_quality"]["mask_attempts"]
        why = "is missing (run: glyph setup)" if missing else "failed on this photo"
        notes.append(f"the person model {why}; a simpler outline of the person was used")
    if "reason" in report["tiers"]["name"]:
        notes.append(f"the name was not drawn: {report['tiers']['name']['reason']}")
    return notes


def render(
    photo: Path,
    text: str,
    out_svg: Path,
    *,
    canvas: str = "4x5",
    options: RenderOptions | None = None,
    png: bool = False,
) -> RenderResult:
    """Write the portrait to ``out_svg`` and, with ``png``, next to it as a PNG. Nothing is written on an error."""
    photo, out_svg = Path(photo), Path(out_svg)
    options = replace(options or RenderOptions(), allow_download=False, write_png=False)
    out = output_size(canvas)
    if max(out) > MAX_ASPECT * min(out):
        raise CanvasError(f"canvas {canvas} is too narrow: one side may be at most {MAX_ASPECT} times the other")
    _check_text(text, options.name)
    image = _open_photo(photo)
    out_png = _png_path(photo, out_svg)
    _check_models(options)

    # Find the person in the whole photo, at the engine's working size.
    shrink = min(1.0, options.long_edge / max(image.size))
    small = image.resize((round(image.width * shrink), round(image.height * shrink)), Image.Resampling.LANCZOS)
    rgb = np.array(small)
    faces = detect_faces(rgb)
    check_photo(rgb, faces)
    mask, mask_source, quality = _find_person(rgb, faces, options)
    kx, ky = image.width / small.width, image.height / small.height
    x, y, w, h = cv2.boundingRect(mask)
    fit = fit_canvas(image.size, (x * kx, y * ky, w * kx, h * ky), out, anchor_bottom=True)

    # The engine's canvas has whole pixels; the view box cuts off the last part of a pixel where the aspect needs it.
    view = tuple(options.long_edge * side / max(out) for side in out)
    engine = (math.ceil(view[0]), math.ceil(view[1]))
    scale = options.long_edge / max(fit.view_box[2:])
    with tempfile.TemporaryDirectory() as tmp:
        cropped, cropped_mask = Path(tmp) / "photo.png", Path(tmp) / "subject.png"
        person = _to_canvas(Image.fromarray(mask), image.size, fit, scale, engine, Image.Resampling.BILINEAR)
        person.save(cropped_mask)
        cx, cy = faces[0].center
        face = ((cx * kx - fit.view_box[0]) * scale, (cy * ky - fit.view_box[1]) * scale)
        part = _to_canvas(image, image.size, fit, scale, engine, Image.Resampling.LANCZOS)
        _hide_false_faces(part, person, face).save(cropped)
        # The mask already passed its checks on the whole photo. Using it again keeps text out of the padding.
        engine_options = replace(options, mask_path=cropped_mask, allow_mask_warnings=True)
        try:
            result = render_portrait(cropped, text, Path(tmp) / "out", engine_options)
        except PrepError as exc:  # the whole photo passed the same checks, so the canvas is the cause
            raise CanvasError(f"the person is too small on canvas {canvas}; use a less extreme shape ({exc})") from exc
        except ValueError as exc:
            if str(exc).startswith("nothing to draw"):
                raise InputError(str(exc)) from exc
            raise
        svg = _set_output_size(result.svg_path.read_text(encoding="utf-8"), engine, view, out)
        done = Path(tmp) / "done.svg"
        done.write_text(svg, encoding="utf-8")
        files = [(done, out_svg)]
        if png:
            files.append((save_png(rasterize_svg(done), Path(tmp) / "done.png"), out_png))
        _write_all(files)

    result.report.update(input=str(photo), output_size=list(out), mask_source=mask_source, mask_quality=quality)
    result.report["notes"] = _notes(result.report)
    return RenderResult(out_svg, out_png if png else None, result.layouts, result.report)
