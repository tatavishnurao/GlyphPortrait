"""SVG -> pixels with resvg, which implements <textPath> to spec.

Every PNG the project publishes and every metric it reports comes from
rasterizing the master SVG here, never from a separate approximation.
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

from glyphforge.svg.fonts import BUNDLED_FAMILY, bundled_font_files


class RasterizerUnavailable(RuntimeError):
    pass


class SvgError(ValueError):
    """The SVG is malformed, has duplicate ids, or has text that the bundled fonts cannot draw."""


_STYLE_FAMILY = re.compile(r"font-family\s*:\s*([^;]+)")


def _own_family(el: ET.Element) -> str | None:
    declared = _STYLE_FAMILY.findall(el.get("style") or "")
    return declared[-1].strip() if declared else el.get("font-family")


def _check_text_fonts(el: ET.Element, family: str | None, in_text: bool) -> None:
    """Every character inside <text> must resolve to the bundled family.

    System fonts are not loaded, so any other name (including generics such as
    sans-serif, or no font-family at all) would draw nothing without an error.
    CSS rules in <style> blocks are not interpreted; the project's SVGs do not use them for fonts.
    """
    family = _own_family(el) or family
    in_text = in_text or el.tag.rsplit("}", 1)[-1] == "text"
    if in_text and ((el.text or "").strip() or any((child.tail or "").strip() for child in el)):
        names = [n.strip().strip("'\"").lower() for n in (family or "").split(",")]
        if BUNDLED_FAMILY.lower() not in names:
            raise SvgError(f"text has no bundled font: font-family={family!r}")
    for child in el:
        _check_text_fonts(child, family, in_text)


def check_svg(text: str) -> None:
    """Raise SvgError for the cases resvg would otherwise render silently or not at all."""
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise SvgError(f"malformed SVG: {exc}") from exc
    seen: set[str] = set()
    for el in root.iter():
        ident = el.get("id")
        if ident is None:
            continue
        if ident in seen:
            raise SvgError(f"duplicate id {ident!r}")
        seen.add(ident)
    _check_text_fonts(root, None, False)


def rasterize_svg(svg: Path | str, zoom: float = 1.0, system_fonts: bool = False) -> np.ndarray:
    """Render an SVG file (Path) or markup (str) to an RGB uint8 array.

    Only the bundled font files are loaded. ``system_fonts=True`` additionally loads the
    machine's fonts; it exists so tests can show that doing so changes nothing.
    """
    try:
        import resvg_py
    except ImportError as exc:  # pragma: no cover - resvg-py is a core dependency
        raise RasterizerUnavailable("resvg-py is not installed; pip install resvg-py") from exc
    text = svg.read_text(encoding="utf-8") if isinstance(svg, Path) else svg
    check_svg(text)
    fonts = [str(path) for path in bundled_font_files()]
    if not fonts:
        raise RasterizerUnavailable("the bundled font files are missing")
    kwargs = {
        "zoom": float(zoom),
        "font_files": fonts,
        "skip_system_fonts": not system_fonts,
        "text_rendering": "geometric_precision",
    }
    if isinstance(svg, Path):
        data = resvg_py.svg_to_bytes(svg_path=str(svg), **kwargs)
    else:
        data = resvg_py.svg_to_bytes(svg_string=svg, **kwargs)
    image = Image.open(io.BytesIO(bytes(data)))
    if image.mode == "RGBA":
        # Transparent regions are composited on black, matching the dark style.
        background = Image.new("RGBA", image.size, (0, 0, 0, 255))
        image = Image.alpha_composite(background, image)
    return np.array(image.convert("RGB"))


def save_png(array: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, optimize=True)
    return path
