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

from glyphforge.svg.fonts import FONT_DIR, family_available


class RasterizerUnavailable(RuntimeError):
    pass


class SvgError(ValueError):
    """The SVG is malformed, has duplicate ids, or names no font that can be drawn."""


GENERIC_FAMILIES = {"serif", "sans-serif", "monospace", "cursive", "fantasy", "system-ui"}
_STYLE_FAMILY = re.compile(r"font-family\s*:\s*([^;]+)")


def _family_lists(root: ET.Element) -> list[str]:
    lists: list[str] = []
    for el in root.iter():
        if el.get("font-family"):
            lists.append(el.get("font-family"))
        style = el.get("style") or ""
        lists += [m.strip() for m in _STYLE_FAMILY.findall(style)]
    return lists


def check_svg(text: str) -> None:
    """Raise SvgError for the three cases resvg would otherwise render silently or not at all."""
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
    for family_list in _family_lists(root):
        names = [n.strip().strip("'\"") for n in family_list.split(",") if n.strip()]
        if any(n.lower() in GENERIC_FAMILIES for n in names):
            continue
        if not any(family_available(n) for n in names):
            raise SvgError(f"no available font for font-family {family_list!r}")


def rasterize_svg(svg: Path | str, zoom: float = 1.0) -> np.ndarray:
    """Render an SVG file (Path) or markup (str) to an RGB uint8 array."""
    try:
        import resvg_py
    except ImportError as exc:  # pragma: no cover - resvg-py is a core dependency
        raise RasterizerUnavailable("resvg-py is not installed; pip install resvg-py") from exc
    text = svg.read_text(encoding="utf-8") if isinstance(svg, Path) else svg
    check_svg(text)
    kwargs = {"zoom": float(zoom), "font_dirs": [str(FONT_DIR)], "text_rendering": "geometric_precision"}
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
