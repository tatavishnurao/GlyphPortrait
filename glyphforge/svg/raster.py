"""SVG -> pixels with resvg, which implements <textPath> to spec.

Every PNG the project publishes and every metric it reports comes from
rasterizing the master SVG here, never from a separate approximation.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from glyphforge.svg.fonts import FONT_DIR


class RasterizerUnavailable(RuntimeError):
    pass


def rasterize_svg(svg: Path | str, zoom: float = 1.0) -> np.ndarray:
    """Render an SVG file (Path) or markup (str) to an RGB uint8 array."""
    try:
        import resvg_py
    except ImportError as exc:  # pragma: no cover - resvg-py is a core dependency
        raise RasterizerUnavailable("resvg-py is not installed; pip install resvg-py") from exc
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
