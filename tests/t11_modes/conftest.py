"""One cached renderer for the folder: each photo, mode and color is rendered once."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import t11_helpers as h
from PIL import Image

from glyphforge.pipeline import RenderOptions, load_canvas, render_portrait
from glyphforge.svg.raster import rasterize_svg


@dataclass
class Render:
    result: object
    svg: str
    mask: np.ndarray
    _raster: np.ndarray | None = None

    @property
    def layouts(self):
        return self.result.layouts

    @property
    def report(self):
        return self.result.report

    @property
    def raster(self):
        if self._raster is None:
            self._raster = rasterize_svg(self.svg)
        return self._raster


@pytest.fixture(scope="session")
def inputs(tmp_path_factory):
    """Photos (canvas-sized PNGs, so that no resampling hides a copied pixel) and the synthetic mask."""
    folder = tmp_path_factory.mktemp("t11_inputs")
    rgb = load_canvas(h.PHOTO, h.LONG_EDGE)
    mask = h.synthetic_mask(rgb.shape[:2])
    sign = h.stripe_sign(rgb.shape[:2])
    arrays = {
        "plain": rgb,
        "blue_suit": h.blue_suit(rgb),
        "red": h.red_inside_green_outside(rgb, mask),
        "noise": h.pixel_noise(rgb, seed=1),
        "stripes": h.equal_luma_chroma(rgb, sign, -sign),
        "black_outside": rgb * (mask[..., None] > 0),
        "red_outside": np.where(mask[..., None] > 0, rgb, np.uint8([255, 0, 0])),
    }
    paths = {name: folder / f"{name}.png" for name in arrays}
    for name, array in arrays.items():
        Image.fromarray(array).save(paths[name])
    Image.fromarray(mask).save(folder / "mask.png")
    recoloured = np.where(h.head_box(mask.shape), 0, mask)  # the part of the subject that noise and stripes cover
    return SimpleNamespace(arrays=arrays, paths=paths, mask=mask, mask_path=folder / "mask.png", recoloured=recoloured)


@pytest.fixture(scope="session")
def fresh_render(inputs, tmp_path_factory):
    def render(photo, mode, color, own_mask=False, mask_path=None, tone_loops=0, **extra):
        options = RenderOptions(
            mode=mode,
            color=color,
            long_edge=h.LONG_EDGE,
            line_scale=h.LINE_SCALE,
            tone_loops=tone_loops,
            write_png=False,
            allow_download=False,
            mask_path=None if own_mask else mask_path or inputs.mask_path,
            allow_mask_warnings=True,
            **extra,
        )
        out = tmp_path_factory.mktemp(f"{photo}_{mode}_{color}")
        result = render_portrait(inputs.paths[photo], h.WORDS, out, options)
        mask = np.array(Image.open(out / "mask.png"))
        return Render(result, result.svg_path.read_text(encoding="utf-8"), mask)

    return render


@pytest.fixture(scope="session")
def render(fresh_render):
    cache = {}

    def cached(photo, mode, color, **extra):
        key = (photo, mode, color, *sorted(extra.items()))
        if key not in cache:
            cache[key] = fresh_render(photo, mode, color, **extra)
        return cache[key]

    return cached
