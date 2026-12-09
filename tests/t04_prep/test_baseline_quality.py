from pathlib import Path

import numpy as np
from PIL import Image

from glyphforge.baselines.lanes.config import CanvasConfig
from glyphforge.baselines.lanes.preprocess import load_and_preprocess


def _write_rgb_and_mask(tmp_path: Path, mask: np.ndarray) -> tuple[Path, Path]:
    image_path = tmp_path / "person.png"
    mask_path = tmp_path / "mask.png"
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    rgb[..., :] = (20, 20, 20)
    rgb[mask > 0] = (220, 150, 95)
    Image.fromarray(rgb, "RGB").save(image_path)
    Image.fromarray(mask.astype(np.uint8), "L").save(mask_path)
    return image_path, mask_path


def test_manual_mask_override_is_used(tmp_path: Path):
    mask = np.zeros((96, 96), dtype=np.uint8)
    mask[20:76, 28:68] = 255
    image_path, mask_path = _write_rgb_and_mask(tmp_path, mask)

    prep = load_and_preprocess(image_path, CanvasConfig(long_edge=96), mask_path=mask_path)

    assert prep.mask_source == "manual"
    assert prep.mask_quality["mask_quality_status"] == "ok"
    assert 0.20 < prep.mask_quality["subject_coverage"] < 0.30


def test_full_canvas_mask_warns(tmp_path: Path):
    mask = np.ones((96, 96), dtype=np.uint8) * 255
    image_path, mask_path = _write_rgb_and_mask(tmp_path, mask)

    prep = load_and_preprocess(image_path, CanvasConfig(long_edge=96), mask_path=mask_path)

    warnings = prep.mask_quality["mask_quality_warnings"]
    assert "Subject mask covers most of the canvas; background likely swallowed." in warnings


def test_tiny_mask_warns(tmp_path: Path):
    mask = np.zeros((96, 96), dtype=np.uint8)
    mask[45:49, 45:49] = 255
    image_path, mask_path = _write_rgb_and_mask(tmp_path, mask)

    prep = load_and_preprocess(image_path, CanvasConfig(long_edge=96), mask_path=mask_path)

    warnings = prep.mask_quality["mask_quality_warnings"]
    assert "Subject mask too small." in warnings


def test_fragmented_mask_warns(tmp_path: Path):
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[20:55, 20:55] = 255
    mask[65:100, 65:100] = 255
    image_path, mask_path = _write_rgb_and_mask(tmp_path, mask)

    prep = load_and_preprocess(image_path, CanvasConfig(long_edge=120), mask_path=mask_path)

    warnings = prep.mask_quality["mask_quality_warnings"]
    assert "Subject mask fragmented." in warnings
    assert prep.mask_quality["largest_component_ratio"] < 0.70


def test_normal_synthetic_mask_passes_quality(tmp_path: Path):
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[20:105, 35:85] = 255
    image_path, mask_path = _write_rgb_and_mask(tmp_path, mask)

    prep = load_and_preprocess(image_path, CanvasConfig(long_edge=120), mask_path=mask_path)

    assert prep.mask_quality["mask_quality_status"] == "ok"
    assert prep.mask_quality["mask_quality_warnings"] == []
