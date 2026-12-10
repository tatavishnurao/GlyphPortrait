import numpy as np

from glyphforge.baselines.lanes.config import MicrographyStyleConfig
from glyphforge.baselines.lanes.lanes import generate_lanes
from glyphforge.baselines.lanes.ordering import order_lanes
from glyphforge.baselines.lanes.preprocess import PreprocessResult
from glyphforge.baselines.lanes.regions import REGION_KEYS, extract_regions
from glyphforge.baselines.lanes.vectorize import vectorize_mask, vectorize_regions


def test_region_extraction_returns_expected_keys():
    rgb = np.zeros((96, 96, 3), dtype=np.uint8)
    rgb[18:78, 24:72] = (210, 150, 95)
    rgb[60:82, 28:68] = (210, 30, 25)
    subject = np.zeros((96, 96), dtype=np.uint8)
    subject[18:82, 24:72] = 255
    prep = PreprocessResult(rgb, subject, np.mean(rgb, axis=2).astype(np.uint8), subject, "black", (96, 96))
    result = extract_regions(prep)
    assert set(REGION_KEYS).issubset(result.masks)
    assert result.masks["subject"].shape == (96, 96)


def test_vectorize_returns_contours_for_synthetic_mask():
    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[20:60, 15:65] = 255
    contours = vectorize_mask("skin_or_warm", mask)
    assert contours
    assert contours[0].closed


def test_lane_generation_returns_long_enough_lanes():
    mask = np.zeros((120, 180), dtype=np.uint8)
    mask[20:100, 20:160] = 255
    contours = {"skin_or_warm": vectorize_mask("skin_or_warm", mask)}
    lanes, diagnostics = generate_lanes(
        {"skin_or_warm": mask, "subject": mask}, contours, MicrographyStyleConfig(min_lane_length_px=40)
    )
    assert lanes
    assert min(lane.length_px for lane in lanes) >= 40
    assert diagnostics["skin_or_warm"]["accepted_lanes"] == len(lanes)


def test_ordering_is_deterministic():
    mask = np.zeros((120, 180), dtype=np.uint8)
    mask[20:100, 20:160] = 255
    contours = vectorize_regions({"skin_or_warm": mask, "subject": mask})
    lanes_a, _ = generate_lanes(
        {"skin_or_warm": mask, "subject": mask}, contours, MicrographyStyleConfig(min_lane_length_px=40)
    )
    lanes_b, _ = generate_lanes(
        {"skin_or_warm": mask, "subject": mask}, contours, MicrographyStyleConfig(min_lane_length_px=40)
    )
    assert [(lane.id, lane.points[0]) for lane in order_lanes(lanes_a)] == [
        (lane.id, lane.points[0]) for lane in order_lanes(lanes_b)
    ]
