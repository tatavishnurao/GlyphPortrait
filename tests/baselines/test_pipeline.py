from pathlib import Path

import numpy as np
from PIL import Image

from glyphforge.baselines.lanes.config import CanvasConfig, MicrographyStyleConfig, PipelineConfig
from glyphforge.baselines.lanes.pipeline import run_pipeline
from glyphforge.baselines.lanes.profiles import profile_from_prompt


def test_pipeline_smoke_generates_svg_and_metrics(tmp_path: Path):
    image_path = tmp_path / "person.png"
    rgb = np.zeros((96, 96, 3), dtype=np.uint8)
    rgb[14:82, 30:66] = (220, 155, 100)
    rgb[58:88, 24:72] = (210, 30, 24)
    Image.fromarray(rgb, "RGB").save(image_path)
    profile = profile_from_prompt("Subject, Hero, Legacy, Focus, Champion")
    config = PipelineConfig(canvas=CanvasConfig(long_edge=96), style=MicrographyStyleConfig(min_lane_length_px=28))
    metrics = run_pipeline(image_path, profile, tmp_path / "out", config=config)
    assert (tmp_path / "out" / "current_best.svg").exists()
    assert (tmp_path / "out" / "current_best_metrics.json").exists()
    assert metrics["lane_count"] > 0
