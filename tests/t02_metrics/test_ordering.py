"""T2 purpose check: photo > masked halftone > plain halftone > shuffled > noise, for every metric.

"Photo" is the subject-on-black target itself. The claim is about the mean over the holdout set;
single photos can and do break the lower rungs (see docs/evaluation.md).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from glyphforge.baselines.halftone import engine_mask, render_halftone, render_masked_halftone
from glyphforge.gate.controls import noise_image, shuffled_copy
from glyphforge.gate.metrics import _luma, face_regions
from glyphforge.gate.similarity import HIGHER_IS_BETTER, similarity, target_image
from glyphforge.pipeline import load_canvas
from glyphforge.prep.faces import detect_faces

ROOT = Path(__file__).resolve().parents[2]
HOLDOUT = ROOT / "data" / "holdout"
ORDER = ["photo", "masked", "plain", "shuffled", "noise"]


@pytest.fixture(scope="module")
def table(tmp_path_factory) -> list[dict[str, dict[str, float]]]:
    words = (ROOT / "data" / "eval" / "words.txt").read_text(encoding="utf-8")
    out = tmp_path_factory.mktemp("ordering")
    rows = []
    for entry in json.loads((HOLDOUT / "manifest.json").read_text(encoding="utf-8"))["images"]:
        photo = HOLDOUT / entry["file"]
        rgb = load_canvas(photo, 1400)
        face = detect_faces(rgb)[0]
        target = target_image(_luma(rgb), engine_mask(photo))
        masked = render_masked_halftone(photo, words, out / entry["id"])
        plain = render_halftone(photo, words, out / entry["id"])
        images = {
            "photo": target,
            "masked": _luma(np.array(Image.open(masked.png_path).convert("RGB"))),
            "plain": _luma(np.array(Image.open(plain.png_path).convert("RGB"))),
            "shuffled": shuffled_copy(target),
            "noise": noise_image(target.shape),
        }
        regions = face_regions(face, rgb.shape[1], rgb.shape[0])
        rows.append({name: similarity(target, image, regions, face.box[2]) for name, image in images.items()})
    return rows


@pytest.mark.parametrize("metric", list(HIGHER_IS_BETTER))
def test_holdout_mean_ordering(table, metric):
    sign = 1 if HIGHER_IS_BETTER[metric] else -1
    means = [sign * float(np.mean([row[name][metric] for row in table])) for name in ORDER]
    assert all(a > b for a, b in zip(means, means[1:])), dict(zip(ORDER, (sign * m for m in means)))
