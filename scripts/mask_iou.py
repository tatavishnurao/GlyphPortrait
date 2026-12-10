"""Mask IoU against hand-labelled masks (T4 purpose check).

    python scripts/mask_iou.py                # holdout
    python scripts/mask_iou.py --set eval

A hand-labelled mask is data/<set>/masks/<id>.png (white = subject). Photos without one are listed as not labelled;
the engine is not run for them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def table(set_name: str) -> str:
    from glyphforge.baselines.halftone import engine_mask

    set_dir = ROOT / "data" / set_name
    rows = ["| Photo | IoU |", "|---|---|"]
    for entry in json.loads((set_dir / "manifest.json").read_text(encoding="utf-8"))["images"]:
        label = set_dir / "masks" / f"{entry['id']}.png"
        if not label.exists():
            rows.append(f"| {entry['id']} | not labelled |")
            continue
        mask = engine_mask(set_dir / entry["file"]) > 0
        truth = Image.open(label).convert("L").resize(mask.shape[::-1], Image.Resampling.NEAREST)
        rows.append(f"| {entry['id']} | {iou(mask, np.array(truth) > 127):.3f} |")
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="holdout", choices=["eval", "holdout"])
    print(table(parser.parse_args().set))
