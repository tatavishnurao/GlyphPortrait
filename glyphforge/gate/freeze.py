"""The T3 freeze: apply the win rule to recorded results, write them once, check the hash on every read.

The rule is stated in data/DECISIONS.md ("win rule, written before the T3 run"). This module only reads
result files written by scripts/evaluate.py; it renders nothing.

    python -m glyphforge.gate --freeze 2026-12-10   # build the freeze from data/*/results (refuses to overwrite)
    python -m glyphforge.gate --check 2026-12-10    # verify the hash and recompute the verdict
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import mean
from typing import Any

from glyphforge.gate.similarity import HIGHER_IS_BETTER

ROOT = Path(__file__).resolve().parents[2]
GATE_DIR = Path(__file__).resolve().parent

DECIDING = ("target_face_mae", "target_edge", "target_blur_r")
REPORTED = ("target_ssim",)
LEGIBILITY = "ocr_word_recovery_z4"
REPORTED_OCR = ("ocr_word_recovery_z1", "ocr_word_recovery_face_z4")

ARMS = {"halftone": "halftone", "masked_halftone": "masked-halftone", "engine": "streamlines"}
SET_DIRS = {"eval": "eval", "holdout": "holdout"}
DECIDING_SET = "holdout"


def _higher_is_better(key: str) -> bool:
    return HIGHER_IS_BETTER[key.removeprefix("target_")]


def compare_metric(engine: dict[str, dict], baseline: dict[str, dict], key: str) -> dict[str, Any]:
    """Mean and per-photo wins of the engine over the baseline for one metric."""
    higher = _higher_is_better(key)
    both = [i for i in engine if key in engine[i] and key in baseline[i]]
    missing = [i for i in engine if key not in engine[i] and key in baseline[i]]
    wins = sum((engine[i][key] > baseline[i][key]) if higher else (engine[i][key] < baseline[i][key]) for i in both)
    engine_mean = mean(engine[i][key] for i in both) if both else None
    baseline_mean = mean(baseline[i][key] for i in both) if both else None
    better_mean = bool(both) and (engine_mean > baseline_mean if higher else engine_mean < baseline_mean)
    return {
        "engine_mean": engine_mean,
        "baseline_mean": baseline_mean,
        "wins": wins,
        "photos": len(engine),
        "engine_unscored": missing,
        "passed": better_mean and wins > len(engine) / 2 and not missing,
    }


def verdict(engine_summary: dict, baseline_summary: dict) -> dict[str, Any]:
    """Apply the win rule to one photo set."""
    if engine_summary.get("wash") or engine_summary.get("source_derived"):
        raise ValueError("a washed (source-derived) render is excluded from the gate")
    engine = {row["id"]: row for row in engine_summary["per_image"]}
    baseline = {row["id"]: row for row in baseline_summary["per_image"]}
    if set(engine) != set(baseline):
        raise ValueError("engine and baseline results cover different photos")
    metrics = {key: compare_metric(engine, baseline, key) for key in DECIDING + REPORTED}

    both = [i for i in engine if LEGIBILITY in engine[i] and LEGIBILITY in baseline[i]]
    engine_ocr = mean(engine[i][LEGIBILITY] for i in both) if both else None
    baseline_ocr = mean(baseline[i][LEGIBILITY] for i in both) if both else None
    legibility = {"engine_mean": engine_ocr, "baseline_mean": baseline_ocr}
    legibility["passed"] = bool(both) and engine_ocr >= baseline_ocr
    return {
        "metrics": metrics,
        "legibility": legibility,
        "passed": all(metrics[key]["passed"] for key in DECIDING) and legibility["passed"],
    }


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def photos_sha(manifest_path: Path) -> str:
    """Hash of which photos were scored and their bytes; manifest notes such as appearance tags may change.

    A photo removed after a freeze stays in the hash through its id and sha256 under ``removed_images``.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    images = manifest["images"] + manifest.get("removed_images", [])
    listing = "".join(f"{e['id']} {e['sha256']}\n" for e in sorted(images, key=lambda e: e["id"]))
    return hashlib.sha256(listing.encode("utf-8")).hexdigest()


def build_freeze(date: str, root: Path = ROOT) -> dict[str, Any]:
    sets: dict[str, Any] = {}
    for name, folder in SET_DIRS.items():
        set_dir = root / "data" / folder
        paths = {arm: set_dir / "results" / f"{engine}_freeze-{date}.json" for arm, engine in ARMS.items()}
        summaries = {arm: json.loads(path.read_text(encoding="utf-8")) for arm, path in paths.items()}
        arms: dict[str, Any] = {}
        for arm, summary in summaries.items():
            rows = summary["per_image"]
            means = {}
            for key in DECIDING + REPORTED + (LEGIBILITY,) + REPORTED_OCR:
                values = [row[key] for row in rows if row.get(key) is not None]
                means[key] = mean(values) if values else None
            arms[arm] = {
                "results": paths[arm].relative_to(root).as_posix(),
                "results_sha256": _sha(paths[arm]),
                "photos": len(rows),
                "failed": sum(1 for row in rows if row.get("error")),
                "svg_valid": sum(1 for row in rows if row.get("svg_valid")),
                "means": means,
            }
        sets[name] = {
            "photos_sha256": photos_sha(set_dir / "manifest.json"),
            "arms": arms,
            "verdict": verdict(summaries["engine"], summaries["masked_halftone"]),
        }
    return {
        "date": date,
        "rule": "data/DECISIONS.md: win rule, written before the T3 run",
        "deciding_set": DECIDING_SET,
        "deciding_metrics": list(DECIDING),
        "legibility_floor": LEGIBILITY,
        "words_sha256": _sha(root / "data" / "eval" / "words.txt"),
        "engine_wash": 0.0,
        "passed": sets[DECIDING_SET]["verdict"]["passed"],
        "sets": sets,
    }


def freeze_path(date: str, directory: Path = GATE_DIR) -> Path:
    return directory / f"freeze-{date}.json"


def write_freeze(freeze: dict[str, Any], directory: Path = GATE_DIR) -> str:
    path = freeze_path(freeze["date"], directory)
    if path.exists():
        raise FileExistsError(f"{path.name} is frozen; record a new dated freeze instead")
    path.write_text(json.dumps(freeze, indent=2) + "\n", encoding="utf-8")
    digest = _sha(path)
    path.with_suffix(".sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def load_freeze(date: str, directory: Path = GATE_DIR) -> dict[str, Any]:
    """Read a freeze. A missing file or hash, or a hash that does not match, is an error."""
    path = freeze_path(date, directory)
    recorded = path.with_suffix(".sha256").read_text(encoding="utf-8").split()[0]
    if _sha(path) != recorded:
        raise ValueError(f"{path.name} does not match its recorded hash")
    return json.loads(path.read_text(encoding="utf-8"))
