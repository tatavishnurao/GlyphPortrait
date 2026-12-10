"""Render the evaluation set with an engine and score every output.

    python scripts/evaluate.py --engine streamlines            # public set -> data/eval/results/
    python scripts/evaluate.py --engine lanes --tag baseline    # the pre-existing engine
    python scripts/evaluate.py --engine streamlines --set holdout --tag base  # fresh holdout, no report rewrite
    python scripts/evaluate.py --engine streamlines --set local # local-only set, results stay in local/

Renders go to outputs/eval/<engine>/<tag>/ (git-ignored). The summary JSON
records per-image metrics, aggregates and the hardware the timings ran on.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from glyphforge.gate.metrics import evaluate_svg  # noqa: E402

SETS = {
    "public": ROOT / "data" / "eval",
    "holdout": ROOT / "data" / "holdout",
    "local": ROOT / "local" / "eval",
}
WORDS = (ROOT / "data" / "eval" / "words.txt").read_text(encoding="utf-8")


def engine_info(out_dir: Path) -> dict[str, object]:
    """What the engine said about its own mask, read from its output files."""
    for name in ("report.json", "current_best_metrics.json"):
        path = out_dir / name
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            quality = data.get("mask_quality", data)
            return {
                "mask_source": data.get("mask_source"),
                "mask_warnings": list(quality.get("mask_quality_warnings", [])),
            }
    return {}


def render_lanes(image: Path, out_dir: Path, seed: int) -> Path:
    from glyphforge.baselines.lanes.config import CanvasConfig, PipelineConfig
    from glyphforge.baselines.lanes.pipeline import run_pipeline
    from glyphforge.baselines.lanes.profiles import profile_from_prompt

    config = PipelineConfig(canvas=CanvasConfig(long_edge=1400), output_dir=out_dir, seed=seed)
    run_pipeline(image, profile_from_prompt(WORDS), out_dir, config=config)
    return out_dir / "current_best.svg"


WASH: float | None = None  # set by --wash; None keeps the engine default


def render_streamlines(image: Path, out_dir: Path, seed: int) -> Path:
    from glyphforge.pipeline import RenderOptions, render_portrait

    result = render_portrait(
        image, WORDS, out_dir, RenderOptions(seed=seed) if WASH is None else RenderOptions(seed=seed, wash=WASH)
    )
    return result.svg_path


ENGINES = {"lanes": render_lanes, "streamlines": render_streamlines}


def hardware() -> dict[str, object]:
    cpu = platform.processor() or "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem_gb = None
    try:
        mem_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        pass
    import cv2
    import numpy

    return {
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "ram_gb": mem_gb,
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "opencv": cv2.__version__,
        "timing_note": "wall clock of the engine call only (excludes scoring), single process, CPU",
    }


AGG_KEYS = [
    "face_tone_r",
    "face_tone_ssim",
    "head_tone_r",
    "sface_forced",
    "render_face_found",
    "render_face_found_blur",
    "edge_recall_adapted",
    "ocr_word_recovery_z1",
    "ocr_word_recovery_z4",
    "ocr_word_recovery_face_z4",
    "face_text_coverage",
    "p95_curvature_x_font",
    "upside_down_share",
    "render_seconds",
]


def aggregate(rows: list[dict[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {"images": len(rows), "failed": sum(1 for r in rows if r.get("error"))}
    for key in AGG_KEYS:
        values = [float(r[key]) for r in rows if isinstance(r.get(key), (int, float, bool))]
        if values:
            out[key] = {"mean": mean(values), "median": median(values), "n": len(values)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", choices=sorted(ENGINES), default="streamlines")
    parser.add_argument("--set", dest="image_set", choices=sorted(SETS), default="public")
    parser.add_argument("--tag", default="current")
    parser.add_argument("--only", nargs="*", help="Restrict to these image ids.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--wash",
        type=float,
        default=None,
        help="Streamline engine: peak brightness of the tonal wash under the text (0 = off; default: engine default).",
    )
    parser.add_argument("--no-report", action="store_true", help="Do not regenerate docs/evaluation.md.")
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Re-score existing renders (after a harness fix); keeps their render_seconds.",
    )
    args = parser.parse_args()

    global WASH
    WASH = args.wash
    set_dir = SETS[args.image_set]
    manifest = json.loads((set_dir / "manifest.json").read_text(encoding="utf-8"))
    out_base = {
        "public": ROOT / "outputs" / "eval",
        "holdout": ROOT / "outputs" / "eval-holdout",
        "local": ROOT / "local" / "outputs" / "eval",
    }[args.image_set]
    out_root = out_base / args.engine / args.tag
    results_dir = (ROOT / "local" / "eval" / "results") if args.image_set == "local" else (set_dir / "results")
    previous: dict[str, dict[str, object]] = {}
    if args.rescore:
        old = json.loads((results_dir / f"{args.engine}_{args.tag}.json").read_text(encoding="utf-8"))
        previous = {row["id"]: row for row in old["per_image"]}
    rows: list[dict[str, object]] = []
    for entry in manifest["images"]:
        if args.only and entry["id"] not in args.only:
            continue
        image = set_dir / entry["file"]
        out_dir = out_root / entry["id"]
        row: dict[str, object] = {"id": entry["id"], "tags": entry.get("tags", [])}
        start = time.perf_counter()
        try:
            if args.rescore:
                prev = previous[entry["id"]]
                row["render_seconds"] = prev["render_seconds"]
                if prev.get("error"):
                    row["error"] = prev["error"]
                    rows.append(row)
                    continue
                svg = next(p for p in (out_dir / "portrait.svg", out_dir / "current_best.svg") if p.exists())
            else:
                svg = ENGINES[args.engine](image, out_dir, args.seed)
                row["render_seconds"] = round(time.perf_counter() - start, 3)
            info = engine_info(out_dir)
            row.update(info)
            row["mask_warnings_rendered"] = bool(info.get("mask_warnings"))
            row.update(evaluate_svg(image, svg, subject_mask=out_dir / "mask.png"))
        except Exception as exc:  # a failed render is a published result, not a crash
            row["render_seconds"] = round(time.perf_counter() - start, 3)
            row["error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        rows.append(row)
        brief = {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in row.items()
            if k in ("face_tone_r", "sface_forced", "ocr_word_recovery_z4", "render_seconds", "error")
        }
        print(entry["id"], brief, flush=True)

    summary = {
        "engine": args.engine,
        "tag": args.tag,
        "image_set": args.image_set,
        "seed": args.seed,
        "command": "python scripts/evaluate.py " + " ".join(a for a in sys.argv[1:] if a != "--rescore"),
        "rescored": bool(args.rescore),
        "hardware": hardware(),
        "aggregate": aggregate(rows),
        "per_image": rows,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{args.engine}_{args.tag}.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}")
    if args.image_set == "public" and not args.no_report:
        from scripts.make_report import main as make_report

        make_report()


if __name__ == "__main__":
    main()
