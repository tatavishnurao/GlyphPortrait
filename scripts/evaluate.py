"""Render the evaluation set with an engine and score every output.

    python scripts/evaluate.py --engine streamlines            # public set -> data/eval/results/
    python scripts/evaluate.py --engine lanes --tag baseline    # the pre-existing engine
    python scripts/evaluate.py --engine streamlines --set holdout --tag base  # fresh holdout, no report rewrite
    python scripts/evaluate.py --engine streamlines --set local # local-only set, results stay in local/
    python scripts/evaluate.py --engine streamlines --wash      # source-derived render, reported apart from the gate
    python scripts/evaluate.py --engine streamlines --names     # every arm also gets the photo's name (names.json)
    python scripts/evaluate.py --engine streamlines --mode outline  # fill mode; --color photo for the photo's hues
    python scripts/evaluate.py --engine masked-halftone         # controls: halftone, masked-halftone
    python scripts/evaluate.py --engine halftone --set sealed   # sealed set: baselines only until T13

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
from datetime import datetime, timezone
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
    "sealed": ROOT / "data" / "sealed",
}
BASELINE_ENGINES = {"lanes", "halftone", "masked-halftone"}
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
    run_pipeline(image, profile_from_prompt(words_text()), out_dir, config=config)
    return out_dir / "current_best.svg"


DEFAULT_WASH = 0.30  # strength used by a bare --wash
WASH = 0.0  # set by --wash; the gate scores the engine without it
DESIGN, MODE, COLOR, NAME_POSITION = (
    "named",
    "both",
    "mono",
    "lower",
)  # engine only, set by the options; the gate scores the defaults
NAME = ""  # set per photo by --names; empty leaves every arm as it was


def words_text() -> str:
    """The words text of the arms that have no name option: the name, when one is set, comes first."""
    return f"{NAME}, {WORDS}" if NAME else WORDS


def render_streamlines(image: Path, out_dir: Path, seed: int) -> Path:
    from glyphforge.pipeline import RenderOptions, render_portrait

    result = render_portrait(
        image,
        WORDS,
        out_dir,
        RenderOptions(
            seed=seed, wash=WASH, name=NAME, design=DESIGN, mode=MODE, color=COLOR, name_position=NAME_POSITION
        ),
    )
    return result.svg_path


def render_plain_halftone(image: Path, out_dir: Path, seed: int) -> Path:
    from glyphforge.baselines.halftone import render_halftone

    return render_halftone(image, words_text(), out_dir).svg_path


def render_masked(image: Path, out_dir: Path, seed: int) -> Path:
    from glyphforge.baselines.halftone import render_masked_halftone

    return render_masked_halftone(image, words_text(), out_dir).svg_path


ENGINES = {
    "lanes": render_lanes,
    "streamlines": render_streamlines,
    "halftone": render_plain_halftone,
    "masked-halftone": render_masked,
}


def scoring_mask(image: Path, out_dir: Path) -> Path | None:
    """The engine's subject mask for this photo. Every engine is scored against it.

    None where the engine's mask gate refuses the photo; mask-based metrics are then absent.
    """
    from PIL import Image

    from glyphforge.baselines.halftone import engine_mask
    from glyphforge.prep.quality import MaskQualityError

    try:
        mask = engine_mask(image)
    except MaskQualityError:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(out_dir / "scoring_mask.png")
    return out_dir / "scoring_mask.png"


def check_sealed(image_set: str, engine: str, final_report: bool) -> None:
    """The sealed set takes baselines at any time; the engine only for the final report."""
    if image_set == "sealed" and engine not in BASELINE_ENGINES and not final_report:
        raise SystemExit("sealed set: the engine is scored on it only at T13 (--final-report). See data/DECISIONS.md.")


STYLE = ("names", "design", "mode", "color", "name_position", "start_word", "wash", "seed")


def check_rescore(old: dict[str, object], args: argparse.Namespace) -> None:
    """A re-scored render keeps its style, so the options must be those it was made with."""
    if "design" not in old:  # written before a file recorded its whole style
        raise SystemExit("--rescore: this older result file does not record its style; use a new --tag")
    for option in STYLE:
        if old.get(option) != getattr(args, option):
            raise SystemExit(f"--rescore: these renders were made with {option} = {old.get(option)!r}")


def is_gated(
    engine: str,
    names: bool,
    mode: str,
    color: str,
    name_position: str,
    wash: float,
    start_word: int = 0,
    design: str = "named",
) -> bool:
    """Only the engine's default render with names, words in file order, is gated; other styles and arms are labelled as not gated."""
    default = ("streamlines", True, "both", "mono", "lower", 0.0)
    return (engine, names, mode, color, name_position, wash) == default and (start_word, design) == (0, "named")


def start_at(words: str, start: int) -> str:
    """The comma separated words, starting at word ``start``; the words before it move to the end."""
    units = [word.strip() for word in words.split(",")]
    if not 0 <= start < len(units):
        raise SystemExit(f"--start-word must be 0 to {len(units) - 1}")
    return ", ".join(units[start:] + units[:start]) if start else words


def photo_name(names: dict[str, str | None], photo_id: str) -> str:
    """The name to draw, or nothing where the set gives none."""
    return names.get(photo_id) or ""


HOLDOUT_LOG = ROOT / "data" / "holdout" / "RUNLOG.txt"


def log_holdout_run(image_set: str, argv: list[str], path: Path = HOLDOUT_LOG) -> None:
    """One line per holdout run, written before anything is rendered so that failed runs count too."""
    if image_set != "holdout":
        return
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with path.open("a", encoding="utf-8") as log:
        log.write(f"{stamp} python scripts/evaluate.py {' '.join(argv)}\n")


def check_wash(engine: str, wash: float) -> None:
    """Only the engine can be washed; the controls never are."""
    if wash and engine != "streamlines":
        raise SystemExit("--wash applies to --engine streamlines only (data/DECISIONS.md)")


def check_fill(engine: str, mode: str, color: str, name_position: str = "lower", design: str = "named") -> None:
    """The controls have no fill or color modes and no large name."""
    if (mode, color, name_position, design) != ("both", "mono", "lower", "named") and engine != "streamlines":
        raise SystemExit("--design, --mode, --color and --name-position apply to --engine streamlines only")


def results_name(engine: str, tag: str, wash: float) -> str:
    """A washed render contains source pixels, so its results say so in the file name."""
    return f"{engine}_{tag}.source-derived.json" if wash else f"{engine}_{tag}.json"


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
    "target_blur_r",
    "target_face_mae",
    "target_ssim",
    "target_edge",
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
        nargs="?",
        const=DEFAULT_WASH,
        default=0.0,
        help="Streamline engine: draw the source-derived tonal wash under the text. Off by default; excluded from the gate.",
    )
    parser.add_argument("--mode", choices=["outline", "body", "both"], default="both", help="Lanes the engine draws.")
    parser.add_argument("--color", choices=["mono", "photo"], default="mono", help="Text color of the engine.")
    parser.add_argument(
        "--name-position",
        choices=["lower", "chest"],
        default="lower",
        help="chest puts the name right under the face; such a render is not gated.",
    )
    parser.add_argument(
        "--design", choices=["named", "plain"], default="named", help="plain has no large text; it is not gated."
    )
    parser.add_argument("--names", action="store_true", help="Give every arm the photo's name (names.json of the set).")
    parser.add_argument("--start-word", type=int, default=0, help="Begin the word list here, in every arm.")
    parser.add_argument("--no-report", action="store_true", help="Do not regenerate docs/evaluation.md.")
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Re-score existing renders (after a harness fix); keeps their render_seconds.",
    )
    parser.add_argument("--final-report", action="store_true", help="T13 only: allows the engine on the sealed set.")
    args = parser.parse_args()
    check_sealed(args.image_set, args.engine, args.final_report)
    check_wash(args.engine, args.wash)
    check_fill(args.engine, args.mode, args.color, args.name_position, args.design)
    log_holdout_run(args.image_set, sys.argv[1:])

    global WASH, NAME, DESIGN, MODE, COLOR, NAME_POSITION, WORDS
    WORDS = start_at(WORDS, args.start_word)
    WASH, MODE, COLOR, NAME_POSITION = args.wash, args.mode, args.color, args.name_position
    DESIGN = args.design
    set_dir = SETS[args.image_set]
    manifest = json.loads((set_dir / "manifest.json").read_text(encoding="utf-8"))
    names = json.loads((set_dir / "names.json").read_text(encoding="utf-8")) if args.names else {}
    out_base = {
        "public": ROOT / "outputs" / "eval",
        "holdout": ROOT / "outputs" / "eval-holdout",
        "local": ROOT / "local" / "outputs" / "eval",
        "sealed": ROOT / "outputs" / "eval-sealed",
    }[args.image_set]
    out_root = out_base / args.engine / (f"{args.tag}.source-derived" if args.wash else args.tag)
    results_dir = (ROOT / "local" / "eval" / "results") if args.image_set == "local" else (set_dir / "results")
    previous: dict[str, dict[str, object]] = {}
    if args.rescore:
        old = json.loads((results_dir / results_name(args.engine, args.tag, args.wash)).read_text(encoding="utf-8"))
        check_rescore(old, args)
        previous = {row["id"]: row for row in old["per_image"]}
    rows: list[dict[str, object]] = []
    for entry in manifest["images"]:
        if args.only and entry["id"] not in args.only:
            continue
        image = set_dir / entry["file"]
        NAME = photo_name(names, entry["id"])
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
                files = ("portrait.svg", "current_best.svg", "halftone.svg", "masked_halftone.svg")
                svg = next(out_dir / n for n in files if (out_dir / n).exists())
            else:
                svg = ENGINES[args.engine](image, out_dir, args.seed)
                row["render_seconds"] = round(time.perf_counter() - start, 3)
            info = engine_info(out_dir)
            row.update(info)
            row["mask_warnings_rendered"] = bool(info.get("mask_warnings"))
            row.update(evaluate_svg(image, svg, subject_mask=scoring_mask(image, out_dir)))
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
        "wash": args.wash,
        "names": args.names,
        "mode": args.mode,
        "name_position": args.name_position,
        # The label covers the options, not the code: an unmerged engine version needs its own note.
        "gated": not args.only
        and args.seed == 7
        and args.image_set != "local"
        and is_gated(
            args.engine, args.names, args.mode, args.color, args.name_position, args.wash, args.start_word, args.design
        ),
        "start_word": args.start_word,
        "design": args.design,
        "color": args.color,
        "source_derived": bool(args.wash),
        "command": "python scripts/evaluate.py " + " ".join(a for a in sys.argv[1:] if a != "--rescore"),
        "rescored": bool(args.rescore),
        "hardware": hardware(),
        "aggregate": aggregate(rows),
        "per_image": rows,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / results_name(args.engine, args.tag, args.wash)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}")
    if args.image_set == "public" and not args.no_report:
        from scripts.make_report import main as make_report

        make_report()


if __name__ == "__main__":
    main()
