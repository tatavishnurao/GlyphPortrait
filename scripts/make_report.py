"""Write the results tables in docs/evaluation.md and check them against the committed targets.

    python scripts/make_report.py          # rewrite tables from data/eval/results/*.json
    python scripts/make_report.py --check  # also exit 1 if any phase-2 target fails

Everything between the BEGIN/END markers in docs/evaluation.md is generated.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "eval" / "results"
THRESHOLDS = ROOT / "glyphforge" / "gate" / "thresholds.json"
DOC = ROOT / "docs" / "evaluation.md"
CURRENT = "streamlines_current.json"

COLUMNS = [
    ("face_tone_r", "tone r", "{:.2f}"),
    ("face_tone_ssim", "SSIM", "{:.2f}"),
    ("sface_forced", "SFace", "{:.2f}"),
    ("render_face_found", "face found", "{}"),
    ("render_face_found_blur", "face found (blur)", "{}"),
    ("edge_recall_adapted", "edge recall (adapted, coverage-sensitive)", "{:.2f}"),
    ("face_text_coverage", "coverage", "{:.2f}"),
    ("ocr_word_recovery_z1", "OCR 1x", "{:.2f}"),
    ("ocr_word_recovery_z4", "OCR 4x", "{:.2f}"),
    ("p95_curvature_x_font", "curv p95", "{:.2f}"),
    ("render_seconds", "seconds", "{:.1f}"),
]


def _value(row: dict, metric: str):
    """Per-image value under the failed-render policy (failures score 0 / False)."""
    v = row.get(metric)
    if row.get("error") and v is None:
        return False if metric in ("render_face_found", "render_face_found_blur", "mask_warnings_rendered") else 0.0
    return v


def stat(rows: list[dict], target: dict) -> float:
    metric, kind = target["metric"], target["stat"]
    values = [_value(r, metric) for r in rows]
    values = [v for v in values if v is not None]
    if kind == "mean":
        return mean(float(v) for v in values)
    if kind == "median":
        return median(float(v) for v in values)
    if kind == "max":
        return max(float(v) for v in values)
    if kind == "count_ge":
        return float(sum(1 for v in values if float(v) >= target["threshold"]))
    if kind == "count_true":
        return float(sum(1 for v in values if bool(v)))
    raise ValueError(kind)


def passes(value: float, target: dict) -> bool:
    return value >= target["value"] if target["op"] == ">=" else value <= target["value"]


def _fmt(row: dict, metric: str, pattern: str) -> str:
    if row.get("error"):
        return "fail" if metric == "face_tone_r" else "–"
    v = row.get(metric)
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    return pattern.format(v)


def per_image_table(summary: dict) -> str:
    head = "| image | tags | mask | " + " | ".join(c[1] for c in COLUMNS) + " |"
    sep = "|" + "---|" * (len(COLUMNS) + 3)
    lines = [head, sep]
    for row in summary["per_image"]:
        mask = row.get("mask_source") or "–"
        if row.get("mask_warnings_rendered"):
            mask += " ⚠"
        cells = [_fmt(row, key, pat) for key, _, pat in COLUMNS]
        lines.append(f"| {row['id']} | {', '.join(row.get('tags', []))} | {mask} | " + " | ".join(cells) + " |")
    errors = [r for r in summary["per_image"] if r.get("error")]
    for row in errors:
        lines.append("")
        lines.append(f"- **{row['id']} failed**: `{row['error'][:400]}`")
    return "\n".join(lines)


def targets_table(
    baseline: dict, current: dict | None, targets: list[dict], reported_only: set[str] | None = None
) -> tuple[str, bool]:
    lines = ["| id | target | baseline | measured | result |", "|---|---|---|---|---|"]
    all_pass = True
    reported_only = reported_only or set()
    for t in targets:
        if "metric" not in t:
            lines.append(f"| {t['id']} | {t['check']} | – | see report | manual |")
            continue
        label = f"{t['stat']}({t['metric']}"
        label += f" ≥ {t['threshold']})" if "threshold" in t else ")"
        label += f" {t['op']} {t['value']}"
        measured_in_baseline = any(r.get(t["metric"]) is not None for r in baseline["per_image"])
        b = stat(baseline["per_image"], t) if measured_in_baseline else float("nan")
        if current is None:
            lines.append(
                f"| {t['id']} | {label} | {'not measured' if not measured_in_baseline else format(b, '.3f')} | not run | – |"
            )
            all_pass = False
            continue
        c = stat(current["per_image"], t)
        ok = passes(c, t)
        if t["id"] in reported_only:
            verdict = "reported, not a gate (" + ("meets" if ok else "below") + " target)"
        else:
            all_pass &= ok
            verdict = "PASS" if ok else "**FAIL**"
        b_text = f"{b:.3f}" if measured_in_baseline else "not measured"
        lines.append(f"| {t['id']} | {label} | {b_text} | {c:.3f} | {verdict} |")
    return "\n".join(lines), all_pass


def _hardware(summary: dict) -> str:
    hw = summary["hardware"]
    return f"{hw['cpu']} ({hw['logical_cpus']} threads, {hw['ram_gb']} GB RAM), {hw['os']}, Python {hw['python']}, OpenCV {hw['opencv']}"


def replace_block(text: str, name: str, body: str) -> str:
    begin, end = f"<!-- BEGIN {name} -->", f"<!-- END {name} -->"
    pattern = re.compile(re.escape(begin) + ".*?" + re.escape(end), re.S)
    block = f"{begin}\n{body}\n{end}"
    if not pattern.search(text):
        raise SystemExit(f"docs/evaluation.md is missing the {name} markers")
    return pattern.sub(lambda _: block, text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv if argv is not None else [])
    thresholds = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    baseline = json.loads((ROOT / thresholds["baseline"]).read_text(encoding="utf-8"))
    current_path = RESULTS / CURRENT
    current = json.loads(current_path.read_text(encoding="utf-8")) if current_path.exists() else None

    reported_only = {i for a in thresholds.get("amendments", []) for i in a["ids"]}
    table, ok = targets_table(baseline, current, thresholds["phase2"], reported_only)
    text = DOC.read_text(encoding="utf-8")
    text = replace_block(text, "TARGETS", table)
    text = replace_block(
        text,
        "BASELINE",
        f"Command: `{baseline['command']}`  \nHardware: {_hardware(baseline)}\n\n" + per_image_table(baseline),
    )
    if current is not None:
        text = replace_block(
            text,
            "CURRENT",
            f"Command: `{current['command']}`  \nHardware: {_hardware(current)}\n\n" + per_image_table(current),
        )
    DOC.write_text(text, encoding="utf-8")
    print(table)
    return 0 if (ok or not args.check) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
