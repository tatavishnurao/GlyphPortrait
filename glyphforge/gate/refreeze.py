"""The 2026-12-25 freeze: same win rule, both arms drawn with text centred on its lane (data/DECISIONS.md).

It covers the evaluation set only. The next holdout run is at CP3; earlier ones are in data/holdout/RUNLOG.txt. The rule, thresholds and metrics come from
freeze.py unchanged, and the 2026-12-10 freeze stays on record.

    python -m glyphforge.gate.refreeze --freeze   # once
    python -m glyphforge.gate.refreeze --check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from glyphforge.gate.freeze import DECIDING, LEGIBILITY, ROOT, _sha, load_freeze, photos_sha, verdict, write_freeze

DATE = "2026-12-25"
# Words of both arms -> (engine results, masked halftone results), file stems in data/eval/results.
COMPARISONS = {
    "with_names": ("streamlines_freeze-2026-12-25-names", "masked-halftone_freeze-2026-12-25-names"),
    "without_names": ("streamlines_freeze-2026-12-25", "masked-halftone_freeze-2026-12-25"),
}
READABILITY = "readability_streamlines_freeze-2026-12-25-names"
GATED = "with_names"  # the default render has the name; this comparison decides


def passes(comparisons: dict[str, Any], readable: dict[str, Any]) -> bool:
    """The default render, with names, must meet the win rule and the readability rule."""
    return bool(comparisons[GATED]["verdict"]["passed"] and readable["passed"])


def build(root: Path = ROOT) -> dict[str, Any]:
    results = root / "data" / "eval" / "results"

    def load(stem: str) -> dict[str, Any]:
        return json.loads((results / f"{stem}.json").read_text(encoding="utf-8"))

    comparisons = {}
    for name, stems in COMPARISONS.items():
        engine, control = (load(stem) for stem in stems)
        comparisons[name] = {
            "results_sha256": {stem: _sha(results / f"{stem}.json") for stem in stems},
            "verdict": verdict(engine, control),
        }
    readability = load(READABILITY)
    readable = {key: readability[key] for key in ("readable", "photos", "passed")}
    return {
        "date": DATE,
        "replaces_control_of": "2026-12-10",
        "reason": "text centred on its lane in every arm",
        "rule": "data/DECISIONS.md: win rule, written before the T3 run; unchanged",
        "deciding_metrics": list(DECIDING),
        "legibility_floor": LEGIBILITY,
        "photos_sha256": photos_sha(root / "data" / "eval" / "manifest.json"),
        "words_sha256": _sha(root / "data" / "eval" / "words.txt"),
        "names_sha256": _sha(root / "data" / "eval" / "names.json"),
        "engine_wash": 0.0,
        "holdout": "not run; once at CP3",
        "comparisons": comparisons,
        "readability": {**readable, "results_sha256": _sha(results / f"{READABILITY}.json")},
        "passed_on_eval": passes(comparisons, readable),
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m glyphforge.gate.refreeze")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--check", action="store_true")
    if parser.parse_args().freeze:
        print(f"sha256 {write_freeze(build())}")
    elif build() != load_freeze(DATE):
        raise SystemExit("the results, photos or words no longer produce this freeze")
    frozen = load_freeze(DATE)
    for name, part in frozen["comparisons"].items():
        print(name, "PASS" if part["verdict"]["passed"] else "FAIL")
        for key, m in part["verdict"]["metrics"].items():
            print(f"  {key} {m['engine_mean']:.3f} v {m['baseline_mean']:.3f} won {m['wins']}/{m['photos']}")
        floor = part["verdict"]["legibility"]
        print(f"  {LEGIBILITY} {floor['engine_mean']:.4f} v {floor['baseline_mean']:.4f} {floor['passed']}")
    print("readability", frozen["readability"]["readable"], "of", frozen["readability"]["photos"])
    print("passed on eval:", frozen["passed_on_eval"])


if __name__ == "__main__":
    main()
