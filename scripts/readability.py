"""Per-photo readability at 1x (data/DECISIONS.md, amendments of 2026-12-25), evaluation set only.

    python scripts/readability.py --tag t10

Reads the renders that scripts/evaluate.py left in outputs/eval/<engine>/<tag>/.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from glyphforge.gate.amendment import photo_readability, set_verdict

EVAL = ROOT / "data" / "eval"


def score(job: tuple[str, str, str, str]) -> tuple[str, dict]:
    photo_id, file, name, render_dir = job
    out = Path(render_dir)
    svg, mask = out / "portrait.svg", out / "scoring_mask.png"
    if not svg.exists() or not mask.exists():
        return photo_id, {"error": "no render", "readable": False}
    words = (EVAL / "words.txt").read_text(encoding="utf-8")
    return photo_id, photo_readability(EVAL / file, svg, mask, name, words)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--engine", default="streamlines")
    args = parser.parse_args()
    names = json.loads((EVAL / "names.json").read_text(encoding="utf-8"))
    images = json.loads((EVAL / "manifest.json").read_text(encoding="utf-8"))["images"]
    base = ROOT / "outputs" / "eval" / args.engine / args.tag
    jobs = [(e["id"], e["file"], names[e["id"]], str(base / e["id"])) for e in images]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = dict(pool.map(score, jobs))
    for photo_id, row in rows.items():
        print(f"{photo_id:20s} {'readable' if row['readable'] else 'no':9s} {row}")
    result = set_verdict({i: r["readable"] for i, r in rows.items()}, [e["id"] for e in images])
    print(result)
    path = EVAL / "results" / f"readability_{args.engine}_{args.tag}.json"
    path.write_text(json.dumps({**result, "per_image": rows}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
