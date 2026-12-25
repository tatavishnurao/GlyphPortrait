"""Per-photo readability at 1x (data/DECISIONS.md, amendments of 2026-12-25).

    python scripts/readability.py --tag t10

Reads the renders that scripts/evaluate.py left in outputs/eval/<engine>/<tag>/, or outputs/eval-holdout/ with
``--set holdout``. It renders nothing, so a holdout run is made and logged by scripts/evaluate.py only.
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

WORDS = ROOT / "data" / "eval" / "words.txt"
SETS = {"public": ("data/eval", "outputs/eval"), "holdout": ("data/holdout", "outputs/eval-holdout")}


def score(job: tuple[str, str, str, str]) -> tuple[str, dict]:
    photo_id, photo, name, render_dir = job
    out = Path(render_dir)
    svg, mask = out / "portrait.svg", out / "scoring_mask.png"
    if not svg.exists() or not mask.exists():
        return photo_id, {"error": "no render", "readable": False}
    return photo_id, photo_readability(Path(photo), svg, mask, name, WORDS.read_text(encoding="utf-8"))


def jobs_for(image_set: str, engine: str, tag: str) -> list[tuple[str, str, str, str]]:
    """(photo id, photo, name, render folder) for every photo of the set, in manifest order."""
    data, renders = (ROOT / folder for folder in SETS[image_set])
    names = json.loads((data / "names.json").read_text(encoding="utf-8"))
    images = json.loads((data / "manifest.json").read_text(encoding="utf-8"))["images"]
    return [(e["id"], str(data / e["file"]), names[e["id"]], str(renders / engine / tag / e["id"])) for e in images]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--engine", default="streamlines")
    parser.add_argument("--set", dest="image_set", choices=SETS, default="public")
    args = parser.parse_args()
    jobs = jobs_for(args.image_set, args.engine, args.tag)
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = dict(pool.map(score, jobs))
    for photo_id, row in rows.items():
        print(f"{photo_id:20s} {'readable' if row['readable'] else 'no':9s} {row}")
    result = set_verdict({i: r["readable"] for i, r in rows.items()}, [job[0] for job in jobs])
    print(result)
    path = ROOT / SETS[args.image_set][0] / "results" / f"readability_{args.engine}_{args.tag}.json"
    summary = {"engine": args.engine, "tag": args.tag, "image_set": args.image_set, **result, "per_image": rows}
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
