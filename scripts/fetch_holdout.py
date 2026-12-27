"""Build the frozen holdout set in data/holdout/ and write assets/SOURCES.md.

    python scripts/fetch_holdout.py            # download, verify licence, write manifest + SOURCES.md
    python scripts/fetch_holdout.py --verify   # check stored files against the manifest hashes

Selection rule (fixed on 2026-10-19, before any score on these images was read):
candidates came from Commons searches for Nationaal Archief, NASA and Library of
Congress portraits; each had to be public domain or CC0, at least 700 px on its
short side, and contain exactly one face (YuNet) between 12% and 60% of the image
width. Candidates were ordered by sha1(title); the first of each source were
taken, skipping a second photo of a sitter already in the dev or holdout sets and
files whose Commons credit does not name that collection (one Minneapolis Institute of Art photo
was replaced by the next Library of Congress candidate before any scoring). The list below is the result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.fetch_eval_set import LONG_EDGE, _commons_info, _download, _reviewed_fields, _store  # noqa: E402

OUT = ROOT / "data" / "holdout"
MANIFEST = OUT / "manifest.json"
SOURCES = ROOT / "assets" / "SOURCES.md"

HOLDOUT: list[tuple[str, str, str]] = [
    ("nina_simone", "File:Nina Simone 1965 - restoration1.jpg", "Nationaal Archief"),
    ("alfons_fink", "File:Portret van de acteur Alfons Fink, Bestanddeelnr 190-0996.jpg", "Nationaal Archief"),
    (
        "leeuwenburg_hordijk",
        "File:Een portret van mevrouw Leeuwenburg-Hordijk, Bestanddeelnr 926-9449.jpg",
        "Nationaal Archief",
    ),
    ("odette", "File:Odette, gospelzangeres in Amsterdam. Portret, Bestanddeelnr 913-2564.jpg", "Nationaal Archief"),
    ("na_932_7106", "File:Nationaal Archief, Bestanddeelnr 932-7106.jpg", "Nationaal Archief"),
    ("jerry_linenger", "File:Official portrait of Astronaut Jerry M. Linenger.jpg", "NASA"),
    ("john_young", "File:Astronaut John Young official portrait.jpg", "NASA"),
    ("roberto_vittori", "File:Roberto Vittori NASA portrait.jpg", "NASA"),
    ("peter_wisoff", "File:Peter J. K. Wisoff - Official portrait of astronaut candidate.jpg", "NASA"),
    # franz_lehar and pearl_bailey removed 2026-12-10 (licence not cleared), clementis, na_921_7169 and
    # samantha_cristoforetti 2026-12-27 (rights in doubt): see data/DECISIONS.md. Do not re-add.
    (
        "woodrow_wilson",
        "File:Thomas Woodrow Wilson, Harris & Ewing bw photo portrait, 1919 (cropped 3x4).jpg",
        "Library of Congress (Harris & Ewing)",
    ),
    ("hattie_caraway", "File:Hattie Caraway by Harris & Ewing, 1914.jpg", "Library of Congress (Harris & Ewing)"),
]


def sources_page(entries: list[dict]) -> str:
    """The text of assets/SOURCES.md."""
    lines = [
        "# Image sources",
        "",
        "Every image shipped in `data/holdout/` is public domain or CC0. The licence below is the one",
        "Wikimedia Commons states for the file, read from its API when `scripts/fetch_holdout.py` ran.",
        "Some credits were completed by hand. Images are stored resized to a 1400 px long edge. Evaluation-set credits are",
        "in `data/README.md`; all sources in `data/eval/manifest.json`, `data/holdout/manifest.json` and",
        "`data/dev/manifest.json`.",
        "",
        "## Fresh holdout (`data/holdout/`)",
        "",
        "| id | collection | licence | source | credit |",
        "|---|---|---|---|---|",
    ]
    for e in entries:
        credit = str(e["author"])[:80].replace("|", "/")
        lines.append(f"| {e['id']} | {e['collection']} | {e['license']} | <{e['page_url']}> | {credit} |")
    lines += [
        "",
        "`na_932_7106` also shows a bust made by the sculptor **Pieter de Monchy** (1983, named in the archive's caption). CC0 is the",
        "licence of the photo. It does not cover the sculpture.",
    ]
    return "\n".join(lines) + "\n"


def fetch() -> None:
    entries = []
    reviewed = _reviewed_fields(MANIFEST)
    for image_id, title, source in HOLDOUT:
        info = _commons_info(title)
        lic = str(info["license"]).lower()
        if not ("public domain" in lic or "cc0" in lic):
            raise SystemExit(f"{title}: licence is {info['license']!r}, not public domain or CC0")
        path = OUT / "images" / f"{image_id}.jpg"
        sha = _store(_download(str(info["download_url"])), path)
        entries.append(
            {
                "id": image_id,
                "file": f"images/{image_id}.jpg",
                "commons_title": title,
                "collection": source,
                **info,
                "tags": ["holdout"],
                "sha256": sha,
                **reviewed.get(image_id, {}),
            }
        )
        print(f"{image_id}: {info['license']}")
    refreshed: dict[str, object] = {"long_edge": LONG_EDGE, "images": entries}
    if MANIFEST.exists():  # the frozen results are checked against these ids and hashes
        old = json.loads(MANIFEST.read_text(encoding="utf-8"))
        refreshed["removed_images"] = old.get("removed_images", [])
    MANIFEST.write_text(json.dumps(refreshed, indent=2) + "\n", encoding="utf-8")
    SOURCES.parent.mkdir(parents=True, exist_ok=True)
    SOURCES.write_text(sources_page(entries), encoding="utf-8")


def verify() -> int:
    bad = 0
    for e in json.loads(MANIFEST.read_text(encoding="utf-8"))["images"]:
        path = OUT / e["file"]
        ok = path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == e["sha256"]
        bad += not ok
        print(("ok   " if ok else "BAD  ") + e["id"])
    return 1 if bad else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        sys.exit(verify())
    fetch()
