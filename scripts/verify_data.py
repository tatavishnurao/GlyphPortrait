"""Check the tracked photo sets against their manifests. Needs no network.

    python scripts/verify_data.py

Fails if a photo is missing or changed, has no recorded source or licence, has an unknown
licence status or appearance value, or sits in an images folder without a manifest entry.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETS = [ROOT / "data" / "eval", ROOT / "data" / "holdout", ROOT / "data" / "sealed"]
LICENCE_STATUS = {"cleared", "pending_owner_check", "owner_photo"}
BOOL = {True, False}
APPEARANCE = {
    "pose": {"frontal", "three_quarter", "profile"},
    "glasses": BOOL,
    "dark_skin": BOOL,
    "hair_heavy": BOOL,
    "people_count": None,  # any non-negative integer
    "body_cropped_at_edge": BOOL,
    "face_visible": BOOL,
    "subject_small": BOOL,
}


def _appearance_problems(entry: dict) -> list[str]:
    tags = entry.get("appearance")
    if not isinstance(tags, dict) or set(tags) != set(APPEARANCE):
        return ["appearance keys differ from data/README.md"]
    out = []
    for key, value in tags.items():
        if value is None:
            continue
        allowed = APPEARANCE[key]
        ok = type(value) is int and value >= 0 if allowed is None else type(value) is not int and value in allowed
        if not ok:
            out.append(f"appearance.{key} has an invalid value {value!r}")
    return out


def problems(set_dir: Path) -> list[str]:
    entries = json.loads((set_dir / "manifest.json").read_text(encoding="utf-8"))["images"]
    found: list[str] = []
    listed: set[str] = set()
    for entry in entries:
        name = f"{set_dir.name}/{entry.get('id')}"
        listed.add(entry.get("file", ""))
        if not (entry.get("page_url") or entry.get("source")):
            found.append(f"{name}: no source recorded")
        if not entry.get("license"):
            found.append(f"{name}: no licence recorded")
        if entry.get("licence_status") not in LICENCE_STATUS:
            found.append(f"{name}: licence_status {entry.get('licence_status')!r} may not be tracked")
        found += [f"{name}: {p}" for p in _appearance_problems(entry)]
        path = set_dir / entry.get("file", "")
        if not path.is_file():
            found.append(f"{name}: file missing")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != entry.get("sha256"):
            found.append(f"{name}: sha256 differs from the manifest")
    ids = [e.get("id") for e in entries]
    found += [f"{set_dir.name}: duplicate id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    for path in sorted((set_dir / "images").glob("*")):
        if f"images/{path.name}" not in listed:
            found.append(f"{set_dir.name}: images/{path.name} has no manifest entry")
    return found


def main() -> int:
    found = [p for set_dir in SETS for p in problems(set_dir)]
    for line in found:
        print("FAIL", line)
    if not found:
        print("ok:", ", ".join(f"{d.name} verified" for d in SETS))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
