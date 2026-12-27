"""The holdout names are fixed by hash before any holdout run that uses them."""

import hashlib
import json
from pathlib import Path

PLACEHOLDER = "Unknown Sitter"  # the manifest titles name nobody (data/DECISIONS.md)
HOLDOUT = Path(__file__).resolve().parents[2] / "data" / "holdout"


def test_names_match_their_hash_and_cover_the_scored_holdout():
    """The names file is fixed by its hash, so it keeps the names of photos that were removed later."""
    raw = (HOLDOUT / "names.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (HOLDOUT / "names.sha256").read_text(encoding="utf-8").split()[0]
    names = json.loads(raw)
    manifest = json.loads((HOLDOUT / "manifest.json").read_text(encoding="utf-8"))
    removed = {e["id"] for e in manifest["removed_images"]}
    assert [i for i in names if i not in removed] == [e["id"] for e in manifest["images"]]
    assert removed <= set(names)


def test_every_name_word_comes_from_the_photo_title():
    names = json.loads((HOLDOUT / "names.json").read_text(encoding="utf-8"))
    for entry in json.loads((HOLDOUT / "manifest.json").read_text(encoding="utf-8"))["images"]:
        if names[entry["id"]] != PLACEHOLDER:
            assert all(word in entry["commons_title"] for word in names[entry["id"]].split())
    assert [i for i, name in names.items() if name == PLACEHOLDER] == ["na_921_7169", "na_932_7106"]
