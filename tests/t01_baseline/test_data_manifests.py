"""D6: tracked photos reproduce from git and every one has a source, a licence and a matching hash."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from scripts import fetch_holdout
from scripts.fetch_eval_set import _reviewed_fields
from scripts.verify_data import SETS, problems

NOT_CLEARED = {
    "michelle_obama",
    "pearl_bailey",
    "franz_lehar",
    "migrant_mother",
    "mona_lisa",
    "pearl_earring",
    "vishnu",
    "barack_obama",
    "albert_einstein",
    "marie_curie",
    "clementis",
    "na_921_7169",
    "samantha_cristoforetti",
}


@pytest.mark.parametrize("set_dir", SETS, ids=lambda p: p.name)
def test_tracked_set_verifies(set_dir):
    assert problems(set_dir) == []


def test_removed_photos_are_in_no_tracked_manifest():
    ids = {e["id"] for d in SETS for e in json.loads((d / "manifest.json").read_text(encoding="utf-8"))["images"]}
    assert not ids & NOT_CLEARED


def test_photos_removed_after_scoring_keep_only_their_hash():
    ids = set()
    for set_dir in (d for d in SETS if d.name in ("eval", "holdout")):
        for entry in json.loads((set_dir / "manifest.json").read_text(encoding="utf-8"))["removed_images"]:
            assert len(entry["sha256"]) == 64 and "file" not in entry
            assert not list((set_dir / "images").glob(f"{entry['id']}*"))
            ids.add(entry["id"])
    # The other three left before the first freeze, so no frozen hash needs them.
    assert ids == NOT_CLEARED - {"michelle_obama", "pearl_bailey", "franz_lehar"}


def test_a_refresh_keeps_the_credits_that_were_completed_by_hand():
    holdout = next(d for d in SETS if d.name == "holdout")
    images = json.loads((holdout / "manifest.json").read_text(encoding="utf-8"))["images"]
    assert fetch_holdout.SOURCES.read_text(encoding="utf-8") == fetch_holdout.sources_page(images)
    kept = _reviewed_fields(holdout / "manifest.json")
    assert {i: fields["author"] for i, fields in kept.items()} == {e["id"]: e["author"] for e in images}


@pytest.fixture
def copy_of_holdout(tmp_path) -> Path:
    return Path(shutil.copytree(next(d for d in SETS if d.name == "holdout"), tmp_path / "holdout"))


def _edit_first(set_dir: Path, change) -> None:
    manifest = json.loads((set_dir / "manifest.json").read_text(encoding="utf-8"))
    change(manifest["images"][0])
    (set_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_changed_photo_is_reported(copy_of_holdout):
    first = sorted((copy_of_holdout / "images").glob("*.jpg"))[0]
    first.write_bytes(first.read_bytes() + b"x")
    assert any("sha256 differs" in p for p in problems(copy_of_holdout))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda e: e.pop("page_url"), "no source recorded"),
        (lambda e: e.pop("license"), "no licence recorded"),
        (lambda e: e.update(licence_status="not_cleared_local_only"), "may not be tracked"),
        (lambda e: e["appearance"].update(pose="sideways"), "invalid value"),
    ],
)
def test_bad_manifest_entry_is_reported(copy_of_holdout, change, message):
    _edit_first(copy_of_holdout, change)
    assert any(message in p for p in problems(copy_of_holdout))


def test_photo_without_manifest_entry_is_reported(copy_of_holdout):
    (copy_of_holdout / "images" / "stray.jpg").write_bytes(b"not listed")
    assert any("no manifest entry" in p for p in problems(copy_of_holdout))
