"""The 2026-12-10 freeze: its hash, and that the committed results still produce it."""

import json

from glyphforge.gate.freeze import ROOT, build_freeze, load_freeze, photos_sha

DATE = "2026-12-10"


def test_committed_freeze_matches_its_hash_results_and_photos():
    assert build_freeze(DATE) == load_freeze(DATE)


def test_every_arm_covers_both_sets_with_legibility():
    sets = load_freeze(DATE)["sets"]
    for name, photos in (("eval", 15), ("holdout", 14)):
        for arm in sets[name]["arms"].values():
            assert arm["photos"] == photos
            assert arm["means"]["ocr_word_recovery_z4"] > 0


def test_manifest_notes_may_change_but_photos_may_not(tmp_path):
    manifest = json.loads((ROOT / "data" / "holdout" / "manifest.json").read_text(encoding="utf-8"))
    path = tmp_path / "manifest.json"

    def digest() -> str:
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return photos_sha(path)

    before = digest()
    manifest["images"][0]["appearance"]["glasses"] = True
    assert digest() == before
    manifest["images"][0]["sha256"] = "0" * 64
    assert digest() != before
