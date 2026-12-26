"""The readability script covers every photo of a set, with the name it was rendered with."""

import json

import pytest

from scripts.readability import ROOT, jobs_for


@pytest.mark.parametrize("image_set, renders", [("public", "outputs/eval"), ("holdout", "outputs/eval-holdout")])
def test_every_photo_is_scored_with_its_name(image_set, renders):
    data = ROOT / "data" / {"public": "eval", "holdout": "holdout"}[image_set]
    names = json.loads((data / "names.json").read_text(encoding="utf-8"))
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest.get("removed_images", []):
        del names[entry["id"]]
    jobs = jobs_for(image_set, "streamlines", "some-tag")
    assert {job[0]: job[2] for job in jobs} == names
    for photo_id, photo, _, folder in jobs:
        assert photo.startswith(str(data / "images")) and photo_id in photo
        assert folder == str(ROOT / renders / "streamlines" / "some-tag" / photo_id)
