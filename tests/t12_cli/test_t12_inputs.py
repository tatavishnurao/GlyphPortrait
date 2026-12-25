"""The tests may only use photos that are cleared for use."""

import json

import t12_helpers as h


def test_every_photo_used_here_is_cleared():
    images = json.loads((h.EVAL / "manifest.json").read_text(encoding="utf-8"))["images"]
    status = {image["id"]: image["licence_status"] for image in images}
    used = {h.PHOTO, h.SECOND_PERSON, *h.PRESET_PHOTOS.values()}
    assert {photo: status[photo] for photo in used} == dict.fromkeys(used, "cleared")
