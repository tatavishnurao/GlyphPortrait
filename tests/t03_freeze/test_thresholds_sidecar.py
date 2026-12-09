"""The frozen thresholds file must match the hash recorded beside it."""

import hashlib
from pathlib import Path

GATE = Path(__file__).resolve().parents[2] / "glyphforge" / "gate"


def test_thresholds_match_sidecar_hash():
    recorded = (GATE / "thresholds.sha256").read_text(encoding="utf-8").split()[0]
    actual = hashlib.sha256((GATE / "thresholds.json").read_bytes()).hexdigest()
    assert actual == recorded, "thresholds.json changed; a frozen threshold was edited"
