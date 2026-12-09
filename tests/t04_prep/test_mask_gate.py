
import numpy as np
import pytest

from glyphforge.prep.quality import MaskQualityError
from glyphforge.prep import segment


def test_swallowed_background_fails_loudly(monkeypatch):
    rgb = np.zeros((120, 100, 3), np.uint8)
    full = np.full((120, 100), 255, np.uint8)
    monkeypatch.setattr(segment, "_candidates", lambda *a, **k: iter([("everything", lambda: full)]))
    with pytest.raises(MaskQualityError, match="background likely swallowed") as excinfo:
        segment.segment_portrait(rgb, faces=[])
    # A full-canvas mask trips two independent checks. Each must be reported on its own,
    # so disabling either one fails this test.
    message = str(excinfo.value)
    assert "Subject mask covers most of the canvas; background likely swallowed." in message
    assert "Subject mask touches most of the top and side edges; background likely swallowed." in message


def test_first_passing_candidate_is_used(monkeypatch):
    rgb = np.zeros((120, 100, 3), np.uint8)
    full = np.full((120, 100), 255, np.uint8)
    good = np.zeros((120, 100), np.uint8)
    good[30:120, 30:70] = 255
    monkeypatch.setattr(segment, "_candidates", lambda *a, **k: iter([("bad", lambda: full), ("good", lambda: good)]))
    mask, source, quality = segment.segment_portrait(rgb, faces=[])
    assert source == "good"
    assert quality["mask_quality_status"] == "ok"
    assert any("bad:" in a for a in quality["mask_attempts"])
