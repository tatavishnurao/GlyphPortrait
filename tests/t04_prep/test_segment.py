
import cv2
import numpy as np

from glyphforge.prep import segment


def test_trimap_only_lets_grabcut_change_a_thin_boundary_band():
    prob = np.zeros((200, 200), np.float32)
    cv2.circle(prob, (100, 100), 60, 1.0, -1)
    labels = segment.trimap(prob)
    assert labels[100, 100] == cv2.GC_FGD
    assert labels[5, 5] == cv2.GC_BGD
    assert labels[100, 100 + 59] == cv2.GC_PR_FGD
    assert labels[100, 100 + 61] == cv2.GC_PR_BGD
    band = np.isin(labels, [cv2.GC_PR_FGD, cv2.GC_PR_BGD])
    assert band.mean() < 0.08, "most pixels keep the network's decision"


def test_grabcut_is_deterministic():
    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)
    rgb[20:60, 20:60] = (200, 120, 80)
    init = np.full((80, 80), cv2.GC_PR_BGD, np.uint8)
    init[25:55, 25:55] = cv2.GC_FGD
    init[:5, :] = cv2.GC_BGD
    assert np.array_equal(segment._grabcut(rgb, init.copy()), segment._grabcut(rgb, init.copy()))
