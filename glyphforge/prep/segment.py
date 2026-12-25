"""Subject masks for portraits, each candidate checked by the mask gate.

Candidates, best first; the first that passes ``evaluate_portrait_mask`` wins:

1. ``rembg`` if the optional ``segmentation`` extra is installed.
2. PP-HumanSeg (OpenCV zoo, 6 MB, fetched once) refined with GrabCut.
3. GrabCut seeded from the detected face: face and torso core as foreground,
   top and side borders as background.

If every candidate fails, ``MaskQualityError`` lists why, so a swallowed
background stops the render instead of producing a wall of text.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Iterator

import cv2
import numpy as np

from glyphforge.prep.faces import Face
from glyphforge.models import ModelUnavailable, model_path
from glyphforge.prep.quality import MaskQualityError, evaluate_portrait_mask


def _largest_component(mask: np.ndarray, seed_box: tuple[float, float, float, float] | None) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    if count <= 1:
        return (mask > 0).astype(np.uint8) * 255
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if seed_box is not None:
        x, y, w, h = seed_box
        cx, cy = int(x + w / 2), int(y + h / 2)
        if 0 <= cy < labels.shape[0] and 0 <= cx < labels.shape[1] and labels[cy, cx] > 0:
            keep = int(labels[cy, cx])
    out = (labels == keep).astype(np.uint8) * 255
    # Fill holes so eyes and dark clothing stay inside the subject.
    flood = out.copy()
    cv2.floodFill(flood, np.zeros((out.shape[0] + 2, out.shape[1] + 2), np.uint8), (0, 0), 255)
    return out | cv2.bitwise_not(flood)


def _rembg(rgb: np.ndarray) -> np.ndarray | None:
    if importlib.util.find_spec("rembg") is None or importlib.util.find_spec("onnxruntime") is None:
        return None
    from rembg import remove

    rgba = remove(rgb)
    return (np.asarray(rgba)[..., 3] > 127).astype(np.uint8) * 255


def _pphumanseg_prob(rgb: np.ndarray, allow_download: bool) -> np.ndarray | None:
    try:
        path = model_path("pphumanseg", download=allow_download)
    except ModelUnavailable:
        return None
    # OpenCV 5.0's new DNN engine mis-evaluates this graph (14% of pixels
    # flipped vs onnxruntime on data/dev/sally_ride); the classic engine
    # matches onnxruntime to 6e-6. OpenCV 4.x only has the classic engine.
    classic = getattr(cv2.dnn, "ENGINE_CLASSIC", None)
    net = (
        cv2.dnn.readNetFromONNX(str(path), engine=classic)
        if classic is not None
        else cv2.dnn.readNetFromONNX(str(path))
    )
    small = cv2.resize(rgb, (192, 192), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    small = (small - 0.5) / 0.5
    net.setInput(cv2.dnn.blobFromImage(small))
    out = net.forward()[0]  # (2, 192, 192): background, person
    if out.min() >= 0 and np.allclose(out.sum(axis=0), 1.0, atol=1e-3):
        prob = out[1]  # the exported graph already ends in softmax
    else:
        prob = np.exp(out[1]) / (np.exp(out[0]) + np.exp(out[1]))
    return cv2.resize(prob, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)


def trimap(prob: np.ndarray) -> np.ndarray:
    """GrabCut labels from a person probability map.

    The network decides everywhere except a thin band at its boundary, where
    GrabCut may snap the edge to the image. Letting GrabCut relabel freely let
    dark hair leak into a dark background on data/dev/sally_ride.
    """
    coarse = (prob > 0.5).astype(np.uint8)
    band = max(3, int(round(max(prob.shape) * 0.012)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    sure_fg = cv2.erode(coarse, kernel) > 0
    maybe = cv2.dilate(coarse, kernel) > 0
    init = np.full(prob.shape, cv2.GC_BGD, np.uint8)
    init[maybe] = cv2.GC_PR_BGD
    init[maybe & (coarse > 0)] = cv2.GC_PR_FGD
    init[sure_fg] = cv2.GC_FGD
    return init


def _grabcut(rgb: np.ndarray, init: np.ndarray, iterations: int = 4) -> np.ndarray:
    # GrabCut at a working size; it is the slowest step otherwise.
    h, w = rgb.shape[:2]
    scale = min(1.0, 640 / max(h, w))
    small = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    small_init = cv2.resize(init, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    if (
        not np.isin(small_init, (cv2.GC_BGD, cv2.GC_PR_BGD)).any()
        or not np.isin(small_init, (cv2.GC_FGD, cv2.GC_PR_FGD)).any()
    ):
        return np.isin(init, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8) * 255  # GrabCut needs both labels
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    # GrabCut's k-means initialisation draws from OpenCV's global RNG; without a
    # fixed seed two identical renders differ (found by hashing the SVGs).
    cv2.setRNGSeed(0)
    cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), small_init, None, bgd, fgd, iterations, cv2.GC_INIT_WITH_MASK)
    fg = np.where((small_init == cv2.GC_FGD) | (small_init == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)
    return (cv2.GaussianBlur(fg, (0, 0), 1.5 / max(scale, 1e-3)) > 127).astype(np.uint8) * 255


def _face_prior(shape: tuple[int, int], face: Face) -> np.ndarray:
    """GrabCut labels from face geometry: head + torso core are foreground."""
    h, w = shape
    init = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    x, y, fw, fh = face.box
    cx, cy = x + fw / 2, y + fh / 2
    # Probable foreground: head and a trapezoid torso widening to the bottom edge.
    cv2.ellipse(init, (int(cx), int(cy)), (int(fw * 0.85), int(fh * 0.95)), 0, 0, 360, cv2.GC_PR_FGD, -1)
    torso = np.array(
        [[cx - fw * 0.9, y + fh * 1.05], [cx + fw * 0.9, y + fh * 1.05], [cx + fw * 2.4, h], [cx - fw * 2.4, h]],
        np.int32,
    )
    cv2.fillPoly(init, [torso], cv2.GC_PR_FGD)
    # Definite foreground: inner face and the neck/chest core.
    cv2.ellipse(init, (int(cx), int(cy)), (int(fw * 0.32), int(fh * 0.4)), 0, 0, 360, cv2.GC_FGD, -1)
    core = np.array(
        [
            [cx - fw * 0.25, y + fh * 1.1],
            [cx + fw * 0.25, y + fh * 1.1],
            [cx + fw * 0.6, min(h, y + fh * 2.2)],
            [cx - fw * 0.6, min(h, y + fh * 2.2)],
        ],
        np.int32,
    )
    cv2.fillPoly(init, [core], cv2.GC_FGD)
    # Definite background: a band along the top and sides.
    band = max(2, int(min(h, w) * 0.02))
    init[:band, :] = cv2.GC_BGD
    init[:, :band] = np.where(init[:, :band] == cv2.GC_FGD, cv2.GC_FGD, cv2.GC_BGD)
    init[:, -band:] = np.where(init[:, -band:] == cv2.GC_FGD, cv2.GC_FGD, cv2.GC_BGD)
    return init


def _candidates(
    rgb: np.ndarray, faces: list[Face], allow_download: bool
) -> Iterator[tuple[str, Callable[[], np.ndarray | None]]]:
    yield "rembg", lambda: _rembg(rgb)
    face = faces[0] if faces else None

    def pphumanseg() -> np.ndarray | None:
        prob = _pphumanseg_prob(rgb, allow_download)
        if prob is None:
            return None
        return _grabcut(rgb, trimap(prob))

    yield "pphumanseg+grabcut", pphumanseg
    if face is not None:
        yield "face_grabcut", lambda: _grabcut(rgb, _face_prior(rgb.shape[:2], face))


def segment_portrait(
    rgb: np.ndarray, faces: list[Face], allow_download: bool = True
) -> tuple[np.ndarray, str, dict[str, object]]:
    """Return (mask uint8 0/255, source name, gate report) or raise MaskQualityError."""
    boxes = [f.box for f in faces]
    attempts: list[str] = []
    for name, make in _candidates(rgb, faces, allow_download):
        raw = make()
        if raw is None:
            attempts.append(f"{name}: unavailable")
            continue
        mask = _largest_component(raw, boxes[0] if boxes else None)
        quality = evaluate_portrait_mask(mask, boxes)
        quality["mask_attempts"] = attempts + [f"{name}: {quality['mask_quality_status']}"]
        if quality["mask_quality_status"] == "ok":
            return mask, name, quality
        attempts.append(f"{name}: " + "; ".join(quality["mask_quality_warnings"]))
    hint = "" if faces else " No face was detected, so face-guided segmentation could not run."
    raise MaskQualityError(
        "No subject mask passed the quality gate."
        + hint
        + " Attempts: "
        + " | ".join(attempts)
        + ". Pass --mask with a hand-made mask, or install the 'segmentation' extra for rembg."
    )
