"""Engine-agnostic quality metrics for a text portrait.

Inputs are the source photo and the engine's master SVG; nothing
engine-internal is used. Definitions (fixed before any tuning, see
docs/evaluation.md):

* Regions come from YuNet on the *source*: the face box, and a head box that
  extends it by 1.0 face width each side, 0.6 face height up, 1.3 down.
* Tone: both images are cropped to the region, Gaussian-blurred with
  sigma = face width / 30, and resized so the face is 64 px wide. ``tone_r``
  is the Pearson correlation of luminance; ``tone_ssim`` is SSIM after the
  render is matched to the source's mean and standard deviation. A render
  region with blurred standard deviation under 1 grey level scores 0.
* Identity: SFace cosine between source and render. ``sface_forced`` aligns
  the render with the source's landmarks (same canvas); ``render_face_found`` (and ``render_face_found_blur`` after a sigma = face width / 30 blur)
  says whether YuNet independently finds a face in the render (IoU > 0.3).
* Readability: CRNN word recovery on straightened word strips (see ocr.py) at
  zoom 1 (as delivered) and zoom 4 (vector zoom).
* Geometry: length-weighted curvature of text-bearing paths, the 95th
  percentile of curvature x font size, and the share of text running
  right-to-left (upside down).
* Coverage: share of face-box pixels within face_width/40 px of ink.
* ``target_*``: similarity to the subject-on-black target (see similarity.py).
* Edge recall (adapted, coverage-sensitive): the lane engine's
  identity_edge_recall formula, with every text-bearing path counted as a
  "feature lane" and the engine's own subject mask. Denser coverage raises it
  by itself, so it is reported, never compared with the lane engine's figure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from glyphforge.gate.ocr import ocr_words
from glyphforge.svg.parse import TextRun, parse_svg_text, turning_curvature
from glyphforge.prep.faces import Face, box_iou, detect_faces, embedding_cosine, face_embedding
from glyphforge.svg.raster import SvgError, check_svg, rasterize_svg

OCR_ZOOM = 4.0
INK_THRESHOLD = 24


def _luma(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)


def _clip_box(box: tuple[float, float, float, float], w: int, h: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    return max(0, int(x0)), max(0, int(y0)), min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1)))


def face_regions(face: Face, w: int, h: int) -> dict[str, tuple[int, int, int, int]]:
    x, y, fw, fh = face.box
    return {
        "face": _clip_box((x, y, x + fw, y + fh), w, h),
        "head": _clip_box((x - fw, y - 0.6 * fh, x + 2 * fw, y + 2.3 * fh), w, h),
    }


def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda img: cv2.GaussianBlur(img, (0, 0), 1.5)  # noqa: E731
    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a**2
    var_b = blur(b * b) - mu_b**2
    cov = blur(a * b) - mu_a * mu_b
    ssim = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    return float(ssim.mean())


def tone_metrics(
    source_l: np.ndarray, render_l: np.ndarray, region: tuple[int, int, int, int], face_w: float
) -> dict[str, float]:
    x0, y0, x1, y1 = region
    sigma = max(1.0, face_w / 30.0)
    s = cv2.GaussianBlur(source_l, (0, 0), sigma)[y0:y1, x0:x1]
    r = cv2.GaussianBlur(render_l, (0, 0), sigma)[y0:y1, x0:x1]
    scale = 64.0 / max(face_w, 1.0)
    size = (max(8, round((x1 - x0) * scale)), max(8, round((y1 - y0) * scale)))
    s = cv2.resize(s, size, interpolation=cv2.INTER_AREA)
    r = cv2.resize(r, size, interpolation=cv2.INTER_AREA)
    # A (near-)blank render region carries no portrait: score it 0 rather than
    # let mean/std matching amplify rounding noise into a high SSIM.
    if s.std() < 1e-6 or r.std() < 1.0:
        return {"tone_r": 0.0, "tone_ssim": 0.0}
    tone_r = float(np.corrcoef(s.ravel(), r.ravel())[0, 1])
    matched = (r - r.mean()) / r.std() * s.std() + s.mean()
    return {"tone_r": tone_r, "tone_ssim": _ssim(s, matched)}


def geometry_metrics(runs: list[TextRun]) -> dict[str, float]:
    weights, kappas, kh, rtl_len, total_len = [], [], [], 0.0, 0.0
    for run in runs:
        if not run.words:
            continue
        lo = min(w.s0 for w in run.words)
        hi = max(w.s1 for w in run.words)
        size = float(np.median([w.font_size for w in run.words]))
        kappa, pos = turning_curvature(run.points, step=max(1.0, size / 2))
        inside = (pos >= lo) & (pos <= hi)
        if inside.any():
            seg = np.gradient(pos)[inside] if inside.sum() > 1 else np.array([hi - lo])
            weights.extend(seg.tolist())
            kappas.extend(kappa[inside].tolist())
            kh.extend((kappa[inside] * size).tolist())
        for word in run.words:
            us = np.linspace(word.s0, word.s1, 5)
            xs = np.interp(us, run.arc, run.points[:, 0])
            length = word.s1 - word.s0
            total_len += length
            if xs[-1] < xs[0] - 0.25 * length:
                rtl_len += length
    if not kappas:
        return {"mean_curvature": 0.0, "p95_curvature_x_font": 0.0, "upside_down_share": 0.0}
    return {
        "mean_curvature": float(np.average(kappas, weights=np.maximum(weights, 1e-6))),
        "p95_curvature_x_font": float(np.percentile(kh, 95)),
        "upside_down_share": float(rtl_len / total_len) if total_len else 0.0,
    }


def adapted_edge_recall(source_rgb: np.ndarray, runs: list[TextRun], subject: np.ndarray) -> float:
    """identity_edge_recall (baselines/lanes/metrics.py) with all text paths as feature lanes."""
    gray = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.dilate(cv2.Canny(cv2.equalizeHist(gray), 70, 150), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    lanes = np.zeros(subject.shape, np.uint8)
    for run in runs:
        if run.words:
            cv2.polylines(lanes, [run.points.astype(np.int32)], False, 255, 9, cv2.LINE_AA)
    ys, xs = np.nonzero(subject)
    if xs.size == 0:
        return 0.0
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    width, height = x1 - x0 + 1, y1 - y0 + 1
    zone = np.zeros_like(subject)
    zone[int(y0 + 0.08 * height) : int(y0 + 0.70 * height), int(x0 + 0.12 * width) : int(x0 + 0.88 * width)] = True
    face_subject = zone & subject
    support = (
        cv2.dilate(
            ((edges > 0) & face_subject).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        )
        > 0
    )
    return float(((lanes > 0) & face_subject & support).sum() / max(int(support.sum()), 1))


def svg_valid(svg_path: Path) -> bool:
    """Well-formed, unique ids, and every character drawable with the bundled fonts."""
    try:
        check_svg(svg_path.read_text(encoding="utf-8"))
    except SvgError:
        return False
    return True


def evaluate_svg(
    source_path: Path, svg_path: Path, ocr_max_words: int = 300, subject_mask: Path | None = None
) -> dict[str, Any]:
    from PIL import Image

    render = rasterize_svg(svg_path, zoom=1.0)
    h, w = render.shape[:2]
    source = np.array(Image.open(source_path).convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
    runs = parse_svg_text(svg_path)
    out: dict[str, Any] = {"canvas": [w, h], "text_runs": len(runs), "words_placed": sum(len(r.words) for r in runs)}
    out["svg_valid"] = svg_valid(svg_path)
    out.update(geometry_metrics(runs))

    subject = None
    if subject_mask is not None and subject_mask.exists():
        subject = np.array(Image.open(subject_mask).convert("L").resize((w, h), Image.Resampling.NEAREST)) > 127
        out["edge_recall_adapted"] = adapted_edge_recall(source, runs, subject)

    ink = (_luma(render) > INK_THRESHOLD).astype(np.uint8)
    out["ink_share_canvas"] = float(ink.mean())

    faces = detect_faces(source)
    out["source_face_found"] = bool(faces)
    if faces:
        face = faces[0]
        fw = face.box[2]
        out["source_face_box"] = [round(v, 1) for v in face.box]
        regions = face_regions(face, w, h)
        src_l, ren_l = _luma(source), _luma(render)
        for name, region in regions.items():
            for key, value in tone_metrics(src_l, ren_l, region, fw).items():
                out[f"{name}_{key}"] = value
        if subject is not None:
            from glyphforge.gate.similarity import similarity, target_image  # similarity imports this module

            target = target_image(src_l, subject)
            for key, value in similarity(target, ren_l, regions, fw).items():
                out[f"target_{key}"] = value
        x0, y0, x1, y1 = regions["face"]
        radius = max(1, round(fw / 40))
        near_ink = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)))
        out["face_text_coverage"] = float(near_ink[y0:y1, x0:x1].mean())
        src_emb = face_embedding(source, face)
        out["sface_forced"] = embedding_cosine(src_emb, face_embedding(render, face))
        found = [f for f in detect_faces(render) if box_iou(f.box, face.box) > 0.3]
        out["render_face_found"] = bool(found)
        blurred = cv2.GaussianBlur(render, (0, 0), max(1.0, fw / 30))  # pre-registered P2.4b: the tone metric's blur
        out["render_face_found_blur"] = any(box_iou(f.box, face.box) > 0.3 for f in detect_faces(blurred))
        out["sface_detected"] = embedding_cosine(src_emb, face_embedding(render, found[0])) if found else None

        def in_face(cx: float, cy: float) -> bool:
            return x0 <= cx < x1 and y0 <= cy < y1
    else:
        in_face = None

    zoomed = rasterize_svg(svg_path, zoom=OCR_ZOOM)
    for label, raster, zoom in (("z1", render, 1.0), ("z4", zoomed, OCR_ZOOM)):
        res = ocr_words(raster, zoom, runs, max_words=ocr_max_words)
        out[f"ocr_word_recovery_{label}"] = res.word_recovery
        out[f"ocr_char_accuracy_{label}"] = res.char_accuracy
        out[f"ocr_sampled_{label}"] = res.sampled
    if in_face is not None:
        res = ocr_words(zoomed, OCR_ZOOM, runs, max_words=ocr_max_words, region=in_face)
        out["ocr_word_recovery_face_z4"] = res.word_recovery
        out["ocr_sampled_face_z4"] = res.sampled
    return out
