"""Mask quality gate: pure checks on a subject mask (shared by baselines and the engine)."""

from __future__ import annotations

import cv2
import numpy as np


def evaluate_mask_quality(mask: np.ndarray) -> dict[str, object]:
    binary = mask > 0
    h, w = binary.shape
    subject_pixels = int(binary.sum())
    total_pixels = max(1, h * w)
    subject_coverage = float(subject_pixels / total_pixels)
    largest_component_ratio = 0.0
    bbox = [0, 0, 0, 0]
    bbox_area_ratio = 0.0

    if subject_pixels > 0:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
        if count > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            largest_index = int(np.argmax(areas)) + 1
            largest_area = int(stats[largest_index, cv2.CC_STAT_AREA])
            largest_component_ratio = float(largest_area / max(subject_pixels, 1))
        ys, xs = np.where(binary)
        min_x = int(xs.min())
        max_x = int(xs.max())
        min_y = int(ys.min())
        max_y = int(ys.max())
        bbox = [min_x, min_y, max_x, max_y]
        bbox_area = (max_x - min_x + 1) * (max_y - min_y + 1)
        bbox_area_ratio = float(bbox_area / total_pixels)

    warnings: list[str] = []
    if subject_coverage > 0.75:
        warnings.append("Subject mask covers most of the canvas; background likely swallowed.")
    if subject_coverage < 0.05:
        warnings.append("Subject mask too small.")
    if subject_pixels > 0 and largest_component_ratio < 0.70:
        warnings.append("Subject mask fragmented.")

    return {
        "subject_coverage": subject_coverage,
        "largest_component_ratio": largest_component_ratio,
        "subject_bbox": bbox,
        "subject_bbox_area_ratio": bbox_area_ratio,
        "mask_quality_status": "warning" if warnings else "ok",
        "mask_quality_warnings": warnings,
    }


class MaskQualityError(ValueError):
    """Raised when no candidate subject mask passes the quality gate."""


def evaluate_portrait_mask(
    mask: np.ndarray,
    face_boxes: list[tuple[float, float, float, float]] | None = None,
) -> dict[str, object]:
    """The mask gate above, plus checks that catch a swallowed background.

    A background-swallowing mask touches most of the top and side image
    edges; a mask that misses the subject leaves the detected face outside.
    """
    quality = evaluate_mask_quality(mask)
    warnings = list(quality["mask_quality_warnings"])
    binary = mask > 0
    h, w = binary.shape
    edge = np.concatenate([binary[0, :], binary[:, 0], binary[:, -1]])
    edge_contact = float(edge.mean())
    quality["edge_contact_top_sides"] = edge_contact
    if edge_contact > 0.45:
        warnings.append("Subject mask touches most of the top and side edges; background likely swallowed.")
    if face_boxes:
        x, y, fw, fh = face_boxes[0]
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(w, int(x + fw)), min(h, int(y + fh))
        face_fill = float(binary[y0:y1, x0:x1].mean()) if x1 > x0 and y1 > y0 else 0.0
        quality["face_fill"] = face_fill
        if face_fill < 0.6:
            warnings.append("Detected face is mostly outside the subject mask.")
        # A head-and-shoulders mask is rarely more than ~25 face areas.
        ratio = float(binary.sum() / max(fw * fh, 1.0))
        quality["mask_to_face_area"] = ratio
        if ratio > 40:
            warnings.append(
                "Subject mask is far larger than a person around the detected face; background likely swallowed."
            )
    quality["mask_quality_warnings"] = warnings
    quality["mask_quality_status"] = "warning" if warnings else "ok"
    return quality
