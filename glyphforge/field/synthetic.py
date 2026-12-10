"""Synthetic images with a known line direction, for checking the orientation field (T8).

Each case gives a luminance image, a subject mask, the analytic line angle at every pixel (radians, defined
modulo pi) and the pixels where that angle is defined and scored.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from glyphforge.field.field import build_field

SIZE = 240
PERIOD = 12.0  # stripe and ring period in pixels
DETAIL_PX = 4.0  # line spacing handed to build_field


@dataclass(frozen=True)
class Case:
    name: str
    luma: np.ndarray
    mask: np.ndarray
    truth: np.ndarray
    scored: np.ndarray


def _grid() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float64)
    cx = cy = (SIZE - 1) / 2
    dx, dy = x - cx, y - cy
    return dx, dy, np.hypot(dx, dy), np.arctan2(dy, dx)


def rings() -> Case:
    _, _, r, phi = _grid()
    luma = 128 + 100 * np.cos(2 * np.pi * r / PERIOD)
    full = np.ones((SIZE, SIZE), bool)
    return Case("concentric rings", luma, full, phi + np.pi / 2, (r > 2 * PERIOD) & (r < 0.45 * SIZE))


def stripes(angle_deg: float = 30.0) -> Case:
    dx, dy, _, _ = _grid()
    t = np.deg2rad(angle_deg)
    across = -dx * np.sin(t) + dy * np.cos(t)  # distance across stripes running at angle t
    luma = 128 + 100 * np.cos(2 * np.pi * across / PERIOD)
    full = np.ones((SIZE, SIZE), bool)
    border = int(2 * PERIOD)
    scored = np.zeros_like(full)
    scored[border:-border, border:-border] = True
    return Case(f"stripes at {angle_deg:g} degrees", luma, full, np.full((SIZE, SIZE), t), scored)


def disk_constant() -> Case:
    """A flat image inside a disk: only the mask boundary gives direction (tangent to the circle)."""
    _, _, r, phi = _grid()
    radius = 0.4 * SIZE
    mask = r < radius
    return Case(
        "constant image, disk mask",
        np.full((SIZE, SIZE), 128.0),
        mask,
        phi + np.pi / 2,
        mask & (r > radius - 3 * DETAIL_PX),
    )


def disk_rings() -> Case:
    _, _, r, phi = _grid()
    radius = 0.4 * SIZE
    mask = r < radius
    luma = 128 + 100 * np.cos(2 * np.pi * r / PERIOD)
    return Case("concentric rings, disk mask", luma, mask, phi + np.pi / 2, mask & (r > 2 * PERIOD))


def disk_stripes() -> Case:
    """Horizontal stripes inside a disk, scored in the edge band against the boundary tangent."""
    edge = disk_constant()
    return Case("horizontal stripes, disk mask, edge band", stripes(0.0).luma, edge.mask, edge.truth, edge.scored)


def cases() -> list[Case]:
    return [rings(), stripes(30.0), stripes(-70.0), disk_constant(), disk_rings(), disk_stripes()]


def angle_error_deg(field_angle: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Line-direction difference in degrees, 0..90 (directions are equal modulo 180)."""
    d = np.abs((field_angle - truth + np.pi / 2) % np.pi - np.pi / 2)
    return np.rad2deg(d)


def measure(case: Case) -> dict[str, float]:
    orient = build_field(case.luma.astype(np.float32), case.mask, 1.0, detail_px=DETAIL_PX)
    err = angle_error_deg(orient.angle_map(), case.truth)[case.scored]
    return {
        "median_deg": float(np.median(err)),
        "p90_deg": float(np.percentile(err, 90)),
        "max_deg": float(err.max()),
        "finite": bool(np.isfinite(orient.c2).all() and np.isfinite(orient.s2).all()),
    }


def table() -> str:
    rows = ["| Image | Median error | 90th percentile | Max |", "|---|---|---|---|"]
    for case in cases():
        m = measure(case)
        rows.append(f"| {case.name} | {m['median_deg']:.1f}° | {m['p90_deg']:.1f}° | {m['max_deg']:.1f}° |")
    return "\n".join(rows)


if __name__ == "__main__":
    print(table())
