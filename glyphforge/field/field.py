"""Orientation field for text lines: a smooth 2-RoSy field from image structure.

Following Maharik et al., "Digital Micrography" (SIGGRAPH 2011), text runs
along a direction field with 180-degree symmetry (a line, not an arrow). We
represent it in the doubled-angle form z = c * exp(2i*theta), so averaging is
well defined, and build it in three steps:

1. Image term: the structure tensor of the luminance gives the isophote
   (edge-tangent) direction with weight = coherence * gradient energy.
2. Constraint term: silhouette tangents and face-landmark guides (rings
   around the eyes, the mouth line, the jaw) are added with high weight.
3. Interpolation: push-pull over an image pyramid fills weak areas from strong
   ones (a fast stand-in for the paper's harmonic interpolation), then a final
   blur keeps streamlines smooth at text scale.

We did not have access to a reference implementation; this follows the paper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


BOUNDARY_REACH = 2.5  # blur of the mask, in line spacings, that sets how far the boundary constraint reaches


@dataclass(frozen=True)
class OrientationField:
    """Unit doubled-angle field (cos 2t, sin 2t) on the analysis grid."""

    c2: np.ndarray
    s2: np.ndarray
    scale: float  # analysis pixels per canvas pixel

    def direction(self, x: float, y: float) -> tuple[float, float]:
        """Line direction at canvas point (x, y), sign arbitrary."""
        gx, gy = x * self.scale, y * self.scale
        h, w = self.c2.shape
        gx = min(max(gx, 0.0), w - 1.001)
        gy = min(max(gy, 0.0), h - 1.001)
        x0, y0 = int(gx), int(gy)
        fx, fy = gx - x0, gy - y0
        c = (
            self.c2[y0, x0] * (1 - fx) * (1 - fy)
            + self.c2[y0, x0 + 1] * fx * (1 - fy)
            + self.c2[y0 + 1, x0] * (1 - fx) * fy
            + self.c2[y0 + 1, x0 + 1] * fx * fy
        )
        s = (
            self.s2[y0, x0] * (1 - fx) * (1 - fy)
            + self.s2[y0, x0 + 1] * fx * (1 - fy)
            + self.s2[y0 + 1, x0] * (1 - fx) * fy
            + self.s2[y0 + 1, x0 + 1] * fx * fy
        )
        theta = 0.5 * math.atan2(s, c)
        return math.cos(theta), math.sin(theta)

    def angle_map(self) -> np.ndarray:
        return 0.5 * np.arctan2(self.s2, self.c2)


def structure_tensor_term(luma: np.ndarray, sigma_grad: float, sigma_tensor: float) -> tuple[np.ndarray, np.ndarray]:
    """Doubled-angle isophote field weighted by coherence * energy (complex as two arrays)."""
    img = cv2.GaussianBlur(luma.astype(np.float32), (0, 0), sigma_grad)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma_tensor)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma_tensor)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma_tensor)
    # Gradient direction in doubled-angle form is (jxx - jyy, 2 jxy); the
    # isophote is perpendicular, i.e. the negated doubled vector.
    re = -(jxx - jyy)
    im = -2.0 * jxy
    mag = np.sqrt(re * re + im * im)  # = lambda1 - lambda2
    trace = jxx + jyy + 1e-6
    coherence = mag / trace
    energy = trace / (np.percentile(trace, 99) + 1e-6)
    weight = coherence**2 * np.clip(energy, 0, 1)
    unit_re = re / (mag + 1e-9)
    unit_im = im / (mag + 1e-9)
    return unit_re * weight, unit_im * weight


def tangent_term(
    points: np.ndarray, closed: bool, shape: tuple[int, int], width: float, weight: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize a guide curve's tangent into doubled-angle form with a soft band."""
    h, w = shape
    re = np.zeros((h, w), np.float32)
    im = np.zeros((h, w), np.float32)
    wt = np.zeros((h, w), np.float32)
    if len(points) < 2:
        return re, im, wt
    pts = np.vstack([points, points[:1]]) if closed else points
    thickness = max(1, int(round(width)))
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        if dx * dx + dy * dy < 1e-9:
            continue
        t = math.atan2(dy, dx)
        p0 = (int(round(x0)), int(round(y0)))
        p1 = (int(round(x1)), int(round(y1)))
        cv2.line(re, p0, p1, float(math.cos(2 * t)) * weight, thickness)
        cv2.line(im, p0, p1, float(math.sin(2 * t)) * weight, thickness)
        cv2.line(wt, p0, p1, weight, thickness)
    return re, im, wt


def smooth_closed(points: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian-smooth a closed polyline (wrap-around)."""
    radius = max(1, int(3 * sigma))
    if len(points) <= 2 * radius:
        return points
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / max(sigma, 1e-6)) ** 2)
    k /= k.sum()
    padded = np.vstack([points[-radius:], points, points[:radius]])
    xs = np.convolve(padded[:, 0], k, mode="valid")
    ys = np.convolve(padded[:, 1], k, mode="valid")
    return np.column_stack([xs, ys]).astype(np.float32)


def push_pull(re: np.ndarray, im: np.ndarray, weight: np.ndarray, levels: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """Fill low-confidence areas from high-confidence ones (weighted pyramid)."""
    pyr = [(re.astype(np.float32), im.astype(np.float32), weight.astype(np.float32))]
    for _ in range(levels):
        r, i, wt = pyr[-1]
        if min(r.shape) < 4:
            break
        pyr.append((cv2.pyrDown(r), cv2.pyrDown(i), cv2.pyrDown(wt)))
    r, i, wt = pyr[-1]
    norm = np.maximum(wt, 1e-6)
    cur_r, cur_i = r / norm, i / norm
    for r, i, wt in reversed(pyr[:-1]):
        up_r = cv2.resize(cur_r, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_LINEAR)
        up_i = cv2.resize(cur_i, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_LINEAR)
        conf = np.clip(wt, 0, 1)
        norm = np.maximum(wt, 1e-6)
        cur_r = conf * (r / norm) + (1 - conf) * up_r
        cur_i = conf * (i / norm) + (1 - conf) * up_i
    return cur_r, cur_i


def build_field(
    luma: np.ndarray,
    mask: np.ndarray,
    scale: float,
    detail_px: float,
    guides: list[tuple[np.ndarray, bool, float, float]] | None = None,
    image_weight: float = 1.0,
) -> OrientationField:
    """Build the field on an analysis grid.

    ``luma`` and ``mask`` are already at analysis resolution. ``guides`` are
    (points, closed, band_width, weight) in analysis pixels. ``detail_px`` is
    the text line spacing in analysis pixels and sets the smoothing scales.
    """
    sigma_grad = max(1.0, detail_px * 0.5)
    sigma_tensor = max(2.0, detail_px * 1.5)
    re, im = structure_tensor_term(luma, sigma_grad, sigma_tensor)
    weight = np.sqrt(re * re + im * im) * image_weight
    re, im = re * image_weight, im * image_weight

    # Silhouette tangent: text hugs the outline instead of being cut by it.
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    all_guides = list(guides or [])
    for contour in contours:
        pts = contour.reshape(-1, 2).astype(np.float32)
        if len(pts) > 20:
            pts = smooth_closed(pts, sigma=detail_px)
            all_guides.append((pts[:: max(1, int(detail_px // 2))], True, detail_px * 1.5, 0.8))
    # Boundary constraint: within about two line spacings of the silhouette, lines run along it.
    # The structure tensor of the blurred mask gives the boundary tangent, fading inward.
    soft = cv2.GaussianBlur((mask > 0).astype(np.float32) * 255.0, (0, 0), max(1.0, detail_px * BOUNDARY_REACH))
    bre, bim = structure_tensor_term(soft, 1.0, max(1.0, detail_px * 0.5))
    bw = np.clip(np.sqrt(bre * bre + bim * bim), 0, 1)
    re = re * (1 - bw) + bre
    im = im * (1 - bw) + bim
    weight = weight * (1 - bw) + bw
    for points, closed, width, wgt in all_guides:
        gr, gi, gw = tangent_term(points, closed, luma.shape, width, wgt)
        # Guides override image structure where they are drawn.
        override = np.clip(gw, 0, 1)
        re = re * (1 - override) + gr
        im = im * (1 - override) + gi
        weight = weight * (1 - override) + gw

    re, im = push_pull(re, im, weight)
    smooth = max(1.0, detail_px * 0.9)
    re = cv2.GaussianBlur(re, (0, 0), smooth)
    im = cv2.GaussianBlur(im, (0, 0), smooth)
    mag = np.sqrt(re * re + im * im) + 1e-9
    return OrientationField(c2=(re / mag).astype(np.float32), s2=(im / mag).astype(np.float32), scale=scale)
