"""Face-landmark guidance: eyes, mouth and jawline as field guides and detail.

YuNet gives five points (eyes, nose tip, mouth corners). From them we derive:

* eye rings: small closed ellipses around each eye, so lines wrap the eye
  socket (open eyelid arcs were tried and lowered SFace on 4 of 5 dev images);
* a mouth line: an ellipse through the mouth corners;
* a jawline: the lower arc of a face ellipse, snapped outward/inward to the
  strongest luminance edge along each normal, then smoothed.

All geometry is returned in canvas pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from glyphforge.prep.faces import Face


@dataclass(frozen=True)
class FaceGuides:
    face: Face
    eye_rings: list[np.ndarray]
    mouth: np.ndarray
    jaw: np.ndarray
    eye_distance: float

    def feature_points(self) -> list[tuple[float, float, float]]:
        """(x, y, radius) spots that deserve finer text."""
        f = self.face
        d = self.eye_distance
        mouth_c = ((f.mouth_left[0] + f.mouth_right[0]) / 2, (f.mouth_left[1] + f.mouth_right[1]) / 2)
        return [
            (*f.right_eye, 0.45 * d),
            (*f.left_eye, 0.45 * d),
            (*f.nose, 0.35 * d),
            (*mouth_c, 0.5 * d),
        ]


def _ellipse(
    cx: float, cy: float, a: float, b: float, angle: float, t0: float = 0.0, t1: float = 2 * math.pi, n: int = 64
) -> np.ndarray:
    ts = np.linspace(t0, t1, n, endpoint=(t1 - t0) < 2 * math.pi - 1e-6)
    ca, sa = math.cos(angle), math.sin(angle)
    xs = a * np.cos(ts)
    ys = b * np.sin(ts)
    return np.column_stack([cx + xs * ca - ys * sa, cy + xs * sa + ys * ca])


def _snap_to_edges(curve: np.ndarray, center: tuple[float, float], luma: np.ndarray, reach: float) -> np.ndarray:
    """Move each point along its radial direction to the strongest nearby edge."""
    blur = cv2.GaussianBlur(luma.astype(np.float32), (0, 0), max(1.0, reach / 6))
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    h, w = luma.shape
    out = curve.copy()
    for k, (x, y) in enumerate(curve):
        rx, ry = x - center[0], y - center[1]
        n = math.hypot(rx, ry) or 1.0
        rx, ry = rx / n, ry / n
        best, best_off = 0.0, 0.0
        for off in np.linspace(-reach, reach, 15):
            px, py = int(round(x + rx * off)), int(round(y + ry * off))
            if 0 <= px < w and 0 <= py < h:
                # Radial derivative magnitude: edges crossing the radial ray.
                mag = abs(gx[py, px] * rx + gy[py, px] * ry) * (1.0 - 0.35 * abs(off) / reach)
                if mag > best:
                    best, best_off = mag, off
        out[k] = (x + rx * best_off, y + ry * best_off)
    # Smooth the snapped offsets so the jaw stays a clean curve.
    k = np.array([1, 2, 3, 2, 1], dtype=np.float64)
    k /= k.sum()
    pad = np.vstack([out[:1].repeat(2, 0), out, out[-1:].repeat(2, 0)])
    return np.column_stack([np.convolve(pad[:, 0], k, "valid"), np.convolve(pad[:, 1], k, "valid")])


def face_guides(face: Face, luma: np.ndarray, eye_style: str = "rings") -> FaceGuides:
    """``eye_style``: "rings" (closed ellipse per eye) or "arcs" (open upper/lower lid arcs)."""
    (rx, ry), (lx, ly) = face.right_eye, face.left_eye
    eye_d = math.hypot(lx - rx, ly - ry)
    roll = math.atan2(ly - ry, lx - rx)
    rings = []
    for ex, ey in (face.right_eye, face.left_eye):
        if eye_style == "arcs":
            rings.append(
                _ellipse(ex, ey, 0.36 * eye_d, 0.2 * eye_d, roll, t0=math.radians(200), t1=math.radians(340), n=24)
            )
            rings.append(
                _ellipse(ex, ey, 0.36 * eye_d, 0.2 * eye_d, roll, t0=math.radians(20), t1=math.radians(160), n=24)
            )
        else:
            rings.append(_ellipse(ex, ey, 0.33 * eye_d, 0.2 * eye_d, roll))
    (mrx, mry), (mlx, mly) = face.mouth_right, face.mouth_left
    mouth_w = math.hypot(mlx - mrx, mly - mry)
    mouth = _ellipse((mrx + mlx) / 2, (mry + mly) / 2, 0.62 * mouth_w + 0.05 * eye_d, 0.22 * eye_d, roll)
    # Face ellipse centred between the eyes and the mouth, sized from eye distance.
    eyes_c = ((rx + lx) / 2, (ry + ly) / 2)
    mouth_c = ((mrx + mlx) / 2, (mry + mly) / 2)
    cx = 0.5 * (eyes_c[0] + mouth_c[0])
    cy = 0.5 * (eyes_c[1] + mouth_c[1])
    a, b = 1.05 * eye_d, 1.45 * eye_d
    # Lower arc from ear to ear: angles measured in the rolled face frame.
    jaw = _ellipse(cx, cy, a, b, roll, t0=math.radians(10), t1=math.radians(170), n=41)
    jaw = _snap_to_edges(jaw, (cx, cy), luma, reach=0.22 * eye_d)
    return FaceGuides(face=face, eye_rings=rings, mouth=mouth, jaw=jaw, eye_distance=eye_d)


def detail_map(shape: tuple[int, int], scale: float, guides: list[FaceGuides]) -> np.ndarray:
    """1.0 everywhere, falling toward 0 in the face and lower at eyes/mouth (analysis grid)."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / scale
    detail = np.zeros((h, w), np.float32)
    for g in guides:
        fx, fy, fw, fh = g.face.box
        cx, cy = fx + fw / 2, fy + fh * 0.55
        r = ((xx - cx) / (0.75 * fw)) ** 2 + ((yy - cy) / (0.8 * fh)) ** 2
        detail = np.maximum(detail, np.exp(-r * 1.2) * 0.75)
        for px, py, rad in g.feature_points():
            rr = ((xx - px) ** 2 + (yy - py) ** 2) / (rad * rad)
            detail = np.maximum(detail, np.exp(-rr) * 1.0)
    return detail
