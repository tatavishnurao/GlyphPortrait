"""Evenly spaced streamlines (Jobard & Lefer 1997) with variable separation.

A line is traced from a seed in both directions through the 2-RoSy field
(RK2, with the field's sign chosen to continue the previous step). It stops
when it leaves the mask, crosses a barrier, comes closer than ``test_ratio``
times the local separation to another line, or bends faster than text of the
local size can follow. New seeds are taken one separation away on either
side of finished lines, so lines fill the region at the requested spacing.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from glyphforge.field.field import OrientationField


@dataclass(frozen=True)
class TraceParams:
    step_ratio: float = 0.33  # step length / local separation
    test_ratio: float = 0.6  # stop when another line is closer than this * separation
    seed_ratio: float = 1.0  # seeds are placed this * separation from a line
    min_length_ratio: float = 3.0  # drop lines shorter than this * separation
    max_curvature_x_size: float = 0.35  # stop if curvature * local text size exceeds this
    max_steps: int = 4000


@dataclass(frozen=True)
class Streamline:
    points: np.ndarray  # (N, 2) canvas px, reading direction (left-to-right-ish)
    separation: float  # median local separation along the line
    region: str = "body"  # "outline" or "body": the part of the subject the line was traced in

    @property
    def arc(self) -> np.ndarray:
        seg = np.hypot(*np.diff(self.points, axis=0).T)
        return np.concatenate([[0.0], np.cumsum(seg)])

    @property
    def length(self) -> float:
        return float(self.arc[-1])


class _Grid:
    def __init__(self, cell: float) -> None:
        self.cell = cell
        self.cells: dict[tuple[int, int], list[tuple[float, float, int, int]]] = {}

    def add(self, x: float, y: float, line: int, idx: int) -> None:
        key = (int(x // self.cell), int(y // self.cell))
        self.cells.setdefault(key, []).append((x, y, line, idx))

    def remove(self, points: list[tuple[float, float]], line: int, drop: set[int]) -> None:
        """Remove samples ``drop`` (by index) of ``line``; ``points`` locate their cells."""
        keys = {(int(x // self.cell), int(y // self.cell)) for x, y in points}
        for key in keys:
            entries = self.cells.get(key)
            if entries:
                self.cells[key] = [e for e in entries if not (e[2] == line and e[3] in drop)]

    def too_close(self, x: float, y: float, radius: float, line: int = -1, idx: int = 0, skip: int = 0) -> bool:
        r2 = radius * radius
        cx, cy = int(x // self.cell), int(y // self.cell)
        reach = int(math.ceil(radius / self.cell))
        for gx in range(cx - reach, cx + reach + 1):
            for gy in range(cy - reach, cy + reach + 1):
                for px, py, pl, pi in self.cells.get((gx, gy), ()):
                    if pl == line and abs(pi - idx) <= skip:
                        continue
                    dx, dy = px - x, py - y
                    if dx * dx + dy * dy < r2:
                        return True
        return False


class _Sampler:
    """Nearest-neighbour lookups of analysis-grid maps at canvas coordinates."""

    def __init__(self, scale: float, mask: np.ndarray, sep: np.ndarray, barrier: np.ndarray | None) -> None:
        self.scale = scale
        self.mask = mask
        self.sep = sep
        self.barrier = barrier
        self.h, self.w = mask.shape

    def _ij(self, x: float, y: float) -> tuple[int, int] | None:
        i, j = int(y * self.scale), int(x * self.scale)
        if 0 <= i < self.h and 0 <= j < self.w:
            return i, j
        return None

    def inside(self, x: float, y: float) -> bool:
        ij = self._ij(x, y)
        if ij is None or not self.mask[ij]:
            return False
        return not (self.barrier is not None and self.barrier[ij])

    def separation(self, x: float, y: float) -> float:
        ij = self._ij(x, y)
        if ij is None:
            return float(self.sep.max())
        return float(self.sep[ij])


def _trace_one_way(start, d0, field, sampler, grid, params, line_id, idx0, sign):
    pts: list[tuple[float, float]] = []
    x, y = start
    dx, dy = d0[0] * sign, d0[1] * sign
    idx = idx0
    for _ in range(params.max_steps):
        sep = sampler.separation(x, y)
        h = sep * params.step_ratio
        # RK2 midpoint, keeping the field's sign consistent with travel.
        ux, uy = field.direction(x, y)
        if ux * dx + uy * dy < 0:
            ux, uy = -ux, -uy
        mx, my = x + ux * h * 0.5, y + uy * h * 0.5
        vx, vy = field.direction(mx, my)
        if vx * ux + vy * uy < 0:
            vx, vy = -vx, -vy
        nx, ny = x + vx * h, y + vy * h
        turn = math.acos(max(-1.0, min(1.0, vx * dx + vy * dy)))
        if pts and turn / h * sep > params.max_curvature_x_size:
            break
        if not sampler.inside(nx, ny):
            break
        skip = int(math.ceil(2.5 / params.step_ratio))
        if grid.too_close(nx, ny, sep * params.test_ratio, line_id, idx + sign, skip):
            break
        x, y, dx, dy = nx, ny, vx, vy
        idx += sign
        pts.append((x, y))
        grid.add(x, y, line_id, idx)
    return pts


def _readable_pieces(points: np.ndarray, min_len: float) -> list[tuple[int, int, bool]]:
    """Split a line where its reading direction flips.

    Returns (start, stop, reverse) index ranges for pieces long enough to keep;
    reversed pieces read left-to-right once flipped.
    """
    if len(points) < 3:
        return []
    d = np.gradient(points, axis=0)
    tx = d[:, 0] / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
    # Hysteresis: near-vertical stretches keep the previous orientation.
    signs = np.zeros(len(points), dtype=np.int8)
    current = 1 if tx[0] >= 0 else -1
    for i, t in enumerate(tx):
        if t > 0.26:
            current = 1
        elif t < -0.26:
            current = -1
        signs[i] = current
    pieces = []
    start = 0
    for i in range(1, len(points) + 1):
        if i == len(points) or signs[i] != signs[start]:
            piece = points[start:i]
            if len(piece) >= 2 and float(np.hypot(*np.diff(piece, axis=0).T).sum()) >= min_len:
                pieces.append((start, i, bool(signs[start] < 0)))
            start = i
    return pieces


def trace_streamlines(
    field: OrientationField,
    mask: np.ndarray,
    separation: np.ndarray,
    seeds: list[tuple[float, float]],
    params: TraceParams | None = None,
    barrier: np.ndarray | None = None,
    existing: list[Streamline] | None = None,
) -> list[Streamline]:
    """Trace evenly spaced lines.

    ``mask``, ``separation`` (canvas px) and ``barrier`` live on the field's
    analysis grid; ``seeds`` are canvas coordinates in priority order.
    ``existing`` lines occupy space but are not returned (for a fill pass).
    """
    params = params or TraceParams()
    sampler = _Sampler(field.scale, mask > 0, separation, barrier)
    grid = _Grid(cell=float(separation.max()) * params.test_ratio)
    kept: list[Streamline] = []
    line_count = 0
    for old in existing or []:
        line_count += 1
        for k, (px, py) in enumerate(old.points):
            grid.add(float(px), float(py), -line_count, k)
    queue: deque[tuple[float, float]] = deque()
    seed_iter = iter(seeds)

    def try_seed(sx: float, sy: float) -> None:
        if not sampler.inside(sx, sy):
            return
        sep = sampler.separation(sx, sy)
        if grid.too_close(sx, sy, sep * params.seed_ratio * 0.95):
            return
        nonlocal line_count
        line_id = line_count
        line_count += 1
        d0 = field.direction(sx, sy)
        grid.add(sx, sy, line_id, 0)
        fwd = _trace_one_way((sx, sy), d0, field, sampler, grid, params, line_id, 0, +1)
        bwd = _trace_one_way((sx, sy), d0, field, sampler, grid, params, line_id, 0, -1)
        raw = bwd[::-1] + [(sx, sy)] + fwd
        pts = np.array(raw, dtype=np.float64)
        pieces = _readable_pieces(pts, min_len=sep * params.min_length_ratio) if len(pts) >= 2 else []
        # Grid indices run from -len(bwd) at the start to +len(fwd) at the end.
        keep_idx = np.zeros(len(pts), dtype=bool)
        for a, b, _ in pieces:
            keep_idx[a:b] = True
        drop = {i - len(bwd) for i in np.nonzero(~keep_idx)[0].tolist()}
        if drop:
            # Discarded samples must not keep other lines away, or they leave holes.
            grid.remove(raw, line_id, drop)
        for a, b, reverse in pieces:
            piece = pts[a:b][::-1] if reverse else pts[a:b]
            kept.append(Streamline(points=piece, separation=sep))
            # Candidate seeds one separation away on both sides of kept pieces.
            tang = np.gradient(piece, axis=0)
            norms = np.maximum(np.hypot(tang[:, 0], tang[:, 1]), 1e-9)
            every = max(1, int(round(1.0 / params.step_ratio)))
            for k in range(0, len(piece), every):
                px, py = piece[k]
                nx, ny = -tang[k, 1] / norms[k], tang[k, 0] / norms[k]
                s = sampler.separation(px, py) * params.seed_ratio
                queue.append((px + nx * s, py + ny * s))
                queue.append((px - nx * s, py - ny * s))

    while True:
        while queue:
            try_seed(*queue.popleft())
        nxt = next(seed_iter, None)
        if nxt is None:
            break
        try_seed(*nxt)

    return kept
