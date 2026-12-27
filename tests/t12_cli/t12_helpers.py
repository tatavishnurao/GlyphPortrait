"""Helpers for the T12 tests: a network block, a probe on the engine's input, one render per case across workers."""

from __future__ import annotations

import json
import os
import pickle
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "data" / "eval"
TEXT = (EVAL / "words.txt").read_text(encoding="utf-8")
# Chosen by hand for their geometry; test_t12_inputs.py checks that each is cleared for use.
PHOTO = "kalpana_chawla"
SECOND_PERSON = "guion_bluford"
PRESET_PHOTOS = {
    "1x1": "guion_bluford",  # crops the photo and pads the sides
    "3x4": "guion_bluford",  # crop only, no padding
    "9x16": "frederick_douglass",  # the subject touches both sides of the photo; padding on all four sides
    "2x3": "abraham_lincoln",
}
PRESETS_FILE = ROOT / "glyphforge" / "canvas" / "presets.yaml"


def photo_path(photo_id: str) -> Path:
    return EVAL / "images" / f"{photo_id}.jpg"


def presets() -> dict[str, tuple[int, int]]:
    """Read presets.yaml here, not through the code under test."""
    lines = [raw.split("#", 1)[0].strip() for raw in PRESETS_FILE.read_text(encoding="utf-8").splitlines()]
    pairs = [line.split(":") for line in lines if line]
    return {name: tuple(int(v) for v in size.strip().split("x")) for name, size in pairs}


class NetworkUsed(AssertionError):
    pass


@contextmanager
def no_network():
    """Every way out raises and is recorded: the engine turns OSError into 'model unavailable', which hides it."""
    attempts: list[str] = []

    def refuse(name: str) -> Callable[..., Any]:
        def call(*args: Any, **_: Any) -> Any:
            attempts.append(f"{name}{args[-1:]!r}")
            raise NetworkUsed(attempts[-1])

        return call

    targets: list[tuple[Any, str]] = [
        (socket.socket, "connect"),
        (socket.socket, "connect_ex"),
        (socket, "create_connection"),
        (socket, "getaddrinfo"),
        (urllib.request, "urlopen"),
        (urllib.request, "urlretrieve"),
    ]
    try:
        import requests

        targets.append((requests.sessions.Session, "request"))
    except ImportError:
        pass
    offline = os.environ.pop("GLYPHPORTRAIT_OFFLINE", None)  # it would hide a download request
    saved = [
        (owner, name, owner.__dict__[name]) if name in owner.__dict__ else (owner, name, None)
        for owner, name in targets
    ]
    for owner, name in targets:
        setattr(owner, name, refuse(name))
    try:
        yield attempts
    finally:
        for owner, name, original in saved:
            if original is None:
                delattr(owner, name)
            else:
                setattr(owner, name, original)
        if offline is not None:
            os.environ["GLYPHPORTRAIT_OFFLINE"] = offline


@dataclass
class Probe:
    """What reached the engine, whichever way the code under test calls it."""

    options: list[dict[str, Any]] = field(default_factory=list)  # every RenderOptions that was built
    photos: list[np.ndarray] = field(default_factory=list)  # every image that glyphforge.pipeline loaded
    downloads: list[bool] = field(default_factory=list)  # allow_download of each segmentation call


@contextmanager
def probe(fast: bool = False):
    """Record the engine's inputs. ``fast`` skips the tone correction passes: same geometry, a third of the time."""
    from glyphforge import pipeline
    from glyphforge.prep import segment

    seen = Probe()
    init, load, prob, fit = (
        pipeline.RenderOptions.__post_init__,
        pipeline.load_canvas,
        segment._pphumanseg_prob,
        pipeline.fit_tone,
    )

    def post_init(self: Any) -> None:
        init(self)
        seen.options.append(asdict(self))

    def load_canvas(*args: Any, **kwargs: Any) -> np.ndarray:
        rgb = load(*args, **kwargs)
        seen.photos.append(rgb.copy())
        return rgb

    def pphumanseg(rgb: np.ndarray, allow_download: bool) -> Any:
        seen.downloads.append(allow_download)
        return prob(rgb, allow_download)

    def fit_tone(layout: Any, _render: Any, target: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        return fit(layout, lambda _: target, target, *args, **{**kwargs, "loops": 0})  # no raster for the error report

    pipeline.RenderOptions.__post_init__ = post_init
    pipeline.load_canvas = load_canvas
    segment._pphumanseg_prob = pphumanseg
    if fast:
        pipeline.fit_tone = fit_tone
    try:
        yield seen
    finally:
        pipeline.RenderOptions.__post_init__ = init
        pipeline.load_canvas = load
        segment._pphumanseg_prob = prob
        pipeline.fit_tone = fit


def once(folder: Path, name: str, make: Callable[[Path], Any]) -> Any:
    """Run ``make(directory)`` once for all pytest-xdist workers and share its pickled result."""
    folder.mkdir(parents=True, exist_ok=True)
    work, done, failed = folder / name, folder / f"{name}.pickle", folder / f"{name}.failed"
    try:
        work.mkdir()
    except FileExistsError:
        deadline = time.monotonic() + 240
        while not done.exists():
            if failed.exists():
                raise RuntimeError(f"{name} failed in another test: {failed.read_text(encoding='utf-8')}") from None
            if time.monotonic() > deadline:
                raise TimeoutError(name) from None
            time.sleep(0.1)
        return pickle.loads(done.read_bytes())
    try:
        result = make(work)
    except BaseException as exc:
        failed.write_text(repr(exc), encoding="utf-8")
        raise
    partial = folder / f"{name}.part"
    partial.write_bytes(pickle.dumps(result))
    partial.replace(done)
    return result


# The child blocks the network, runs the real CLI entry point and appends one JSON line with what it saw.
_CHILD = """
import json, sys
import t12_helpers as h
with h.no_network() as attempts, h.probe(fast=sys.argv[1] == "fast") as seen:
    from glyphforge.cli import main
    code = main(sys.argv[2:])
print("\\n" + json.dumps({"code": code, "network": attempts, "downloads": seen.downloads, "options": seen.options[-1:]}, default=str))
"""


def cli_process(argv: list[str], fast: bool = False, hash_seed: str = "1") -> dict[str, Any]:
    env = {**os.environ, "PYTHONPATH": f"{ROOT}{os.pathsep}{Path(__file__).parent}", "PYTHONHASHSEED": hash_seed}
    command = [sys.executable, "-c", _CHILD, "fast" if fast else "full", *argv]
    done = subprocess.run(command, capture_output=True, text=True, env=env, cwd=ROOT, timeout=240)
    if done.returncode != 0:
        raise AssertionError(f"exit {done.returncode}\n{done.stderr}")
    return {**json.loads(done.stdout.splitlines()[-1]), "stderr": done.stderr}


@dataclass(frozen=True)
class Placement:
    """Source photo pixels -> engine pixels, measured from matched image features."""

    matrix: np.ndarray  # 2x3
    inliers: int

    @property
    def scales(self) -> tuple[float, float]:
        return float(np.hypot(*self.matrix[:, 0])), float(np.hypot(*self.matrix[:, 1]))

    @property
    def shear(self) -> float:
        a, b = self.matrix[:, 0], self.matrix[:, 1]
        return float(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    def box(self, x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
        """(left, top, right, bottom) in engine pixels."""
        x0, y0 = self.matrix @ [x, y, 1.0]
        x1, y1 = self.matrix @ [x + w, y + h, 1.0]
        return float(x0), float(y0), float(x1), float(y1)


def measure_placement(source: np.ndarray, engine_input: np.ndarray) -> Placement:
    orb = cv2.ORB_create(4000)
    (ka, da), (kb, db) = (
        orb.detectAndCompute(cv2.cvtColor(i, cv2.COLOR_RGB2GRAY), None) for i in (source, engine_input)
    )
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    a = np.float64([ka[m.queryIdx].pt for m in matches])
    b = np.float64([kb[m.trainIdx].pt for m in matches])
    cv2.setRNGSeed(0)
    matrix, inliers = cv2.estimateAffine2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.0, maxIters=5000)
    assert matrix is not None, "the engine's input does not show the source photo"
    return Placement(matrix, int(inliers.sum()))


def word_centres(svg: Path) -> tuple[np.ndarray, np.ndarray]:
    """(x, y) of each word's middle and its font size, in viewBox pixels."""
    from glyphforge.svg.parse import parse_svg_text

    points, sizes = [], []
    for run in parse_svg_text(svg):
        for word in run.words:
            middle = (word.s0 + word.s1) / 2
            points.append([np.interp(middle, run.arc, run.points[:, k]) for k in (0, 1)])
            sizes.append(word.font_size)
    return np.array(points), np.array(sizes)
