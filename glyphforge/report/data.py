"""Read and check the result files of one comparison. Every number stays as it is in the files."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from glyphforge.gate.freeze import DECIDING, LEGIBILITY, compare_metric, verdict

CONTROL_ENGINE = "masked-halftone"
SET_FOLDERS = {"public": "data/eval", "holdout": "data/holdout", "sealed": "data/sealed", "local": "local/eval"}


@dataclass
class Comparison:
    engine: dict
    control: dict
    readability: dict | None
    verdict: dict
    engine_rows: dict[str, dict]
    control_rows: dict[str, dict]
    images: dict[str, tuple[Path, Path]]  # photo id -> source photo and render; cleared photos only
    not_shown: dict[str, str]  # photo id -> why there is no image
    sources: list[tuple[str, str]]  # file name and sha256 of each input

    def result(self, photo: str, key: str) -> str:
        """won, lost or tie, counted with the gate's own comparison."""
        engine, control = self.engine_rows[photo], self.control_rows[photo]
        if key not in engine or key not in control:
            return "not scored"
        if compare_metric({photo: engine}, {photo: control}, key)["wins"]:
            return "won"
        return "tie" if engine[key] == control[key] else "lost"

    def won(self, photo: str) -> int:
        return sum(self.result(photo, key) == "won" for key in DECIDING)

    def errors(self, photo: str) -> list[tuple[str, str]]:
        arms = (("engine", self.engine_rows), ("halftone", self.control_rows))
        return [(arm, rows[photo]["error"]) for arm, rows in arms if rows[photo].get("error")]

    def losses(self) -> list[str]:
        """Photos with an error, or where the engine is not better on all three deciding metrics."""
        return [i for i in self.engine_rows if self.errors(i) or self.won(i) < len(DECIDING)]

    def smallest_lead(self) -> str | None:
        """The photo the engine wins by the least. The rule is printed on the page."""

        def gap(photo: str, key: str) -> float:
            return abs(self.engine_rows[photo][key] - self.control_rows[photo][key])

        scored = [i for i in self.engine_rows if all(self.result(i, k) != "not scored" for k in DECIDING)]
        usual = {key: mean(gap(i, key) for i in scored) for key in DECIDING} if scored else {}
        winners = [i for i in scored if self.won(i) == len(DECIDING)]
        return min(winners, key=lambda i: (min(gap(i, k) / usual[k] for k in DECIDING), i), default=None)


def _rows(summary: dict, name: str) -> dict[str, dict]:
    listed = summary.get("per_image")
    if not isinstance(listed, list) or not listed:
        raise ValueError(f"{name} has no per_image list")
    rows = {row["id"]: row for row in listed}
    if len(rows) != len(listed):
        raise ValueError(f"{name} lists a photo twice")
    return rows


def _check_metrics(rows: dict[str, dict], other: dict[str, dict], name: str) -> None:
    """A deciding metric may be absent only where a render failed: with no mask, neither arm has scores."""
    for photo, row in rows.items():
        failed = row.get("error") or other[photo].get("error")
        for key in (*DECIDING, "target_ssim", LEGIBILITY):
            if key not in row and (failed or key == "target_ssim"):  # SSIM is reported only
                continue
            value = row.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} has no usable {key} for {photo}")


def _check_same_photos(a: dict, b: dict, name: str) -> None:
    if set(a) != set(b):
        raise ValueError(f"{name} covers different photos: {', '.join(sorted(set(a) ^ set(b)))}")


def _find_images(photos: dict, image_set: str | None, renders: Path | None, root: Path) -> tuple[dict, dict]:
    if image_set not in SET_FOLDERS:
        raise ValueError(f"unknown photo set: {image_set}")
    folder = root / SET_FOLDERS[image_set]
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    entries = {entry["id"]: entry for entry in manifest["images"]}
    images, not_shown = {}, {}
    for photo in photos:
        entry = entries.get(photo, {})
        licence = entry.get("licence_status", "not recorded")
        if licence != "cleared":
            not_shown[photo] = f"licence status {licence}"
        elif photos[photo].get("error") or renders is None or not (renders / photo / "portrait.png").exists():
            not_shown[photo] = "no render"
        else:
            images[photo] = (folder / entry["file"], renders / photo / "portrait.png")
    return images, not_shown


def load_comparison(
    engine_path: Path, control_path: Path, readability_path: Path | None, renders: Path | None, root: Path
) -> Comparison:
    paths = [path for path in (engine_path, control_path, readability_path) if path]
    raw = [path.read_bytes() for path in paths]
    engine, control, *rest = (json.loads(data) for data in raw)
    readability = rest[0] if rest else None

    if control.get("engine", CONTROL_ENGINE) != CONTROL_ENGINE:
        raise ValueError(f"{control_path.name} is not a {CONTROL_ENGINE} result")
    for key in ("image_set", "names"):
        if key in engine and key in control and engine[key] != control[key]:
            raise ValueError(f"{engine_path.name} and {control_path.name} differ in {key}")
    engine_rows, control_rows = _rows(engine, engine_path.name), _rows(control, control_path.name)
    _check_same_photos(engine_rows, control_rows, f"{engine_path.name} v {control_path.name}")
    _check_metrics(engine_rows, control_rows, engine_path.name)
    _check_metrics(control_rows, engine_rows, control_path.name)
    if readability:
        per_image = readability.get("per_image", {})
        _check_same_photos(engine_rows, per_image, readability_path.name)
        count = sum(bool(row["readable"]) for row in per_image.values())
        if (readability["readable"], readability["photos"]) != (count, len(per_image)):
            raise ValueError(f"{readability_path.name}: the count does not match its rows")

    images, not_shown = _find_images(engine_rows, engine.get("image_set"), renders, root)
    return Comparison(
        engine=engine,
        control=control,
        readability=readability,
        verdict=verdict(engine, control),
        engine_rows=engine_rows,
        control_rows=control_rows,
        images=images,
        not_shown=not_shown,
        sources=[(path.name, hashlib.sha256(data).hexdigest()) for path, data in zip(paths, raw)],
    )
