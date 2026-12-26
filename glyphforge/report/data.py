"""Read and check the result files of one comparison. Every number stays as it is in the files."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from glyphforge.gate.amendment import set_verdict
from glyphforge.gate.freeze import DECIDING, LEGIBILITY, compare_metric, verdict

CONTROL_ENGINE = "masked-halftone"
SET_FOLDERS = {"public": "data/eval", "holdout": "data/holdout", "sealed": "data/sealed", "local": "local/eval"}
PLACEHOLDER = "Unknown Sitter"  # for holdout photos whose source names nobody (data/DECISIONS.md)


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
    named: dict[str, bool | None]  # arm -> did its words include the photo's name; None: the file does not say
    placeholders: tuple[int, int] | None  # holdout only: placeholder names, all names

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


def _parse(data: bytes, name: str) -> dict:
    try:
        parsed = json.loads(data)
    except ValueError as exc:
        raise ValueError(f"{name} is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{name} is not a JSON object")
    return parsed


def _list_of_photos(summary: dict, field: str, name: str) -> list[dict]:
    listed = summary.get(field)
    if not isinstance(listed, list) or not all(isinstance(e, dict) and isinstance(e.get("id"), str) for e in listed):
        raise ValueError(f"{name}: {field} is not a list of entries with an id")
    return listed


def _rows(summary: dict, name: str) -> dict[str, dict]:
    listed = _list_of_photos(summary, "per_image", name)
    if not listed:
        raise ValueError(f"{name} has no photos")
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


def _named(summary: dict) -> bool | None:
    """Newer files have a names flag; the 2026-12-25 freeze files have the options of the run instead."""
    if isinstance(summary.get("names"), bool):
        return summary["names"]
    options = summary.get("options")
    if isinstance(options, str) and "--names" in options.split():
        return True
    return False if options == "" else None


def _check_readability(readability: dict, name: str, engine: dict, engine_rows: dict[str, dict]) -> dict:
    """The readability result, counted again from its rows. It must be for this engine run."""
    run = (engine.get("engine"), engine.get("tag"))
    if "engine" in readability or "tag" in readability:
        same = (readability.get("engine"), readability.get("tag")) == run
    else:  # older files do not say which run they scored, except in their name
        same = name == f"readability_{run[0]}_{run[1]}.json"
    if not same or readability.get("image_set", engine.get("image_set")) != engine.get("image_set"):
        raise ValueError(f"{name} is not for {run[0]}, {run[1]}")
    rows = readability.get("per_image")
    if not isinstance(rows, dict) or not all(
        isinstance(r, dict) and isinstance(r.get("readable"), bool) for r in rows.values()
    ):
        raise ValueError(f"{name}: per_image does not say for each photo whether it is readable")
    _check_same_photos(engine_rows, rows, name)
    readable = {i: row["readable"] and not engine_rows[i].get("error") for i, row in rows.items()}
    counted = set_verdict(readable, list(engine_rows))
    if any(readability.get(key) != value for key, value in counted.items()):
        raise ValueError(f"{name}: the stored result does not match its rows, which give {counted}")
    return {**counted, "per_image": rows}


def _placeholders(root: Path) -> tuple[int, int]:
    path = root / SET_FOLDERS["holdout"] / "names.json"
    names = _parse(path.read_bytes(), path.name)
    return sum(name == PLACEHOLDER for name in names.values()), len(names)


def _find_images(photos: dict, image_set: str | None, renders: Path | None, root: Path) -> tuple[dict, dict]:
    if not isinstance(image_set, str) or image_set not in SET_FOLDERS:
        raise ValueError(f"unknown photo set: {image_set}")
    folder = root / SET_FOLDERS[image_set]
    manifest = _parse((folder / "manifest.json").read_bytes(), "manifest.json")
    entries = {entry["id"]: entry for entry in _list_of_photos(manifest, "images", "manifest.json")}
    images, not_shown = {}, {}
    for photo in photos:
        entry = entries.get(photo, {})
        licence = entry.get("licence_status", "not recorded")
        if licence != "cleared":
            not_shown[photo] = f"licence status {licence}"
        elif photos[photo].get("error") or renders is None or not (renders / photo / "portrait.png").exists():
            not_shown[photo] = "no render"
        elif not isinstance(entry.get("file"), str):
            raise ValueError(f"manifest.json names no file for {photo}")
        else:
            images[photo] = (folder / entry["file"], renders / photo / "portrait.png")
    return images, not_shown


def load_comparison(
    engine_path: Path, control_path: Path, readability_path: Path | None, renders: Path | None, root: Path
) -> Comparison:
    paths = [path for path in (engine_path, control_path, readability_path) if path]
    raw = [path.read_bytes() for path in paths]
    engine, control, *rest = (_parse(data, path.name) for path, data in zip(paths, raw))

    if control.get("engine", CONTROL_ENGINE) != CONTROL_ENGINE:
        raise ValueError(f"{control_path.name} is not a {CONTROL_ENGINE} result")
    named = {"engine": _named(engine), "halftone": _named(control)}
    if engine.get("image_set") != control.get("image_set"):
        raise ValueError(f"{engine_path.name} and {control_path.name} differ in image_set")
    if None not in named.values() and named["engine"] != named["halftone"]:
        raise ValueError(f"{engine_path.name} and {control_path.name} differ in names")
    if engine.get("start_word", 0) != control.get("start_word", 0):  # older files all start at the first word
        raise ValueError(f"{engine_path.name} and {control_path.name} differ in start_word")
    if not isinstance(engine.get("wash"), (int, float)):
        raise ValueError(f"{engine_path.name} does not say whether the photo was washed in")
    engine_rows, control_rows = _rows(engine, engine_path.name), _rows(control, control_path.name)
    _check_same_photos(engine_rows, control_rows, f"{engine_path.name} v {control_path.name}")
    _check_metrics(engine_rows, control_rows, engine_path.name)
    _check_metrics(control_rows, engine_rows, control_path.name)
    readability = _check_readability(rest[0], readability_path.name, engine, engine_rows) if rest else None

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
        named=named,
        placeholders=_placeholders(root) if engine.get("image_set") == "holdout" else None,
    )
