"""Characterization of current behaviour: golden hashes, metric replay, thresholds hash.

These tests record what the engines produce today. A failure means behaviour changed.
Record the golden file once, on the untouched baseline, with:

    python tests/characterization/test_golden.py --record

Golden values are only meaningful with the pinned environment in requirements.lock. The tests marked ``cpu_exact``
also depend on the type of CPU, because OpenCV picks different code for different instruction sets. They run by
default. Only the hosted CI runners skip them, with GLYPHPORTRAIT_SKIP_CPU_EXACT=1 (see tests/conftest.py).
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "data" / "eval"
HOLDOUT = ROOT / "data" / "holdout"
GOLDEN_PATH = Path(__file__).with_name("golden.json")
# Metrics of the current engine, re-recorded with golden.json (--record). The historical
# data/eval/results/streamlines_current.json stays as it was.
REPLAY_PATH = EVAL / "results" / "streamlines_characterization.json"
THRESHOLDS = ROOT / "glyphforge" / "gate" / "thresholds.json"
SEMANTIC_IDS = ["astronaut_collins", "frederick_douglass"]
SEED = 7
REPLAY_SKIP_KEYS = {"id", "tags", "render_seconds", "mask_source", "mask_warnings", "mask_warnings_rendered"}


def _manifest() -> list[dict]:
    return json.loads((EVAL / "manifest.json").read_text(encoding="utf-8"))["images"]


def _words() -> str:
    return (EVAL / "words.txt").read_text(encoding="utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_streamline(entry: dict, out_dir: Path, wash: float | None = None):
    from glyphforge.pipeline import RenderOptions, render_portrait

    opts = RenderOptions(seed=SEED) if wash is None else RenderOptions(seed=SEED, wash=wash)
    return render_portrait(EVAL / entry["file"], _words(), out_dir, opts)


def render_semantic(entry: dict, out_dir: Path) -> dict:
    from glyphforge.baselines.lanes.config import CanvasConfig, PipelineConfig
    from glyphforge.baselines.lanes.pipeline import run_pipeline
    from glyphforge.baselines.lanes.profiles import profile_from_prompt

    config = PipelineConfig(canvas=CanvasConfig(long_edge=1400), output_dir=out_dir, seed=SEED)
    return run_pipeline(EVAL / entry["file"], profile_from_prompt(_words()), out_dir, config=config)


def _holdout() -> list[dict]:
    return json.loads((HOLDOUT / "manifest.json").read_text(encoding="utf-8"))["images"]


def render_naive(entry: dict, out_dir: Path):
    from glyphforge.baselines.halftone import render_halftone

    return render_halftone(HOLDOUT / entry["file"], _words(), out_dir)


def collect_replay() -> dict:
    """Score the current engine's render of every public image, as the replay test will."""
    from glyphforge.gate.metrics import evaluate_svg

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for entry in _manifest():
            out = Path(tmp) / entry["id"]
            result = render_streamline(entry, out)
            rows.append(
                {
                    "id": entry["id"],
                    **evaluate_svg(EVAL / entry["file"], result.svg_path, subject_mask=out / "mask.png"),
                }
            )
    return {
        "note": "Characterization record; re-recorded by tests/characterization/test_golden.py --record",
        "per_image": rows,
    }


def _resvg_version() -> str:
    from importlib.metadata import version

    return version("resvg-py")


def collect_golden() -> dict:
    """Render everything once per engine (twice for the streamline check) and collect hashes."""
    golden: dict = {
        "env": {"resvg_py": _resvg_version(), "seed": SEED},
        "streamline": {},
        "semantic": {},
        "halftone": {},
        "thresholds_sha256": _sha(THRESHOLDS),
    }
    by_id = {e["id"]: e for e in _manifest()}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for entry in _manifest():
            first = render_streamline(entry, tmp / "a" / entry["id"])
            second = render_streamline(entry, tmp / "b" / entry["id"])
            svg_a, svg_b = _sha(first.svg_path), _sha(second.svg_path)
            png_a, png_b = _sha(first.png_path), _sha(second.png_path)
            if (svg_a, png_a) != (svg_b, png_b):
                raise SystemExit(f"NON-DETERMINISTIC render for {entry['id']}; not recording")
            golden["streamline"][entry["id"]] = {"svg_sha256": svg_a, "png_sha256": png_a}
        for entry in _holdout():
            golden["halftone"][entry["id"]] = _sha(render_naive(entry, tmp / "half" / entry["id"]).svg_path)
        for sid in SEMANTIC_IDS:
            metrics = render_semantic(by_id[sid], tmp / "sem" / sid)
            golden["semantic"][sid] = {
                "svg_sha256": _sha(tmp / "sem" / sid / "current_best.svg"),
                "rasterizer": metrics["rasterizer"],
            }
    return golden


STREAM_IDS = [e["id"] for e in _manifest()]


@pytest.fixture(scope="module")
def golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


@pytest.mark.cpu_exact
@pytest.mark.parametrize("image_id", STREAM_IDS)
def test_streamline_render_matches_golden(golden, image_id, tmp_path):
    entry = next(e for e in _manifest() if e["id"] == image_id)
    result = render_streamline(entry, tmp_path)
    want = golden["streamline"][image_id]
    assert _sha(result.svg_path) == want["svg_sha256"], "SVG bytes changed"
    assert _sha(result.png_path) == want["png_sha256"], "PNG bytes changed (renderer or raster path)"


def test_streamline_render_is_deterministic_in_process(tmp_path):
    entry = _manifest()[0]
    a = render_streamline(entry, tmp_path / "a")
    b = render_streamline(entry, tmp_path / "b")
    assert _sha(a.svg_path) == _sha(b.svg_path)
    assert _sha(a.png_path) == _sha(b.png_path)


@pytest.mark.parametrize("sid", SEMANTIC_IDS)
def test_semantic_baseline_matches_golden(golden, sid, tmp_path):
    entry = next(e for e in _manifest() if e["id"] == sid)
    metrics = render_semantic(entry, tmp_path)
    want = golden["semantic"][sid]
    assert metrics["rasterizer"] == want["rasterizer"], "rasterizer changed: environment or code path differs"
    assert _sha(tmp_path / "current_best.svg") == want["svg_sha256"], "baseline SVG bytes changed"


def test_metric_replay_record_covers_every_public_image():
    """The record also keeps its rows of photos that were removed later; those are not replayed."""
    recorded = {r["id"] for r in json.loads(REPLAY_PATH.read_text(encoding="utf-8"))["per_image"]}
    removed = {e["id"] for e in json.loads((EVAL / "manifest.json").read_text(encoding="utf-8"))["removed_images"]}
    assert set(STREAM_IDS) <= recorded <= set(STREAM_IDS) | removed


@pytest.mark.cpu_exact
@pytest.mark.parametrize("image_id", STREAM_IDS)
def test_metric_replay_matches_committed_results(image_id, tmp_path):
    """Recompute the committed metrics for a public image and compare them with the stored record."""
    from glyphforge.gate.metrics import evaluate_svg

    committed = json.loads(REPLAY_PATH.read_text(encoding="utf-8"))
    rows = {r["id"]: r for r in committed["per_image"]}
    mismatches: list[str] = []
    entry = next(e for e in _manifest() if e["id"] == image_id)
    out = tmp_path / entry["id"]
    result = render_streamline(entry, out)
    metrics = evaluate_svg(EVAL / entry["file"], result.svg_path, subject_mask=out / "mask.png")
    row = rows[entry["id"]]
    for key, stored in row.items():
        if key in REPLAY_SKIP_KEYS:
            continue
        if key not in metrics:
            mismatches.append(f"{entry['id']}.{key}: missing from replay")
            continue
        got = metrics[key]
        if isinstance(stored, float) or isinstance(got, float):
            # face-recognition scores drift by ~2e-4 between runs of the same code; allow 1e-3 there only
            tol = 1e-3 if key.startswith("sface") else 1e-9
            if stored is None or got is None or abs(float(got) - float(stored)) > tol:
                mismatches.append(f"{entry['id']}.{key}: stored {stored!r} != replay {got!r}")
        elif got != stored:
            mismatches.append(f"{entry['id']}.{key}: stored {stored!r} != replay {got!r}")
    assert not mismatches, "\n".join(mismatches[:40])


@pytest.mark.parametrize("image_id", [e["id"] for e in _holdout()])
def test_halftone_matches_golden(golden, image_id, tmp_path):
    entry = next(e for e in _holdout() if e["id"] == image_id)
    svg = render_naive(entry, tmp_path).svg_path
    assert _sha(svg) == golden["halftone"][image_id], "halftone SVG changed (code, photo or words.txt)"


def test_thresholds_file_hash_matches_golden(golden):
    assert _sha(THRESHOLDS) == golden["thresholds_sha256"], "thresholds.json was edited after it was frozen"


if __name__ == "__main__":
    if "--record" not in sys.argv and "--record-replay" not in sys.argv:
        raise SystemExit("usage: python tests/characterization/test_golden.py --record | --record-replay")
    REPLAY_PATH.write_text(json.dumps(collect_replay(), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {REPLAY_PATH.relative_to(ROOT)}")
    if "--record-replay" in sys.argv:
        raise SystemExit(0)
    data = collect_golden()
    GOLDEN_PATH.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"wrote {GOLDEN_PATH.relative_to(ROOT)}: {len(data['streamline'])} streamline, {len(data['semantic'])} semantic"
    )
