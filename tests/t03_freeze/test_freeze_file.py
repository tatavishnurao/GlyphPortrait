"""A freeze is written once, and reading it checks the hash."""

import pytest

from glyphforge.gate.freeze import freeze_path, load_freeze, write_freeze
from scripts.evaluate import check_wash, results_name

FREEZE = {"date": "2000-01-01", "threshold": 0.5, "passed": False}


def test_round_trip(tmp_path):
    write_freeze(FREEZE, tmp_path)
    assert load_freeze("2000-01-01", tmp_path) == FREEZE


def test_a_tampered_value_is_rejected(tmp_path):
    write_freeze(FREEZE, tmp_path)
    path = freeze_path("2000-01-01", tmp_path)
    path.write_text(path.read_text().replace("0.5", "0.4"))
    with pytest.raises(ValueError, match="hash"):
        load_freeze("2000-01-01", tmp_path)


@pytest.mark.parametrize("suffix", [".json", ".sha256"])
def test_a_missing_file_is_an_error(tmp_path, suffix):
    write_freeze(FREEZE, tmp_path)
    freeze_path("2000-01-01", tmp_path).with_suffix(suffix).unlink()
    with pytest.raises(FileNotFoundError):
        load_freeze("2000-01-01", tmp_path)


def test_a_freeze_is_not_overwritten(tmp_path):
    write_freeze(FREEZE, tmp_path)
    with pytest.raises(FileExistsError):
        write_freeze({**FREEZE, "passed": True}, tmp_path)


def test_wash_is_engine_only_and_labelled():
    check_wash("streamlines", 0.3)
    check_wash("masked-halftone", 0.0)
    for engine in ("halftone", "masked-halftone", "lanes"):
        with pytest.raises(SystemExit):
            check_wash(engine, 0.3)
    assert results_name("streamlines", "t", 0.3) == "streamlines_t.source-derived.json"
    assert results_name("streamlines", "t", 0.0) == "streamlines_t.json"
