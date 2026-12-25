"""The 2026-12-25 freeze matches its hash and its results, and leaves the first freeze alone."""

import hashlib

from glyphforge.gate.freeze import GATE_DIR, load_freeze
from glyphforge.gate.refreeze import DATE, build, passes


def test_refreeze_matches_its_hash_and_results():
    assert build() == load_freeze(DATE)


def test_the_first_freeze_is_untouched():
    digest = hashlib.sha256((GATE_DIR / "freeze-2026-12-10.json").read_bytes()).hexdigest()
    assert digest == "785aaf8d1d280e958bf2d429e7c11f7e527ef61a45a1d86d57b751937129965a"


def test_the_holdout_is_not_part_of_it():
    frozen = load_freeze(DATE)
    assert frozen["holdout"].startswith("not run")
    assert "sets" not in frozen
    assert {part["verdict"]["metrics"]["target_edge"]["photos"] for part in frozen["comparisons"].values()} == {15}


def test_the_default_must_meet_both_rules():
    def compared(with_names, without_names):
        return {
            "with_names": {"verdict": {"passed": with_names}},
            "without_names": {"verdict": {"passed": without_names}},
        }

    assert passes(compared(True, False), {"passed": True})
    assert not passes(compared(False, True), {"passed": True})
    assert not passes(compared(True, True), {"passed": False})
