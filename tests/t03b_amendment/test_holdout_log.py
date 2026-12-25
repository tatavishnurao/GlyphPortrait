"""Every holdout run leaves a line in the run log."""

from scripts.evaluate import log_holdout_run


def test_only_holdout_runs_are_logged_and_lines_accumulate(tmp_path):
    log = tmp_path / "RUNLOG.txt"
    log_holdout_run("public", ["--set", "public"], log)
    assert not log.exists()
    log_holdout_run("holdout", ["--set", "holdout", "--tag", "a"], log)
    log_holdout_run("holdout", ["--set", "holdout", "--tag", "b"], log)
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines[0].endswith("evaluate.py --set holdout --tag a")
    assert lines[1].endswith("evaluate.py --set holdout --tag b")
