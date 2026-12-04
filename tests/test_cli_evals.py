"""`rf runs` / `rf compare` read a run's eval folder: sweep results only, any friction value."""

import json

import pytest

from roboforge import cli
from roboforge import runs as R


@pytest.fixture
def run_with_evals(tmp_path, monkeypatch):
    logs = tmp_path / "logs" / "rsl_rl"
    d = logs / "b2w_flat_default_physx" / "20261204-095014"
    (d / "eval").mkdir(parents=True)
    (d / "model_1999.pt").write_bytes(b"")
    (d / R.MANIFEST).write_text(json.dumps({
        "run_id": d.name, "experiment": "b2w_flat_default_physx", "task": "T", "physics": "ovphysx",
        "max_iterations": 2000, "overrides": [], "ordering_overrides": []}), encoding="utf-8")
    sweep = {"checkpoint": "model_1999.pt", "physics": "ovphysx", "axis": "yaw", "unit": "rad/s",
             "friction": "task randomisation", "rows": [{"cmd_mps": 1.0, "achieved_mps": 0.5}],
             "max_tracked_speed_mps": None, "real_rated_max_speed_mps": None}
    (d / "eval" / "model_1999_ovphysx_yaw.json").write_text(json.dumps(sweep), encoding="utf-8")
    pinned = dict(sweep, axis="forward", unit="m/s", friction=0.5, max_tracked_speed_mps=2.0)
    (d / "eval" / "model_1999_ovphysx_mu0.5.json").write_text(json.dumps(pinned), encoding="utf-8")
    turn = {"checkpoint": "model_1999.pt", "physics": "ovphysx", "friction": "task randomisation",
            "rows": [{"cmd": [0, 0, 1], "yaw_rate": 0.5}]}  # scripts/turn_probe.py report
    (d / "eval" / "model_1999_ovphysx_turn.json").write_text(json.dumps(turn), encoding="utf-8")
    monkeypatch.setattr(R, "LOGS", logs)
    return d


def test_evals_skip_turn_probe_reports(run_with_evals):
    run = R.find_run("b2w_flat_default_physx/20261204-095014")
    assert sorted(e.get("axis") for e in run.evals()) == ["forward", "yaw"]


def test_runs_and_compare_print_with_turn_reports_and_unpinned_friction(run_with_evals, capsys):
    assert cli.main(["runs"]) == 0
    assert cli.main(["compare", "b2w_flat_default_physx/20261204-095014"]) == 0
    out = capsys.readouterr().out
    assert "eval model_1999.pt yaw on ovphysx" in out  # task randomisation: no mu label
    assert "eval model_1999.pt forward mu 0.5 on ovphysx" in out and "1->0.50" in out
