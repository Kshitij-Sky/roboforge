"""`rf resume`: rebuilds the launch from the parent's frozen manifest and passes the checkpoint.

No training: subprocess.Popen is replaced, so only the command and the manifest are checked.
"""

import json

import pytest

from roboforge import cli
from roboforge import runs as R


@pytest.fixture
def parent(tmp_path, monkeypatch):
    logs = tmp_path / "logs" / "rsl_rl"
    d = logs / "b2w_stairs" / "20261203-183721"
    d.mkdir(parents=True)
    for it in (0, 100, 4900, 4999):
        (d / f"model_{it}.pt").write_bytes(b"")
    manifest = {
        "run_id": d.name, "experiment": "b2w_stairs", "task": "RoboForge-Velocity-Stairs-B2W-v0",
        "physics": "newton_mjwarp", "num_envs": 4096, "max_iterations": 5000, "seed": 42,
        "overrides": ["env.rewards.upward.weight=0.5"],
        "ordering_overrides": ["env.scene.robot.joint_ordering=x", "env.scene.robot.body_ordering=x"],
        "experiment_yaml": "task: RoboForge-Velocity-Stairs-B2W-v0\n", "code": {},
    }
    (d / R.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(R, "LOGS", logs)
    monkeypatch.setattr(cli.shutil, "which", lambda _name: "isaaclab")
    launched = []

    class FakePopen:
        def __init__(self, cmd, **kw):
            launched.append((cmd, kw))
            self.pid = 4242

    # Popen is replaced module-wide, so keep git (subprocess.run) out of the way too
    monkeypatch.setattr(R, "code_state", lambda: {"commit": "test", "_diff": ""})
    monkeypatch.setattr(R, "relevant_diff_sha1", lambda _task: None)
    monkeypatch.setattr(R, "code_drift", lambda _run: [])
    monkeypatch.setattr(cli.subprocess, "Popen", FakePopen)
    return d, launched


def _new_manifest(parent_dir):
    runs = [p for p in parent_dir.parent.iterdir() if p != parent_dir]
    assert len(runs) == 1
    return json.loads((runs[0] / R.MANIFEST).read_text(encoding="utf-8"))


def test_resume_latest(parent):
    d, launched = parent
    assert cli.main(["resume", "b2w_stairs/20261203-183721", "--iterations", "3000", "--detach"]) == 0
    cmd, kw = launched[0]
    assert cmd[cmd.index("--checkpoint") + 1] == str(d / "model_4999.pt")
    assert cmd[cmd.index("--max_iterations") + 1] == "3000"  # Isaac Lab counts iterations added
    assert cmd[cmd.index("--num_envs") + 1] == "4096"
    assert "env.rewards.upward.weight=0.5" in cmd and "physics=newton_mjwarp" in cmd
    assert kw["creationflags"] & 0x08000000  # hidden console: no window to close by accident
    m = _new_manifest(d)
    assert m["max_iterations"] == 4999 + 3000 and m["iterations_added"] == 3000
    assert m["resumed_from"] == {"run": "b2w_stairs/20261203-183721", "checkpoint": "model_4999.pt",
                                 "iteration": 4999}
    assert m["experiment"] == "b2w_stairs" and m["pid"] == 4242


def test_resume_named_checkpoint_default_budget(parent):
    d, launched = parent
    assert cli.main(["resume", str(d), "--checkpoint", "4900", "--detach"]) == 0
    cmd, _ = launched[0]
    assert cmd[cmd.index("--checkpoint") + 1] == str(d / "model_4900.pt")
    assert cmd[cmd.index("--max_iterations") + 1] == "5000"  # parent's budget again
    assert _new_manifest(d)["max_iterations"] == 4900 + 5000


def test_resume_missing_checkpoint(parent):
    d, _ = parent
    with pytest.raises(FileNotFoundError, match="model_1234"):
        cli.main(["resume", str(d), "--checkpoint", "1234", "--detach"])
