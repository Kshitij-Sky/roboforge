"""rf play's per-motor torque record (Sky 2026-12-08): limits from the actuator cfg, ratings from the package,
running mean / RMS / peak / clip share. Pure torch except the package lookup."""

from types import SimpleNamespace as NS

import pytest
import torch

from roboforge import torque_record as T


def test_limit_is_the_smallest_finite_cap():
    v1_hip = NS(saturation_effort=240.46, actuator_effort_limit=120.0, joint_effort_limit=1e9, effort_limit=None)
    b2w_wheel = NS(saturation_effort=None, actuator_effort_limit=None, joint_effort_limit=20.0)
    assert T.cfg_limit(v1_hip) == 120.0  # the DC torque-speed saturation sits above the cap
    assert T.cfg_limit(b2w_wheel) == 20.0
    assert T.cfg_limit(NS(joint_effort_limit=1e9)) is None
    acts = {"hip": NS(joint_names_expr=[".*_hip_joint"], actuator_effort_limit=120.0),
            "wheel": NS(joint_names_expr=[".*_wheel_joint"], actuator_effort_limit=36.0)}
    assert T.joint_limits(acts, ["FL_hip_joint", "FL_wheel_joint", "FL_calf_joint"]) == [120.0, 36.0, None]


def test_stats_mean_rms_peak_and_clip():
    rec = T.TorqueRecord(["a_joint", "b_joint"], [100.0, None], [(40.0, "motor x"), (None, "")])
    assert rec.cont[1] == (None, f"[EST] {T.CONT_FRACTION:.0%} of limit")  # no limit: no estimate either
    for tau in ([30.0, 0.0], [-40.0, 0.0]):
        applied = torch.tensor([tau])
        rec.update(applied, applied + torch.tensor([[2.0, 0.1]]), 0.02)  # a clipped, b within CLIP_NM
    r = {row["joint"]: row for row in rec.rows()}["a_joint"]
    assert (r["now_nm"], r["mean_nm"], r["peak_nm"]) == pytest.approx((40.0, 35.0, 40.0))
    assert r["rms_nm"] == pytest.approx((0.5 * (30**2 + 40**2)) ** 0.5)
    assert r["asked_peak_nm"] == pytest.approx(38.0)  # -40 asked as -38
    assert r["clip_pct"] == pytest.approx(100.0) and rec.rows()[1]["clip_pct"] == 0.0
    assert r["peak_pct_of_limit"] == pytest.approx(40.0)
    assert r["rms_pct_of_cont"] == pytest.approx(100 * r["rms_nm"] / 40)
    assert rec.seconds == pytest.approx(0.04) and len(rec.lines()) == 4
    rec.reset()
    assert rec.n == 0 and rec.rows()[0]["peak_nm"] == 0.0


def test_estimated_continuous_without_a_rating():
    rec = T.TorqueRecord(["a_joint"], [200.0])
    assert rec.cont[0] == (pytest.approx(T.CONT_FRACTION * 200.0), f"[EST] {T.CONT_FRACTION:.0%} of limit")


def test_package_lookup_reads_the_profile():
    from roboforge.model import build
    from roboforge.model.spec import ROBOTS_DIR

    build.build("v1_wheeled_quad")
    assert T.package_of(ROBOTS_DIR / "v1_wheeled_quad" / "build" / "v1_wheeled_quad.urdf") == "v1_wheeled_quad"
    assert T.package_of(ROBOTS_DIR / "v1_wheeled_quad" / "robot.yaml") is None
    assert T.package_of(None) is None
    cont = T.package_continuous("v1_wheeled_quad", ["FL_hip_joint", "FL_calf_joint", "FL_wheel_joint", "x"])
    assert [c for c, _ in cont] == [60.0, 60.0, 11.0, None]  # hip RS04 x 1.5 (Sky 2026-12-08), knee QDD, wheel RS06
