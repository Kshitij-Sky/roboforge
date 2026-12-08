# ruff: noqa: E501  (URDF fixture lines)
"""`rf inspect` numbers (P1.4), without Isaac Lab: ratings, stand-load verdicts, the spawned-mass
check, and the motor picker's what-if and temporary package."""

import math
import textwrap

import pytest

from roboforge import inspection as I
from roboforge.model import motors, spec
from roboforge.model import urdf as U
from roboforge.model.package import load_package


@pytest.fixture(scope="module")
def v1():
    from roboforge.model import build

    pkg = load_package("v1_wheeled_quad")
    build.build(pkg)
    return pkg


def test_ratings_come_from_the_catalog(v1):
    cat = motors.load_catalog()
    r = I.ratings(v1)
    acts = spec.load(v1.sidecar).actuators  # hip: RS04 x 1.5 since Sky 2026-12-08 (180 N.m)
    for role, m in {"hip": "robstride_04", "calf": "qdd_s100_300", "wheel": "robstride_06"}.items():
        n = acts[role].transmission
        assert (r[role].peak, r[role].cont) == (cat.motors[m].tau_peak * n, cat.motors[m].tau_cont * n)
    assert (r["hip"].peak, r["hip"].cont) == (180.0, 60.0)
    b2w = I.ratings(load_package("unitree_b2w"))
    assert b2w["calf"].peak == 320.0 and b2w["calf"].cont is None  # robot_lab has no continuous rating


def test_stand_load_verdicts():
    rt = I.Rating(peak=100.0, cont=40.0, source="x")
    v = lambda tau, r=rt: I.JointLoad("j", "calf", tau, 0.0, r).verdict  # noqa: E731
    assert v(20.0) == "ok"
    assert v(-35.0) == "close to continuous"  # 87.5% > NEAR_CONT; sign does not matter
    assert v(50.0).startswith("OVER CONTINUOUS")
    assert v(150.0) == "OVER PEAK"
    assert v(10.0, I.Rating(peak=100.0, cont=None, source="preset")).startswith("not rated")
    ld = I.JointLoad("j", "calf", -30.0, 0.1, rt)
    assert ld.of_cont == pytest.approx(0.75) and ld.of_peak == pytest.approx(0.30)


def test_stand_loads_map_joints_to_roles(v1):
    joints = ["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FL_wheel_joint", "RR_calf_joint"]
    loads = I.stand_loads(joints, [1.0, 5.0, 20.0, 0.0, -26.0], [0.0] * 5, v1)
    assert [ld.role for ld in loads] == ["hip", "thigh", "calf", "wheel", "calf"]
    assert I.worst_per_role(loads)["calf"].joint == "RR_calf_joint"
    assert len(I.load_table(loads)) == 6


def _fake_urdf(tmp_path):
    p = tmp_path / "r.urdf"
    p.write_text(textwrap.dedent("""\
        <robot name="r">
          <link name="base"><inertial><mass value="10"/><inertia ixx="1" iyy="2" izz="2.5" ixy="0" ixz="0" iyz="0"/></inertial></link>
          <link name="imu"><inertial><mass value="0.5"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial></link>
          <link name="leg"><inertial><mass value="2"/><inertia ixx="0.1" iyy="0.2" izz="0.15" ixy="0" ixz="0" iyz="0"/></inertial></link>
          <joint name="imu_fix" type="fixed"><parent link="base"/><child link="imu"/></joint>
          <joint name="leg_j" type="revolute"><parent link="base"/><child link="leg"/><axis xyz="0 1 0"/>
            <limit lower="-1" upper="1" effort="10" velocity="10"/></joint>
        </robot>"""), encoding="utf-8")
    return U.load(p)


def test_body_mass_check_merges_fixed_links(tmp_path):
    u = _fake_urdf(tmp_path)
    # converter merged imu into base: base must carry 10.5 kg; its inertia is not compared
    ok = I.body_mass_check(u, ["base", "leg"], [10.5, 2.0], [[0.0] * 9, [0.1, 0, 0, 0, 0.2, 0, 0, 0, 0.15]])
    assert [c.ok for c in ok] == [True, True]
    assert ok[0].merged == ("imu",) and ok[0].inertia_ok is None and ok[1].inertia_ok is True
    bad = I.body_mass_check(u, ["base", "leg"], [10.0, 2.0], [[0.0] * 9, [0.1, 0, 0, 0, 0.25, 0, 0, 0, 0.15]])
    assert [c.ok for c in bad] == [False, False]
    assert "MISMATCH: base, leg" in I.mass_summary(bad)
    # a converter that keeps fixed links as bodies (Isaac Lab 3.0 does): nothing merged
    kept = I.body_mass_check(u, ["base", "imu", "leg"], [10.0, 0.5, 2.0])
    assert all(c.ok and not c.merged for c in kept)


def test_b2w_urdf_masses_check_against_themselves():
    pkg = load_package("unitree_b2w")
    from roboforge.model import build

    build.build(pkg)
    u = I.built_model(pkg)
    names = list(u.links)
    m = [u.links[n].inertial.mass if u.links[n].inertial else 0.0 for n in names]
    import numpy as np

    rng = np.random.default_rng(0)  # what an engine might give a massless link: any small inertia
    inertia = [[1e-6 * rng.random() for _ in range(3)] if mi <= I.MASSLESS_KG else _principal_of(u, n)
               for n, mi in zip(names, m)]
    checks = I.body_mass_check(u, names, m, inertia)
    assert all(c.ok for c in checks), [c.body for c in checks if not c.ok]
    assert sum(c.massless and c.inertia_ok is None for c in checks) == 7  # placeholders: not compared
    assert sum(c.got for c in checks) == pytest.approx(82.420, abs=1e-3)  # [URDF] as rf check reports


def _principal_of(u, name):
    return I._principal(u.links[name].inertial.inertia)


def test_what_if_says_whether_mass_follows(v1):
    cat = motors.load_catalog()
    w = I.what_if(v1, "calf", "robstride_04", -26.0)
    assert (w.rating.peak, w.rating.cont) == (120.0, 40.0) and w.stand_tau == 26.0
    assert w.mass_delta == pytest.approx(cat.motors["robstride_04"].mass - cat.motors["qdd_s100_300"].mass)
    assert not w.mass_applied and any("NOT applied" in ln for ln in w.lines())
    assert I.what_if(v1, "wheel", "robstride_04", 1.0).mass_applied  # wheel motor mass is in the model
    assert "motor: robstride_04" in w.yaml_line and "stiffness: 160.0" in w.yaml_line


def test_override_package_swaps_one_line_and_leaves_robot_yaml_alone(v1):
    before = v1.sidecar.read_bytes()
    out = I.override_package(v1, {"calf": "robstride_04", "hip": "robstride_04"})  # hip unchanged
    assert v1.sidecar.read_bytes() == before
    a, b = before.decode().splitlines(), out.sidecar.read_text(encoding="utf-8").splitlines()
    changed = [(x, y) for x, y in zip(a, b) if x != y]
    assert len(a) == len(b) and len(changed) == 1
    assert changed[0][1].lstrip().startswith("calf: {motor: robstride_04") and "[CFG]" in changed[0][1]
    s = spec.load(out.sidecar)
    assert s.actuators["calf"].motor.name == "robstride_04" and s.mass == spec.load(v1.sidecar).mass
    calf = I.built_model(out).joints["FL_calf_joint"]
    assert calf.effort == pytest.approx(120.0)
    assert I.ratings(out)["calf"].cont == 40.0


def test_override_urdf_package_preset_to_motor_keeps_gains():
    pkg = load_package("unitree_b2w")
    out = I.override_package(pkg, {"calf": "robstride_04"})
    cfg = I.actuator_cfgs(out)["calf"]
    assert cfg["motor"] == "robstride_04" and "preset" not in cfg
    assert cfg["gains"]["stiffness"] > 0  # carried over from robot_lab's preset
    assert I.ratings(out)["calf"].peak == 120.0


def test_parse_motor_args():
    assert I.parse_motor_args(["calf=robstride_04"]) == {"calf": "robstride_04"}
    for bad in (["knee=robstride_04"], ["calf"]):
        with pytest.raises(ValueError, match="role=name"):
            I.parse_motor_args(bad)
    assert math.isclose(I.NEAR_CONT, 0.8)


def test_rf_inspect_relaunches_with_picked_motors(monkeypatch, v1):
    """The motor picker exits with RESPAWN after writing respawn.json; `rf inspect` relaunches."""
    from roboforge import cli
    from roboforge.inspector import RESPAWN

    calls = []
    req = I.whatif_dir(v1) / "respawn.json"

    def fake_call(cmd, **_kw):
        calls.append(cmd[cmd.index("roboforge.inspector") + 1:])
        if len(calls) == 1:  # first window: the user picks a calf motor and presses Respawn
            req.write_text('{"motor": {"calf": "robstride_04"}}', encoding="utf-8")
            return RESPAWN
        return 0

    monkeypatch.setattr(cli.subprocess, "call", fake_call)
    assert cli.main(["inspect", "v1_wheeled_quad"]) == 0
    assert calls == [["v1_wheeled_quad", "--physics", "newton_mjwarp"],
                     ["v1_wheeled_quad", "--physics", "newton_mjwarp", "--motor", "calf=robstride_04"]]
    assert not req.exists()  # cleared before every launch, so a stale request never respawns
