"""`rf check`: package readiness for Isaac Lab (P1.2 gate: v1 and a vendor URDF report correctly)."""

import pytest

from roboforge.model import check, urdf

LEGS = ("FL", "FR", "RL", "RR")


def test_v1_parametric_ready_once_built():
    from roboforge.model import build

    build.build("v1_wheeled_quad")
    rep = check.check("v1_wheeled_quad")
    assert rep.package.kind == "parametric" and rep.fidelity == "M0"
    assert rep.of(check.BLOCKER) == [], rep.render()
    assert {"armature_estimated", "gains_estimated", "no_latency", "no_sensors"} <= rep.codes(check.TRAINING)
    assert rep.ready


def test_v1_unbuilt_reports_no_urdf(tmp_path):
    src = check.load_package("v1_wheeled_quad").sidecar
    (tmp_path / "robot.yaml").write_bytes(src.read_bytes())  # same spec, no build/ folder
    rep = check.check(tmp_path)
    assert rep.codes(check.BLOCKER) == {"no_urdf"}


def test_b2w_vendor_urdf_is_ready_with_known_gaps():
    rep = check.check("unitree_b2w")
    assert rep.package.kind == "urdf" and rep.fidelity == "vendor"
    assert rep.of(check.BLOCKER) == [], rep.render()
    # robot_lab's B2-W gaps, as found by hand in P1.1 (robots/TRACKER.md)
    assert {"no_armature", "no_friction", "wheel_convex_hull", "preset_actuator", "no_latency"} <= rep.codes(check.TRAINING)
    assert rep.facts["base link"] == "base_link"
    assert rep.facts["total mass"].startswith("82.420")
    assert rep.ready


# --- a small synthetic package, broken on purpose -------------------------------------------------

INERTIAL = '<inertial><mass value="{m}"/><inertia ixx="{i}" ixy="0" ixz="0" iyy="{i}" iyz="0" izz="{i}"/></inertial>'


def _urdf(extra_links="", extra_joints="", wheel_mesh="wheel.stl", calf_inertial=True, bad_hip=False):
    links = [f'<link name="base">{INERTIAL.format(m=10, i=0.1)}<collision><geometry><box size="0.5 0.3 0.1"/></geometry></collision></link>']
    joints = []
    for leg in LEGS:
        for part, parent in (("hip", "base"), ("thigh", f"{leg}_hip"), ("calf", f"{leg}_thigh"), ("wheel", f"{leg}_calf")):
            inert = INERTIAL.format(m=1, i=0.01)
            if part == "calf" and not calf_inertial:
                inert = ""
            if part == "hip" and bad_hip:  # principal moments 1, 0.01, 0.01: violates a + b >= c
                inert = '<inertial><mass value="1"/><inertia ixx="1" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>'
            geo = f'<collision><geometry><mesh filename="{wheel_mesh}"/></geometry></collision>' if part == "wheel" else ""
            links.append(f'<link name="{leg}_{part}">{inert}{geo}</link>')
            jtype = "continuous" if part == "wheel" else "revolute"
            lim = '<limit effort="10" velocity="10"/>' if part == "wheel" else '<limit lower="-1" upper="1" effort="10" velocity="10"/>'
            joints.append(f'<joint name="{leg}_{part}_joint" type="{jtype}"><parent link="{parent}"/>'
                          f'<child link="{leg}_{part}"/><axis xyz="0 1 0"/>{lim}</joint>')
    return f'<robot name="t">{"".join(links)}{extra_links}{"".join(joints)}{extra_joints}</robot>'


SIDECAR = """meta: {{name: t, source_kind: solidworks}}
source: {{urdf: source/t.urdf}}
joints: {{hip: ".*_hip_joint", thigh: ".*_thigh_joint", calf: "{calf_rx}", wheel: ".*_wheel_joint"}}
actuators:
  hip: {{preset: unitree_b2_hip}}
  thigh: {{preset: unitree_b2_thigh}}
  calf: {{preset: {calf_preset}}}
  wheel: {{preset: unitree_b2w_wheel}}
{init}
imu_link: base
latency_ms: 5.0   # [EST]
sensors: {{imu: {{}}}}
"""
GOOD_INIT = 'init_state:\n  pos: [0.0, 0.0, 0.5]  # [EST]\n  joint_pos: {".*_thigh_joint": 0.5}  # [EST]'


def _package(tmp_path, urdf_text, calf_rx=".*_calf_joint", calf_preset="unitree_b2_calf", init=GOOD_INIT, mesh=True):
    (tmp_path / "source").mkdir()
    (tmp_path / "source" / "t.urdf").write_text(urdf_text, encoding="utf-8")
    if mesh:
        (tmp_path / "source" / "wheel.stl").write_bytes(b"solid w\nendsolid w\n")
    (tmp_path / "robot.yaml").write_text(SIDECAR.format(calf_rx=calf_rx, calf_preset=calf_preset, init=init),
                                         encoding="utf-8")
    return check.check(tmp_path)


def test_synthetic_good_package(tmp_path):
    rep = _package(tmp_path, _urdf())
    assert rep.of(check.BLOCKER) == [], rep.render()
    assert rep.fidelity == "M1"
    assert "wheel_convex_hull" in rep.codes(check.TRAINING)
    assert "init_default_zero" in rep.codes(check.TRAINING)  # only thighs given a start angle


@pytest.mark.parametrize("kwargs, code", [
    (dict(urdf_text=_urdf(), mesh=False), "mesh_missing"),
    (dict(urdf_text=_urdf(calf_inertial=False)), "no_inertial"),
    (dict(urdf_text=_urdf(bad_hip=True)), "bad_inertia"),
    (dict(urdf_text=_urdf(extra_joints='<joint name="loop" type="fixed"><parent link="base"/><child link="FL_calf"/></joint>')),
     "closed_loop"),
    (dict(urdf_text=_urdf(), calf_rx="FL_calf_joint"), "role_match"),
    (dict(urdf_text=_urdf(), calf_preset="no_such_preset"), "actuator_unknown"),
    (dict(urdf_text=_urdf(), init='init_state:\n  joint_pos: {".*_thigh_joint": 0.5}  # [EST]'), "no_start_pose"),
    (dict(urdf_text=_urdf(), init='init_state:\n  pos: [0.0, 0.0, 0.5]  # [EST]\n  joint_pos: {".*_thigh_joint": 2.0}  # [EST]'),
     "init_out_of_range"),
    (dict(urdf_text=_urdf(), init='init_state:\n  pos: [0.0, 0.0, 0.5]\n  joint_pos: {".*_thigh_joint": 0.5}  # [EST]'),
     "untagged_numbers"),
    (dict(urdf_text=_urdf(wheel_mesh="wheel.step")), "mesh_missing"),
])
def test_synthetic_blockers(tmp_path, kwargs, code):
    rep = _package(tmp_path, **kwargs)
    assert code in rep.codes(check.BLOCKER), rep.render()
    assert not rep.ready


def test_inertia_problem():
    ok = urdf.Inertial(1.0, (0, 0, 0), (0.01, 0, 0, 0.01, 0, 0.01))
    assert urdf.inertia_problem(ok) is None
    assert "mass" in urdf.inertia_problem(urdf.Inertial(0.0, (0, 0, 0), ok.inertia))
    assert "positive definite" in urdf.inertia_problem(urdf.Inertial(1.0, (0, 0, 0), (0.01, 0, 0, -0.01, 0, 0.01)))
