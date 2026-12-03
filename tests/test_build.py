"""`rf build` (P1.3): the v1 URDF is the same robot as its MJCF; urdf packages get absolute meshes
and collision overrides; task names come from the built URDF.

MuJoCo would fuse the URDF's fixed root ``base`` into its world body (dropping its mass from the
model), so the test loads the URDF with ``fusestatic="false"``: ``base`` stays a body, welded to world.
"""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from roboforge.model import build, package, urdf


@pytest.fixture(scope="module")
def v1_models():
    import mujoco

    paths = build.build("v1_wheeled_quad")
    u = next(p for p in paths if p.suffix == ".urdf")
    x = next(p for p in paths if p.name == "model.xml")
    root = ET.parse(u).getroot()
    ET.SubElement(ET.SubElement(root, "mujoco"), "compiler", fusestatic="false")
    mu = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return mu, mujoco.MjModel.from_xml_path(str(x)), mujoco


def test_v1_urdf_matches_mjcf_body_by_body(v1_models):
    mu, mx, mujoco = v1_models
    names = lambda m, kind, n: [mujoco.mj_id2name(m, kind, i) for i in range(n)]  # noqa: E731
    bodies = [b for b in names(mx, mujoco.mjtObj.mjOBJ_BODY, mx.nbody) if b != "world"]
    assert sorted(bodies) == sorted(b for b in names(mu, mujoco.mjtObj.mjOBJ_BODY, mu.nbody) if b != "world")
    for b in bodies:
        iu, ix = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for m in (mu, mx))
        assert mu.body_mass[iu] == pytest.approx(mx.body_mass[ix], rel=1e-5), b
        assert np.allclose(mu.body_ipos[iu], mx.body_ipos[ix], atol=1e-6), b
        assert np.allclose(np.sort(mu.body_inertia[iu]), np.sort(mx.body_inertia[ix]), rtol=1e-4), b
        if b != "base":  # base: free body at spawn height in the MJCF, the fixed root in the URDF
            assert np.allclose(mu.body_pos[iu], mx.body_pos[ix], atol=1e-6), b
    for j in names(mx, mujoco.mjtObj.mjOBJ_JOINT, mx.njnt):
        if j == "root":
            continue
        iu, ix = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for m in (mu, mx))
        assert iu >= 0, j
        assert np.allclose(mu.jnt_axis[iu], mx.jnt_axis[ix]), j
        if mx.jnt_limited[ix]:
            assert np.allclose(mu.jnt_range[iu], mx.jnt_range[ix], atol=1e-4), j
    assert mu.body_mass.sum() == pytest.approx(mx.body_mass.sum(), rel=1e-6)


def test_v1_names_for_tasks():
    build.build("v1_wheeled_quad")
    n = build.robot_names("v1_wheeled_quad")
    assert n.base_link == "base"
    assert n.leg_joints[:3] == ["FR_hip_joint", "FR_thigh_joint", "FR_calf_joint"]  # robot_lab order
    assert n.wheel_joints == ["FR_wheel_joint", "FL_wheel_joint", "RR_wheel_joint", "RL_wheel_joint"]
    assert n.wheel_link_regex == ".*_wheel"


def test_b2w_built_urdf_is_source_with_absolute_meshes():
    pkg = package.load_package("unitree_b2w")
    out = build.build(pkg)[0]
    src, got = urdf.load(pkg.urdf_path), urdf.load(out)
    assert set(src.links) == set(got.links) and set(src.joints) == set(got.joints)
    for name, lk in src.links.items():
        assert lk.inertial == got.links[name].inertial
        for g in got.links[name].visuals + got.links[name].collisions:
            if g.kind == "mesh":
                assert g.path.is_absolute() and g.path.exists()
    for name, j in src.joints.items():
        assert j == got.joints[name]
    n = build.robot_names(pkg)
    assert (n.base_link, n.wheel_link_regex) == ("base_link", ".*_foot")  # robot_lab's B2-W names


def test_collision_override_replaces_wheel_mesh_with_cylinder(tmp_path):
    src = package.load_package("unitree_b2w")
    text = src.sidecar.read_text(encoding="utf-8").replace(
        "collision: {}", "collision: {wheel: {shape: cylinder, radius: 0.10, width: 0.05}}  # [EST]")
    text = text.replace("urdf: robot_lab:", f"urdf: {package.ROBOT_LAB_DATA.as_posix()}/")
    (tmp_path / "robot.yaml").write_text(text, encoding="utf-8")
    pkg = package.load_package(tmp_path)
    out = build.build(pkg)[0]
    root = ET.parse(out).getroot()
    for leg in ("FL", "FR", "RL", "RR"):
        link = next(lk for lk in root.findall("link") if lk.get("name") == f"{leg}_foot")
        cols = link.findall("collision")
        assert len(cols) == 1
        cyl = cols[0].find("geometry/cylinder")
        assert (cyl.get("radius"), cyl.get("length")) == ("0.1", "0.05")
        assert cols[0].find("origin").get("rpy").startswith("1.5708")  # cylinder axis along the wheel axle (Y)
    from roboforge.model import check

    assert "wheel_convex_hull" not in check.check(tmp_path).codes()
