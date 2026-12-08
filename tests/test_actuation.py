"""Motor catalog and the joint-actuator -> Isaac Lab mapping.

The robot_lab equivalence tests import robot_lab's asset configs (Isaac Lab, no simulator
launch) and are skipped where those are not installed.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roboforge.model import actuation, motors, spec  # noqa: E402

FIELDS = (
    "joint_effort_limit", "joint_velocity_limit", "actuator_effort_limit", "actuator_velocity_limit",
    "saturation_effort", "stiffness", "damping", "armature", "friction", "dynamic_friction", "viscous_friction",
)


@pytest.fixture(scope="module")
def cat():
    return motors.load_catalog()


# --- catalog ------------------------------------------------------------------------------

def test_catalog_numbers_have_provenance():
    assert spec.untagged_numbers(motors.CATALOG_PATH) == []


def test_catalog_loads(cat):
    hej = {"maxon_hej_50", "maxon_hej_70", "maxon_hej_90"}
    assert {"robstride_04", "qdd_s100_300", "robstride_06"} | hej <= set(cat.motors)
    assert all(p.model in motors.ACTUATOR_MODELS for p in cat.presets.values())
    assert cat.motors["qdd_s100_300"].vel_max_at_v is None  # blank stays blank


def test_catalog_rejects_unknown_fields_and_clashes(tmp_path):
    bad = tmp_path / "m.yaml"
    bad.write_text("motors:\n  x: {tau_peak: 1.0, torque_max: 2.0}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown fields"):
        motors.load_catalog(bad)
    bad.write_text("motors:\n  x: {tau_peak: 1.0}\npresets:\n  x: {model: implicit}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="both a motor and a preset"):
        motors.load_catalog(bad)
    bad.write_text("presets:\n  y: {model: dc_motor, stiffness: 1.0}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="saturation_effort"):
        motors.load_catalog(bad)


def test_parametric_spec_uses_the_catalog(cat):
    s = spec.load("v1_wheeled_quad")
    assert s.actuators["hip"].motor == cat.motors["robstride_04"]
    with pytest.raises(ValueError, match="presets carry no motor mass"):
        spec.resolve_actuator("calf", {"preset": "unitree_b2_calf"}, cat.motors, 0.0)
    with pytest.raises(ValueError, match="defined both"):
        spec.motor_library({"robstride_04": {"tau_peak": 1.0}})


def test_published_output_inertia_and_friction_replace_rotor_and_estimate(cat):
    """maxon publishes the inertia at the joint and the backdriving torque, not N and J_rotor (Sky 2026-12-08)."""
    m = cat.motors["maxon_hej_90"]
    assert m.gear_ratio is None and m.rotor_inertia is None and spec.parametric_missing(m) == []
    a = actuation.from_motor(m, transmission=1.5, gains={"stiffness": 160.0, "damping": 5.0}, v_bus=48.0)
    assert a.params["armature"] == pytest.approx(1.5**2 * 0.045) and a.complete
    assert a.params["saturation_effort"] == pytest.approx(140.0 * 1.5 * 10.4 / (10.4 - 5.84))
    j = spec.resolve_actuator("hip", {"motor": "maxon_hej_90", "gains": {"stiffness": 160.0, "damping": 5.0}},
                              cat.motors, 0.0)
    assert (j.armature, j.frictionloss, j.tau_cont) == (pytest.approx(0.045), 1.5, 75.0)
    rs = cat.motors["robstride_04"]  # no published output values: rotor route and the Katz estimate, as before
    assert rs.armature(1.5) == pytest.approx((1.5 * 9.0) ** 2 * 4.5e-4)
    f = spec.resolve_actuator("hip", {"motor": "robstride_04"}, cat.motors, 0.0).frictionloss
    assert f == pytest.approx(spec.frictionloss_estimate(rs))


def test_parametric_model_names_what_a_motor_still_lacks():
    bare = motors.Motor(name="x", tau_peak=10.0, tau_cont=5.0, vel_max=20.0, mass=1.0)
    miss = spec.parametric_missing(bare)
    assert miss == ["inertia_out (or gear_ratio and rotor_inertia)", "friction_out (or gear_ratio and eta_fwd)"]
    with pytest.raises(ValueError, match="inertia_out"):
        spec.resolve_actuator("hip", {"motor": "x"}, {"x": bare}, 0.0)
    rotor = motors.Motor(name="y", tau_peak=10.0, tau_cont=5.0, vel_max=20.0, mass=1.0, gear_ratio=9.0,
                         rotor_inertia=1e-4, eta_fwd=0.9)
    assert spec.parametric_missing(rotor) == [] and rotor.armature() == pytest.approx(81e-4)
    assert motors.Motor(name="z").armature() is None


# --- mapping ------------------------------------------------------------------------------

def test_dc_motor_mapping(cat):
    m = cat.motors["robstride_04"]
    a = actuation.from_motor(m, transmission=1.5, gains={"stiffness": 100.0, "damping": 4.0}, v_bus=50.4)
    p = a.params
    assert p["actuator_effort_limit"] == pytest.approx(120.0 * 1.5)
    # curve corner: both speeds scale with transmission and voltage, so their ratio is unchanged
    assert p["saturation_effort"] == pytest.approx(120.0 * 1.5 * 20.9 / (20.9 - 10.47))
    assert p["actuator_velocity_limit"] == pytest.approx(20.9 / 1.5 * 50.4 / 48.0)
    assert p["armature"] == pytest.approx((1.5 * 9.0) ** 2 * 4.5e-4)
    assert p["joint_effort_limit"] == actuation.SOLVER_CLAMP_OFF
    assert (p["stiffness"], p["damping"]) == (100.0, 4.0)
    assert a.tau_cont == pytest.approx(40.0 * 1.5)
    assert a.complete


def test_curve_corner_mapping(cat):
    """vel_peak: DCMotor's clipped line is flat at tau_peak to the corner, then reaches 0 at no-load."""
    m = cat.motors["robstride_06"]
    a = actuation.from_motor(m, gains={"stiffness": 0.0, "damping": 1.0}, v_bus=50.4)
    p, k = a.params, 50.4 / 48.0
    vel, corner = 50.27 * k, 26.18 * k
    assert p["actuator_velocity_limit"] == pytest.approx(vel)
    assert p["actuator_effort_limit"] == pytest.approx(36.0)

    def dc_max(v):  # Isaac Lab DCMotor torque ceiling at speed v
        return min(p["saturation_effort"] * (1.0 - v / p["actuator_velocity_limit"]), p["actuator_effort_limit"])

    assert dc_max(0.0) == pytest.approx(36.0)
    assert dc_max(corner) == pytest.approx(36.0)
    assert dc_max(vel) == pytest.approx(0.0, abs=1e-9)
    assert dc_max(0.5 * (corner + vel)) == pytest.approx(18.0)
    # the implicit model has no curve: the corner changes nothing there
    imp = actuation.from_motor(m, model="implicit", gains={"stiffness": 0.0, "damping": 1.0}, v_bus=50.4)
    assert imp.params["joint_effort_limit"] == pytest.approx(36.0)
    with pytest.raises(ValueError, match="vel_peak"):
        actuation.from_motor(motors.Motor(name="bad", tau_peak=1.0, vel_max=1.0, vel_peak=2.0))


def test_implicit_mapping_and_blank_voltage(cat):
    a = actuation.from_motor(cat.motors["qdd_s100_300"], model="implicit",
                             gains={"stiffness": 1.0, "damping": 0.1}, v_bus=50.4)
    assert a.params["joint_effort_limit"] == pytest.approx(300.0)
    assert a.params["joint_velocity_limit"] == pytest.approx(11.1)  # not scaled: quote voltage blank
    assert any("not voltage-scaled" in n for n in a.notes)
    assert "saturation_effort" not in a.params


def test_missing_data_is_reported_not_defaulted():
    a = actuation.from_motor(motors.Motor(name="unknown", tau_peak=10.0))
    assert "vel_max" in a.missing and "gains" in a.missing
    assert any(m.startswith("armature") for m in a.missing)
    with pytest.raises(ValueError, match="missing"):
        actuation.to_isaac_cfg(a, [".*"])


def test_natural_frequency_rule():
    g, miss = actuation.pd_gains({"natural_freq_hz": 10.0, "damping_ratio": 2.0}, 0.01)
    w = 2 * math.pi * 10.0
    assert not miss
    assert g["stiffness"] == pytest.approx(0.01 * w * w)
    assert g["damping"] == pytest.approx(2 * 2.0 * 0.01 * w)


def test_spec_settings_match_its_mjcf_values():
    s = spec.load("v1_wheeled_quad")
    out = actuation.from_spec(s)
    for j, a in s.actuators.items():
        assert out[j].params["armature"] == pytest.approx(a.armature)
        assert out[j].params["friction"] == pytest.approx(a.frictionloss)
        assert out[j].params["viscous_friction"] == pytest.approx(a.damping)
        assert out[j].complete, (j, out[j].missing)


# --- equivalence with robot_lab -----------------------------------------------------------

# robot_lab config -> {actuator group: preset}
ROBOT_LAB = {
    "unitree.UNITREE_A1_CFG": {"legs": "unitree_a1_leg"},
    "unitree.UNITREE_GO2_CFG": {"legs": "unitree_go2_leg"},
    "unitree.UNITREE_GO2W_CFG": {"legs": "unitree_go2w_leg", "wheels": "unitree_go2w_wheel"},
    "unitree.UNITREE_B2_CFG": {"hip": "unitree_b2_hip", "thigh": "unitree_b2_thigh", "calf": "unitree_b2_calf"},
    "unitree.UNITREE_B2W_CFG": {"hip": "unitree_b2_hip", "thigh": "unitree_b2_thigh", "calf": "unitree_b2_calf",
                                "wheel": "unitree_b2w_wheel"},
    "deeprobotics.DEEPROBOTICS_M20_CFG": {"joint": "deeprobotics_m20_leg", "wheel": "deeprobotics_m20_wheel"},
    "deeprobotics.DEEPROBOTICS_LITE3_CFG": {"Hip": "deeprobotics_lite3_hip", "Knee": "deeprobotics_lite3_knee"},
}


def _robot_lab(path: str):
    mod, name = path.split(".")
    m = pytest.importorskip(f"robot_lab.assets.{mod}")
    return getattr(m, name)


@pytest.mark.parametrize("cfg_path", sorted(ROBOT_LAB))
def test_presets_rebuild_robot_lab_actuators(cat, cfg_path):
    """Our preset -> Isaac Lab cfg must equal robot_lab's own cfg, field for field."""
    ref = _robot_lab(cfg_path)
    assert set(ref.actuators) == set(ROBOT_LAB[cfg_path])
    for group, preset in ROBOT_LAB[cfg_path].items():
        theirs = ref.actuators[group]
        ours = actuation.to_isaac_cfg(actuation.from_preset(cat.presets[preset]), theirs.joint_names_expr)
        assert type(ours) is type(theirs), (group, type(ours).__name__, type(theirs).__name__)
        for f in FIELDS:
            if hasattr(theirs, f):  # saturation_effort exists on DCMotorCfg only
                assert getattr(ours, f) == getattr(theirs, f), (cfg_path, group, f)


def test_g1_presets_match_robot_lab_leg_values(cat):
    ref = _robot_lab("unitree.UNITREE_G1_29DOF_CFG").actuators["legs"]
    for joint, preset in {".*_hip_pitch_joint": "unitree_g1_7520_14", ".*_hip_roll_joint": "unitree_g1_7520_22",
                          ".*_hip_yaw_joint": "unitree_g1_7520_14", ".*_knee_joint": "unitree_g1_7520_22"}.items():
        p = actuation.from_preset(cat.presets[preset]).params
        assert p["armature"] == ref.armature[joint]
        assert p["joint_effort_limit"] == ref.joint_effort_limit[joint]
        assert p["joint_velocity_limit"] == ref.joint_velocity_limit[joint]
        # robot_lab uses pi = 3.1415926535 in its natural frequency; agree to 1e-9
        assert p["stiffness"] == pytest.approx(ref.stiffness[joint], rel=1e-9)
        assert p["damping"] == pytest.approx(ref.damping[joint], rel=1e-9)
