"""Robot profile (pipeline plan S1): `rf build` writes build/profile.json, read from the built URDF and the sidecar.
Gate: B2-W's profile matches its known URDF numbers; v1's matches its spec."""

import json

import pytest

from roboforge.model import build, profile


def test_v1_profile_is_its_spec():
    paths = build.build("v1_wheeled_quad")
    out = next(p for p in paths if p.name == "profile.json")
    p = json.loads(out.read_text(encoding="utf-8"))
    assert p == profile.load_profile("v1_wheeled_quad")
    assert (p["thigh_m"], p["calf_m"], p["reach_m"]) == (0.28, 0.18, 0.46)  # robot.yaml l1, l2
    assert p["mass_kg"] == pytest.approx(64.944, abs=1e-3)
    assert p["wheelbase_m"] == pytest.approx(2 * 0.28)  # hip_x
    assert p["track_m"] == pytest.approx(2 * (0.13 + 0.135))  # body_w / 2 + abd
    assert p["wheel"] == {"radius_m": 0.1, "width_m": 0.055, "from": "cylinder collision"}
    assert p["names"]["wheel_links"] == ["FR_wheel", "FL_wheel", "RR_wheel", "RL_wheel"]
    a = p["actuators"]
    assert (a["calf"]["peak_nm"], a["calf"]["cont_nm"]) == (300.0, 60.0)  # QDD 300 [3P]
    assert (a["wheel"]["peak_nm"], a["wheel"]["cont_nm"]) == (36.0, 11.0)  # RS06 [3P]
    for leg, (sx, sy) in {"FR": (1, -1), "FL": (1, 1), "RR": (-1, -1), "RL": (-1, 1)}.items():
        x, y, z = p["legs"][leg]["wheel_xyz_zero_m"]
        assert (x, y, z) == pytest.approx((sx * 0.28, sy * 0.265, -0.46))


def test_b2w_profile_matches_its_urdf():
    pytest.importorskip("robot_lab")
    build.build("unitree_b2w")
    p = profile.load_profile("unitree_b2w")
    assert (p["thigh_m"], p["calf_m"]) == (0.35, 0.35)  # [URDF]
    assert p["mass_kg"] == pytest.approx(82.42, abs=0.01)
    assert p["wheelbase_m"] == pytest.approx(0.657)
    assert p["names"]["base_link"] == "base_link" and p["names"]["wheel_links"][1] == "FL_foot"
    assert p["wheel"]["radius_m"] == pytest.approx(0.113, abs=0.001)  # the convex hull the engine uses
    assert p["wheel"]["from"].startswith("mesh bounds")
    assert p["actuators"]["wheel"]["cont_nm"] is None  # robot_lab presets carry no continuous rating
