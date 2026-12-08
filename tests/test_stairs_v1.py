"""v1 stairs only (Sky 2026-12-08): b2w_stairsonly_physx's task with v1 swapped in, the realistic risers, and the
front-pitched stair stance as the default pose (model/stance.py, tasks/locomotion/generic.py StairsOnly)."""

import math

import pytest

from roboforge.model import build, parametric_quad, spec, stance
from roboforge.model import urdf as U
from roboforge.model.package import load_package

ROBOT = "v1_wheeled_quad"


def _v1():
    build.build(ROBOT)
    pkg = load_package(ROBOT)
    return pkg, spec.load(pkg.sidecar)


def test_body_front_is_the_abduction_motor_housing():
    pkg, s = _v1()
    u = U.load(build.built_urdf(pkg))
    hip_x = s.geometry.hip_x
    front = stance.front_extent(u, "base")
    assert front == pytest.approx(hip_x + 0.055, abs=1e-5)  # 0.11 m long hip motor along x, on the abduction axis
    assert max(stance.geometry_max_x(g) for g in u.links["base"].collisions) == pytest.approx(hip_x)  # body box
    # the thigh-pitch motor rides on the thigh: at the stance's front thigh angle its front is behind the housing
    th = stance.stair_stance(ROBOT)["joint_pos"]["F[LR]_thigh_joint"]
    motor = next(g for g in u.links["FL_thigh"].collisions if g.kind == "cylinder")
    front_motor = hip_x + motor.xyz[2] * math.sin(th) + float(motor.params["radius"])  # rotate the centre by th
    assert front - front_motor == pytest.approx(0.0047, abs=1e-4)


def test_stair_stance_puts_the_front_wheels_one_radius_ahead_of_the_body_at_the_stand_height():
    _, s = _v1()
    g, r = s.geometry, s.wheel["radius"]
    pose = parametric_quad.stand_pose(s)
    st = stance.stair_stance(ROBOT)
    jp = st["joint_pos"]
    fx, fz = stance.wheel_xz(g.l1, g.l2, jp["F[LR]_thigh_joint"], jp["F[LR]_calf_joint"])
    assert g.hip_x + fx == pytest.approx(st["front_m"], abs=1e-6)  # front wheel centre under the body front
    assert fz == pytest.approx(-pose["d"], abs=1e-6)  # same hip height: body level, base height unchanged
    assert stance.wheel_xz(g.l1, g.l2, pose["thigh"], pose["calf"]) == pytest.approx((0.0, -pose["d"]), abs=1e-6)
    assert (jp["R[LR]_thigh_joint"], jp["R[LR]_calf_joint"]) == (pose["thigh"], pose["calf"])  # rear: stand pose
    assert jp[".*_hip_joint"] == jp[".*_wheel_joint"] == 0.0
    assert st["lead_m"] == pytest.approx(r) and st["lead_stand_m"] == pytest.approx(0.045, abs=1e-4)
    assert st["x_off_m"] == pytest.approx(0.055, abs=1e-4)
    assert st["thigh_pitch_deg"] == pytest.approx(9.28, abs=0.01)  # "pitched slightly forward"
    for role in ("thigh", "calf"):  # inside the soft limits (robot_cfg.SOFT_LIMIT_FACTOR about the range centre)
        lo, hi = s.joint_range[role]
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * 0.9
        assert mid - half < jp[f"F[LR]_{role}_joint"] < mid + half


def test_stair_stance_refuses_a_urdf_package():
    with pytest.raises(ValueError, match="parametric"):
        stance.stair_stance("unitree_b2w")


def test_wheel_bodies_in_leg_order_for_either_naming():
    C = pytest.importorskip("roboforge.tasks.locomotion.stair_climb", exc_type=ImportError)
    v1 = ["base", "FR_hip", "FR_wheel", "FL_wheel", "RR_wheel", "RL_wheel", "FL_thigh"]
    assert C.wheel_bodies(v1, ".*_wheel") == ["FL_wheel", "FR_wheel", "RL_wheel", "RR_wheel"]
    b2w = ["base_link", "FR_foot", "FL_foot", "RR_foot", "RL_foot", "FL_calf"]
    assert C.wheel_bodies(b2w) == ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]  # robot_lab's '.*_foot'
    with pytest.raises(ValueError):
        C.wheel_bodies(v1, ".*_foot")


def test_v1_stairs_only_is_b2w_stairs_only_with_v1_its_stance_and_the_realistic_risers():
    pytest.importorskip("robot_lab.assets.unitree")
    build.build(ROBOT)
    from roboforge import terrains
    from roboforge.tasks.locomotion import generic
    from roboforge.tasks.locomotion import stair_climb as C
    from roboforge.tasks.locomotion import stairs as S

    ours, b2w = generic.StairsOnly_v1_wheeled_quad_EnvCfg(), S.B2WStairsOnlyEnvCfg()

    def terms(cfg):
        return {n: (t.func.__name__, t.weight) for n, t in vars(cfg.rewards).items() if t is not None}

    t_ours, t_b2w = terms(ours), terms(b2w)
    assert set(t_ours) == set(t_b2w) and len(t_ours) == 23  # b2w_stairsonly_physx's Episode_Reward terms
    assert {n: v for n, v in t_ours.items() if n != "joint_mirror"} == {
        n: v for n, v in t_b2w.items() if n != "joint_mirror"}
    assert t_ours["joint_mirror"] == ("joint_mirror_about_default", t_b2w["joint_mirror"][1])
    for f, v in S.STAIRS_ONLY_FLAGS.items():
        assert getattr(ours, f) == getattr(b2w, f) == v
    assert ours.curriculum.climb.func is C.climb_log and ours.commands.base_velocity.ranges == \
        b2w.commands.base_velocity.ranges
    gen, gb = ours.scene.terrain.terrain_generator, b2w.scene.terrain.terrain_generator

    def sub(g):
        return {n: (s.proportion, s.step_height_range, s.step_width) for n, s in g.sub_terrains.items()}

    risers = terrains.STAIR_RISER_M
    assert risers == (0.15, 0.25)  # the realistic range (Sky 2026-12-08)
    assert sub(gen) == sub(gb) == {"stairs_up": (0.5, risers, 0.30), "stairs_down": (0.5, risers, 0.30)}
    assert (gen.num_rows, gen.num_cols, gen.border_width, gen.curriculum) == (gb.num_rows, gb.num_cols, 0.0, True)
    assert ours.scene.terrain.max_init_terrain_level == b2w.scene.terrain.max_init_terrain_level
    buf = ours.terminations.terrain_out_of_bounds.params["distance_buffer"]
    assert buf == b2w.terminations.terrain_out_of_bounds.params["distance_buffer"] == 1.0
    for group in ("policy", "critic"):
        a, b = getattr(ours.observations, group), getattr(b2w.observations, group)
        assert [n for n, v in vars(a).items() if v is not None] == [n for n, v in vars(b).items() if v is not None]
    assert ours.actions.joint_pos.scale == b2w.actions.joint_pos.scale
    assert ours.scene.robot.init_state.joint_pos == stance.stair_stance(ROBOT)["joint_pos"]
    assert ours.scene.robot.spawn.asset_path.endswith("v1_wheeled_quad.urdf")
    assert (ours.foot_link_name, ours.wheel_joint_names[0]) == (".*_wheel", "FR_wheel_joint")
    assert generic.StairsOnly_v1_wheeled_quad_PPORunnerCfg().algorithm == S.B2WStairsPPORunnerCfg().algorithm


def test_stairs_only_task_registered_for_v1_only():
    gym = pytest.importorskip("gymnasium")
    import roboforge.tasks.locomotion  # noqa: F401

    assert "RoboForge-Velocity-StairsOnly-v1_wheeled_quad-v0" in gym.registry
    assert "RoboForge-Velocity-StairsOnly-unitree_b2w-v0" not in gym.registry


def test_v1_stairs_experiment_runs_like_the_b2w_stairs_only_run():
    from roboforge import runs

    v1, b2w = runs.load_experiment("v1_stairsonly_physx"), runs.load_experiment("b2w_stairsonly_physx")
    assert v1.task == "RoboForge-Velocity-StairsOnly-v1_wheeled_quad-v0"
    for f in ("physics", "num_envs", "max_iterations", "seed", "overrides"):
        assert getattr(v1, f) == getattr(b2w, f)
    assert not v1.init_from  # from scratch
