"""v1 all-terrain (Sky 2026-12-10): StairsPose + all_terrain.apply (tasks/locomotion/all_terrain.py, generic.py)."""

import math

import pytest

torch = pytest.importorskip("torch")

ROBOT = "v1_wheeled_quad"
TASK = "RoboForge-Velocity-AllTerrain-v1_wheeled_quad-v0"


def _at():
    return pytest.importorskip("roboforge.tasks.locomotion.all_terrain", exc_type=ImportError)


def _g(roll_deg: float, pitch_deg: float) -> torch.Tensor:
    """Projected gravity (1, 3) of a body rolled then pitched (|g_x| = sin pitch, -g_z = cos roll cos pitch)."""
    r, p = math.radians(roll_deg), math.radians(pitch_deg)
    return torch.tensor([[math.sin(p), -math.sin(r) * math.cos(p), -math.cos(r) * math.cos(p)]])


def test_upright_with_no_free_pitch_is_robot_labs_upward():
    A = _at()
    g = torch.nn.functional.normalize(torch.randn(64, 3), dim=1)
    g[:, 2] = -g[:, 2].abs()  # upright half: robot_lab's term on robots that have not fallen
    assert A.upright_pitch_free(g, 0.0).tolist() == pytest.approx((1 - g[:, 2]).square().tolist(), abs=1e-5)


def test_pitch_inside_the_free_band_costs_nothing_and_beyond_it_counts_from_the_band_edge():
    A = _at()
    free = math.radians(A.PITCH_FREE_DEG)
    assert float(A.upright_pitch_free(_g(0, 40), free)[0]) == pytest.approx(4.0)  # the steepest flight: level pay
    assert float(A.upright_pitch_free(_g(0, -40), free)[0]) == pytest.approx(4.0)  # nose down too
    assert float(A.upright_pitch_free(_g(20, 30), free)[0]) == pytest.approx((1 + math.cos(math.radians(20))) ** 2)
    assert float(A.upright_pitch_free(_g(0, 60), free)[0]) == pytest.approx((1 + math.cos(math.radians(15))) ** 2)
    assert float(A.upright_pitch_free(_g(0, 40), 0.0)[0]) == pytest.approx((1 + math.cos(math.radians(40))) ** 2)


def test_the_upward_cost_of_pitch_is_what_the_design_note_says():
    A = _at()
    cost = [3.0 * (4.0 - float(A.upright_pitch_free(_g(0, d), 0.0)[0])) for d in (19, 40)]  # upward weight 3
    assert cost == pytest.approx([0.65, 2.64], abs=0.01)


def test_hips_are_priced_under_forward_backward_and_stand_and_free_while_turning():
    A = _at()
    cmd = torch.tensor([[0.5, 0, 0], [-0.5, 0, 0], [0, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0, 0, -0.3]])
    assert A.straight(cmd).tolist() == [True, True, True, False, False, False]  # strafe: hip_splay only
    assert A.turning(cmd).tolist() == [False, False, False, False, True, True]  # yaw: neither hip term


def test_wheel_joints_one_per_leg_in_wheels_order_for_b2w_and_v1():
    M = pytest.importorskip("roboforge.tasks.locomotion.movement", exc_type=ImportError)
    b2w = ["FR_hip_joint", "FL_foot_joint", "RR_foot_joint", "FR_foot_joint", "RL_foot_joint"]
    assert M.wheel_joints(b2w) == ["FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint"]
    v1 = ["FR_wheel_joint", "FL_wheel_joint", "RR_wheel_joint", "RL_wheel_joint", "FL_hip_joint"]
    assert M.wheel_joints(v1, v1[:4]) == ["FL_wheel_joint", "FR_wheel_joint", "RL_wheel_joint", "RR_wheel_joint"]
    with pytest.raises(ValueError):
        M.wheel_joints(v1)  # no *_foot_joint and no names given


def test_ramped_weight_runs_from_where_model_4900_trained_to_the_target():
    P = pytest.importorskip("roboforge.tasks.locomotion.pose", exc_type=ImportError)
    A = _at()
    w = [P.ramped_weight(-100.0, A.FROM_WEIGHTS["base_height_l2"], i, A.RAMP_ITERATIONS) for i in (0, 750, 1500, 3000)]
    assert w == pytest.approx([-75.0, -87.5, -100.0, -100.0])
    assert P.ramped_weight(-2.0, 0.0, 750, 1500) == pytest.approx(-1.0)
    assert P.ramp_scale(3000, 0.0, 4000) == pytest.approx(0.75)  # StairsPoseRamp at model_4900 (its iteration 3000)


def test_v1_all_terrain_is_stairs_pose_plus_the_four_changes():
    pytest.importorskip("robot_lab.assets.unitree")
    from roboforge.model import build

    build.build(ROBOT)
    from roboforge import terrains
    from roboforge.tasks.locomotion import all_terrain as A
    from roboforge.tasks.locomotion import generic, movement
    from roboforge.tasks.locomotion import pose as P
    from roboforge.torque_record import joint_limits

    ours, base = generic.AllTerrain_v1_wheeled_quad_EnvCfg(), generic.StairsPose_v1_wheeled_quad_EnvCfg()

    def terms(cfg):
        return {n: (t.func.__name__, t.weight) for n, t in vars(cfg.rewards).items() if t is not None}

    t_ours, t_base = terms(ours), terms(base)
    for name in A.DROPPED:
        assert name in t_base and name not in t_ours
    changed = {
        "move_hold": ("move_hold", -5.0), "move_hold_effort": ("move_hold_effort", -1.0),  # C
        "yaw_wheel_spread": ("yaw_wheel_spread", -0.1), "yaw_scrub": ("yaw_scrub", -2.0),  # B
        "yaw_step": ("yaw_step", 2.0), "diagonal": ("move_diagonal", -2.0), "air_time": ("move_air_time", -2.0),
        "joint_pos_penalty": ("joint_pos_penalty_move", t_base["joint_pos_penalty"][1]),  # v1's -1 kept
        "hip_splay": ("hip_splay_turn_free", -1.0), "hip_straight": ("hip_straight", -2.0),  # D
        "upward": ("upward_stairs", t_base["upward"][1]),
    }
    assert t_base["joint_pos_penalty"] == ("joint_pos_penalty_climb", -1.0)
    assert t_ours == {**{k: v for k, v in t_base.items() if k not in A.DROPPED}, **changed}
    # A: the all-terrain grid, no outer border
    want = terrains.training_generator("all_terrain")
    want.border_width = 0.0
    assert ours.scene.terrain.terrain_generator == want
    assert ours.terminations.terrain_out_of_bounds == base.terminations.terrain_out_of_bounds
    # the ramp from model_4900's weights, and the behaviour log
    pc = ours.curriculum.posture
    assert pc.func is P.posture and pc.params["iterations"] == 1500
    assert pc.params["weights"] == {"base_height_l2": -100.0, "hip_splay": -1.0, "hip_straight": -2.0}
    assert pc.params["from_weights"] == {"base_height_l2": -75.0, "hip_splay": -0.75, "hip_straight": 0.0}
    assert ours.curriculum.behaviour.func is movement.behaviour_log
    # read by movement.MoveState: 1 s to brake; the wheel cap is the actuator cfg's (v1 hub: 36 N*m peak [3P])
    assert ours.move_hold_settle_s == 1.0
    wheels = ours.wheel_joint_names
    assert ours.move_wheel_tau_max == min(joint_limits(ours.scene.robot.actuators, wheels)) == pytest.approx(36.0)
    # everything else as StairsPose: commands (six moves), observations (blind actor), actions, events, stance, PPO
    for f in ("commands", "observations", "actions", "events"):
        assert getattr(ours, f) == getattr(base, f)
    assert ours.scene.robot.init_state.joint_pos == base.scene.robot.init_state.joint_pos
    for f in ("climb_intended_heading", "climb_speed_cap", "penalty_upright_gate"):
        assert getattr(ours, f) == getattr(base, f)
    assert generic.AllTerrain_v1_wheeled_quad_PPORunnerCfg().algorithm == \
        generic.StairsPose_v1_wheeled_quad_PPORunnerCfg().algorithm
    assert not hasattr(generic.StairsPose_v1_wheeled_quad_EnvCfg(), "move_hold_settle_s")


def test_all_terrain_registered_for_v1_only_and_its_experiment_starts_from_ramp_model_4900():
    gym = pytest.importorskip("gymnasium")
    import roboforge.tasks.locomotion  # noqa: F401
    from roboforge import runs

    assert TASK in gym.registry
    assert "RoboForge-Velocity-AllTerrain-unitree_b2w-v0" not in gym.registry
    e = runs.load_experiment("v1_allterrain_physx")
    assert (e.task, e.physics, e.num_envs, e.seed, e.max_iterations) == (TASK, "ovphysx", 4096, 42, 4000)
    assert e.init_from == "v1_stairs_pose_ramp_physx/20261209-221753:4900" and not e.overrides
