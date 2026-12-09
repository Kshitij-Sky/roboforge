"""v1 stairs with the stance held (Sky 2026-12-09): StairsOnly + pose.apply (tasks/locomotion/pose.py, generic.py)."""

import pytest

torch = pytest.importorskip("torch")

ROBOT = "v1_wheeled_quad"


def test_still_motion_counts_base_speed_and_yaw_only_at_zero_command_and_upright():
    P = pytest.importorskip("roboforge.tasks.locomotion.pose", exc_type=ImportError)
    v = torch.tensor([[0.3, 0.4], [0.3, 0.4], [0.3, 0.4], [0.3, 0.4], [0.0, 0.0]])
    wz = torch.tensor([1.0, 1.0, -1.0, 1.0, 0.0])
    cmd = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.05], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    gz = torch.tensor([-1.0, -1.0, -1.0, 0.0, -1.0])  # robot 3 lies on its side
    out = P.still_motion(v, wz, cmd, gz, yaw_radius_m=0.3, threshold=0.1)
    assert out.tolist() == pytest.approx([0.5 + 0.3, 0.0, 0.5 + 0.3, 0.0, 0.0])  # |v| 0.5; |cmd| 0.05 < 0.1
    assert P.upright_scale(torch.tensor([-1.0, -0.7, -0.35, 0.0, 0.5])).tolist() == pytest.approx([1, 1, 0.5, 0, 0])


def test_the_weights_cost_what_the_design_note_says_at_the_probe_numbers():
    P = pytest.importorskip("roboforge.tasks.locomotion.pose", exc_type=ImportError)
    assert pytest.approx(2.56) == -P.HEIGHT_WEIGHT * 0.16 ** 2  # the measured crouch
    assert pytest.approx(2.4) == -P.SPLAY_WEIGHT * 4 * 0.6  # the measured splay on four hips
    drift = P.still_motion(torch.tensor([[0.3, 0.0]]), torch.tensor([0.4]), torch.zeros(1, 3), torch.tensor([-1.0]))
    assert -P.STILL_WEIGHT * float(drift[0]) == pytest.approx(1.26)  # the measured launch drift


def test_v1_stairs_pose_is_stairs_only_plus_the_four_pose_changes():
    pytest.importorskip("robot_lab.assets.unitree")
    from roboforge.model import build

    build.build(ROBOT)
    from roboforge.tasks.locomotion import generic, moves
    from roboforge.tasks.locomotion import pose as P

    ours, base = generic.StairsPose_v1_wheeled_quad_EnvCfg(), generic.StairsOnly_v1_wheeled_quad_EnvCfg()

    def terms(cfg):
        return {n: (t.func.__name__, t.weight) for n, t in vars(cfg.rewards).items() if t is not None}

    t_ours, t_base = terms(ours), terms(base)
    added = {"base_height_l2": ("base_height_l2", -100.0), "hip_splay": ("hip_splay_l1", -1.0),
             "stand_still_motion": ("stand_still_motion", -3.0)}
    assert len(t_base) == 23 and t_ours == {**t_base, **added}  # the 23 terms untouched
    bh = ours.rewards.base_height_l2.params
    assert (bh["target_height"], bh["sensor_cfg"].name) == (0.42, "height_scanner")
    assert ours.rewards.hip_splay.params["asset_cfg"].joint_names == [
        "FR_hip_joint", "FL_hip_joint", "RR_hip_joint", "RL_hip_joint"]
    c = ours.commands.base_velocity
    assert isinstance(c, moves.SixMoveVelocityCommandCfg) and not c.heading_command
    assert (c.rel_standing_envs, c.rel_heading_envs, c.resampling_time_range) == (0.0, 0.0, (10.0, 10.0))
    assert ours.curriculum.moves.func is moves.moves_log and ours.curriculum.climb.func is base.curriculum.climb.func
    assert ours.curriculum.terrain_levels.func is moves.terrain_levels_moves  # the demotion fix
    assert base.curriculum.terrain_levels.func.__name__ == "terrain_levels_vel"
    # everything else as StairsOnly: terrain, observations (blind actor), actions, stance, flags, events, PPO
    assert ours.scene.terrain.terrain_generator == base.scene.terrain.terrain_generator
    for group in ("policy", "critic"):
        a, b = getattr(ours.observations, group), getattr(base.observations, group)
        assert [n for n, v in vars(a).items() if v is not None] == [n for n, v in vars(b).items() if v is not None]
    assert "height_scan" not in [n for n, v in vars(ours.observations.policy).items() if v is not None]
    assert ours.actions == base.actions and ours.events == base.events and ours.terminations == base.terminations
    assert ours.scene.robot.init_state.joint_pos == base.scene.robot.init_state.joint_pos
    for f in ("climb_intended_heading", "climb_speed_cap", "penalty_upright_gate"):
        assert getattr(ours, f) == getattr(base, f)
    assert generic.StairsPose_v1_wheeled_quad_PPORunnerCfg().algorithm == \
        generic.StairsOnly_v1_wheeled_quad_PPORunnerCfg().algorithm
    assert P.HEIGHT_SENSOR in vars(ours.scene) and getattr(ours.scene, P.HEIGHT_SENSOR) is not None


def test_travel_step_counts_commanded_travel_and_progress_along_it_clamped():
    M = pytest.importorskip("roboforge.tasks.locomotion.moves", exc_type=ImportError)
    cmd = torch.tensor([[0.5, 0.0], [0.5, 0.0], [0.5, 0.0], [0.0, -0.4], [0.0, 0.0]])
    vel = torch.tensor([[0.3, 0.2], [-0.3, 0.0], [0.9, 0.0], [0.1, -0.4], [0.3, 0.0]])
    c, d = M.travel_step(cmd, vel, 0.02)
    assert c.tolist() == pytest.approx([0.01, 0.01, 0.01, 0.008, 0.0])
    assert d.tolist() == pytest.approx([0.006, 0.0, 0.01, 0.008, 0.0])  # backwards 0, overshoot capped


def test_level_moves_demotes_only_robots_that_fell_short_of_what_they_were_asked():
    M = pytest.importorskip("roboforge.tasks.locomotion.moves", exc_type=ImportError)
    distance = torch.tensor([5.0, 1.0, 1.0, 0.0, 1.0])
    achieved = torch.tensor([1.0, 1.0, 3.0, 0.0, 2.9])
    commanded = torch.tensor([9.0, 6.0, 6.0, 0.0, 6.0])  # robot 3: yaw and stand moves all episode
    up, down = M.level_moves(distance, achieved, commanded, half_tile=4.0)
    assert up.tolist() == [True, False, False, False, False]
    assert down.tolist() == [False, True, False, False, True]  # never demoted when nothing was asked


def test_stairs_pose_task_registered_for_v1_only():
    gym = pytest.importorskip("gymnasium")
    import roboforge.tasks.locomotion  # noqa: F401

    assert "RoboForge-Velocity-StairsPose-v1_wheeled_quad-v0" in gym.registry
    assert "RoboForge-Velocity-StairsPose-unitree_b2w-v0" not in gym.registry


def test_v1_stairs_pose_experiment_runs_like_v1_stairs_only():
    from roboforge import runs

    new, old = runs.load_experiment("v1_stairs_pose_physx"), runs.load_experiment("v1_stairsonly_physx")
    assert new.task == "RoboForge-Velocity-StairsPose-v1_wheeled_quad-v0"
    for f in ("physics", "num_envs", "max_iterations", "seed", "overrides"):
        assert getattr(new, f) == getattr(old, f)
    assert not new.init_from  # from scratch


def test_warm_start_is_the_stairs_pose_task_from_v1_stairs_only_at_its_curriculum_plateau():
    from roboforge import runs

    warm, scratch = runs.load_experiment("v1_stairs_pose_warm_physx"), runs.load_experiment("v1_stairs_pose_physx")
    for f in ("task", "physics", "num_envs", "seed", "overrides"):
        assert getattr(warm, f) == getattr(scratch, f)
    assert warm.init_from == "v1_stairsonly_physx/20261208-233954:1900"
    assert warm.max_iterations == 6000


def test_ramp_scale_rises_linearly_then_holds_and_is_one_without_a_ramp():
    P = pytest.importorskip("roboforge.tasks.locomotion.pose", exc_type=ImportError)
    assert [P.ramp_scale(i, 0.0, 4000) for i in (0, 1000, 4000, 6000)] == pytest.approx([0.0, 0.25, 1.0, 1.0])
    assert P.ramp_scale(2000, 0.2, 4000) == pytest.approx(0.6)
    assert P.ramp_scale(0, 0.0, 0) == 1.0  # StairsPose: full weights throughout


def test_posture_readout_is_signed_and_counts_upright_robots_only():
    P = pytest.importorskip("roboforge.tasks.locomotion.pose", exc_type=ImportError)
    dz = torch.tensor([-0.10, -0.02, 0.04, 5.0])
    hip = torch.tensor([[0.1, -0.1, 0.1, -0.1], [0.0, 0.0, 0.0, 0.0], [0.2, 0.2, -0.2, 0.2], [3.0, 3.0, 3.0, 3.0]])
    gz = torch.tensor([-1.0, -0.8, -0.7, 0.0])  # robot 3 is on its side: left out
    out = P.posture_readout(dz, hip, gz)
    assert float(out["height_dev_m"]) == pytest.approx(-0.08 / 3)
    assert float(out["height_rms_m"]) == pytest.approx(((0.01 + 0.0004 + 0.0016) / 3) ** 0.5)
    assert float(out["hip_dq_rad"]) == pytest.approx(0.1)


def test_stairs_pose_ramp_is_stairs_pose_with_the_height_and_splay_weights_ramped():
    pytest.importorskip("robot_lab.assets.unitree")
    from roboforge.model import build

    build.build(ROBOT)
    from roboforge.tasks.locomotion import generic
    from roboforge.tasks.locomotion import pose as P

    ramp, pose = generic.StairsPoseRamp_v1_wheeled_quad_EnvCfg(), generic.StairsPose_v1_wheeled_quad_EnvCfg()

    def terms(cfg):
        return {n: (t.func.__name__, t.weight) for n, t in vars(cfg.rewards).items() if t is not None}

    assert terms(ramp) == terms(pose)  # full weights in the cfg; the curriculum term scales them at run time
    pr, pp = ramp.curriculum.posture, pose.curriculum.posture
    assert pr.func is pp.func is P.posture
    assert pr.params["weights"] == pp.params["weights"] == {"base_height_l2": -100.0, "hip_splay": -1.0}
    assert (pr.params["iterations"], pp.params["iterations"]) == (4000, 0)
    assert pr.params["start"] == 0.0 and pr.params["steps_per_iteration"] == 24
    assert generic.StairsPoseRamp_v1_wheeled_quad_PPORunnerCfg().num_steps_per_env == 24
    for f in ("commands", "observations", "actions", "events", "terminations"):
        assert getattr(ramp, f) == getattr(pose, f)
    assert ramp.scene.terrain.terrain_generator == pose.scene.terrain.terrain_generator
    assert ramp.scene.robot.init_state.joint_pos == pose.scene.robot.init_state.joint_pos


def test_ramp_task_registered_for_v1_only_and_its_experiment_is_the_warm_start_with_the_ramp():
    gym = pytest.importorskip("gymnasium")
    import roboforge.tasks.locomotion  # noqa: F401
    from roboforge import runs

    assert "RoboForge-Velocity-StairsPoseRamp-v1_wheeled_quad-v0" in gym.registry
    assert "RoboForge-Velocity-StairsPoseRamp-unitree_b2w-v0" not in gym.registry
    ramp, warm = runs.load_experiment("v1_stairs_pose_ramp_physx"), runs.load_experiment("v1_stairs_pose_warm_physx")
    assert ramp.task == "RoboForge-Velocity-StairsPoseRamp-v1_wheeled_quad-v0"
    for f in ("physics", "num_envs", "max_iterations", "seed", "overrides", "init_from"):
        assert getattr(ramp, f) == getattr(warm, f)
