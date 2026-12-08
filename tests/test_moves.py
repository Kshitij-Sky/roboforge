"""Six basic movements on a plane (Sky 2026-12-08): the command, its log, and the task = Flat + the command.
Pure torch except the task checks (robot_lab)."""

import pytest
import torch

M = pytest.importorskip("roboforge.tasks.locomotion.moves", exc_type=ImportError)


def test_each_move_commands_one_axis_with_its_sign():
    move = torch.arange(len(M.MOVES))
    cmd = M.pure_moves(move, torch.full((len(M.MOVES),), 0.5))
    want = torch.tensor([[0.5, 0, 0], [-0.5, 0, 0], [0, 0.5, 0], [0, -0.5, 0], [0, 0, 0.5], [0, 0, -0.5], [0, 0, 0]])
    assert torch.equal(cmd, want)  # +y left, +wz a left turn, stand all zero


def test_log_values_split_speed_along_the_command_from_drift_and_unwanted_yaw():
    i = M.MOVES.index
    move = torch.tensor([i("forward"), i("right"), i("yaw_left"), i("stand")])
    cmd = M.pure_moves(move, torch.tensor([0.5, 0.5, 0.6, 0.0]))
    lin = torch.tensor([[0.4, 0.1], [0.0, -0.45], [0.1, 0.0], [0.03, -0.04]])
    wz = torch.tensor([0.2, -0.1, 0.3, 0.05])
    v = dict(zip(M.LOG_COLS, M.move_log_values(move, cmd, lin, wz).T))
    assert v["along"].tolist() == pytest.approx([0.4, 0.45, 0.3, 0.0])
    assert v["cmd"].tolist() == pytest.approx([0.5, 0.5, 0.6, 0.0])
    assert v["drift"].tolist() == pytest.approx([0.1, 0.0, 0.1, 0.05])  # yaw and stand: all base speed
    assert v["yaw_off"].tolist() == pytest.approx([0.2, 0.1, 0.0, 0.05])  # yaw moves: none


def test_rates_are_ratios_of_the_decayed_sums():
    acc = torch.zeros(len(M.MOVES), len(M.LOG_COLS))
    k = {c: j for j, c in enumerate(M.LOG_COLS)}
    acc[:, k["n"]] = 10.0
    acc[:, k["cmd"]] = 5.0
    acc[:, k["along"]] = torch.tensor([4.0, 5.0, 2.5, 6.0, 5.0, 1.0, 0.0])
    acc[:, k["drift"]] = 1.0
    acc[:, k["yaw_off"]] = torch.tensor([2.0, 0, 0, 0, 0, 0, 0.5])
    r = M.move_rates(acc)
    assert r["speed_ratio_forward"] == pytest.approx(0.8) and r["speed_ratio_right"] == pytest.approx(1.2)
    assert r["speed_ratio_yaw_right"] == pytest.approx(0.2)
    assert r["drift_stand"] == pytest.approx(0.1)
    assert r["yaw_off_forward"] == pytest.approx(0.2) and r["yaw_off_stand"] == pytest.approx(0.05)
    assert "speed_ratio_stand" not in r and "yaw_off_yaw_left" not in r
    assert len(r) == 6 + 7 + 5


@pytest.mark.parametrize("robot", ["v1_wheeled_quad", "unitree_b2w"])
def test_moves_task_is_the_flat_task_with_only_the_command_changed(robot):
    pytest.importorskip("robot_lab.assets.unitree")
    from roboforge.model import build

    build.build(robot)
    from roboforge.tasks.locomotion import generic

    flat, ours = getattr(generic, f"Flat_{robot}_EnvCfg")(), getattr(generic, f"Moves_{robot}_EnvCfg")()
    c = ours.commands.base_velocity
    assert isinstance(c, M.SixMoveVelocityCommandCfg)
    assert (c.heading_command, c.rel_heading_envs, c.rel_standing_envs) == (False, 0.0, 0.0)
    assert c.move_speed == M.MOVE_SPEED and c.ranges.heading is None
    assert c.resampling_time_range == flat.commands.base_velocity.resampling_time_range == (10.0, 10.0)
    assert flat.commands.base_velocity.heading_command  # the Flat task keeps robot_lab's
    assert ours.curriculum.moves.func is M.moves_log and getattr(flat.curriculum, "moves", None) is None
    terms = lambda cfg: {n: t.weight for n, t in vars(cfg.rewards).items() if t is not None}  # noqa: E731
    assert terms(ours) == terms(flat)
    for group in ("policy", "critic"):
        a, b = getattr(ours.observations, group), getattr(flat.observations, group)
        assert [n for n, v in vars(a).items() if v is not None] == [n for n, v in vars(b).items() if v is not None]
    assert ours.scene.terrain.terrain_type == "plane"
    assert ours.scene.robot.spawn.asset_path == flat.scene.robot.spawn.asset_path
    assert ours.scene.robot.init_state.joint_pos == flat.scene.robot.init_state.joint_pos


def test_moves_experiments_train_both_robots_alike():
    from roboforge import runs

    v1, b2w = runs.load_experiment("v1_moves_physx"), runs.load_experiment("b2w_moves_physx")
    assert (v1.task, b2w.task) == ("RoboForge-Velocity-Moves-v1_wheeled_quad-v0",
                                   "RoboForge-Velocity-Moves-unitree_b2w-v0")
    for f in ("physics", "num_envs", "max_iterations", "seed", "overrides"):
        assert getattr(v1, f) == getattr(b2w, f)
    assert v1.physics == "ovphysx" and not v1.init_from and not b2w.init_from  # both from scratch
