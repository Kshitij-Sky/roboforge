"""All-terrain fine-tune (Sky 2026-12-06): the behaviour log and the task composition."""

import math

import pytest
import torch

from roboforge.tasks.locomotion import movement as M


def _acc(rows: list[dict[str, float]]) -> torch.Tensor:
    acc = torch.zeros(len(rows), len(M.BEH_COLS))
    for i, row in enumerate(rows):
        for k, v in row.items():
            acc[i, M.BEH_COLS.index(k)] = v
    return acc


def test_behaviour_rates_split_by_tile_type_and_pool_the_rest():
    acc = _acc([
        {"hold_s": 2.0, "drift": 0.2, "move_s": 4.0, "away_s": 0.0, "speed_along": 4.0, "speed_cmd": 4.0,
         "h_move_s": 4.0, "h_move": 2.4, "straight_s": 1.0, "rear_hip": math.radians(4.0),
         "left_s": 1.0, "left_err": 0.1},
        {"hold_s": 1.0, "drift": 0.5, "move_s": 2.0, "away_s": 1.0, "speed_along": 2.6, "speed_cmd": 2.0,
         "h_move_s": 2.0, "h_move": 1.0, "h_hold_s": 1.0, "h_hold": 0.6, "straight_s": 1.0,
         "rear_hip": math.radians(8.0), "rate_s": 2.0, "yaw_along": 12.0, "yaw_cmd": 2.0, "yaw_err": 10.0,
         "right_s": 2.0, "right_err": 0.6},
    ])
    r = M.behaviour_rates(acc, ("flat", "down"))
    assert r["hold_drift_m_flat"] == pytest.approx(0.1) and r["hold_drift_m_down"] == pytest.approx(0.5)
    assert r["away_pct_flat"] == 0.0 and r["away_pct_down"] == pytest.approx(50.0)
    assert r["speed_ratio_flat"] == pytest.approx(1.0) and r["speed_ratio_down"] == pytest.approx(1.3)
    assert r["base_height_moving_m"] == pytest.approx(3.4 / 6.0)  # pooled over tile types
    assert r["base_height_holding_m"] == pytest.approx(0.6)
    assert r["rear_hip_deg_straight"] == pytest.approx(6.0)
    assert r["yaw_rate_ratio"] == pytest.approx(6.0)  # model_17300's overshoot reads as 6
    assert r["yaw_rate_err"] == pytest.approx(5.0)
    assert r["side_err_left"] == pytest.approx(0.1) and r["side_err_right"] == pytest.approx(0.3)


def test_behaviour_rates_are_zero_before_anything_is_seen():
    r = M.behaviour_rates(torch.zeros(1, len(M.BEH_COLS)), ("all",))
    assert set(r.values()) == {0.0}


def test_all_terrain_task_is_the_move_task_plus_stairs_with_the_climb_fixes():
    pytest.importorskip("robot_lab.assets.unitree")
    from roboforge import terrains
    from roboforge.tasks.locomotion import move_command
    from roboforge.tasks.locomotion import stair_climb as C
    from roboforge.tasks.locomotion import stairs as S

    ours, move = S.B2WAllTerrainEnvCfg(), S.B2WMoveEnvCfg()
    gen = ours.scene.terrain.terrain_generator
    assert {n: round(s.proportion, 2) for n, s in gen.sub_terrains.items()} == {
        "flat": 0.25, "rough": 0.25, "stairs_up": 0.25, "stairs_down": 0.25}
    assert gen.sub_terrains["stairs_up"].step_height_range == pytest.approx(terrains.STAIR_RISER_M)
    assert ours.climb_intended_heading and not getattr(move, "climb_intended_heading", False)
    assert ours.move_hold_settle_s == S.ALL_HOLD_SETTLE_S and getattr(move, "move_hold_settle_s", 0.0) == 0.0
    assert not getattr(S.B2WStairsClimbEnvCfg(), "climb_intended_heading", False)  # the climb run's task is unchanged

    terms = {n: t for n, t in vars(ours.rewards).items() if t is not None}
    assert {n: terms[n].weight for n in S.ALL_CLIMB_WEIGHTS} == S.ALL_CLIMB_WEIGHTS
    assert terms["stair_descend"].func is C.stair_descend and terms["stair_descend"].weight == S.ALL_DESCEND_WEIGHT
    assert "stair_diagonal" not in terms and "stair_air_time" not in terms  # movement.py's apply everywhere
    assert "yaw_step" not in terms
    kept = {n: w for n, w in M.WEIGHTS.items() if n != "yaw_step"}
    assert {n: terms[n].weight for n in kept} == kept
    assert terms["joint_pos_penalty"].func is M.joint_pos_penalty_move
    assert terms["joint_pos_penalty"].weight == M.POSE_WEIGHT
    assert ours.curriculum.climb.func is C.climb_log and ours.curriculum.behaviour.func is M.behaviour_log

    c, mc = ours.commands.base_velocity, move.commands.base_velocity
    assert isinstance(c, move_command.TurnStandVelocityCommandCfg)
    assert (c.rel_turn_envs, c.rel_standing_envs) == (S.MOVE_TURN_ENVS, S.MOVE_STANDING_ENVS)
    assert c.rel_heading_envs == S.ALL_HEADING_ENVS and c.heading_command
    assert c.ranges.ang_vel_z == S.ALL_YAW_RANGE
    assert (c.ranges.lin_vel_x, c.ranges.lin_vel_y) == (mc.ranges.lin_vel_x, mc.ranges.lin_vel_y)
    assert mc.ranges.ang_vel_z == (-1.0, 1.0)  # the Move task keeps robot_lab's

    for group in ("policy", "critic"):  # the movement checkpoint loads whole
        a, b = getattr(ours.observations, group), getattr(move.observations, group)
        assert [n for n, v in vars(a).items() if v is not None] == [n for n, v in vars(b).items() if v is not None]
    assert ours.scene.robot.init_state.joint_pos == move.scene.robot.init_state.joint_pos
    assert vars(ours.actions).keys() == vars(move.actions).keys()


def test_all_terrain_experiment_fine_tunes_movement_17300():
    from roboforge import runs

    exp = runs.load_experiment("b2w_allterrain_physx")
    assert exp.task == "RoboForge-Velocity-AllTerrain-B2W-v0"
    assert exp.init_from == "b2w_move_physx/20261206-091342:17300"


def test_all_terrain_v1_is_v0_with_the_move_runs_yaw():
    pytest.importorskip("robot_lab.assets.unitree")
    from roboforge.tasks.locomotion import stairs as S

    v1, v0, move = S.B2WAllTerrainV1EnvCfg(), S.B2WAllTerrainEnvCfg(), S.B2WMoveEnvCfg()
    c1, cm = v1.commands.base_velocity, move.commands.base_velocity
    assert (c1.rel_heading_envs, c1.heading_command, c1.heading_control_stiffness) == (
        cm.rel_heading_envs, cm.heading_command, cm.heading_control_stiffness) == (1.0, True, 0.5)
    assert c1.ranges.ang_vel_z == cm.ranges.ang_vel_z == (-1.0, 1.0)
    assert (c1.rel_turn_envs, c1.rel_standing_envs) == (cm.rel_turn_envs, cm.rel_standing_envs)
    assert (c1.ranges.lin_vel_x, c1.ranges.lin_vel_y) == (cm.ranges.lin_vel_x, cm.ranges.lin_vel_y)

    def terms(cfg):
        return {n: (t.func, t.weight, t.params) for n, t in vars(cfg.rewards).items() if t is not None}
    r1, r0, rm = terms(v1), terms(v0), terms(move)
    for name in ("track_ang_vel_z_exp", "yaw_step", "yaw_wheel_spread", "yaw_scrub"):  # the Move run's yaw
        assert r1[name] == rm[name]
    from roboforge.tasks.locomotion import movement as Mv
    assert (r1["side_drag"][:2], r1["side_step"][:2]) == ((Mv.side_drag, -2.0), (Mv.side_step, 2.0))
    added = {"yaw_step", "side_drag", "side_step"}
    assert {n: t for n, t in r1.items() if n not in added} == r0  # everything else is v0's
    assert v1.scene.terrain.terrain_generator == v0.scene.terrain.terrain_generator
    assert v1.climb_intended_heading and v1.move_hold_settle_s == v0.move_hold_settle_s


def test_all_terrain_v1_experiment_starts_again_from_17300():
    from roboforge import runs

    exp = runs.load_experiment("b2w_allterrain_v1_physx")
    assert exp.task == "RoboForge-Velocity-AllTerrain-B2W-v1"
    assert exp.init_from == "b2w_move_physx/20261206-091342:17300"


def test_speed_cap_pays_in_full_up_to_the_command_and_no_more_per_second_above():
    from roboforge.tasks.locomotion import stair_climb as C

    v_cmd = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.0])
    v_along = torch.tensor([0.2, 0.5, 1.0, -0.3, 0.4])  # slow, on command, 2x, backing off, no command
    cap = C.speed_cap(v_along, v_cmd)
    assert cap[:4].tolist() == pytest.approx([1.0, 1.0, 0.5, 1.0])
    assert float(cap[4]) == 0.0  # nothing commanded: no pay (stair pay is gated on a command anyway)
    # pay per second ~ metres per second x cap: flat past the commanded speed
    assert float(v_along[2] * cap[2]) == pytest.approx(float(v_along[1] * cap[1]))


def test_speed_cap_is_on_in_v1_only():
    pytest.importorskip("robot_lab.assets.unitree")
    from roboforge.tasks.locomotion import stairs as S

    assert S.B2WAllTerrainV1EnvCfg().climb_speed_cap
    assert not getattr(S.B2WAllTerrainEnvCfg(), "climb_speed_cap", False)
    assert not getattr(S.B2WStairsClimbEnvCfg(), "climb_speed_cap", False)


def test_scratch_experiment_is_v1_from_nothing():
    from roboforge import runs

    exp, ft = runs.load_experiment("b2w_allterrain_scratch_physx"), runs.load_experiment("b2w_allterrain_v1_physx")
    assert exp.task == ft.task and not exp.init_from
    assert (exp.physics, exp.num_envs, exp.seed) == (ft.physics, ft.num_envs, ft.seed)


def test_v2_is_v1_with_the_upright_gate_off_the_penalties():
    pytest.importorskip("robot_lab.assets.unitree")
    from roboforge.tasks.locomotion import stairs as S

    v1, v2 = S.B2WAllTerrainV1EnvCfg(), S.B2WAllTerrainV2EnvCfg()
    assert not v2.penalty_upright_gate and getattr(v1, "penalty_upright_gate", True)
    terms = lambda cfg: {k: (v.func, v.weight) for k, v in vars(cfg.rewards).items() if v is not None}  # noqa: E731
    assert terms(v1) == terms(v2)
    assert v1.commands.base_velocity == v2.commands.base_velocity
    assert v1.scene.terrain.terrain_generator == v2.scene.terrain.terrain_generator


def test_scratch_v2_experiment_is_the_scratch_run_on_v2():
    from roboforge import runs

    v1, v2 = runs.load_experiment("b2w_allterrain_scratch_physx"), runs.load_experiment("b2w_allterrain_scratch_physx_v2")
    assert v2.task == "RoboForge-Velocity-AllTerrain-B2W-v2" and not v2.init_from
    assert (v2.physics, v2.num_envs, v2.seed, v2.max_iterations) == (v1.physics, v1.num_envs, v1.seed, v1.max_iterations)


def test_penalty_gate_applies_penalties_to_upright_robots_only_when_on():
    from roboforge.tasks.locomotion import stair_climb as C

    up = torch.tensor([True, False])
    assert C.penalty_on(up, True).tolist() == [True, False]
    assert C.penalty_on(up, False).tolist() == [True, True]


def _gate_env(upright, pen_on):
    from types import SimpleNamespace as NS

    n = len(upright)
    up, pen = torch.tensor(upright), torch.tensor(pen_on)
    lifted = torch.tensor([[True, True, False, False]] * n)  # FL + FR: a non-diagonal pair
    out = NS(lifted=lifted, air_excess=torch.full((n, 4), 0.5))
    cl = NS(step=7, out=out, upright=up, pen_on=pen, fresh=torch.zeros(n, dtype=torch.bool),
            on_stairs=torch.ones(n, dtype=torch.bool), pen_moving=pen.clone(), intended=False,
            cmd_dir_b=torch.tensor([[1.0, 0.0]] * n))
    ones = torch.ones(n)
    st = NS(step=7, drift=ones, effort=ones, spread=ones, scrub=ones, upright=up, pen_on=pen,
            holding=torch.ones(n, dtype=torch.bool), yawing=torch.tensor([True, False] * (n // 2)),
            side_pay=torch.ones(n, 4), side_cap=ones, step_pay=torch.ones(n, 4))
    robot = NS(data=NS(root_lin_vel_b=torch.tensor([[-1.0, 0.0, 0.0]] * n)))
    return NS(common_step_counter=7, step_dt=0.02, _roboforge_move=st, _roboforge_climb=cl, scene={"robot": robot})


def test_tilted_robot_pays_the_penalties_but_is_never_paid_when_the_gate_is_off():
    from roboforge.tasks.locomotion import stair_climb as C

    env = _gate_env(upright=[False, False], pen_on=[True, True])  # tilted, gate off
    for f in (M.move_hold, M.move_hold_effort, M.move_diagonal, M.move_air_time, C.stair_diagonal, C.stair_air_time,
              C.stair_reverse):
        assert (f(env) > 0).all(), f.__name__
    assert M.yaw_wheel_spread(env)[0] > 0 and M.yaw_scrub(env)[0] > 0 and M.side_drag(env)[1] > 0
    for f in (M.side_step, M.yaw_step):
        assert (f(env) == 0).all(), f.__name__
    gated = _gate_env(upright=[False, False], pen_on=[False, False])  # tilted, gate on (v1)
    for f in (M.move_hold, M.move_hold_effort, M.yaw_wheel_spread, M.yaw_scrub, M.side_drag, M.move_diagonal,
              M.move_air_time, C.stair_diagonal, C.stair_air_time, C.stair_reverse):
        assert (f(gated) == 0).all(), f.__name__
