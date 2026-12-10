"""Hold the stance while moving, learn the six moves, stop at zero command (Sky 2026-12-09). Stairs tasks.

Why: v1_stairsonly_physx (and B2-W's climb and stairs-only runs) climbed in a low, splayed crawl once given a
command and never stopped at zero command. Sky: "encourage the 6 movements to be learned the same way we did in
v1_moves_physx and heavily encourage maintaining the starting pose and height we set while allowing the legs to
be lifted for climbing"; "stop moving as soon as movement commands are stopped" (a small correction if not
stable, then stop, even angled on a staircase). The actor stays blind (Sky: the fallback when vision fails).

Probe of v1_stairsonly_physx model_9999 [MEAS, scripts/posture_probe.py, experiments tracker]: at zero command
on flat ground the base sits 0.41-0.42 m above the height-scan mean with the hips within 0.07-0.09 rad of the
default pose; moving at 0.5 m/s on the same flat ground, 0.24-0.28 m with the hips 0.59-0.64 rad out. Stopped on
a flight it travelled another 3.0-4.3 m; at zero command from launch it circled at ~0.3 m/s and ~0.4 rad/s.

apply() makes four changes, each aimed at one measured behaviour with its own read-out, and swaps the terrain
curriculum for moves.terrain_levels_moves (a fix: Isaac Lab's never demotes after a yaw or stand move):
  commands            the six-move command (moves.apply): forward, backward, left, right, yaw left, yaw right,
                      stand, 1/7 each, held 10 s, one axis; standing 14% of the time (robot_lab's: 2%) and held
                      yaw rates trained. Read-out Curriculum/moves/*
  base_height_l2      robot_lab's term, weight HEIGHT_WEIGHT, on the base height above the mean of the 1.6 x 1.0 m
                      height scan (HEIGHT_SENSOR) with target HEIGHT_TARGET_M. robot_lab's default sensor is the
                      0.1 x 0.1 m patch under the base, which jumps by a riser at every step edge; the wide scan
                      ramps with the flight. The probe measured the same quantity
  hip_splay           L1 deviation of the abduction joints from the default pose, never exempt (the climb
                      posture penalty leaves out a lifted or blocked leg, hip included), upright-gated as
                      robot_lab's posture terms. Climbing straight needs no abduction
  stand_still_motion  at zero command, |v_xy| + STILL_YAW_RADIUS_M * |w_z| of the base, upright-gated. L1, so
                      the last cm/s still cost and the policy settles to a stop; a correction costs only while it
                      lasts. robot_lab's stand_still is a pose term only, and nothing else penalised motion at
                      zero command

Posture ramp (curriculum term `posture`, StairsPoseRamp, Sky 2026-12-09: "We don't want the low height but also want it
to climb stairs"). Warm-started from v1_stairsonly_physx model_1900 with these weights at full strength, the policy gave
up climbing within 500 iterations (climb on up flights 4.7 -> 0.34 m/min, forward speed ratio 1.00 -> 0.49) [MEAS,
experiments tracker]: a crouched, splayed climber pays more posture than it earns. The ramp scales base_height_l2 and
hip_splay from RAMP_START to full over RAMP_ITERATIONS, so the climbing gait is pushed upright a little at a time, and
the checkpoints along the ramp trace climbing against posture. StairsPose keeps full weights (ramp 0). Read-outs under
Curriculum/posture/ (upright robots, every step, both tasks): scale, height_dev_m (signed mean of base height above the
1.6 x 1.0 m scan mean minus HEIGHT_TARGET_M: negative = crouched), height_rms_m, hip_dq_rad (mean |dq| per hip).

Costs at the probe's numbers [WB from the weights]: the 0.16 m crouch 100 x 0.16^2 = 2.6/s, 0.05 m of give
0.25/s (the climb, lift and descent pays together: 4.2/s at the end of v1_stairsonly_physx [MEAS]); the 0.6 rad
splay on four hips 2.4/s, the 0.08 rad at rest 0.3/s; the launch drift 3 x (0.3 + 0.3 x 0.4) = 1.3/s.
Every weight and threshold here is [CFG] unless tagged.
"""

from __future__ import annotations

import torch

from roboforge.tasks.locomotion.stair_stepping import _t

HEIGHT_TARGET_M = 0.42  # [MEAS] v1_stairsonly_physx model_9999 at zero command on flat ground, same sensor
HEIGHT_SENSOR = "height_scanner"  # robot_lab's 1.6 x 1.0 m, 0.1 m grid (the critic's height scan)
HEIGHT_WEIGHT = -100.0  # [CFG]
SPLAY_WEIGHT = -1.0  # [CFG]
STILL_WEIGHT = -3.0  # [CFG]
STILL_YAW_RADIUS_M = 0.3  # [CFG] ~ the wheels' distance from the yaw axis: a yaw rate as wheel speed
STILL_CMD_THRESHOLD = 0.1  # [CFG] robot_lab's stand_still and feet_contact_without_cmd threshold
UPRIGHT_FULL = 0.7  # robot_lab's posture gate: clamp(-g_z, 0, 0.7) / 0.7
RAMP_ITERATIONS = 4000  # [CFG] StairsPoseRamp: full weights after 4000 of the run's 6000 iterations
RAMP_START = 0.0  # [CFG] scale at the run's first iteration
STEPS_PER_ITERATION = 24  # robot_lab's PPO num_steps_per_env: env steps per RSL-RL iteration
RAMPED = {"base_height_l2": HEIGHT_WEIGHT, "hip_splay": SPLAY_WEIGHT}


def upright_scale(gz: torch.Tensor) -> torch.Tensor:
    """(N,) robot_lab's posture-term gate from the projected gravity's z (-1 upright): 1 within ~45 deg of upright,
    falling to 0 on the side."""
    return torch.clamp(-gz, 0.0, UPRIGHT_FULL) / UPRIGHT_FULL


def still_motion(v_xy: torch.Tensor, w_z: torch.Tensor, cmd: torch.Tensor, gz: torch.Tensor,
                 yaw_radius_m: float = STILL_YAW_RADIUS_M, threshold: float = STILL_CMD_THRESHOLD) -> torch.Tensor:
    """(N,) base motion at zero command: |v_xy| + yaw_radius_m * |w_z| where |cmd| < threshold, else 0; upright-gated.
    v_xy (N, 2) m/s and w_z (N,) rad/s in the base frame, cmd (N, 3) the velocity command, gz (N,)."""
    zero = torch.linalg.norm(cmd, dim=1) < threshold
    return (torch.linalg.norm(v_xy, dim=1) + yaw_radius_m * w_z.abs()) * zero.float() * upright_scale(gz)


def stand_still_motion(env, command_name: str = "base_velocity", command_threshold: float = STILL_CMD_THRESHOLD,
                       yaw_radius_m: float = STILL_YAW_RADIUS_M, asset_name: str = "robot") -> torch.Tensor:
    asset = env.scene[asset_name]
    return still_motion(_t(asset.data.root_lin_vel_b)[:, :2], _t(asset.data.root_ang_vel_b)[:, 2],
                        env.command_manager.get_command(command_name), _t(asset.data.projected_gravity_b)[:, 2],
                        yaw_radius_m, command_threshold)


def hip_splay_l1(env, asset_cfg) -> torch.Tensor:
    """(N,) sum of |q - q_default| over asset_cfg's joints (the abduction joints), upright-gated."""
    asset = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    dq = _t(asset.data.joint_pos)[:, ids] - _t(asset.data.default_joint_pos)[:, ids]
    return dq.abs().sum(dim=1) * upright_scale(_t(asset.data.projected_gravity_b)[:, 2])


def ramp_scale(iteration: float, start: float, iterations: int) -> float:
    """Posture weight scale: start at iteration 0, linear to 1 at `iterations`, then 1. 1 if iterations <= 0."""
    if iterations <= 0:
        return 1.0
    return start + (1.0 - start) * min(max(iteration / iterations, 0.0), 1.0)


def posture_readout(dz: torch.Tensor, hip_dq: torch.Tensor, gz: torch.Tensor) -> dict[str, torch.Tensor]:
    """Signed mean and RMS of the height error dz (N,) m and the mean |dq| per hip from hip_dq (N, H) rad, over upright
    robots (-g_z >= UPRIGHT_FULL, where the posture terms are at full strength). Tensors: no GPU sync."""
    up = (-gz >= UPRIGHT_FULL).float()
    n = up.sum().clamp(min=1.0)
    return {"height_dev_m": (dz * up).sum() / n, "height_rms_m": torch.sqrt((dz.square() * up).sum() / n),
            "hip_dq_rad": (hip_dq.abs().mean(dim=1) * up).sum() / n}


def ramped_weight(w_to: float, w_from: float, iteration: float, iterations: int) -> float:
    """w_from at iteration 0, linear to w_to at `iterations`, then w_to (w_to throughout if iterations <= 0)."""
    return w_from + (w_to - w_from) * ramp_scale(iteration, 0.0, iterations)


def posture(env, env_ids, weights: dict[str, float], start: float = RAMP_START, iterations: int = 0,
            steps_per_iteration: int = STEPS_PER_ITERATION, from_weights: dict[str, float] | None = None) -> dict:
    """Curriculum term: set the RAMPED weights to weight x ramp_scale, log Curriculum/posture/* (module docstring).
    from_weights (all_terrain.py): per term, the weight at iteration 0 instead of start x weight; scale logs 0 -> 1."""
    it = env.common_step_counter / steps_per_iteration
    s = ramp_scale(it, 0.0 if from_weights else start, iterations)
    for name, w in weights.items():
        target = ramped_weight(w, from_weights.get(name, start * w), it, iterations) if from_weights else w * s
        term = env.reward_manager.get_term_cfg(name)
        if term.weight != target:
            term.weight = target
            env.reward_manager.set_term_cfg(name, term)
    robot = env.scene["robot"]
    hits = _t(env.scene.sensors[HEIGHT_SENSOR].data.ray_hits_w)[..., 2]
    dz = _t(robot.data.root_pos_w)[:, 2] - torch.nan_to_num(hits, nan=0.0, posinf=0.0, neginf=0.0).mean(dim=1)
    ids = env.reward_manager.get_term_cfg("hip_splay").params["asset_cfg"].joint_ids
    dq = _t(robot.data.joint_pos)[:, ids] - _t(robot.data.default_joint_pos)[:, ids]
    out = posture_readout(dz - HEIGHT_TARGET_M, dq, _t(robot.data.projected_gravity_b)[:, 2])
    return {"scale": s, **out}


def apply(cfg, hip_joints: list[str], ramp_iterations: int = 0) -> None:
    """The four changes (module docstring) on a stairs task cfg whose robot has the abduction joints hip_joints, and
    the `posture` curriculum term (ramp_iterations 0: full weights throughout, read-outs only)."""
    from isaaclab.managers import CurriculumTermCfg as CurrTerm
    from isaaclab.managers import RewardTermCfg as RewTerm
    from isaaclab.managers import SceneEntityCfg

    from roboforge.tasks.locomotion import moves

    moves.apply(cfg)
    cfg.curriculum.terrain_levels.func = moves.terrain_levels_moves
    bh = cfg.rewards.base_height_l2  # robot_lab's term, weight 0 on its B2-W tasks
    bh.weight = HEIGHT_WEIGHT
    bh.params["target_height"] = HEIGHT_TARGET_M
    bh.params["sensor_cfg"] = SceneEntityCfg(HEIGHT_SENSOR)
    cfg.rewards.hip_splay = RewTerm(func=hip_splay_l1, weight=SPLAY_WEIGHT,
                                    params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(hip_joints))})
    cfg.rewards.stand_still_motion = RewTerm(
        func=stand_still_motion, weight=STILL_WEIGHT,
        params={"command_name": "base_velocity", "command_threshold": STILL_CMD_THRESHOLD,
                "yaw_radius_m": STILL_YAW_RADIUS_M})
    cfg.curriculum.posture = CurrTerm(func=posture, params={
        "weights": dict(RAMPED), "start": RAMP_START, "iterations": int(ramp_iterations),
        "steps_per_iteration": STEPS_PER_ITERATION})
