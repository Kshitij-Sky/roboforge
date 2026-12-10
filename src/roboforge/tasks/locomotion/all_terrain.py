"""All-terrain task for the parametric robots (v1): six moves with a stepping yaw, stairs without the splay
(Sky 2026-12-10). RoboForge-Velocity-AllTerrain-<robot>-v0 = StairsPose (generic.py) + ``apply`` below.

Why, from v1_stairs_pose_ramp_physx model_4900 (Sky's playback [OBS], scripts/leg_probe.py [MEAS], climb grid,
risers 0.15 / 0.20 / 0.25 m, 0.30 m treads):
  splay    the legs on the higher steps splay out on flights, the front going up 0.32-0.56 rad, the rear going down
           0.38-0.59 rad (flat <= 0.04). The body pitches 8-19 deg on flights of 27-40 deg, so the high legs must
           shorten: robot_lab's `upward` pays a level body (pitching with a 40 deg flight costs 2.6/s, 19 deg
           0.65/s [WB]), and the posture penalty is the NORM of the 12-joint offset, so a hip offset added to a
           bent thigh and calf costs almost nothing at first (sqrt(k^2 + h^2) ~ k + h^2 / 2k). The only first-order
           hip price was hip_splay, -0.75 at model_4900. Splayed legs carry 26-38 N*m on the hip motor (5-19 flat).
  yaw      skid-steer: 0.49-0.61 of a 1 rad/s command, wheel-spin spread 18-27 rad/s, sideways wheel drag
           0.60-0.73 m/s, almost no wheel off the ground. Nothing priced it (v1_moves_physx: the same gap).
  stop     after a stop on a flight it travels 0.5-1.4 m more and still moves 0.04-0.16 m/s 4-8 s later:
           stand_still_motion charges speed, a one-off toll per metre, while standing on a flight costs posture
           every second, so rolling to the landing pays (B2-W did the same; movement.move_hold fixed it).
  moves    the stairs-only grid trains every move on stairs: backward 0.48, strafe 0.38, yaw 0.71 of the command
           [MEAS, TensorBoard 4900] where v1_moves_physx reached 0.95-0.99 on flat.

The four changes (each its own term, readable on its own in TensorBoard):
  A terrain  stairs_tall -> all_terrain: a quarter each of flat, rough, stairs up, stairs down, the same
             0.15-0.25 m risers and 0.30 m treads (terrains.TRAINING_MIXES)
  B yaw      b2w_move_physx's movement set (movement.WEIGHTS: yaw_wheel_spread -0.1, yaw_scrub -2, yaw_step +2,
             diagonal -2 and air_time -2 on every tile, replacing stair_climb's stairs-only pair), hips left out
             of the posture penalty while yaw is commanded (movement.joint_pos_penalty_move); the posture weight
             stays v1's -1. Not B2-W All-terrain's side_drag / side_step: Sky, the strafe needs no correction
  C hold     movement.move_hold -5 per metre from where the command went to zero (+0.3 m per radian of heading),
             charged every second, with HOLD_SETTLE_S to brake (B2-W All-terrain measured 0.65-0.87 m of braking
             read as drift without it), and move_hold_effort -1; replaces pose.stand_still_motion
  D splay    hip_straight: the hips' L1 offset under forward, backward and stand commands, ramped 0 -> HIP_STRAIGHT
             (with hip_splay, -1 there in all); hip_splay itself left out while yaw is commanded (outward
             placement for the stepping turn, Sky). On a stairs tile, upward counts pitch only beyond
             PITCH_FREE_DEG: the body may pitch with the flight, so the legs need not shorten
Unchanged: tracking, the six-move command, height -100 at 0.42 m (its ramp finishes), posture -1 with the climb
exemption, the climb pay terms, effort and smoothness terms.

Ramp (pose.posture, from the weights model_4900 trained at: StairsPoseRamp's scale 0.75 at its iteration 3000):
base_height_l2 -75 -> -100, hip_splay -0.75 -> -1, hip_straight 0 -> HIP_STRAIGHT over RAMP_ITERATIONS.

Every threshold and weight is [CFG], set by reasoning; the pure functions are tested in tests/test_all_terrain_v1.py.
TensorBoard: Curriculum/posture/*, Curriculum/moves/*, Curriculum/climb/*, Curriculum/behaviour/* (movement.py).
"""

from __future__ import annotations

import math

import torch

from roboforge.tasks.locomotion import movement, pose
from roboforge.tasks.locomotion import stair_climb as C
from roboforge.tasks.locomotion.stair_stepping import _t

TERRAIN = "all_terrain"
HIP_STRAIGHT = -2.0  # [CFG] per rad of hip offset, summed over the hips: with hip_splay -1, 0.5 rad on two legs
#   costs 3/s under forward, backward and stand, above the ~1.3/s climbing pays a robot [EST]
PITCH_FREE_DEG = 45.0  # [CFG] the steepest flight in the grid is atan(0.25 / 0.30) = 39.8 deg [WB]
HOLD_SETTLE_S = 1.0  # [CFG] B2-W All-terrain's ALL_HOLD_SETTLE_S
RAMP_ITERATIONS = 1500  # [CFG]
FROM_WEIGHTS = {"base_height_l2": 0.75 * pose.HEIGHT_WEIGHT, "hip_splay": 0.75 * pose.SPLAY_WEIGHT, "hip_straight": 0.0}
TO_WEIGHTS = {"base_height_l2": pose.HEIGHT_WEIGHT, "hip_splay": pose.SPLAY_WEIGHT, "hip_straight": HIP_STRAIGHT}
DROPPED = ("stand_still_motion", "stair_diagonal", "stair_air_time")  # replaced by move_hold, diagonal, air_time


# --------------------------------------------------------------------------- pure functions

def turning(cmd: torch.Tensor) -> torch.Tensor:
    """(N,) a turn is commanded: |yaw| above movement's YAW_CMD_MIN (the movement terms' own test)."""
    return cmd[:, 2].abs() > movement.YAW_CMD_MIN


def straight(cmd: torch.Tensor) -> torch.Tensor:
    """(N,) forward, backward or stand: no turn and no sideways command (|vy| < movement.CMD_MIN)."""
    return ~turning(cmd) & (cmd[:, 1].abs() < movement.CMD_MIN)


def upright_pitch_free(g: torch.Tensor, free_rad: torch.Tensor | float) -> torch.Tensor:
    """(N,) robot_lab's `upward` reward (1 - g_z)^2 = (1 + cos roll cos pitch)^2 from the projected gravity g (N, 3),
    with the first free_rad of pitch (either sign) not counted. free_rad 0: robot_lab's exactly."""
    gx, gz = g[:, 0], g[:, 2]
    cos_p = torch.sqrt((1.0 - gx.square()).clamp(min=1e-6))
    cos_r = (-gz / cos_p).clamp(-1.0, 1.0)
    excess = (torch.asin(gx.abs().clamp(max=1.0)) - free_rad).clamp(min=0.0)
    return (1.0 + cos_r * torch.cos(excess)).square()


# --------------------------------------------------------------------------- reward terms

def hip_splay_turn_free(env, asset_cfg, command_name: str = "base_velocity") -> torch.Tensor:
    """pose.hip_splay_l1 left out while a turn is commanded."""
    cmd = env.command_manager.get_command(command_name)
    return pose.hip_splay_l1(env, asset_cfg) * (~turning(cmd)).float()


def hip_straight(env, asset_cfg, command_name: str = "base_velocity") -> torch.Tensor:
    """pose.hip_splay_l1 under forward, backward and stand commands only (D, module docstring)."""
    cmd = env.command_manager.get_command(command_name)
    return pose.hip_splay_l1(env, asset_cfg) * straight(cmd).float()


def upward_stairs(env, asset_name: str = "robot") -> torch.Tensor:
    """robot_lab's `upward`, with PITCH_FREE_DEG of pitch free on a stairs tile (stair_climb's on_stairs)."""
    g = _t(env.scene[asset_name].data.projected_gravity_b)
    free = C.state(env).on_stairs.float() * math.radians(PITCH_FREE_DEG)
    return upright_pitch_free(g, free)


# --------------------------------------------------------------------------- task cfg

def apply(cfg, hip_joints: list[str]) -> None:
    """A-D (module docstring) on a StairsPose cfg (pose.apply done). Call before robot_lab's zero-weight pruning: the
    DROPPED terms go to weight 0 and are pruned. Set cfg.move_hold_settle_s and cfg.move_wheel_tau_max on the class
    (movement.MoveState reads them)."""
    from isaaclab.managers import CurriculumTermCfg as CurrTerm
    from isaaclab.managers import RewardTermCfg as RewTerm
    from isaaclab.managers import SceneEntityCfg

    from roboforge import terrains

    cfg.scene.terrain.terrain_generator = terrains.training_generator(TERRAIN)  # A
    terrains.no_outer_border(cfg)  # stairs_only set it on the generator just replaced
    movement.add_terms(cfg, pose_weight=cfg.rewards.joint_pos_penalty.weight)  # B and C (b2w_move's weights)
    for name in DROPPED:
        getattr(cfg.rewards, name).weight = 0.0
    hips = SceneEntityCfg("robot", joint_names=list(hip_joints))
    cfg.rewards.hip_splay.func = hip_splay_turn_free  # D
    cfg.rewards.hip_straight = RewTerm(func=hip_straight, weight=HIP_STRAIGHT, params={"asset_cfg": hips})
    cfg.rewards.upward.func = upward_stairs
    p = cfg.curriculum.posture.params
    p["weights"], p["from_weights"], p["iterations"] = dict(TO_WEIGHTS), dict(FROM_WEIGHTS), RAMP_ITERATIONS
    cfg.curriculum.behaviour = CurrTerm(func=movement.behaviour_log)
