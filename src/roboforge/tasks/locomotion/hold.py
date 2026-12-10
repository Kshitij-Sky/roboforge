"""Zero-command hold (Sky 2026-12-11): task AllTerrainHold = AllTerrain + this module's apply (generic.py).

Why, from v1_allterrain_physx model_7000 [MEAS]:
  creep      on a plane at zero command it drives forward at 0.118 m/s for as long as the command stays zero. The
             policy sets the wheel targets itself (+1.20 rad/s mean; wheels turn at +1.18 rad/s with 0.10 m radius,
             no slip), with the legs at the default pose (within 0.06 rad) (scripts/creep_probe.py). Sky's
             `rf play` shows +0.11 m/s.
  pull-down  stopped in the middle of a flight, it holds on 26.6 deg flights but goes to the bottom of 33.7 and
             39.8 deg ones: 1.2-2.3 m, most of it 0.5-2 s after the stop (scripts/stop_probe.py)
Sky's spec: stop where it is when the command goes to zero, with small corrections allowed while unstable. Hold
while tilted on stairs or rough ground. Past a constant 40 deg tilt it may be pulled down, very slowly, so the
operator can take over and steer. In Sky's words: "the simplest answer was we had a penalty on going against the
heading direction".

The change is one term:
  hold_motion  with a zero command, every direction is against the command. HOLD_MOTION_WEIGHT per m/s of base
               speed, plus YAW_RADIUS_M per rad/s of yaw rate. It applies from the moment the command goes to zero,
               braking included, and is upright-gated. This is pose.stand_still_motion's measure at a stronger
               weight. The ramp run had it at -3 [CFG], and model_4900 still crept and travelled 0.49-1.43 m after
               a stop on a flight. All-terrain replaced it with move_hold, which charged the creep about 2.2/s per
               standing robot and did not stop it either.
  release      once the body has been tilted FREE_TILT_DEG or more from upright for FREE_AFTER_S, with the command
               at zero throughout, the first FREE_SPEED_MPS of speed is free. Yaw still costs, so it goes down
               straight. move_hold's anchor also follows the robot while released (movement.MoveState.free).
Sizing [EST, from the probes]: the creep costs 1.2/s. A 2 m descent at ~1 m/s costs ~20, against at most 1.7/s that
the bottom saves over holding on the flight (the stop probe's per-second stand costs). Braking from 1 m/s (~0.25 m)
costs ~2.5, once.
Everything else is AllTerrain's, at full weight from the first iteration. model_7000 trained at full weight from
6400, so there is no posture ramp. The steepest training flight is 39.8 deg [WB], and the body pitched 38.9 deg on
it at a stop [MEAS]. So training rarely reaches the release: below 40 deg the policy learns to hold.

Read-outs, Curriculum/hold/*, over upright robots at zero command (tilt under 60 deg), decayed ~25 steps:
  speed_level_mps   base speed while tilted under LEVEL_DEG (the creep)
  speed_tilted_mps  base speed while tilted LEVEL_DEG or more and not released (holding on a flight or slope)
  tilted_pct        share of the hold time in that band
  free_pct          share of the hold time released
"""
from __future__ import annotations

import torch

from roboforge.tasks.locomotion import movement, pose
from roboforge.tasks.locomotion import stair_climb as C
from roboforge.tasks.locomotion.stair_stepping import _t

HOLD_MOTION_WEIGHT = -10.0  # [CFG] per m/s at zero command (stand_still_motion was -3)
FREE_TILT_DEG = 40.0  # Sky 2026-12-11
FREE_AFTER_S = 2.0  # [CFG] Sky's "constant angle": the tilt held this long, without a break
FREE_SPEED_MPS = 0.1  # [CFG] Sky's "very slowly": 1 m in 10 s
YAW_RADIUS_M = pose.STILL_YAW_RADIUS_M  # 0.3 m: a yaw rate as wheel speed
LEVEL_DEG = 10.0  # [CFG] read-out band: level ground
UPRIGHT_DEG = 60.0  # [CFG] read-outs: past this the robot is down, not holding
LOG_COLS = ("hold_s", "level_s", "level_speed", "tilted_s", "tilted_speed", "free_s")


def motion_excess(v_xy: torch.Tensor, w_z: torch.Tensor, free: torch.Tensor,
                  free_speed: float = FREE_SPEED_MPS, yaw_radius: float = YAW_RADIUS_M) -> torch.Tensor:
    """(N,) base speed |v_xy| + yaw_radius * |w_z|, with the first free_speed m/s of |v_xy| free where `free`."""
    speed = torch.linalg.norm(v_xy, dim=-1)
    lin = torch.where(free, (speed - free_speed).clamp(min=0.0), speed)
    return lin + yaw_radius * w_z.abs()


def hold_bins(tilt_deg: torch.Tensor, holding: torch.Tensor, free: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """(hold, level, tilted, released) masks of the read-outs (module docstring)."""
    h = holding & (tilt_deg < UPRIGHT_DEG)
    return h, h & (tilt_deg < LEVEL_DEG), h & (tilt_deg >= LEVEL_DEG) & ~free, h & free


def hold_motion(env) -> torch.Tensor:
    st = movement.state(env)
    robot = env.scene["robot"]
    v = _t(robot.data.root_lin_vel_b)[:, :2]
    w = _t(robot.data.root_ang_vel_b)[:, 2]
    gz = _t(robot.data.projected_gravity_b)[:, 2]
    _accumulate(env, st, v, gz)
    return motion_excess(v, w, st.free) * st.holding.float() * pose.upright_scale(gz)


def _accumulate(env, st, v: torch.Tensor, gz: torch.Tensor) -> None:
    """Decayed sums of LOG_COLS over all robots (no GPU sync); read by hold_log."""
    tilt = torch.rad2deg(torch.acos((-gz).clamp(-1.0, 1.0)))
    h, level, tilted, free = hold_bins(tilt, st.holding, st.free)
    speed = torch.linalg.norm(v, dim=-1)
    f = lambda m: m.float()  # noqa: E731
    vals = torch.stack([f(h).sum(), f(level).sum(), (speed * f(level)).sum(), f(tilted).sum(),
                        (speed * f(tilted)).sum(), f(free).sum()]) * env.step_dt
    acc = getattr(env, "_roboforge_hold_acc", None)
    env._roboforge_hold_acc = vals if acc is None else acc * C.LOG_DECAY + vals


def hold_rates(acc: list[float]) -> dict[str, float]:
    """Curriculum/hold/* from the LOG_COLS sums."""
    k = {c: acc[i] for i, c in enumerate(LOG_COLS)}

    def r(num, den):
        return k[num] / max(k[den], 1e-9)

    return {"speed_level_mps": r("level_speed", "level_s"), "speed_tilted_mps": r("tilted_speed", "tilted_s"),
            "tilted_pct": 100.0 * r("tilted_s", "hold_s"), "free_pct": 100.0 * r("free_s", "hold_s")}


def hold_log(env, env_ids) -> dict[str, float]:
    acc = getattr(env, "_roboforge_hold_acc", None)
    return {} if acc is None else hold_rates(acc.tolist())


def apply(cfg) -> None:
    """The change (module docstring) on an AllTerrain cfg (all_terrain.apply done). Set cfg.move_hold_free_tilt_deg
    and cfg.move_hold_free_after_s on the class (movement.MoveState reads them)."""
    from isaaclab.managers import CurriculumTermCfg as CurrTerm
    from isaaclab.managers import RewardTermCfg as RewTerm

    cfg.rewards.hold_motion = RewTerm(func=hold_motion, weight=HOLD_MOTION_WEIGHT)
    p = cfg.curriculum.posture.params
    p["from_weights"], p["iterations"] = None, 0  # full weights from the start, as model_7000 trained them
    cfg.curriculum.hold = CurrTerm(func=hold_log)
