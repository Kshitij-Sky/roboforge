"""Movement rewards for the flat-ground stage (Sky 2026-12-06). Any terrain; trained first on a plane.

Why: the diagonal stair-climb run (b2w_stairs_climb_physx, model_15300) climbs every riser Sky tried,
but (Sky, playback) it drops into a low knees-bent stance on any movement command, yaws by pitching
one leg outside the stance and spinning a tilted wheel, refuses to descend (turns round to climb
again) and, with no command on a slope, rolls down until it can hold its pose. Measured
[MEAS, torque_probe]: rear knee +45% at 1 m/s on flat, rear thigh RMS 54-60% of peak while climbing,
rear wheels at 78% of peak RMS standing still.

Sky's plan: fine-tune model_15300 on flat + rough ground (task RoboForge-Velocity-Move-B2W-v0) to
hold the pose and learn the yaw, then fine-tune that onto stairs (descent, holding on a slope).
Wanted here:
  hold still     no command: stay where it is, without fighting itself (wheels idle)
  pose           keep the standing pose while moving too, except a leg that is lifted or blocked
  stepping yaw   every turn (in place or while driving) by diagonal stepping, not wheel spin: for
                 yaw left, FL and RR lift and land further round the body in the turn direction
                 (outward allowed, not required), then FR and RL; lifted legs only ever a diagonal

Terms:
  move_hold        - metres the base drifted from where the command went to zero (+ HOLD_YAW_M per
                     radian of heading drift), capped at HOLD_CAP_M; anchored afresh at each stop
  move_hold_effort - sum over wheels of (wheel torque / its limit)^2 while holding: wheels at rest
  yaw_wheel_spread - sum over wheels of |spin - mean spin of the four| while yaw is commanded:
                     driving straight spins all four alike; skid-steer or one tilted wheel does not
  yaw_scrub        - sum over wheels in contact of the speed along the wheel's axle while yaw is
                     commanded: a wheel dragged sideways is turning the robot on friction
  yaw_step         + per touchdown of a lifted wheel while yaw is commanded: how far the foot moved
                     round the base, in the base frame, in the commanded turn direction, from
                     liftoff to touchdown (+-STEP_CAP_M per step, so stepping back undoes it)
  side_drag        - yaw_scrub's sideways wheel drag while NO turn is commanded (All-terrain v1, Sky
                     2026-12-06: model_17300 drags its wheels on small side-step and yaw commands and steps
                     only on big ones); with yaw_scrub, drag is priced at all times
  side_step        + per touchdown of a lifted wheel while a sideways command (|vy| >= CMD_MIN) is given:
                     how far it moved sideways in the base frame, in the commanded direction, from liftoff
                     to touchdown (+-STEP_CAP_M per step); paid no faster than the commanded sideways speed
                     (stair_climb.speed_cap). Equal weight to side_drag: lift-and-drag-back breaks even
  diagonal, air_time  stair_climb's two terms without its stairs-tile gate: non-diagonal lifted
                      pairs; wheel air time beyond 0.3 s
  Penalty gate: move_hold, move_hold_effort, yaw_wheel_spread, yaw_scrub, side_drag, diagonal and
                      air_time apply only while upright unless the env cfg turns penalty_upright_gate off
                      (All-terrain v2: at any tilt; see stair_climb). yaw_step and side_step keep the gate.
  joint_pos_penalty   robot_lab's posture penalty with lifted or blocked legs left out and the hip
                      (splay) joints left out while yaw is commanded; weight POSE_WEIGHT

Every threshold and weight is [CFG], set by reasoning; the step and scrub terms are pure functions
tested in tests/test_movement.py.

TensorBoard (curriculum term ``behaviour``, All-terrain task, Sky 2026-12-06: "make sure we're
tracking all the behaviours we need"), under Curriculum/behaviour/, decayed like the climb log:
  hold_drift_m_<type>      mean drift from the hold anchor while holding, by assigned tile type
  away_pct_<type>          % of commanded-motion time facing more than 90 deg from the intended heading
                           (stair_climb.intended_heading): model_15300 turned round on down tiles. Flat is the
                           baseline (~25% for model_17300 [MEAS, pre-flight]: turning to each new heading
                           target takes time); turning round on stairs shows as stairs tiles above flat
  speed_ratio_<type>       speed along the command / commanded speed: above 1 overshoots
                           (model_17300 drove 1.39 m/s at 1.0 on flat [MEAS, gait_probe])
  base_height_moving_m, base_height_holding_m   base above the ground under it (height_scanner_base)
  rear_hip_deg_straight    mean |rear hip offset| while not turning (Sky: rear legs left splayed after a turn)
  yaw_rate_ratio, yaw_rate_err   robots given a yaw RATE (not heading control): achieved / commanded,
                           and mean |error| [rad/s] (model_17300 turned 5.9-6.0 rad/s at 1.0 [MEAS, gait_probe])
  side_err_left, side_err_right  mean |vy error| [m/s] under left / right sideways commands (Sky: the
                           right side-step was weaker at 18299)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from roboforge.tasks.locomotion import stair_climb as C
from roboforge.tasks.locomotion.stair_stepping import WHEELS, _t

BEH_COLS = ("robot_s", "hold_s", "drift", "move_s", "away_s", "speed_along", "speed_cmd", "h_move_s", "h_move",
            "h_hold_s", "h_hold", "straight_s", "rear_hip", "rate_s", "yaw_along", "yaw_cmd", "yaw_err",
            "left_s", "left_err", "right_s", "right_err")
SIDE_CMD_MIN = 0.2  # [CFG] |vy| command above this: a sideways command

CMD_MIN = 0.1  # [CFG] |v_xy| and |yaw| under this: no command (robot_lab's joint_pos_penalty threshold)
YAW_CMD_MIN = 0.2  # [CFG] yaw command above this [rad/s]: a turn, done by stepping
HOLD_CAP_M = 1.0  # [CFG] drift stops growing here
HOLD_YAW_M = 0.3  # [CFG] metres of drift per radian of heading drift (half the 0.66 m wheelbase [URDF])
STEP_CAP_M = 0.15  # [CFG] most foot travel paid per step, either sign
WHEEL_TAU_MAX = 20.0  # [URDF] B2-W wheel effort limit, N*m; other robots set env cfg move_wheel_tau_max
# [CFG] robot_lab's -1.0 x 2.5. At -1.0 the crouch on the move cost 1.5/s in b2w_stairs_climb_physx at
# 15 000 [MEAS, TensorBoard] while linear tracking paid 1.29/s and yaw tracking 0.50/s: cheaper than what
# it bought. x2.5 prices the same crouch at 3.75/s, above what linear tracking pays. The standing scale
# (robot_lab's 5x) is unchanged, so standing becomes 12.5 per radian of offset.
POSE_WEIGHT = -2.5

WEIGHTS = {  # [CFG] Sky 2026-12-06 movement set
    # 0.5 m of drift costs 2.5/s for as long as it stays there: more than the posture penalty saved by
    # rolling to flat ground (standing scale 5 x a 0.3-0.5 rad leg offset on a stair, 1.5-2.5/s)
    "move_hold": -5.0,
    # four wheels at their limit cost 4/s; model_15300 standing (rear 78%, front 54% RMS) ~1.8/s
    "move_hold_effort": -1.0,
    # model_15300 turning in place at 1 rad/s [MEAS, turn_probe]: 0.53 rad/s reached (0.62/s of yaw
    # tracking), front-right wheel splayed and spinning +14.9 rad/s, spread 23 rad/s, 0.80 m/s of sideways
    # drag summed over wheels in contact. These two price that trick at 2.3 + 1.6 = 3.9/s, ~6x its pay.
    "yaw_wheel_spread": -0.1,  # per rad/s of spread
    "yaw_scrub": -2.0,  # per m/s of sideways wheel drag, summed over wheels in contact
    "yaw_step": 2.0,  # per metre of foot travel round the base: a 0.1 m step pays 0.2
    "diagonal": -2.0,  # stair_climb's, per non-diagonal lifted pair per second
    "air_time": -2.0,  # stair_climb's, per wheel-second of air beyond 0.3 s
}


SIDE_WEIGHTS = {  # [CFG] All-terrain v1 (Sky 2026-12-06), added by add_side_terms, not by add_terms
    "side_drag": -2.0,  # per m/s of sideways wheel drag, wheels in contact, no turn commanded: yaw_scrub's
    "side_step": 2.0,  # per metre a lifted wheel moved sideways in the commanded direction: yaw_step's
}


# --------------------------------------------------------------------------- pure state machines

@dataclass
class Hold:
    anchor_xy: torch.Tensor  # (N, 2) base position where the command went to zero
    anchor_yaw: torch.Tensor  # (N,)
    was_holding: torch.Tensor  # (N,) bool
    t_hold: torch.Tensor  # (N,) seconds since holding started

    @classmethod
    def zeros(cls, n: int, device="cpu") -> Hold:
        return cls(torch.zeros(n, 2, device=device), torch.zeros(n, device=device),
                   torch.zeros(n, dtype=torch.bool, device=device), torch.zeros(n, device=device))


def hold_step(h: Hold, *, xy: torch.Tensor, yaw: torch.Tensor, holding: torch.Tensor,
              fresh: torch.Tensor, settle_s: float = 0.0, dt: float = 0.02,
              release: torch.Tensor | None = None) -> torch.Tensor:
    """(N,) drift from the anchor while holding (0 otherwise). The anchor is set when holding starts and
    follows the robot for ``settle_s`` (braking to a stop is not drift; creeping or rolling after is), and
    wherever ``release`` (N,) is set (the hold task's slow descent past a steady tilt: hold.py)."""
    start = holding & (~h.was_holding | fresh)
    h.t_hold = torch.where(start, torch.zeros_like(h.t_hold), h.t_hold + dt)
    follow = start | (holding & (h.t_hold < settle_s))
    if release is not None:
        follow = follow | (holding & release)
    h.anchor_xy = torch.where(follow[:, None], xy, h.anchor_xy)
    h.anchor_yaw = torch.where(follow, yaw, h.anchor_yaw)
    h.was_holding = holding.clone()
    dyaw = torch.atan2(torch.sin(yaw - h.anchor_yaw), torch.cos(yaw - h.anchor_yaw)).abs()
    drift = torch.linalg.norm(xy - h.anchor_xy, dim=-1) + HOLD_YAW_M * dyaw
    return torch.where(holding, drift.clamp(max=HOLD_CAP_M), torch.zeros_like(drift))


def tilt_timer(t: torch.Tensor, *, tilted: torch.Tensor, holding: torch.Tensor, dt: float) -> torch.Tensor:
    """(N,) seconds the robot has held a zero command while tilted, without a break (either ends it: 0)."""
    return torch.where(holding & tilted, t + dt, torch.zeros_like(t))


@dataclass
class Steps:
    in_air: torch.Tensor  # (N, W) bool: off the ground this step
    was_lifted: torch.Tensor  # (N, W) bool: lifted (not just flicker) at some point this stretch
    lo: torch.Tensor  # (N, W, 2) base-frame wheel position at liftoff

    @classmethod
    def zeros(cls, n: int, wheels: int = len(WHEELS), device="cpu") -> Steps:
        b = torch.zeros(n, wheels, dtype=torch.bool, device=device)
        return cls(b, b.clone(), torch.zeros(n, wheels, 2, device=device))


def step_track(s: Steps, *, r_body: torch.Tensor, contact: torch.Tensor, lifted: torch.Tensor,
               yaw_cmd: torch.Tensor, fresh: torch.Tensor) -> torch.Tensor:
    """(N, W) metres each wheel moved round the base in the commanded turn direction, paid at touchdown.

    r_body (N, W, 2): wheel centres relative to the base, base frame. A stretch counts only if the
    wheel was lifted (above its support height), so contact flicker on flat ground pays nothing.
    """
    air = ~contact & ~fresh[:, None]
    start = air & ~s.in_air
    s.lo = torch.where(start[..., None], r_body, s.lo)
    s.was_lifted = torch.where(start, lifted, s.was_lifted | (air & lifted))
    land = contact & s.in_air & s.was_lifted & ~fresh[:, None]
    mid = 0.5 * (r_body + s.lo)
    tang = torch.stack([-mid[..., 1], mid[..., 0]], dim=-1)  # z x r: counter-clockwise round the base
    tang = tang / torch.linalg.norm(tang, dim=-1, keepdim=True).clamp(min=1e-6)
    sign = torch.sign(yaw_cmd) * (yaw_cmd.abs() > YAW_CMD_MIN)
    along = ((r_body - s.lo) * tang).sum(-1).clamp(-STEP_CAP_M, STEP_CAP_M) * sign[:, None]
    s.in_air = air
    s.was_lifted = s.was_lifted & air
    return torch.where(land, along, torch.zeros_like(along))


def side_step_track(s: Steps, *, r_body: torch.Tensor, contact: torch.Tensor, lifted: torch.Tensor,
                    vy_cmd: torch.Tensor, fresh: torch.Tensor) -> torch.Tensor:
    """(N, W) metres each wheel moved sideways (base y) in the commanded sideways direction, liftoff to
    touchdown, paid at touchdown; lifted stretches only (a dragged wheel pays nothing), +-STEP_CAP_M."""
    air = ~contact & ~fresh[:, None]
    start = air & ~s.in_air
    s.lo = torch.where(start[..., None], r_body, s.lo)
    s.was_lifted = torch.where(start, lifted, s.was_lifted | (air & lifted))
    land = contact & s.in_air & s.was_lifted & ~fresh[:, None]
    sign = torch.sign(vy_cmd) * (vy_cmd.abs() >= CMD_MIN)
    along = (r_body[..., 1] - s.lo[..., 1]).clamp(-STEP_CAP_M, STEP_CAP_M) * sign[:, None]
    s.in_air = air
    s.was_lifted = s.was_lifted & air
    return torch.where(land, along, torch.zeros_like(along))


def wheel_joints(joint_names, wheel_joint_names=None) -> list[str]:
    """The wheel joints, one per leg in WHEELS order: from the task's wheel_joint_names (generic tasks) or
    robot_lab's B2-W naming (<leg>_foot_joint)."""
    pool = list(wheel_joint_names) if wheel_joint_names else [f"{w}_foot_joint" for w in WHEELS]
    out = []
    for w in WHEELS:
        m = [n for n in pool if n.startswith(f"{w}_") and n in joint_names]
        if len(m) != 1:
            raise ValueError(f"wheel joint of leg {w}: {len(m)} candidates ({m})")
        out.append(m[0])
    return out


def wheel_spin_spread(spin: torch.Tensor) -> torch.Tensor:
    """(N,) sum over wheels of |spin - mean spin|: zero when all four roll alike."""
    return (spin - spin.mean(dim=1, keepdim=True)).abs().sum(dim=1)


def scrub(v_axle: torch.Tensor, contact: torch.Tensor) -> torch.Tensor:
    """(N,) sum over wheels in contact of the wheel-centre speed along the axle (sideways drag)."""
    return (v_axle.abs() * contact.float()).sum(dim=1)


def behaviour_rates(acc: torch.Tensor, types: tuple[str, ...]) -> dict[str, float]:
    """Curriculum/behaviour/* from the decayed sums acc (T, len(BEH_COLS)) (one GPU sync)."""
    k = {c: i for i, c in enumerate(BEH_COLS)}
    tot = acc.sum(0)

    def r(num, den, a=acc):
        return a[..., k[num]] / a[..., k[den]].clamp(min=1e-9)

    vec = torch.cat([r("drift", "hold_s"), 100.0 * r("away_s", "move_s"), r("speed_along", "speed_cmd"),
                     torch.stack([r("h_move", "h_move_s", tot), r("h_hold", "h_hold_s", tot),
                                  torch.rad2deg(r("rear_hip", "straight_s", tot)), r("yaw_along", "yaw_cmd", tot),
                                  r("yaw_err", "rate_s", tot), r("left_err", "left_s", tot),
                                  r("right_err", "right_s", tot)])])
    keys = ([f"hold_drift_m_{t}" for t in types] + [f"away_pct_{t}" for t in types]
            + [f"speed_ratio_{t}" for t in types]
            + ["base_height_moving_m", "base_height_holding_m", "rear_hip_deg_straight", "yaw_rate_ratio",
               "yaw_rate_err", "side_err_left", "side_err_right"])
    return dict(zip(keys, vec.tolist()))


# --------------------------------------------------------------------------- env glue

def _quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate v by the inverse of unit quaternion q (w, x, y, z); broadcasts over leading dims."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v - w * t + torch.cross(xyz, t, dim=-1)


def _quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


class MoveState:
    """Per-env state shared by the movement terms, advanced once per env step."""

    def __init__(self, env, command_name: str = "base_velocity"):
        robot = env.scene["robot"]
        # the task's wheel links and joints (robot_lab's B2-W: *_foot, *_foot_joint; generic tasks: the package's)
        feet = C.wheel_bodies(robot.body_names, getattr(env.cfg, "foot_link_name", ".*_foot"))
        self.command_name = command_name
        self.body_ids = robot.find_bodies(feet, preserve_order=True)[0]
        names = list(robot.joint_names)
        self.wheel_j = [names.index(n) for n in wheel_joints(names, getattr(env.cfg, "wheel_joint_names", None))]
        self.wheel_tau_max = float(getattr(env.cfg, "move_wheel_tau_max", WHEEL_TAU_MAX))
        self.hip_j = [j for j, n in enumerate(names) if n.endswith("_hip_joint")]
        n, dev = env.num_envs, env.device
        self.hold = Hold.zeros(n, dev)
        self.settle_s = float(getattr(env.cfg, "move_hold_settle_s", 0.0))  # All-terrain: HOLD_SETTLE_S
        # hold task (hold.py): past this body tilt for free_after_s at zero command, the hold is released (0: never)
        self.free_tilt_cos = math.cos(math.radians(float(getattr(env.cfg, "move_hold_free_tilt_deg", 0.0) or 90.0)))
        self.free_on = float(getattr(env.cfg, "move_hold_free_tilt_deg", 0.0)) > 0.0
        self.free_after_s = float(getattr(env.cfg, "move_hold_free_after_s", 0.0))
        self.steps = Steps.zeros(n, device=dev)
        self.side_steps = Steps.zeros(n, device=dev)
        self.step = -1
        self.started = False
        z = torch.zeros(n, device=dev)
        self.drift, self.spread, self.scrub, self.effort = z.clone(), z.clone(), z.clone(), z.clone()
        self.step_pay = torch.zeros(n, len(WHEELS), device=dev)
        self.side_pay = torch.zeros(n, len(WHEELS), device=dev)
        self.side_cap = torch.ones(n, device=dev)
        self.holding = torch.zeros(n, dtype=torch.bool, device=dev)
        self.t_tilt = z.clone()  # seconds at zero command past the free tilt, without a break
        self.free = torch.zeros(n, dtype=torch.bool, device=dev)  # hold released (slow descent allowed)
        self.yawing = torch.zeros(n, dtype=torch.bool, device=dev)
        self.upright = torch.zeros(n, dtype=torch.bool, device=dev)
        self.pen_on = torch.ones(n, dtype=torch.bool, device=dev)  # penalties apply (stair_climb penalty gate)
        self.rear_hip_j = [names.index(f"{w}_hip_joint") for w in ("RL", "RR")]
        self.beh_acc = None  # (T, len(BEH_COLS)) decayed sums, made on the first advance (tile types known)

    def advance(self, env) -> None:
        robot = env.scene["robot"]
        cl = C.state(env)  # contacts, lifted wheels, upright (advanced once per step too)
        cmd = env.command_manager.get_command(self.command_name)
        fresh = env.episode_length_buf <= 1
        if not self.started:  # RSL-RL starts at random episode lengths (see stair_climb.ClimbState)
            fresh = torch.ones_like(fresh)
            self.started = True
        self.holding = (torch.linalg.norm(cmd[:, :2], dim=1) < CMD_MIN) & (cmd[:, 2].abs() < CMD_MIN)
        self.yawing = cmd[:, 2].abs() > YAW_CMD_MIN
        self.upright = cl.upright
        self.pen_on = cl.pen_on

        root_q = _t(robot.data.root_quat_w)
        root_p = _t(robot.data.root_pos_w)
        if self.free_on:
            tilted = -_t(robot.data.projected_gravity_b)[:, 2] <= self.free_tilt_cos
            self.t_tilt = tilt_timer(self.t_tilt, tilted=tilted & ~fresh, holding=self.holding, dt=env.step_dt)
            self.free = self.t_tilt >= self.free_after_s
        self.drift = hold_step(self.hold, xy=root_p[:, :2], yaw=_t(robot.data.heading_w), holding=self.holding,
                               fresh=fresh, settle_s=self.settle_s, dt=env.step_dt,
                               release=self.free if self.free_on else None)

        wheel_p = _t(robot.data.body_pos_w)[:, self.body_ids]
        q4 = root_q[:, None].expand(-1, len(WHEELS), -1)
        r_body = _quat_rotate_inverse(q4, wheel_p - root_p[:, None])[..., :2]
        sensor = env.scene.sensors["contact_forces"]
        f = _t(sensor.data.net_normal_forces_w)[:, cl.sensor_ids]
        contact = torch.linalg.norm(f, dim=-1) >= C.CONTACT_N
        self.step_pay = step_track(self.steps, r_body=r_body, contact=contact, lifted=cl.out.lifted,
                                   yaw_cmd=cmd[:, 2], fresh=fresh)
        self.side_pay = side_step_track(self.side_steps, r_body=r_body, contact=contact, lifted=cl.out.lifted,
                                        vy_cmd=cmd[:, 1], fresh=fresh)
        vy_along = _t(robot.data.root_lin_vel_b)[:, 1] * torch.sign(cmd[:, 1])
        self.side_cap = C.speed_cap(vy_along, cmd[:, 1].abs())

        spin = _t(robot.data.joint_vel)[:, self.wheel_j]
        self.spread = wheel_spin_spread(spin)
        wheel_q = _t(robot.data.body_quat_w)[:, self.body_ids]
        axle = _quat_rotate(wheel_q, torch.tensor([0.0, 1.0, 0.0], device=wheel_q.device).expand_as(wheel_p))
        bv = getattr(robot.data, "body_lin_vel_w", None)
        v_w = _t(bv if bv is not None else robot.data.body_link_lin_vel_w)[:, self.body_ids]
        self.scrub = scrub((v_w * axle).sum(-1), contact)
        tau = _t(robot.data.applied_torque)[:, self.wheel_j]
        self.effort = (tau / self.wheel_tau_max).pow(2).sum(dim=1)
        self._log_behaviour(env, cl, cmd, root_p)

    def _log_behaviour(self, env, cl, cmd, root_p) -> None:
        """Accumulate the Curriculum/behaviour/* sums (module docstring). Changes no reward."""
        robot = env.scene["robot"]
        if self.beh_acc is None:
            self.beh_acc = torch.zeros(len(cl.types), len(BEH_COLS), device=root_p.device)
        term = env.command_manager.get_term(self.command_name)
        dt = env.step_dt
        up = self.upright & ~cl.fresh
        v_b = _t(robot.data.root_lin_vel_b)[:, :2]
        w_z = _t(robot.data.root_ang_vel_b)[:, 2]
        speed_cmd = torch.linalg.norm(cmd[:, :2], dim=1)
        moving = up & (speed_cmd >= SIDE_CMD_MIN)
        holding = up & self.holding
        if cl.intended:
            d = _t(robot.data.heading_w) - cl.psi_intended
            away = torch.atan2(torch.sin(d), torch.cos(d)).abs() > torch.pi / 2
        else:
            away = torch.zeros_like(moving)
        sensor = env.scene.sensors.get("height_scanner_base") if hasattr(env.scene.sensors, "get") else None
        if sensor is not None:
            h = root_p[:, 2] - _t(sensor.data.ray_hits_w)[..., 2].nan_to_num(nan=0.0).mean(dim=1)
            has_h = torch.ones_like(moving)
        else:
            h, has_h = torch.zeros_like(root_p[:, 2]), torch.zeros_like(moving)
        straight = up & ~self.yawing
        q = _t(robot.data.joint_pos)[:, self.rear_hip_j] - _t(robot.data.default_joint_pos)[:, self.rear_hip_j]
        rate = up & ~term.is_heading_env & ~term.is_standing_env & self.yawing
        sign = torch.sign(cmd[:, 2])
        left, right = up & (cmd[:, 1] > SIDE_CMD_MIN), up & (cmd[:, 1] < -SIDE_CMD_MIN)
        vy_err = (v_b[:, 1] - cmd[:, 1]).abs()
        f = lambda m: m.float()  # noqa: E731
        vals = torch.stack([
            torch.ones_like(h), f(holding), self.drift * f(holding), f(moving), f(moving & away),
            (v_b * cl.cmd_dir_b).sum(1) * f(moving), speed_cmd * f(moving), f(moving & has_h), h * f(moving & has_h),
            f(holding & has_h), h * f(holding & has_h), f(straight), q.abs().mean(1) * f(straight), f(rate),
            w_z * sign * f(rate), cmd[:, 2].abs() * f(rate), (w_z - cmd[:, 2]).abs() * f(rate),
            f(left), vy_err * f(left), f(right), vy_err * f(right)], dim=-1) * dt
        self.beh_acc = C.log_accumulate(self.beh_acc, cl.assigned_type(env), vals)

    def log(self, env) -> dict[str, float]:
        return {} if self.beh_acc is None else behaviour_rates(self.beh_acc, C.state(env).types)


def state(env) -> MoveState:
    st = getattr(env, "_roboforge_move", None)
    if st is None:
        st = env._roboforge_move = MoveState(env)
    if st.step != env.common_step_counter:
        st.advance(env)
        st.step = env.common_step_counter
    return st


# --------------------------------------------------------------------------- reward terms

def move_hold(env) -> torch.Tensor:
    st = state(env)
    return st.drift * st.pen_on.float()


def move_hold_effort(env) -> torch.Tensor:
    st = state(env)
    return st.effort * (st.holding & st.pen_on).float()


def yaw_wheel_spread(env) -> torch.Tensor:
    st = state(env)
    return st.spread * (st.yawing & st.pen_on).float()


def yaw_scrub(env) -> torch.Tensor:
    st = state(env)
    return st.scrub * (st.yawing & st.pen_on).float()


def side_drag(env) -> torch.Tensor:
    st = state(env)
    return st.scrub * (~st.yawing & st.pen_on).float()


def side_step(env) -> torch.Tensor:
    st = state(env)
    return st.side_pay.sum(dim=1) * st.side_cap * st.upright.float() / env.step_dt


def yaw_step(env) -> torch.Tensor:
    st = state(env)
    return st.step_pay.sum(dim=1) * st.upright.float() / env.step_dt


def move_diagonal(env) -> torch.Tensor:
    cl = C.state(env)
    return C.diagonal_violations(cl.out.lifted) * (cl.pen_on & ~cl.fresh).float()


def move_air_time(env) -> torch.Tensor:
    cl = C.state(env)
    return cl.out.air_excess.sum(dim=1) * (cl.pen_on & ~cl.fresh).float()


def joint_pos_penalty_move(env, command_name: str, asset_cfg, stand_still_scale: float,
                           velocity_threshold: float, command_threshold: float) -> torch.Tensor:
    """stair_climb's posture penalty (lifted or blocked legs left out) with the hips left out while
    yaw is commanded: splaying a leg outward to turn is allowed, crouching is not."""
    asset = env.scene[asset_cfg.name]
    st, cl = state(env), C.state(env)
    ids = asset_cfg.joint_ids
    if isinstance(ids, slice):
        ids = list(range(asset.num_joints))[ids]
    cmd = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
    body_vel = torch.linalg.norm(_t(asset.data.root_lin_vel_b)[:, :2], dim=1)
    dq = _t(asset.data.joint_pos)[:, ids] - _t(asset.data.default_joint_pos)[:, ids]
    legs = [cl.joint_leg.get(j) for j in ids]
    if any(lg is not None for lg in legs):
        cols = torch.tensor([lg if lg is not None else 0 for lg in legs], device=dq.device)
        is_leg = torch.tensor([lg is not None for lg in legs], device=dq.device)
        dq = dq * ~(cl.out.exempt[:, cols] & is_leg)
    is_hip = torch.tensor([j in st.hip_j for j in ids], device=dq.device)
    dq = dq * ~(st.yawing[:, None] & is_hip)
    running = torch.linalg.norm(dq, dim=1)
    reward = torch.where(torch.logical_or(cmd > command_threshold, body_vel > velocity_threshold),
                         running, stand_still_scale * running)
    reward *= torch.clamp(-_t(asset.data.projected_gravity_b)[:, 2], 0, 0.7) / 0.7
    return reward


def behaviour_log(env, env_ids) -> dict[str, float]:
    """Curriculum term that changes nothing: Curriculum/behaviour/<key> (module docstring)."""
    st = getattr(env, "_roboforge_move", None)
    return {} if st is None else st.log(env)


TERMS = {"move_hold": move_hold, "move_hold_effort": move_hold_effort, "yaw_wheel_spread": yaw_wheel_spread,
         "yaw_scrub": yaw_scrub, "yaw_step": yaw_step, "diagonal": move_diagonal, "air_time": move_air_time}


def add_side_terms(cfg, weights: dict[str, float] | None = None) -> None:
    """Add side_drag and side_step (All-terrain v1) at SIDE_WEIGHTS."""
    from isaaclab.managers import RewardTermCfg as RewTerm

    w = {**SIDE_WEIGHTS, **(weights or {})}
    cfg.rewards.side_drag = RewTerm(func=side_drag, weight=w["side_drag"])
    cfg.rewards.side_step = RewTerm(func=side_step, weight=w["side_step"])


def add_terms(cfg, weights: dict[str, float] | None = None, pose_weight: float = POSE_WEIGHT) -> None:
    """Add the movement terms, swap in the movement posture penalty at pose_weight."""
    from isaaclab.managers import RewardTermCfg as RewTerm

    w = {**WEIGHTS, **(weights or {})}
    for name, func in TERMS.items():
        setattr(cfg.rewards, name, RewTerm(func=func, weight=w[name]))
    cfg.rewards.joint_pos_penalty.func = joint_pos_penalty_move
    cfg.rewards.joint_pos_penalty.weight = pose_weight

