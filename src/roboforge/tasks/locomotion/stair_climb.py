"""Diagonal stair-climb rewards (Sky 2026-12-05). Stairs tiles only.

Why: on robot_lab's task the B2-W backs off when a riser pushes on a wheel. The first stepping
rewards (stair_stepping.py, run b2w_stairs_step_physx) stopped the back-off but were farmed: lift
paid per latch, and a new latch started each time a wheel dropped back and was pushed again, so
the policy pumped its legs. Probe of that run's model_9999 on PhysX [MEAS, stair_probe] against
its baseline: lift 26.8 vs 4.0 m/min on up tiles, 0.31 m lifted per "step-up" (the 0.30 m cap
every time), 44 "step-ups"/min on DOWN tiles where there is nothing to climb, posture penalty
-1.0 vs -0.57 /s; speed against the command 0.009 vs 0.112 m/s (the reverse penalty worked).

Sky's behaviour: do not back off; when a riser blocks a wheel, lift that leg until the riser is
cleared and climb; keep diagonal support: while front-left is lifted, front-right and rear-left
stay down (rear-right may lift too if it has a step to climb), then the other diagonal.

Nothing here can be farmed in place. Every payout is a per-wheel high-water mark above that
wheel's ANCHOR, the tread it last stood on; the anchor moves only after the base has covered
ADVANCE_M of NEW ground along the commanded direction (a progress high-water mark, so backing up
and coming back does not count) and the wheel is neither blocked nor lifted. Lifting and
dropping, rocking on a nosing, or backing off and re-approaching pays nothing new.

Per wheel:
  supported  vertical force > SUPPORT_N and not pressed against a face (< RELEASE_N); the
             wheel-centre height then is its support height
  lifted     no contact (force < CONTACT_N) and the wheel centre > LIFTED_M above its support
             height. Rolling off a step edge falls BELOW the support height: not lifted
  blocked    the terrain pushes on the wheel against the commanded travel direction with more
             than BLOCK_N of normal force (the latch from stair_stepping: ends when the wheel
             stands again, after MAX_LATCH_S, or when the command stops)

Terms (zero off the stairs tiles; joint_pos_penalty is robot_lab's there):
  stair_climb     + metres a wheel's support height rose above its anchor (new highs only), capped
                  at one riser of that row plus CLEARANCE_M
  stair_lift      + metres a BLOCKED wheel rose above its anchor (new highs only), same cap: lift
                  until the riser is cleared, no further
  stair_diagonal  - pairs of lifted wheels that are not a diagonal (FL+FR, RL+RR, FL+RL, FR+RR)
  stair_reverse   - base speed against the commanded direction, m/s
  stair_descend   + metres a wheel's support height fell below its anchor (new lows only), same cap
                  (All-terrain task only, Sky 2026-12-06: model_15300 would not descend; nothing paid it)
  Penalty gate (env cfg penalty_upright_gate, default on; off in All-terrain v2, Sky 2026-12-07): the
                  penalties (stair_diagonal, stair_air_time, stair_reverse) apply only while upright
                  (-g_z > UPRIGHT_GZ) when on, at any tilt when off. The pays and the latch logic keep the
                  upright gate either way, so a tumbling robot is never paid. Why: robots spawn at random
                  orientations, and the scratch v1 policy righted itself only to just under the gate,
                  where the penalties were off [MEAS, experiments tracker].
  Speed cap (env cfg climb_speed_cap, All-terrain v1, Sky 2026-12-06): stair_climb and stair_descend x
                  speed_cap(), 1 up to the commanded speed and command / speed along it above, so the pay per
                  second stops growing past the command: no reward for rushing up or throwing itself down

Commanded direction. By default it is the command in the robot's own frame, so climbing pays
whichever way the robot faces: model_15300 turned round on down tiles and climbed back up (Sky,
2026-12-06). With ``climb_intended_heading`` set on the env cfg (All-terrain task) it is the command
in the INTENDED frame: the heading target for heading-controlled robots, and for robots given a
yaw rate, the heading at the last command resample integrated with the commanded rate. Facing
away no longer counts as progress, and stair_reverse costs speed against that direction.
  stair_air_time  - per wheel, seconds off the ground beyond AIR_GRACE_S (Sky: scale the riser and
                  regain contact at once), capped at AIR_CAP_S; grows the longer a wheel stays up
  joint_pos_penalty  robot_lab's posture penalty with a blocked or lifted wheel's leg left out

TensorBoard (curriculum term `climb`, Sky 2026-12-05: the plateau at level ~6.5 could not be read
from the mean level or from the episode rewards), under Curriculum/climb/:
  level_<type>             mean curriculum row of the robots assigned to each tile type (up, down):
                           Curriculum/terrain_levels averages the two
  climb_m_per_min_<type>   metres climbed (paid, summed over the four wheels) per robot-minute, by
                           the robot's assigned tile type; scripts/climb_probe.py reports the same unit
  diag_s_per_min_<type>    non-diagonal lifted pair-seconds per robot-minute, by assigned tile type:
                           down tiles have nothing to climb, so their lifts are not climbing steps
  diag_pairs_per_m         non-diagonal lifted pair-seconds (all tiles) per metre climbed: falls if the
                           gait changes (stair_diagonal also falls when the policy simply climbs less).
                           Counts overlaps, not the gait: at 2600 Sky saw it alternate diagonals while
                           this read ~1.07
  lift_per_climb           metres lifted per metre climbed: far above 1 means lift is being farmed
  descend_m_per_min_<type> metres descended (support height below the anchor, summed over the wheels) per
                           robot-minute, by assigned tile type
Rates are decayed sums over every robot and step (LOG_DECAY: about one RSL-RL iteration); ratios
stop at RATIO_CAP while almost nothing is climbed.

Every threshold and weight here is [CFG], set by reasoning, not measured; scripts/climb_probe.py
measures what the terms see.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch

from roboforge import terrains
from roboforge.tasks.locomotion.stair_stepping import (
    BLOCK_N,
    CMD_MIN,
    MAX_LATCH_S,
    RELEASE_N,
    STAIR_TILES,
    SUPPORT_N,
    UPRIGHT_GZ,
    WHEELS,
    _t,
    tile_index,
)

CONTACT_N = 1.0  # [CFG] robot_lab's contact threshold (feet_air_time)
LIFTED_M = 0.02  # [CFG] wheel centre this far above its support height and off the ground: lifted
ADVANCE_M = 0.15  # [CFG] new ground along the command before a wheel's anchor moves: half a 0.30 m tread
CLEARANCE_M = 0.03  # [CFG] lift paid up to one riser plus this
CAP_DEFAULT_M = 0.45  # [CFG] cap where the riser is unknown (no curriculum grid): 0.40 m riser + clearance
AIR_GRACE_S = 0.30  # [CFG] free air time per wheel: a free fall off a 0.40 m riser takes 0.29 s [WB]
AIR_CAP_S = 1.0  # [CFG] the excess air time stops growing here
LOG_DECAY = 0.96  # [CFG] per env step: logged rates average ~25 steps (an RSL-RL iteration is 24)
RATIO_CAP = 10.0  # [CFG] logged ratios stop here (nothing climbed yet: the denominator is ~0)
LOG_COLS = ("robot_s", "climb_m", "lift_m", "diag_ps", "descend_m")  # columns of the decayed sums, per tile type

FORBIDDEN = ((0, 1), (2, 3), (0, 2), (1, 3))  # FL+FR, RL+RR, FL+RL, FR+RR (WHEELS order)

WEIGHTS = {  # [CFG] Sky 2026-12-05 reward set
    "stair_climb": 5.0,  # per metre: a 0.115 m riser climbed by all four wheels pays 2.3
    "stair_lift": 2.0,  # per metre: at most (riser + 0.03) x 2 per wheel per riser, ~0.3 on row 0
    "stair_diagonal": -2.0,  # per non-diagonal lifted pair per second
    "stair_reverse": -2.0,  # per m/s against the command (stair_stepping's; cut back-off 0.112 -> 0.009 m/s)
    "stair_air_time": -2.0,  # per wheel-second of air beyond 0.3 s, per second: a wheel up 0.8 s costs 1.0/s by then
}


# --------------------------------------------------------------------------- the per-wheel state (pure torch)

@dataclass
class Climb:
    q: torch.Tensor  # (N,) base progress along the commanded direction this episode [m]
    q_anchor: torch.Tensor  # (N, W) progress when the anchor last moved [m]
    support_z: torch.Tensor  # (N, W) wheel-centre height when last supported [m]
    anchor_z: torch.Tensor  # (N, W) support height at the anchor [m]
    lift_best: torch.Tensor  # (N, W) highest paid lift above the anchor [m]
    climb_best: torch.Tensor  # (N, W) highest paid support height above the anchor [m]
    blocked: torch.Tensor  # (N, W) bool
    timer: torch.Tensor  # (N, W) time in the current latch [s]
    air_t: torch.Tensor  # (N, W) time off the ground, this stretch [s]
    descend_best: torch.Tensor  # (N, W) deepest paid support height below the anchor [m]
    anchored: torch.Tensor  # (N, W) bool: stood since the reset (the anchor is a tread, not the spawn height)

    @classmethod
    def zeros(cls, n: int, wheels: int = len(WHEELS), device="cpu") -> Climb:
        z = torch.zeros(n, wheels, device=device)
        b = torch.zeros(n, wheels, dtype=torch.bool, device=device)
        return cls(torch.zeros(n, device=device), z.clone(), z.clone(), z.clone(), z.clone(), z.clone(),
                   b.clone(), z.clone(), z.clone(), z.clone(), b.clone())


@dataclass
class ClimbOut:
    lift_gain: torch.Tensor  # (N, W) metres of new paid lift this step
    climb_gain: torch.Tensor  # (N, W) metres of new paid support height this step
    lifted: torch.Tensor  # (N, W) bool
    exempt: torch.Tensor  # (N, W) bool: leg left out of the posture penalty
    air_excess: torch.Tensor  # (N, W) seconds off the ground beyond AIR_GRACE_S, capped [s]
    descend_gain: torch.Tensor  # (N, W) metres of new paid descent this step


def climb_step(c: Climb, *, f_back, f_z, f_norm, wheel_z, dq, cap, active, fresh, dt) -> ClimbOut:
    """Advance every wheel by one env step. Reassigns ``c``'s fields (no in-place ops: RSL-RL steps
    the env in inference mode and these tensors were made outside it).

    f_back (N, W) normal force against the commanded travel direction [N]; f_z (N, W) vertical
    normal force [N]; f_norm (N, W) contact force magnitude [N]; wheel_z (N, W) wheel-centre height
    [m]; dq (N,) base displacement along the commanded direction this step [m]; cap (N,) most paid
    per anchor [m]; active (N,) on a stairs tile, moving command, upright; fresh (N,) first step
    after a reset.
    """
    fr, fw = fresh, fresh[:, None]
    zero = torch.zeros_like(wheel_z)
    c.q = torch.where(fr, torch.zeros_like(c.q), c.q + dq)
    c.q_anchor = torch.where(fw, zero, c.q_anchor)
    c.support_z = torch.where(fw, wheel_z, c.support_z)
    c.anchor_z = torch.where(fw, wheel_z, c.anchor_z)
    c.lift_best = torch.where(fw, zero, c.lift_best)
    c.climb_best = torch.where(fw, zero, c.climb_best)
    c.descend_best = torch.where(fw, zero, c.descend_best)
    c.blocked = c.blocked & ~fw
    c.timer = torch.where(fw, zero, c.timer)

    act = (active & ~fr)[:, None]
    capw = cap[:, None]
    supported = (f_z > SUPPORT_N) & (f_back < RELEASE_N)
    c.support_z = torch.where(supported, wheel_z, c.support_z)
    # Robots spawn a little above the ground: the anchor set at the reset is the spawn height until the
    # wheel first stands, so the landing would pay as descent (all-terrain pre-flight, 2026-12-06).
    first = supported & (~c.anchored | fw)
    c.anchor_z = torch.where(first, wheel_z, c.anchor_z)
    c.anchored = (c.anchored & ~fw) | supported
    air = (f_norm < CONTACT_N) & ~fw
    lifted = air & (wheel_z - c.support_z > LIFTED_M)
    c.air_t = torch.where(air, c.air_t + dt, zero)

    start = act & (f_back > BLOCK_N) & ~c.blocked
    c.blocked = c.blocked | start
    c.timer = torch.where(start, zero, c.timer) + dt * c.blocked

    rise = (wheel_z - c.anchor_z).clamp(min=0.0).minimum(capw)
    pay_lift = c.blocked & act
    lift_gain = torch.where(pay_lift, (rise - c.lift_best).clamp(min=0.0), zero)
    c.lift_best = torch.where(pay_lift, torch.maximum(c.lift_best, rise), c.lift_best)

    up = (c.support_z - c.anchor_z).clamp(min=0.0).minimum(capw)
    pay_climb = supported & act
    climb_gain = torch.where(pay_climb, (up - c.climb_best).clamp(min=0.0), zero)
    c.climb_best = torch.where(pay_climb, torch.maximum(c.climb_best, up), c.climb_best)
    down = (c.anchor_z - c.support_z).clamp(min=0.0).minimum(capw)
    descend_gain = torch.where(pay_climb, (down - c.descend_best).clamp(min=0.0), zero)
    c.descend_best = torch.where(pay_climb, torch.maximum(c.descend_best, down), c.descend_best)

    c.blocked = c.blocked & ~(supported | (c.timer > MAX_LATCH_S) | ~act)
    exempt = c.blocked | lifted

    move = (c.q[:, None] - c.q_anchor >= ADVANCE_M) & ~exempt  # new ground: the anchor moves
    c.q_anchor = torch.where(move, c.q[:, None].expand_as(c.q_anchor), c.q_anchor)
    c.anchor_z = torch.where(move, c.support_z, c.anchor_z)
    c.lift_best = torch.where(move, zero, c.lift_best)
    c.climb_best = torch.where(move, zero, c.climb_best)
    c.descend_best = torch.where(move, zero, c.descend_best)
    return ClimbOut(lift_gain, climb_gain, lifted, exempt, (c.air_t - AIR_GRACE_S).clamp(0.0, AIR_CAP_S),
                    descend_gain)


def intended_heading(psi_ref: torch.Tensor, *, heading: torch.Tensor, target: torch.Tensor,
                     use_target: torch.Tensor, yaw_cmd: torch.Tensor, reset: torch.Tensor,
                     dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(new psi_ref, intended heading), both (N,) [rad].

    psi_ref is the yaw-rate robots' reference: the actual heading at a reset or command resample,
    then advanced by the commanded rate. Heading-controlled robots (use_target) intend the target.
    """
    psi = torch.where(reset, heading, psi_ref + yaw_cmd * dt)
    psi = torch.atan2(torch.sin(psi), torch.cos(psi))
    return psi, torch.where(use_target, target, psi)


def penalty_on(upright: torch.Tensor, gated: bool) -> torch.Tensor:
    """(N,) bool: where the penalties apply. Upright robots only when gated, every robot when not
    (penalty gate, module docstring)."""
    return upright if gated else torch.ones_like(upright)


def speed_cap(v_along: torch.Tensor, v_cmd: torch.Tensor) -> torch.Tensor:
    """(N,) scale on climb / descent pay: 1 up to the commanded speed, v_cmd / v_along above it."""
    return (v_cmd / v_along.clamp(min=1e-6)).clamp(max=1.0)


def diagonal_violations(lifted: torch.Tensor) -> torch.Tensor:
    """(N,) number of lifted wheel pairs that are not a diagonal."""
    return sum((lifted[:, a] & lifted[:, b]).float() for a, b in FORBIDDEN)


def log_accumulate(acc: torch.Tensor, group: torch.Tensor, vals: torch.Tensor,
                   decay: float = LOG_DECAY) -> torch.Tensor:
    """Decayed sums per tile type: acc (T, len(LOG_COLS)), group (N,) type index, vals (N, len(LOG_COLS))."""
    return acc * decay + torch.zeros_like(acc).index_add_(0, group, vals.to(acc.dtype))


def log_rates(acc: torch.Tensor, level_sum: torch.Tensor, level_n: torch.Tensor,
              types: tuple[str, ...]) -> dict[str, float]:
    """The TensorBoard scalars from the decayed sums and the per-type curriculum rows (one GPU sync)."""
    tot = acc.sum(0)
    climb = tot[1].clamp(min=1e-9)
    vec = torch.cat([level_sum / level_n.clamp(min=1),
                     acc[:, 1] / acc[:, 0].clamp(min=1e-9) * 60.0,
                     acc[:, 3] / acc[:, 0].clamp(min=1e-9) * 60.0,
                     (tot[3] / climb).clamp(max=RATIO_CAP)[None], (tot[2] / climb).clamp(max=RATIO_CAP)[None],
                     acc[:, 4] / acc[:, 0].clamp(min=1e-9) * 60.0])
    keys = ([f"level_{t}" for t in types] + [f"climb_m_per_min_{t}" for t in types]
            + [f"diag_s_per_min_{t}" for t in types] + ["diag_pairs_per_m", "lift_per_climb"]
            + [f"descend_m_per_min_{t}" for t in types])
    return dict(zip(keys, vec.tolist()))


def riser_caps(gen_cfg) -> list[float]:
    """Per curriculum row: the tallest riser that row can draw plus CLEARANCE_M."""
    stairs = [s for s in gen_cfg.sub_terrains.values() if hasattr(s, "step_height_range")]
    if not stairs:
        return [CAP_DEFAULT_M] * gen_cfg.num_rows
    lo, hi = stairs[0].step_height_range
    d0, d1 = gen_cfg.difficulty_range
    rows = gen_cfg.num_rows
    top = [lo + (hi - lo) * min(1.0, d0 + (d1 - d0) * (r + 1) / rows) for r in range(rows)]
    return [t + CLEARANCE_M for t in top]


# --------------------------------------------------------------------------- env glue

def wheel_bodies(body_names, regex: str = ".*_foot") -> list[str]:
    """The wheel bodies, one per leg in WHEELS order: the bodies matching the task's foot_link_name (robot_lab's
    B2-W: '.*_foot'; the generic tasks: the package's wheel links, e.g. v1's '.*_wheel')."""
    hits = [n for n in body_names if re.fullmatch(regex, n)]
    out = []
    for w in WHEELS:
        m = [n for n in hits if n.startswith(f"{w}_")]
        if len(m) != 1:
            raise ValueError(f"wheel of leg {w}: {len(m)} bodies match {regex!r} ({m})")
        out.append(m[0])
    return out


class ClimbState:
    """Per-env state shared by the climb terms, advanced once per env step (first term to ask)."""

    def __init__(self, env, command_name: str = "base_velocity"):
        robot = env.scene["robot"]
        sensor = env.scene.sensors["contact_forces"]
        feet = wheel_bodies(robot.body_names, getattr(env.cfg, "foot_link_name", ".*_foot"))
        self.command_name = command_name
        self.body_ids = robot.find_bodies(feet, preserve_order=True)[0]
        self.sensor_ids = sensor.find_bodies(feet, preserve_order=True)[0]
        wheel_j = set(getattr(env.cfg, "wheel_joint_names", None)
                      or [n for n in robot.joint_names if n.endswith("_foot_joint")])
        self.joint_leg = {j: WHEELS.index(n[:2]) for j, n in enumerate(robot.joint_names)
                          if n[:2] in WHEELS and n not in wheel_j}
        self.dt = env.step_dt
        n = env.num_envs
        self.climb = Climb.zeros(n, device=env.device)
        self.step = -1
        self.started = False  # the first advance is fresh for every robot (see advance)
        self.stair_tile = None  # (rows, cols) bool; None: one plane or a random layout, every tile counts
        self.cap_row = None
        self.type_of_tile = None  # (rows, cols) index into self.types, for the TensorBoard split
        self.types: tuple[str, ...] = ("all",)
        gen = env.cfg.scene.terrain.terrain_generator
        origins = getattr(env.scene.terrain, "terrain_origins", None)
        if gen is not None and origins is not None and getattr(gen, "curriculum", False):
            layout = terrains.tile_layout(gen)
            self.stair_tile = torch.tensor([[k in STAIR_TILES for k in row] for row in layout], device=env.device)
            kinds = list(dict.fromkeys(k for row in layout for k in row))
            self.types = tuple(k.removeprefix("stairs_") for k in kinds)
            self.type_of_tile = torch.tensor([[kinds.index(k) for k in row] for row in layout], device=env.device)
            self.cap_row = torch.tensor(riser_caps(gen), device=env.device)
            self.size = tuple(float(s) for s in gen.size)
            self.corner = origins[0, 0, :2] - torch.tensor(self.size, device=env.device) / 2  # origins: tile centres
        self.prev_xy = _t(robot.data.root_pos_w)[:, :2].clone()
        zw = torch.zeros(n, len(WHEELS), device=env.device)
        self.out = ClimbOut(zw.clone(), zw.clone(), zw.bool(), zw.bool(), zw.clone(), zw.clone())
        self.on_stairs = torch.zeros(n, dtype=torch.bool, device=env.device)
        self.upright = torch.zeros(n, dtype=torch.bool, device=env.device)
        self.moving = torch.zeros(n, dtype=torch.bool, device=env.device)
        self.pen_on = torch.ones(n, dtype=torch.bool, device=env.device)  # penalties apply (penalty gate)
        self.pen_moving = torch.zeros(n, dtype=torch.bool, device=env.device)  # stair_reverse applies
        self.fresh = torch.ones(n, dtype=torch.bool, device=env.device)
        self.cmd_dir_b = torch.zeros(n, 2, device=env.device)
        self.dir_w = torch.zeros(n, 2, device=env.device)  # commanded direction, world xy
        self.log_acc = torch.zeros(len(self.types), len(LOG_COLS), device=env.device)
        self.intended = bool(getattr(env.cfg, "climb_intended_heading", False))  # see the module docstring
        self.speed_capped = bool(getattr(env.cfg, "climb_speed_cap", False))  # see the module docstring
        self.penalty_gate = bool(getattr(env.cfg, "penalty_upright_gate", True))  # see the module docstring
        self.pay_scale = torch.ones(n, device=env.device)
        self.psi_ref = torch.zeros(n, device=env.device)
        self.psi_intended = torch.zeros(n, device=env.device)
        self.cmd_count = None

    def assigned_type(self, env) -> torch.Tensor:
        """(N,) index into self.types of each robot's curriculum tile (where it spawns), 0 without a grid."""
        terrain = env.scene.terrain
        levels, cols = getattr(terrain, "terrain_levels", None), getattr(terrain, "terrain_types", None)
        if self.type_of_tile is None or levels is None or cols is None:
            return torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        return self.type_of_tile[levels, cols]

    def log(self, env) -> dict[str, float]:
        """Curriculum/climb/* scalars (see the module docstring)."""
        group = self.assigned_type(env)
        levels = getattr(env.scene.terrain, "terrain_levels", None)
        levels = torch.zeros(env.num_envs, device=env.device) if levels is None else levels.float()
        nt = len(self.types)
        level_sum = torch.zeros(nt, device=env.device).index_add_(0, group, levels)
        level_n = torch.zeros(nt, device=env.device).index_add_(0, group, torch.ones_like(levels))
        return log_rates(self.log_acc, level_sum, level_n, self.types)

    def _tiles(self, xy):
        if self.stair_tile is None:
            ones = torch.ones(len(xy), dtype=torch.bool, device=xy.device)
            return ones, torch.full((len(xy),), CAP_DEFAULT_M, device=xy.device)
        rows, cols = self.stair_tile.shape
        i, j = tile_index(xy, self.corner, self.size, rows, cols)
        return self.stair_tile[i, j], self.cap_row[i]

    def advance(self, env) -> None:
        robot = env.scene["robot"]
        sensor = env.scene.sensors["contact_forces"]
        cmd = env.command_manager.get_command(self.command_name)[:, :2]
        speed = torch.linalg.norm(cmd, dim=1)
        self.cmd_dir_b = cmd / speed.clamp(min=1e-6)[:, None]
        yaw = _t(robot.data.heading_w)
        self.fresh = env.episode_length_buf <= 1  # first step after a reset: positions jumped
        if not self.started:  # RSL-RL starts with random episode lengths: no robot reads as just reset, and
            self.fresh = torch.ones_like(self.fresh)  # one on a pyramid top was paid its height above 0
            self.started = True
        if self.intended:
            term = env.command_manager.get_term(self.command_name)
            count = term.command_counter.clone()
            first = self.cmd_count is None
            reset = torch.ones_like(self.fresh) if first else self.fresh | (count != self.cmd_count)
            self.cmd_count = count
            self.psi_ref, self.psi_intended = intended_heading(
                self.psi_ref, heading=yaw, target=term.heading_target, use_target=term.is_heading_env,
                yaw_cmd=env.command_manager.get_command(self.command_name)[:, 2], reset=reset, dt=self.dt)
            yaw = self.psi_intended
        c, s = torch.cos(yaw), torch.sin(yaw)
        dx, dy = self.cmd_dir_b[:, 0], self.cmd_dir_b[:, 1]
        dir_w = self.dir_w = torch.stack([c * dx - s * dy, s * dx + c * dy], dim=-1)
        if self.speed_capped:
            v_along = (_t(robot.data.root_lin_vel_w)[:, :2] * dir_w).sum(-1)
            self.pay_scale = speed_cap(v_along, speed)

        xy = _t(robot.data.root_pos_w)[:, :2]
        dq = torch.where(self.fresh, torch.zeros_like(speed), ((xy - self.prev_xy) * dir_w).sum(-1))
        self.prev_xy = xy.clone()
        self.on_stairs, cap = self._tiles(xy)
        self.upright = -_t(robot.data.projected_gravity_b)[:, 2] > UPRIGHT_GZ
        self.moving = self.on_stairs & (speed > CMD_MIN) & self.upright
        self.pen_on = penalty_on(self.upright, self.penalty_gate)
        self.pen_moving = self.on_stairs & (speed > CMD_MIN) & self.pen_on

        f = _t(sensor.data.net_normal_forces_w)[:, self.sensor_ids]  # (N, W, 3) on the wheel
        self.out = climb_step(
            self.climb, f_back=-(f[..., :2] * dir_w[:, None]).sum(-1), f_z=f[..., 2],
            f_norm=torch.linalg.norm(f, dim=-1), wheel_z=_t(robot.data.body_pos_w)[:, self.body_ids, 2],
            dq=dq, cap=cap, active=self.moving, fresh=self.fresh, dt=self.dt)

        diag = diagonal_violations(self.out.lifted) * (self.on_stairs & self.upright & ~self.fresh).float()
        vals = torch.stack([torch.full_like(speed, self.dt), self.out.climb_gain.sum(1), self.out.lift_gain.sum(1),
                            diag * self.dt, self.out.descend_gain.sum(1)], dim=-1)
        self.log_acc = log_accumulate(self.log_acc, self.assigned_type(env), vals)


def state(env) -> ClimbState:
    st = getattr(env, "_roboforge_climb", None)
    if st is None:
        st = env._roboforge_climb = ClimbState(env)
    if st.step != env.common_step_counter:
        st.advance(env)
        st.step = env.common_step_counter
    return st


# --------------------------------------------------------------------------- reward terms

def stair_climb(env) -> torch.Tensor:
    st = state(env)
    return st.out.climb_gain.sum(dim=1) / st.dt * st.pay_scale


def stair_lift(env) -> torch.Tensor:
    st = state(env)
    return st.out.lift_gain.sum(dim=1) / st.dt


def stair_diagonal(env) -> torch.Tensor:
    st = state(env)
    return diagonal_violations(st.out.lifted) * (st.on_stairs & st.pen_on & ~st.fresh).float()


def stair_air_time(env) -> torch.Tensor:
    st = state(env)
    return st.out.air_excess.sum(dim=1) * (st.on_stairs & st.pen_on & ~st.fresh).float()


def stair_descend(env) -> torch.Tensor:
    st = state(env)
    return st.out.descend_gain.sum(dim=1) / st.dt * st.pay_scale


def stair_reverse(env) -> torch.Tensor:
    st = state(env)
    if st.intended:  # against the intended direction, world frame: driving off facing away costs too
        v = _t(env.scene["robot"].data.root_lin_vel_w)[:, :2]
        return (-(v * st.dir_w).sum(dim=1)).clamp(min=0.0) * st.pen_moving.float()
    v = _t(env.scene["robot"].data.root_lin_vel_b)[:, :2]
    return (-(v * st.cmd_dir_b).sum(dim=1)).clamp(min=0.0) * st.pen_moving.float()


def joint_pos_penalty_climb(env, command_name: str, asset_cfg, stand_still_scale: float,
                            velocity_threshold: float, command_threshold: float) -> torch.Tensor:
    """robot_lab's ``joint_pos_penalty`` with the joints of a blocked or lifted wheel's leg left out.

    Identical to robot_lab's wherever no wheel is blocked or lifted.
    """
    asset = env.scene[asset_cfg.name]
    st = state(env)
    ids = asset_cfg.joint_ids
    if isinstance(ids, slice):
        ids = list(range(asset.num_joints))[ids]
    cmd = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
    body_vel = torch.linalg.norm(_t(asset.data.root_lin_vel_b)[:, :2], dim=1)
    dq = _t(asset.data.joint_pos)[:, ids] - _t(asset.data.default_joint_pos)[:, ids]
    legs = [st.joint_leg.get(j) for j in ids]
    if any(lg is not None for lg in legs):
        cols = torch.tensor([lg if lg is not None else 0 for lg in legs], device=dq.device)
        is_leg = torch.tensor([lg is not None for lg in legs], device=dq.device)
        dq = dq * ~(st.out.exempt[:, cols] & is_leg)
    running = torch.linalg.norm(dq, dim=1)
    reward = torch.where(torch.logical_or(cmd > command_threshold, body_vel > velocity_threshold),
                         running, stand_still_scale * running)
    reward *= torch.clamp(-_t(asset.data.projected_gravity_b)[:, 2], 0, 0.7) / 0.7
    return reward


TERMS = {"stair_climb": stair_climb, "stair_lift": stair_lift, "stair_diagonal": stair_diagonal,
         "stair_reverse": stair_reverse, "stair_air_time": stair_air_time}


def climb_log(env, env_ids) -> dict[str, float]:
    """Curriculum term that changes nothing: Isaac Lab logs its dict as Curriculum/climb/<key> at resets."""
    st = getattr(env, "_roboforge_climb", None)
    return {} if st is None else st.log(env)  # None: the start-up reset, before the first step


def add_terms(cfg, weights: dict[str, float] | None = None) -> None:
    """Add the climb terms to a stairs task's reward cfg, swap in the climb posture penalty and log the
    climb scalars to TensorBoard."""
    from isaaclab.managers import CurriculumTermCfg as CurrTerm
    from isaaclab.managers import RewardTermCfg as RewTerm

    w = {**WEIGHTS, **(weights or {})}
    for name, func in TERMS.items():
        setattr(cfg.rewards, name, RewTerm(func=func, weight=w[name]))
    cfg.rewards.joint_pos_penalty.func = joint_pos_penalty_climb
    cfg.curriculum.climb = CurrTerm(func=climb_log)

