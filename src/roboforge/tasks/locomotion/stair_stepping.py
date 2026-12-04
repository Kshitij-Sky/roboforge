"""Stair-stepping rewards (Sky 2026-12-04). Stairs tiles only.

Why: robot_lab's B2-W rewards never pay for lifting a leg (air time, foot height, stumble and gait
all weight 0), charge for it through the posture penalty, and barely charge for driving against
the command. Trained on the stairs grid (b2w_stairs_physx), the policy learned to back off when a
riser stops a wheel, which takes the load off the wheel, instead of stepping up.

Sky's idea: when the terrain pushes back on a wheel, lift that leg until the step is cleared and
the wheel can roll again. Per wheel, a latch:

  blocked   the terrain pushes on the wheel against the commanded travel direction with more than
            BLOCK_N of normal force. The contact sensor reports friction separately, so braking or
            accelerating on a level floor never counts. Starts only on a stairs tile, with a moving
            command (> CMD_MIN), base within ~45 deg of upright, not in the first step of an episode.
  lift      while blocked, the wheel centre's rise above where it was blocked. Each new high counts
            once (lifting and dropping again does not pay twice), capped at LIFT_CAP_M.
  step up   the latch ends when the wheel stands on something again (vertical force > SUPPORT_N) and
            is no longer pushed back (< RELEASE_N). Landing > STEP_UP_M above where it was blocked
            pays one bonus. Backing off (still on the floor, push gone) ends it with no bonus. It also
            ends after MAX_LATCH_S, off a stairs tile, when the command stops, or on reset.

Terms (stair_* are zero off the stairs tiles; joint_pos_penalty is robot_lab's there):
  stair_lift          + metres risen while blocked (returned per second: rise this step / dt)
  stair_step_up       + one per wheel that lands a step higher (returned as count / dt)
  stair_reverse       - base speed against the commanded direction, m/s, on a stairs tile
  joint_pos_penalty   robot_lab's posture penalty with a blocked wheel's leg left out, so it does
                      not fight the lift

Every threshold and weight here is [CFG], set by reasoning, not measured; scripts/stair_probe.py
measures how often the detector fires, per tile type.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from roboforge import terrains

WHEELS = ("FL", "FR", "RL", "RR")
STAIR_TILES = ("stairs_up", "stairs_down")

BLOCK_N = 50.0  # [CFG] normal force against the travel direction that marks a wheel blocked
RELEASE_N = 20.0  # [CFG] push below this: no longer pressed against a face
SUPPORT_N = 20.0  # [CFG] vertical force above this: standing on something
MAX_LATCH_S = 1.5  # [CFG] longest a latch lasts
STEP_UP_M = 0.04  # [CFG] landing this much higher counts as a step up (risers start at 0.05 m)
LIFT_CAP_M = 0.30  # [CFG] most rise paid per latch (risers top out at 0.25 m)
CMD_MIN = 0.1  # [CFG] robot_lab's command threshold
UPRIGHT_GZ = 0.7  # [CFG] -gravity_z in the base frame; robot_lab's upright factor saturates here (45.6 deg)

WEIGHTS = {  # [CFG] Sky 2026-12-04 reward set
    "stair_lift": 4.0,  # per metre lifted: a 0.15 m riser pays 0.6 per wheel
    "stair_step_up": 1.0,  # per wheel per step climbed
    "stair_reverse": -2.0,  # per m/s against the command: backing at 0.5 m/s costs 1.0/s (was 0.055/s)
}


# --------------------------------------------------------------------------- the latch (pure torch)

@dataclass
class Latch:
    blocked: torch.Tensor  # (N, W) bool
    z0: torch.Tensor  # (N, W) wheel-centre height when the latch started [m]
    best: torch.Tensor  # (N, W) highest rise above z0 so far in this latch [m]
    timer: torch.Tensor  # (N, W) time in this latch [s]

    @classmethod
    def zeros(cls, n: int, wheels: int = len(WHEELS), device="cpu") -> Latch:
        z = torch.zeros(n, wheels, device=device)
        return cls(torch.zeros(n, wheels, dtype=torch.bool, device=device), z.clone(), z.clone(), z.clone())


def latch_step(lt: Latch, f_back: torch.Tensor, f_z: torch.Tensor, wheel_z: torch.Tensor,
               active: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance every wheel's latch by one env step, in place.

    f_back  (N, W) normal force on the wheel against the commanded travel direction [N]
    f_z     (N, W) vertical normal force on the wheel [N]
    wheel_z (N, W) wheel-centre height [m]
    active  (N,)   latches may run (stairs tile, moving command, upright, not a fresh episode)
    Returns (gain, step_up): metres of new rise this step (N, W) and wheels that just landed a
    step higher (N, W, bool).
    """
    act = active[:, None]
    start = act & (f_back > BLOCK_N) & ~lt.blocked
    lt.z0 = torch.where(start, wheel_z, lt.z0)
    lt.best = torch.where(start, torch.zeros_like(lt.best), lt.best)
    lt.timer = torch.where(start, torch.zeros_like(lt.timer), lt.timer)
    lt.blocked = lt.blocked | start
    lt.timer = lt.timer + dt * lt.blocked

    rise = (wheel_z - lt.z0).clamp(0.0, LIFT_CAP_M)
    gain = torch.where(lt.blocked, (rise - lt.best).clamp(min=0.0), torch.zeros_like(rise))
    lt.best = torch.where(lt.blocked, torch.maximum(lt.best, rise), lt.best)

    released = lt.blocked & (f_z > SUPPORT_N) & (f_back < RELEASE_N)
    step_up = released & (wheel_z - lt.z0 > STEP_UP_M)
    lt.blocked = lt.blocked & ~(released | (lt.timer > MAX_LATCH_S) | ~act)
    return gain, step_up


def tile_index(xy: torch.Tensor, corner: torch.Tensor, size: tuple[float, float], rows: int, cols: int):
    """(row, col) of the tile under each xy (rows along x). Positions off the grid clamp to the edge tile."""
    i = ((xy[:, 0] - corner[0]) / size[0]).floor().long().clamp(0, rows - 1)
    j = ((xy[:, 1] - corner[1]) / size[1]).floor().long().clamp(0, cols - 1)
    return i, j


# --------------------------------------------------------------------------- env glue

def _t(x):
    """Isaac Lab 3.0 asset data are ProxyArrays; the torch view."""
    return x.torch if hasattr(x, "torch") else x


class StairState:
    """Per-env state shared by the stairs terms, advanced once per env step (first term to ask)."""

    def __init__(self, env, command_name: str = "base_velocity"):
        robot = env.scene["robot"]
        sensor = env.scene.sensors["contact_forces"]
        feet = [f"{w}_foot" for w in WHEELS]
        self.command_name = command_name
        self.body_ids = robot.find_bodies(feet, preserve_order=True)[0]
        self.sensor_ids = sensor.find_bodies(feet, preserve_order=True)[0]
        self.joint_leg = {j: WHEELS.index(n[:2]) for j, n in enumerate(robot.joint_names)
                          if n[:2] in WHEELS and not n.endswith("_foot_joint")}
        self.dt = env.step_dt
        self.latch = Latch.zeros(env.num_envs, device=env.device)
        self.step = -1
        self.stair_tile = None  # (rows, cols) bool; None: one plane or a random layout, every tile counts
        gen = env.cfg.scene.terrain.terrain_generator
        origins = getattr(env.scene.terrain, "terrain_origins", None)
        if gen is not None and origins is not None and getattr(gen, "curriculum", False):
            layout = terrains.tile_layout(gen)
            self.stair_tile = torch.tensor([[n in STAIR_TILES for n in row] for row in layout], device=env.device)
            self.size = tuple(float(s) for s in gen.size)
            self.corner = origins[0, 0, :2] - torch.tensor(self.size, device=env.device) / 2  # origins: tile centres
        n = env.num_envs
        self.gain = torch.zeros(n, len(WHEELS), device=env.device)
        self.step_up = torch.zeros(n, len(WHEELS), dtype=torch.bool, device=env.device)
        self.on_stairs = torch.zeros(n, dtype=torch.bool, device=env.device)
        self.moving = torch.zeros(n, dtype=torch.bool, device=env.device)
        self.cmd_dir_b = torch.zeros(n, 2, device=env.device)
        self.f_back = torch.zeros(n, len(WHEELS), device=env.device)
        self.f_z = torch.zeros(n, len(WHEELS), device=env.device)

    def tiles_are_stairs(self, xy: torch.Tensor) -> torch.Tensor:
        if self.stair_tile is None:
            return torch.ones(len(xy), dtype=torch.bool, device=xy.device)
        rows, cols = self.stair_tile.shape
        i, j = tile_index(xy, self.corner, self.size, rows, cols)
        return self.stair_tile[i, j]

    def advance(self, env) -> None:
        robot = env.scene["robot"]
        sensor = env.scene.sensors["contact_forces"]
        cmd = env.command_manager.get_command(self.command_name)[:, :2]
        speed = torch.linalg.norm(cmd, dim=1)
        self.cmd_dir_b = cmd / speed.clamp(min=1e-6)[:, None]
        yaw = _t(robot.data.heading_w)
        c, s = torch.cos(yaw), torch.sin(yaw)
        dx, dy = self.cmd_dir_b[:, 0], self.cmd_dir_b[:, 1]
        dir_w = torch.stack([c * dx - s * dy, s * dx + c * dy], dim=-1)  # commanded direction, world xy

        upright = -_t(robot.data.projected_gravity_b)[:, 2] > UPRIGHT_GZ
        self.on_stairs = self.tiles_are_stairs(_t(robot.data.root_pos_w)[:, :2])
        self.moving = self.on_stairs & (speed > CMD_MIN) & upright
        fresh = env.episode_length_buf <= 1  # first step after a reset: positions jumped

        f = _t(sensor.data.net_normal_forces_w)[:, self.sensor_ids]  # (N, W, 3) on the wheel
        self.f_back = -(f[..., :2] * dir_w[:, None]).sum(-1)
        self.f_z = f[..., 2]
        wheel_z = _t(robot.data.body_pos_w)[:, self.body_ids, 2]
        self.latch.blocked = self.latch.blocked & ~fresh[:, None]  # no in-place ops: RSL-RL steps in inference mode
        self.gain, self.step_up = latch_step(self.latch, self.f_back, self.f_z, wheel_z,
                                             self.moving & ~fresh, self.dt)


def state(env) -> StairState:
    st = getattr(env, "_roboforge_stairs", None)
    if st is None:
        st = env._roboforge_stairs = StairState(env)
    if st.step != env.common_step_counter:
        st.advance(env)
        st.step = env.common_step_counter
    return st


# --------------------------------------------------------------------------- reward terms

def stair_lift(env) -> torch.Tensor:
    st = state(env)
    return st.gain.sum(dim=1) / st.dt


def stair_step_up(env) -> torch.Tensor:
    st = state(env)
    return st.step_up.float().sum(dim=1) / st.dt


def stair_reverse(env) -> torch.Tensor:
    st = state(env)
    v = _t(env.scene["robot"].data.root_lin_vel_b)[:, :2]
    against = (-(v * st.cmd_dir_b).sum(dim=1)).clamp(min=0.0)
    return against * st.moving.float()


def joint_pos_penalty_stepping(env, command_name: str, asset_cfg, stand_still_scale: float,
                               velocity_threshold: float, command_threshold: float) -> torch.Tensor:
    """robot_lab's ``joint_pos_penalty`` with the joints of a blocked wheel's leg left out.

    Identical to robot_lab's wherever no latch runs, which is everywhere off the stairs tiles.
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
        dq = dq * ~(st.latch.blocked[:, cols] & is_leg)
    running = torch.linalg.norm(dq, dim=1)
    reward = torch.where(torch.logical_or(cmd > command_threshold, body_vel > velocity_threshold),
                         running, stand_still_scale * running)
    reward *= torch.clamp(-_t(asset.data.projected_gravity_b)[:, 2], 0, 0.7) / 0.7
    return reward


def add_terms(cfg, weights: dict[str, float] | None = None) -> None:
    """Add the stairs terms to a stairs task's reward cfg and swap in the stepping posture penalty."""
    from isaaclab.managers import RewardTermCfg as RewTerm

    w = {**WEIGHTS, **(weights or {})}
    for name, func in (("stair_lift", stair_lift), ("stair_step_up", stair_step_up),
                       ("stair_reverse", stair_reverse)):
        setattr(cfg.rewards, name, RewTerm(func=func, weight=w[name]))
    cfg.rewards.joint_pos_penalty.func = joint_pos_penalty_stepping

