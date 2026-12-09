"""Six basic movements on a plane: the first task for a new robot (Sky 2026-12-08).

"For the first task we can have it on a completely flat terrain learning all 6 basic movements. Keep it
simple for now as we're changing the robot itself for the first time." Same task for v1 and B2-W, so
how fast each learns and what each learns is comparable.

Task RoboForge-Velocity-Moves-<robot>-v0 = the generic Flat task (robot_lab's B2-W flat: plane,
rewards, observations, PPO) with ONE change, the command. At each resample (every 10 s, robot_lab's)
every robot draws one of seven moves with equal chance and holds it:

  forward, backward   vx = +-s        left, right           vy = +-s
  yaw_left, yaw_right wz = +-w        stand                  all zero

s, w uniform in MOVE_SPEED (m/s, rad/s). No heading control: the yaw command IS the rate, held for
the whole move. robot_lab instead mixes vx, vy and a heading target on every robot, so a pure move
or a held turn rate is rare there (move_command.py docstring).

TensorBoard, Curriculum/moves/ (decayed sums, LOG_DECAY ~ one iteration; only robots more than
SETTLE_S into their move, so braking from the previous move is not counted):
  speed_ratio_<move>   speed along the commanded axis / commanded speed (1 = tracks; > 1 overshoots).
                       Yaw moves: yaw rate / commanded rate
  drift_<move>         m/s of base speed off the commanded axis (yaw and stand moves: all base speed)
  yaw_off_<move>       rad/s of unwanted turning, linear moves and stand

Terrain curriculum on a terrain grid (terrain_levels_moves; StairsPose, Sky 2026-12-09). Isaac Lab's
terrain_levels_vel demotes a robot that covered less than half of |v_cmd,xy| x the episode length,
reading the command at the reset only: after a yaw or stand move (3/7 of resets) that is zero, so the
robot is never demoted, and a robot whose last move was fast is judged on 20 s of a 10 s move
[v1_stairs_pose_physx read 500, experiments tracker]. Here the episode's own commands set the bar:
the term accumulates the commanded travel (|v_cmd,xy| dt) and the travel achieved along it
(v_b . v_cmd/|v_cmd| dt, clamped to 0..|v_cmd|: no credit for going backwards or overshooting), and a
robot is demoted when it achieved less than half of what it was asked. Promotion as Isaac Lab's:
farther than half a tile from the origin, i.e. across a staircase.
Every value here is [CFG].
"""

from __future__ import annotations

import copy

import torch
from isaaclab.utils import configclass
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.commands import (
    UniformThresholdVelocityCommand,
    UniformThresholdVelocityCommandCfg,
)

from roboforge.tasks.locomotion.stair_climb import LOG_DECAY
from roboforge.tasks.locomotion.stair_stepping import _t

MOVES = ("forward", "backward", "left", "right", "yaw_left", "yaw_right", "stand")
AXIS = (0, 0, 1, 1, 2, 2, -1)  # command index per move (vx, vy, wz); -1 = none
SIGN = (1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0)  # +y is left, +wz is a left (counter-clockwise) turn
STAND = MOVES.index("stand")
MOVE_SPEED = (0.2, 1.0)  # [CFG] m/s and rad/s: robot_lab's +-1 range above its 0.2 m/s zeroing threshold
SETTLE_S = 2.0  # [CFG] seconds into a move before it is logged
LOG_COLS = ("n", "along", "cmd", "drift", "yaw_off")


def pure_moves(move: torch.Tensor, mag: torch.Tensor) -> torch.Tensor:
    """(N, 3) command for move ids (N,) and magnitudes (N,): one axis per robot, zero for stand."""
    axis = torch.as_tensor(AXIS, device=move.device)[move]
    sign = torch.as_tensor(SIGN, device=move.device)[move]
    cmd = torch.zeros(len(move), 3, device=move.device)
    moving = axis >= 0
    cmd[moving, axis[moving]] = sign[moving] * mag[moving]
    return cmd


def move_log_values(move: torch.Tensor, cmd: torch.Tensor, lin_b: torch.Tensor, wz: torch.Tensor) -> torch.Tensor:
    """(N, len(LOG_COLS)) per-robot values for one step: base velocity (N, 2), yaw rate (N,) in the base frame."""
    axis = torch.as_tensor(AXIS, device=move.device)[move]
    vel = torch.cat([lin_b, wz[:, None]], 1)
    ax = axis.clamp(min=0)
    sign = torch.sign(cmd.gather(1, ax[:, None])[:, 0])
    along = vel.gather(1, ax[:, None])[:, 0] * sign
    linear = axis <= 1
    off = lin_b.clone()
    rows = torch.arange(len(move), device=move.device)
    off[rows[linear & (axis >= 0)], ax[linear & (axis >= 0)]] = 0.0  # drop the commanded linear axis
    stand = axis < 0
    one = torch.ones_like(wz)
    return torch.stack([one,
                        torch.where(stand, torch.zeros_like(wz), along),
                        cmd.abs().sum(1),
                        off.norm(dim=1),
                        torch.where(linear | stand, wz.abs(), torch.zeros_like(wz))], 1)


def move_rates(acc: torch.Tensor) -> dict[str, float]:
    """Curriculum/moves/* from the decayed sums acc (len(MOVES), len(LOG_COLS)) (one GPU sync)."""
    k = {c: i for i, c in enumerate(LOG_COLS)}
    n = acc[:, k["n"]].clamp(min=1e-9)
    vec = torch.cat([acc[:STAND, k["along"]] / acc[:STAND, k["cmd"]].clamp(min=1e-9),
                     acc[:, k["drift"]] / n,
                     torch.cat([acc[:4, k["yaw_off"]], acc[STAND:, k["yaw_off"]]]) / torch.cat([n[:4], n[STAND:]])])
    keys = ([f"speed_ratio_{m}" for m in MOVES[:STAND]] + [f"drift_{m}" for m in MOVES]
            + [f"yaw_off_{m}" for m in MOVES[:4] + MOVES[STAND:]])
    return dict(zip(keys, vec.tolist()))


DEMOTE_FRACTION = 0.5  # [CFG] Isaac Lab's terrain_levels_vel: demoted below half the commanded travel


def travel_step(cmd_xy: torch.Tensor, lin_b: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(commanded, achieved) travel in one step, both (N,) m: |v_cmd| dt and the base velocity along the command,
    clamped to 0..|v_cmd|, times dt. cmd_xy and lin_b (N, 2) in the base frame."""
    speed = torch.linalg.norm(cmd_xy, dim=1)
    along = (lin_b * cmd_xy).sum(1) / speed.clamp(min=1e-6)
    return speed * dt, torch.minimum(along.clamp(min=0.0), speed) * dt


def level_moves(distance: torch.Tensor, achieved: torch.Tensor, commanded: torch.Tensor,
                half_tile: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(move_up, move_down) (N,) bool: up past half a tile from the origin, down below DEMOTE_FRACTION of the
    episode's commanded travel; never both."""
    up = distance > half_tile
    return up, (achieved < DEMOTE_FRACTION * commanded) & ~up


class SixMoveVelocityCommand(UniformThresholdVelocityCommand):
    cfg: SixMoveVelocityCommandCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.move = torch.full((self.num_envs,), STAND, dtype=torch.long, device=self.device)
        self.since = torch.zeros(self.num_envs, device=self.device)
        self.log_acc = torch.zeros(len(MOVES), len(LOG_COLS), device=self.device)
        self.cmd_travel = torch.zeros(self.num_envs, device=self.device)  # this episode, m (terrain_levels_moves)
        self.done_travel = torch.zeros(self.num_envs, device=self.device)

    def reset(self, env_ids=None):
        out = super().reset(env_ids)  # after the curriculum has read this episode's travel (_reset_idx order)
        ids = slice(None) if env_ids is None else env_ids
        self.cmd_travel[ids] = 0.0
        self.done_travel[ids] = 0.0
        return out

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)  # robot_lab's draw, then replaced: keeps its flags and RNG use
        ids = torch.arange(self.num_envs, device=self.device)[env_ids] if isinstance(env_ids, slice) else \
            torch.as_tensor(env_ids, device=self.device)
        move = torch.randint(0, len(MOVES), (len(ids),), device=self.device)
        mag = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.move_speed)
        self.vel_command_b[ids] = pure_moves(move, mag)
        self.move[ids] = move
        self.is_heading_env[ids] = False
        # is_standing_env stays the parent's (rel_standing_envs = 0: never): the stand move is already a zero
        # command, and a standing flag would zero rf play's keyboard command every step (UniformVelocityCommand)
        self.since[ids] = 0.0

    def _update_metrics(self):
        super()._update_metrics()
        self.since += self._env.step_dt
        vals = move_log_values(self.move, self.vel_command_b, _t(self.robot.data.root_lin_vel_b)[:, :2],
                               _t(self.robot.data.root_ang_vel_b)[:, 2])
        vals *= (self.since > SETTLE_S).float()[:, None]
        self.log_acc = self.log_acc * LOG_DECAY + torch.zeros_like(self.log_acc).index_add_(0, self.move, vals)
        c, d = travel_step(self.vel_command_b[:, :2], _t(self.robot.data.root_lin_vel_b)[:, :2], self._env.step_dt)
        self.cmd_travel += c
        self.done_travel += d


@configclass
class SixMoveVelocityCommandCfg(UniformThresholdVelocityCommandCfg):
    class_type: type = SixMoveVelocityCommand
    move_speed: tuple[float, float] = MOVE_SPEED
    """Speed range of a move: m/s for the linear moves, rad/s for the yaw moves."""


def six_moves(old: UniformThresholdVelocityCommandCfg) -> SixMoveVelocityCommandCfg:
    """The same command settings (asset, resampling, debug vis), heading control and standing share off."""
    kw = {f: getattr(old, f) for f in old.__dataclass_fields__ if f != "class_type"}
    kw.update(heading_command=False, rel_heading_envs=0.0, rel_standing_envs=0.0, ranges=copy.deepcopy(old.ranges))
    kw["ranges"].heading = None
    return SixMoveVelocityCommandCfg(**kw)


def moves_log(env, env_ids) -> dict[str, float]:
    """Curriculum term that changes nothing: Curriculum/moves/<key> (module docstring)."""
    term = env.command_manager.get_term("base_velocity")
    return move_rates(term.log_acc) if isinstance(term, SixMoveVelocityCommand) else {}


def terrain_levels_moves(env, env_ids) -> torch.Tensor:
    """Isaac Lab's terrain_levels_vel with the demotion bar set by the episode's commanded travel (module docstring).
    Returns the mean terrain level, as Isaac Lab's."""
    term = env.command_manager.get_term("base_velocity")
    terrain = env.scene.terrain
    pos = _t(env.scene["robot"].data.root_pos_w)[env_ids, :2]
    distance = torch.linalg.norm(pos - env.scene.env_origins[env_ids, :2], dim=1)
    up, down = level_moves(distance, term.done_travel[env_ids], term.cmd_travel[env_ids],
                           terrain.cfg.terrain_generator.size[0] / 2)
    terrain.update_env_origins(env_ids, up, down)
    return torch.mean(terrain.terrain_levels.float())


def apply(cfg) -> None:
    """Turn a velocity-task cfg into the six-move task: the command and its log, nothing else."""
    from isaaclab.managers import CurriculumTermCfg as CurrTerm

    cfg.commands.base_velocity = six_moves(cfg.commands.base_velocity)
    cfg.curriculum.moves = CurrTerm(func=moves_log)
