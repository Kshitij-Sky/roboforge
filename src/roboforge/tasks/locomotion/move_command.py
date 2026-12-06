"""robot_lab's velocity command with a share of turn-in-place robots (movement stage, Sky 2026-12-06).

robot_lab samples vx, vy in [-1, 1] m/s and steers every robot to a random heading, and zeroes a
linear command under 0.2 m/s, so turning in place almost never comes up (|v| < 0.2 m/s in ~3% of
samples) and only 2% of robots stand. Stepping yaw and holding still need both often. At each
resample, ``rel_turn_envs`` of the robots get a zero linear command: they turn to their new
heading in place (yaw from the heading error), then hold until the next resample.

Imports robot_lab: reference this module only from task configs (see tasks/locomotion/__init__.py).
"""

from __future__ import annotations

import torch
from isaaclab.utils import configclass
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.commands import (
    UniformThresholdVelocityCommand,
    UniformThresholdVelocityCommandCfg,
)


class TurnStandVelocityCommand(UniformThresholdVelocityCommand):
    cfg: TurnStandVelocityCommandCfg

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = torch.arange(self.num_envs, device=self.device)[env_ids] if isinstance(env_ids, slice) else \
            torch.as_tensor(env_ids, device=self.device)
        turn = torch.rand(len(ids), device=self.device) < self.cfg.rel_turn_envs
        self.vel_command_b[ids[turn], :2] = 0.0


@configclass
class TurnStandVelocityCommandCfg(UniformThresholdVelocityCommandCfg):
    class_type: type = TurnStandVelocityCommand
    rel_turn_envs: float = 0.0
    """Share of robots given a zero linear command at each resample (turn to the heading in place)."""


def turn_stand(old: UniformThresholdVelocityCommandCfg, *, rel_turn_envs: float,
               rel_standing_envs: float) -> TurnStandVelocityCommandCfg:
    """The same command settings with the turn-in-place and standing shares set."""
    kw = {f: getattr(old, f) for f in old.__dataclass_fields__ if f != "class_type"}
    kw.update(rel_turn_envs=rel_turn_envs, rel_standing_envs=rel_standing_envs)
    return TurnStandVelocityCommandCfg(**kw)
