"""Stairs tasks: robot_lab's B2-W rough task on a stairs-heavy terrain grid.

Terrain (roboforge.terrains, "stairs"): 10 difficulty rows x 20 columns of 8 m tiles, 70% stair
pyramids (half up, half down, risers 0.05 -> 0.25 m with difficulty), 15% flat, 15% mild rough.
Flights recur every 8 m in both directions. robot_lab's terrain curriculum moves each robot to
a harder row when it travels far enough and to an easier one when it does not.

Two variants, otherwise identical to robot_lab's UnitreeB2WRoughEnvCfg (rewards, actuators,
randomization):
  * Blind: the actor sees proprioception only; the critic also sees the 1.6 m x 1.0 m height
    scan (robot_lab's default for B2-W rough). Deployable without a terrain sensor.
  * Perceptive: the actor also gets the height scan, with robot_lab's +-0.1 m noise. On the real
    robot this needs an elevation map from a depth camera or LiDAR (P6).

Probe 2026-12-03: robot_lab's height scanner targets /World/ground only, and on flat ground no
ray hit the robot on either engine (Isaac Lab #8796 does not affect it).
"""

from __future__ import annotations

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.unitree_b2w.agents.rsl_rl_ppo_cfg import (
    UnitreeB2WRoughPPORunnerCfg,
)
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.unitree_b2w.rough_env_cfg import (
    UnitreeB2WRoughEnvCfg,
)

from roboforge import terrains

START_ROW = 3  # [CFG] robots start in the easier rows (0-3); robot_lab starts rough at 5


@configclass
class B2WStairsEnvCfg(UnitreeB2WRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = terrains.training_generator("stairs")
        self.scene.terrain.max_init_terrain_level = START_ROW
        terrains.robot_lab_friction(self)  # robot_lab's 0.3-1.0 friction on Newton too (benchmarks B4)
        if type(self) is B2WStairsEnvCfg:  # robot_lab's pruning crashes if run twice
            self.disable_zero_weight_rewards()


@configclass
class B2WStairsPerceptiveEnvCfg(B2WStairsEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-1.0, 1.0),
            scale=1.0,
        )
        self.disable_zero_weight_rewards()


@configclass
class B2WStairsPPORunnerCfg(UnitreeB2WRoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "b2w_stairs"
