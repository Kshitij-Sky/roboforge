"""Stairs tasks: robot_lab's B2-W rough task on a stairs-heavy terrain grid.

Terrain (roboforge.terrains, "stairs"): 10 difficulty rows x 20 columns of 8 m tiles, 70% stair
pyramids (half up, half down, risers 0.05 -> 0.25 m with difficulty), 15% flat, 15% mild rough.
Flights recur every 8 m in both directions. robot_lab's terrain curriculum moves each robot to
a harder row when it travels far enough and to an easier one when it does not.

Variants, otherwise identical to robot_lab's UnitreeB2WRoughEnvCfg (rewards, actuators,
randomization):
  * Blind: the actor sees proprioception only; the critic also sees the 1.6 m x 1.0 m height
    scan (robot_lab's default for B2-W rough). Deployable without a terrain sensor.
  * Perceptive: the actor also gets the height scan, with robot_lab's +-0.1 m noise. On the real
    robot this needs an elevation map from a depth camera or LiDAR (P6).
  * Reach (Sky 2026-12-04): blind, with the front legs reaching forward in the default pose so
    the front wheel centres sit at the body's front face. Climbing risers taller than trained,
    the front legs got pulled back under the body, a forward-tipping risk. The default pose is
    the zero of the leg actions and of the joint-position observations, the reset pose and the
    target of the posture penalties, so this needs its own training; old checkpoints replay
    on the old task.
  * Step (Sky 2026-12-04): Reach plus stair-stepping rewards (stair_stepping.py). On a stairs
    tile, a wheel the terrain pushes back on is latched as blocked; lifting it pays, landing a
    step higher pays a bonus, its leg is exempt from the posture penalty meanwhile, and driving
    against the command costs. Off the stairs tiles the rewards are Reach's. Same observations
    and actions as Reach, so Reach checkpoints load (scripts/stair_probe.py).

Tall (Sky 2026-12-05): back to robot_lab's own B2-W rough task (rewards, stance, actuators,
commands, randomisation, start rows 0-5), with only the terrain swapped for terrains "stairs_tall":
stairs only, half up and half down, risers by curriculum row (terrains.STAIR_RISER_M: 0.15-0.25 m since
2026-12-08; the B2-W runs trained on 0.10-0.40 m), 0.30 m treads everywhere.
None of the variants above.

Climb (Sky 2026-12-05): Tall plus the diagonal stair-climb rewards (stair_climb.py): no backing off,
lift a blocked wheel until the riser is cleared, climb, and keep diagonal support (while a wheel
is lifted, the wheel beside it and the one behind or ahead of it stay down), and do not hold a
wheel up past 0.3 s. Every payout is
gated on new ground along the command, so pumping a leg pays nothing.

Split (Sky 2026-12-07): the all-terrain v2 scratch run stood, drove and turned but never climbed, so one
task per skill. Flat + rough: v2's movement half on 20% flat and 80% graded rough (flat tiles scattered among
the rough; the rough field's top height rises with the row, its bump spacing varies tile to tile). Stairs
only: the Climb task on the tall stairs grid with v2's climb settings.

Contact friction is robot_lab's 0.3-1.0 per body on Newton too (terrains.robot_lab_friction,
benchmarks B4); stair treads are drawn per tile, 0.20-0.40 m (terrains.STEP_WIDTH_M).

Probe 2026-12-03: robot_lab's height scanner targets /World/ground only, and on flat ground no
ray hit the robot on either engine (Isaac Lab #8796 does not affect it).
"""

from __future__ import annotations

import dataclasses

import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp
import torch
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.unitree_b2w.agents.rsl_rl_ppo_cfg import (
    UnitreeB2WRoughPPORunnerCfg,
)
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.unitree_b2w.rough_env_cfg import (
    UnitreeB2WRoughEnvCfg,
)

from roboforge import terrains
from roboforge.tasks.locomotion import move_command, movement, stair_climb, stair_stepping

START_ROW = 3  # [CFG] robots start in the easier rows (0-3); robot_lab starts rough at 5

# Front-reach default pose. IK [WB] on the B2-W thigh and calf, 0.35 m each [URDF], hip pitch axes
# at x = +-0.3285 m [URDF]. robot_lab's 0.8 / -1.5 puts the front wheel centre 0.026 m behind its
# hip and 0.512 m below it. Here the front wheel centre is at x = +0.431 m, the body's front face
# (base_link visual mesh [URDF]), at the same 0.512 m below the hip, so the body stays level.
# Wheelbase 0.657 -> 0.785 m [WB]. Rear legs unchanged.
REACH_POSE = {
    "F[LR]_thigh_joint": 0.532,  # [WB] robot_lab 0.8
    "F[LR]_calf_joint": -1.460,  # [WB] robot_lab -1.5
    "R[LR]_thigh_joint": 0.8,  # robot_lab
    "R[LR]_calf_joint": -1.5,  # robot_lab
    ".*_hip_joint": 0.0,
    ".*_foot_joint": 0.0,
}


def joint_mirror_about_default(env, asset_cfg: SceneEntityCfg, mirror_joints: list[list[str]]) -> torch.Tensor:
    """robot_lab's ``joint_mirror`` on deviations from the default pose instead of raw angles.

    Same value as robot_lab's when the default pose is mirror-symmetric across the diagonal pairs
    (robot_lab's B2-W). With the reach pose, robot_lab's term would pay the policy to pull the
    front legs back to the rear legs' angles, undoing the stance.
    """
    asset = env.scene[asset_cfg.name]
    cache = getattr(env, "_roboforge_mirror_ids", None)
    if cache is None:
        cache = env._roboforge_mirror_ids = [[asset.find_joints(n)[0] for n in pair] for pair in mirror_joints]
    dq = asset.data.joint_pos.torch - asset.data.default_joint_pos.torch
    reward = torch.zeros(env.num_envs, device=env.device)
    for a, b in cache:
        reward += torch.sum(torch.square(dq[:, a] - dq[:, b]), dim=-1)
    reward *= 1 / len(mirror_joints) if len(mirror_joints) > 0 else 0
    reward *= torch.clamp(-asset.data.projected_gravity_b.torch[:, 2], 0, 0.7) / 0.7
    return reward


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
class B2WStairsTallEnvCfg(UnitreeB2WRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = terrains.training_generator("stairs_tall")
        # start rows: robot_lab's (0-5), not START_ROW
        terrains.robot_lab_friction(self)  # on PhysX the same contact friction as robot_lab's; fixes Newton
        if type(self) is B2WStairsTallEnvCfg:  # robot_lab's pruning crashes if run twice
            self.disable_zero_weight_rewards()


@configclass
class B2WStairsClimbEnvCfg(B2WStairsTallEnvCfg):
    def __post_init__(self):
        super().__post_init__()  # Tall prunes only when it is the final class
        stair_climb.add_terms(self)
        self.disable_zero_weight_rewards()


MOVE_TURN_ENVS = 0.2  # [CFG] share of robots turning in place at each 10 s resample (robot_lab: ~3%)
MOVE_STANDING_ENVS = 0.15  # [CFG] share standing still (robot_lab: 2%)


@configclass
class B2WMoveEnvCfg(B2WStairsTallEnvCfg):
    """Movement stage (Sky 2026-12-06): fine-tune the stair climber on flat + rough ground to hold the
    pose, hold still without a command and turn by diagonal stepping (tasks/locomotion/movement.py).

    The Tall task's observations, actions, robot and PPO settings unchanged, so a Climb checkpoint
    loads whole (actor, critic, optimizer); only the terrain, the command mix and the rewards differ.
    The climb terms are left out: there are no stairs.
    """

    def __post_init__(self):
        super().__post_init__()  # Tall prunes only when it is the final class
        self.scene.terrain.terrain_generator = terrains.training_generator("move")
        self.commands.base_velocity = move_command.turn_stand(
            self.commands.base_velocity, rel_turn_envs=MOVE_TURN_ENVS, rel_standing_envs=MOVE_STANDING_ENVS)
        movement.add_terms(self)
        self.disable_zero_weight_rewards()


# All-terrain (Sky 2026-12-06), from the movement policy's model_17300 [CFG]:
ALL_HEADING_ENVS = 0.5  # share of moving robots under heading control; the rest get a yaw RATE for 10 s.
#   robot_lab: 1.0. Under heading control the yaw command is 0.5 x heading error, clipped, so it fades as
#   the turn closes and a sustained rate is never trained: model_17300 turned 5.9-6.0 rad/s when held at
#   1.0 and 2.87 at 0.5 while driving [MEAS, gait_probe]. Rate robots learn that the command is the rate.
ALL_YAW_RANGE = (-3.0, 3.0)  # rad/s, robot_lab +-1. Sky 2026-12-06: fast yaw is wanted and controllable,
#   so the fast turn becomes a commanded speed instead of an overshoot. Heading control stays within
#   0.5 x pi = 1.57 rad/s; rate robots draw up to 3.
ALL_CLIMB_WEIGHTS = {"stair_climb": 5.0, "stair_lift": 2.0, "stair_reverse": -2.0}  # stair_climb.WEIGHTS'
ALL_DESCEND_WEIGHT = 5.0  # per metre descended, the same as climbing: going down pays like going up
ALL_HOLD_SETTLE_S = 1.0  # the hold anchor follows the robot this long after the command stops: braking from
#   1 m/s is not drift. Without it hold drift read 0.65-0.87 m on every tile type, flat included [MEAS, pre-flight]
ALL_MOVE_WEIGHTS = {"yaw_step": 0.0}  # dropped: paid 0.07-0.70/s for spinning faster, not for stepping, and
#   counted ~25% of the swing travel (2 cm lift gate); the stepping turn exists without it [MEAS, gait_probe]

# All-terrain v1 (Sky 2026-12-06): the Move run's yaw restored. v0's held yaw rates and +-3 rad/s cost the
# stepping yaw: the 19.9k model has forgotten how to yaw (Sky, playback); rate robots fell from 2.16x the
# command to 0.33-0.38x [MEAS, TensorBoard]. model_17300's fast snap turn is fine (Sky).
V1_HEADING_ENVS = 1.0  # every moving robot steers to a heading target (robot_lab, the Move run)
V1_YAW_RANGE = (-1.0, 1.0)  # rad/s, the Move run's (robot_lab's)
# Climb and descent pay capped at the commanded speed (Sky 2026-12-06): 1 m/s down a 0.18 / 0.30 m flight
# pays ~12/s of descent against at most 3/s of linear tracking [EST], so rushing always paid.
# Sideways drag priced at all times and sideways stepping paid (movement.add_side_terms, Sky 2026-12-06):
# model_17300 drags its wheels sideways on small side-step and yaw commands and steps only on big ones, and
# yaw_scrub priced drag only while a turn above 0.2 rad/s was commanded.


@configclass
class B2WAllTerrainEnvCfg(B2WStairsTallEnvCfg):
    """One policy for flat, rough, stairs up and stairs down (Sky 2026-12-06), fine-tuned from the
    movement policy (b2w_move_physx model_17300: stepping yaw, holds the pose, climbs ~difficulty 0.3).

    Rewards: the Move task's on every tile (hold still, wheel-yaw penalties, diagonal lifts only, air
    time, posture x2.5 with lifted legs and turning hips exempt) plus the climb terms on stairs tiles,
    with three changes from the climb run: progress counts along the INTENDED heading (turning round
    to climb back up no longer pays), descending pays like climbing (stair_descend), and backing off
    is priced against the intended direction. stair_climb's own diagonal and air-time terms are
    dropped: movement.py's apply on every tile already. Commands: the Move task's 20% turn-in-place
    and 15% standing, half the moving robots on a yaw rate, yaw up to 3 rad/s.
    TensorBoard: Curriculum/climb/* and Curriculum/behaviour/* (movement.py docstring).
    """

    climb_intended_heading: bool = True  # read by stair_climb.ClimbState
    move_hold_settle_s: float = ALL_HOLD_SETTLE_S  # read by movement.MoveState

    def __post_init__(self):
        super().__post_init__()
        from isaaclab.managers import CurriculumTermCfg as CurrTerm
        from isaaclab.managers import RewardTermCfg as RewTerm

        self.scene.terrain.terrain_generator = terrains.training_generator("all_terrain")
        c = move_command.turn_stand(self.commands.base_velocity, rel_turn_envs=MOVE_TURN_ENVS,
                                    rel_standing_envs=MOVE_STANDING_ENVS)
        c.rel_heading_envs = ALL_HEADING_ENVS
        c.ranges.ang_vel_z = ALL_YAW_RANGE
        self.commands.base_velocity = c
        # stair_climb's diagonal / air time at weight 0 (pruned below): movement.py's cover every tile.
        # Not None: robot_lab's pruning reads .weight of every term and crashes on None.
        stair_climb.add_terms(self, weights={**ALL_CLIMB_WEIGHTS, "stair_diagonal": 0.0, "stair_air_time": 0.0})
        self.rewards.stair_descend = RewTerm(func=stair_climb.stair_descend, weight=ALL_DESCEND_WEIGHT)
        movement.add_terms(self, weights=ALL_MOVE_WEIGHTS)  # also swaps in the movement posture penalty
        self.curriculum.behaviour = CurrTerm(func=movement.behaviour_log)
        self.disable_zero_weight_rewards()


@configclass
class B2WAllTerrainV1EnvCfg(B2WAllTerrainEnvCfg):
    """All-terrain with the Move run's yaw: heading control for every robot, yaw +-1 rad/s, yaw_step at its
    Move weight; climb and descent pay capped at the commanded speed; sideways wheel drag priced at all
    times and sideways stepping paid (side_drag, side_step). Everything else is v0's (terrain, climb and
    descent pay along the intended heading, hold settle, behaviour log)."""

    climb_speed_cap: bool = True  # read by stair_climb.ClimbState

    def __post_init__(self):
        super().__post_init__()
        from isaaclab.managers import RewardTermCfg as RewTerm

        c = self.commands.base_velocity
        c.rel_heading_envs = V1_HEADING_ENVS
        c.ranges.ang_vel_z = V1_YAW_RANGE
        self.rewards.yaw_step = RewTerm(func=movement.yaw_step, weight=movement.WEIGHTS["yaw_step"])
        movement.add_side_terms(self)


@configclass
class B2WAllTerrainV2EnvCfg(B2WAllTerrainV1EnvCfg):
    """v1 with the upright gate taken off the penalties (Sky 2026-12-07). Robots spawn at random
    orientations (robot_lab's B2-W reset); v1 from scratch righted itself only to just under -g_z 0.70,
    where every movement and climb penalty switched off, and stayed tilted ~50 deg [MEAS, probe_gate].
    The pays (climb, lift, descend, side and yaw steps) and the latch logic keep the gate, so a tumbling
    robot is never paid. Nothing else changes."""

    penalty_upright_gate: bool = False  # read by stair_climb.ClimbState


# Split tasks (Sky 2026-12-07). Playback of the v2 scratch run: neither model_4000 nor model_5500 climbs, and
# 5500 drags a rear leg turning (Sky). One task for flat + rough, one for stairs only.
FLAT_ROUGH_DROPPED = ("stair_climb", "stair_lift", "stair_reverse", "stair_descend")  # no stairs to pay for


@configclass
class B2WFlatRoughEnvCfg(B2WAllTerrainV2EnvCfg):
    """Flat + rough (Sky 2026-12-07): 20% flat, 80% rough, the rough as rough as possible (terrains
    "flat_rough": a 10 x 10 grid, flat on every 5th tile, scattered so no two touch; the rough field's top
    height rises 0.04 -> 0.24 m with the curriculum row and its bump spacing is drawn per tile, 0.10-0.40 m).

    All-terrain v2's movement half, unchanged: its commands (20% turn in place, 15% standing, heading
    control, yaw +-1 rad/s), the movement and side terms, hold settle, behaviour log and the penalty gate
    off. The climb and descent pays are removed (FLAT_ROUGH_DROPPED). The `climb` log term stays: it gives
    the curriculum row per tile type (Curriculum/climb/level_rough_graded = how rough).
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = terrains.training_generator("flat_rough")
        terrains.no_outer_border(self)  # Sky 2026-12-07: outside the grid is out of bounds
        for name in FLAT_ROUGH_DROPPED:  # robot_lab's pruning has run; Isaac Lab's managers skip None terms
            setattr(self.rewards, name, None)


@configclass
class B2WStairsOnlyEnvCfg(B2WStairsClimbEnvCfg):
    """Stairs only (Sky 2026-12-07): the Climb task, where model_15300 learned to climb (terrains
    "stairs_tall": stairs up and down as a checkerboard, risers by curriculum row (0.10-0.40 m when it ran;
    terrains.STAIR_RISER_M since 2026-12-08), one riser
    height per staircase, 0.30 m treads; robot_lab's rewards, commands and posture penalty; the diagonal
    climb terms), with All-terrain v2's climb settings:
      * progress along the intended heading, and descending paid like climbing: model_15300 turned round
        on down tiles and climbed back up (Sky's playback);
      * climb and descent pay capped at the commanded speed: no reward for rushing;
      * the penalty gate off: a scratch run rights itself only to just under the gate [MEAS, probe_gate].
    No movement terms: their posture, hold and wheel-yaw rules work against climbing. The behaviour log is
    added for the per-tile speed ratio and base height.
    """

    climb_intended_heading: bool = True  # read by stair_climb.ClimbState
    climb_speed_cap: bool = True  # read by stair_climb.ClimbState
    penalty_upright_gate: bool = False  # read by stair_climb.ClimbState

    def __post_init__(self):
        super().__post_init__()
        from isaaclab.managers import CurriculumTermCfg as CurrTerm
        from isaaclab.managers import RewardTermCfg as RewTerm

        self.rewards.stair_descend = RewTerm(func=stair_climb.stair_descend, weight=ALL_DESCEND_WEIGHT)
        self.curriculum.behaviour = CurrTerm(func=movement.behaviour_log)
        terrains.no_outer_border(self)  # Sky 2026-12-07: outside the grid is out of bounds


# The stairs-only task for any robot (generic.py, RoboForge-Velocity-StairsOnly-<robot>-v0; Sky 2026-12-08: v1's
# stairs run, "the rewards the same way we had for the B2W" in b2w_stairsonly_physx). Read by stair_climb.ClimbState;
# generic.py sets them as env cfg fields, so they are saved in the run's params/env.yaml.
STAIRS_ONLY_FLAGS = {"climb_intended_heading": True, "climb_speed_cap": True, "penalty_upright_gate": False}


def stairs_only(cfg) -> None:
    """B2WStairsOnlyEnvCfg's changes on a robot_lab rough task cfg with any robot swapped in: the stairs_tall grid
    (stairs up and down as a checkerboard, risers terrains.STAIR_RISER_M by curriculum row, 0.30 m treads), the
    diagonal climb terms, descent paid like climbing, no outer border. With STAIRS_ONLY_FLAGS on the cfg the
    rewards are b2w_stairsonly_physx's (tests/test_stairs_v1.py). Call before robot_lab's zero-weight pruning.

    Not carried over: the behaviour log (movement.behaviour_log). It reads movement.MoveState, which only a
    movement term creates, and the stairs-only task has none: b2w_stairsonly_physx logged no Curriculum/behaviour
    scalar [MEAS, its TensorBoard]. It changes no reward.
    """
    from isaaclab.managers import RewardTermCfg as RewTerm

    cfg.scene.terrain.terrain_generator = terrains.training_generator("stairs_tall")  # start rows: robot_lab's
    stair_climb.add_terms(cfg)
    cfg.rewards.stair_descend = RewTerm(func=stair_climb.stair_descend, weight=ALL_DESCEND_WEIGHT)
    terrains.no_outer_border(cfg)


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
class B2WStairsReachEnvCfg(B2WStairsEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        robot = self.scene.robot  # a new InitialStateCfg: robot_lab's is shared with UNITREE_B2W_CFG
        robot.init_state = dataclasses.replace(robot.init_state, joint_pos=dict(REACH_POSE))
        self.rewards.joint_mirror.func = joint_mirror_about_default
        self.disable_zero_weight_rewards()


@configclass
class B2WStairsStepEnvCfg(B2WStairsReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()  # Reach already pruned the zero-weight terms (a second pass crashes)
        stair_stepping.add_terms(self)


@configclass
class B2WStairsPPORunnerCfg(UnitreeB2WRoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "b2w_stairs"
