"""Generic wheeled-quadruped velocity tasks for any robot package: RoboForge-Velocity-{Flat,Rough,Moves}-<robot>-v0,
and RoboForge-Velocity-{StairsOnly,StairsPose,StairsPoseRamp,AllTerrain,AllTerrainHold}-<robot>-v0 for parametric
packages (v1).

robot_lab's B2-W task (rewards, observations, terrain, curriculum) with the robot swapped for
our package: ``robot_cfg.articulation_cfg(robot)`` and the names from the built URDF
(``model.build.robot_names``). Reward weights stay robot_lab's; experiments change them.
Moves = Flat with the six-movement command (moves.py), the first task for a new robot.
StairsOnly (Sky 2026-12-08) = Rough with b2w_stairsonly_physx's changes (stairs.stairs_only: the stairs_tall grid,
the climb terms, descent pay, no outer border, STAIRS_ONLY_FLAGS) and the stair stance as the default pose
(model/stance.py: front legs pitched forward so the front wheels lead the body by one wheel radius; rear legs at
the stand pose). The default pose is the zero of the leg actions and joint observations, the reset pose and the
posture penalties' target, so the mirror penalty compares deviations from it (stairs.joint_mirror_about_default,
as B2-W's Reach task): robot_lab's compares raw angles and would pay the front legs back to the rear legs' angles.
StairsPose (Sky 2026-12-09) = StairsOnly + pose.apply: the six-move command, the body height held, the hip splay
penalised, motion at zero command penalised (pose.py). StairsPoseRamp = StairsPose with the height and hip-splay
weights ramped in over pose.RAMP_ITERATIONS (pose.py). AllTerrain (Sky 2026-12-10) = StairsPose + all_terrain.apply:
the all-terrain grid, b2w_move_physx's stepping-yaw and hold terms, the hip priced under forward / backward / stand,
pitch free on stairs tiles (all_terrain.py).
AllTerrainHold (Sky 2026-12-11) = AllTerrain + hold.apply: a penalty on motion at zero command, released past a
steady 40 deg tilt for a slow descent (hold.py).

Classes are created per package when this module is imported (at environment creation, after
roboforge.compat), and registered by name from ``__init__`` without importing robot_lab.
"""

from __future__ import annotations

import dataclasses

from isaaclab.utils import configclass
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.unitree_b2w.agents.rsl_rl_ppo_cfg import (
    UnitreeB2WFlatPPORunnerCfg,
    UnitreeB2WRoughPPORunnerCfg,
)
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.unitree_b2w.flat_env_cfg import (
    UnitreeB2WFlatEnvCfg,
)
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.unitree_b2w.rough_env_cfg import (
    UnitreeB2WRoughEnvCfg,
)

from roboforge import terrains
from roboforge.model.build import robot_names
from roboforge.model.package import list_packages, load_package
from roboforge.robot_cfg import articulation_cfg
from roboforge.tasks.locomotion import all_terrain, hold, moves, pose, stairs
from roboforge.torque_record import joint_limits

TERRAINS = {"Flat": (UnitreeB2WFlatEnvCfg, UnitreeB2WFlatPPORunnerCfg),
            "Rough": (UnitreeB2WRoughEnvCfg, UnitreeB2WRoughPPORunnerCfg),
            "Moves": (UnitreeB2WFlatEnvCfg, UnitreeB2WFlatPPORunnerCfg),  # + moves.apply
            "StairsOnly": (UnitreeB2WRoughEnvCfg, UnitreeB2WRoughPPORunnerCfg),  # + stairs.stairs_only, stance
            "StairsPose": (UnitreeB2WRoughEnvCfg, UnitreeB2WRoughPPORunnerCfg),  # StairsOnly + pose.apply
            "StairsPoseRamp": (UnitreeB2WRoughEnvCfg, UnitreeB2WRoughPPORunnerCfg),  # + the posture ramp
            "AllTerrain": (UnitreeB2WRoughEnvCfg, UnitreeB2WRoughPPORunnerCfg),  # StairsPose + all_terrain.apply
            "AllTerrainHold": (UnitreeB2WRoughEnvCfg, UnitreeB2WRoughPPORunnerCfg)}  # AllTerrain + hold.apply
PARAMETRIC_ONLY = ("StairsOnly", "StairsPose", "StairsPoseRamp", "AllTerrain", "AllTerrainHold")  # stair stance
STAIRS = PARAMETRIC_ONLY


def wheeled_packages() -> list[str]:
    out = []
    for name in list_packages():
        pkg = load_package(name)
        if pkg.kind == "parametric" or "wheel" in (pkg.data.get("joints") or {}):
            out.append(name)
    return out


def class_names(robot: str, terrain: str) -> tuple[str, str]:
    return f"{terrain}_{robot}_EnvCfg", f"{terrain}_{robot}_PPORunnerCfg"


def _make(robot: str, terrain: str):
    base_env, base_ppo = TERRAINS[terrain]
    env_name, ppo_name = class_names(robot, terrain)
    if terrain in PARAMETRIC_ONLY and load_package(robot).kind != "parametric":
        return None, None
    try:
        n = robot_names(robot)
    except FileNotFoundError:
        return None, None  # not built yet: the task fails with a clear message only if someone uses it

    def env_post_init(self):
        base_env.__post_init__(self)
        self.scene.robot = articulation_cfg(robot)
        terrains.robot_lab_friction(self)  # robot_lab's 0.3-1.0 friction on Newton too (benchmarks B4)
        for sc in ("height_scanner", "height_scanner_base"):
            s = getattr(self.scene, sc, None)
            if s is not None:
                s.prim_path = f"{{ENV_REGEX_NS}}/Robot/Geometry/{n.base_link}"
        if len(n.wheel_links) == 4:
            fl, fr, rl, rr = (n.wheel_links[["FR", "FL", "RR", "RL"].index(leg)] for leg in ("FL", "FR", "RL", "RR"))
            self.rewards.feet_gait.params["synced_feet_pair_names"] = ((fl, rr), (fr, rl))
        if terrain == "Moves":
            moves.apply(self)
        if terrain in STAIRS:
            from roboforge.model.stance import stair_stance

            stairs.stairs_only(self)
            r = self.scene.robot  # a new InitialStateCfg, as stairs.B2WStairsReachEnvCfg
            r.init_state = dataclasses.replace(r.init_state, joint_pos=dict(stair_stance(robot)["joint_pos"]))
            self.rewards.joint_mirror.func = stairs.joint_mirror_about_default
        hips = [j for j in n.leg_joints if j.endswith("_hip_joint")]
        if terrain in ("StairsPose", "StairsPoseRamp", "AllTerrain", "AllTerrainHold"):
            pose.apply(self, hips, ramp_iterations=pose.RAMP_ITERATIONS if terrain == "StairsPoseRamp" else 0)
        if terrain in ("AllTerrain", "AllTerrainHold"):
            all_terrain.apply(self, hips)
            self.move_wheel_tau_max = min(joint_limits(self.scene.robot.actuators, n.wheel_joints))
        if terrain == "AllTerrainHold":
            hold.apply(self)
        if type(self).__name__ == env_name:
            self.disable_zero_weight_rewards()

    flags = stairs.STAIRS_ONLY_FLAGS if terrain in STAIRS else {}
    # read by movement.MoveState: the hold anchor's settle time; the wheel torque cap (set in env_post_init)
    move = {"move_hold_settle_s": all_terrain.HOLD_SETTLE_S, "move_wheel_tau_max": 0.0}
    move = move if terrain in ("AllTerrain", "AllTerrainHold") else {}
    if terrain == "AllTerrainHold":  # the hold's release past a steady tilt (hold.py)
        move = {**move, "move_hold_free_tilt_deg": hold.FREE_TILT_DEG, "move_hold_free_after_s": hold.FREE_AFTER_S}
    env_cls = type(env_name, (base_env,), {
        "__module__": __name__,
        "__annotations__": {"base_link_name": str, "foot_link_name": str, "leg_joint_names": list,
                            "wheel_joint_names": list, "joint_names": list, **{k: bool for k in flags},
                            **{k: float for k in move}},
        "base_link_name": n.base_link,
        "foot_link_name": n.wheel_link_regex,
        "leg_joint_names": n.leg_joints,
        "wheel_joint_names": n.wheel_joints,
        "joint_names": n.leg_joints + n.wheel_joints,
        **flags,
        **move,
        "__post_init__": env_post_init,
    })

    def ppo_post_init(self):
        base_ppo.__post_init__(self)
        self.experiment_name = f"{robot}_{terrain.lower()}"

    ppo_cls = type(ppo_name, (base_ppo,), {"__module__": __name__, "__post_init__": ppo_post_init})
    return configclass(env_cls), configclass(ppo_cls)


for _robot in wheeled_packages():
    for _terrain in TERRAINS:
        _env, _ppo = _make(_robot, _terrain)
        if _env is not None:
            _en, _pn = class_names(_robot, _terrain)
            globals()[_en], globals()[_pn] = _env, _ppo
