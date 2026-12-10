"""Locomotion tasks (wheeled-legged velocity tracking: blind, height-scan teacher, depth student).

Plan: ../../TRACKER.md (P4/P6). Benchmark variants: benchmarks/TRACKER.md (B4).
Config modules are referenced by string so robot_lab is NOT imported here — importing it before
roboforge.compat has run would break physics=ovphysx (see compat.py).
"""

import gymnasium as gym

gym.register(
    id="RoboForge-Velocity-Flat-B2W-RealRange-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.real_range:B2WFlatRealRangeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.real_range:B2WFlatRealRangePPORunnerCfg",
    },
)

for _id, _cfg in (("RoboForge-Velocity-Stairs-B2W-v0", "B2WStairsEnvCfg"),
                  ("RoboForge-Velocity-Stairs-B2W-Perceptive-v0", "B2WStairsPerceptiveEnvCfg"),
                  ("RoboForge-Velocity-Stairs-B2W-Reach-v0", "B2WStairsReachEnvCfg"),
                  ("RoboForge-Velocity-Stairs-B2W-Step-v0", "B2WStairsStepEnvCfg"),
                  ("RoboForge-Velocity-StairsTall-B2W-v0", "B2WStairsTallEnvCfg"),
                  ("RoboForge-Velocity-StairsClimb-B2W-v0", "B2WStairsClimbEnvCfg"),
                  ("RoboForge-Velocity-Move-B2W-v0", "B2WMoveEnvCfg"),
                  ("RoboForge-Velocity-AllTerrain-B2W-v0", "B2WAllTerrainEnvCfg"),
                  ("RoboForge-Velocity-AllTerrain-B2W-v1", "B2WAllTerrainV1EnvCfg"),
                  ("RoboForge-Velocity-AllTerrain-B2W-v2", "B2WAllTerrainV2EnvCfg"),
                  ("RoboForge-Velocity-FlatRough-B2W-v0", "B2WFlatRoughEnvCfg"),
                  ("RoboForge-Velocity-StairsOnly-B2W-v0", "B2WStairsOnlyEnvCfg")):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.stairs:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{__name__}.stairs:B2WStairsPPORunnerCfg",
        },
    )


# Generic tasks for every wheeled robot package in robots/ (generic.py; built with `rf build`).
def _register_generic() -> None:
    from roboforge.model.package import list_packages, load_package

    for robot in list_packages():
        pkg = load_package(robot)
        if pkg.kind != "parametric" and "wheel" not in (pkg.data.get("joints") or {}):
            continue
        stairs = ("StairsOnly", "StairsPose", "StairsPoseRamp", "AllTerrain", "AllTerrainHold")  # = PARAMETRIC_ONLY
        stairs = stairs if pkg.kind == "parametric" else ()
        for terrain in ("Flat", "Rough", "Moves", *stairs):  # generic.TERRAINS
            gym.register(
                id=f"RoboForge-Velocity-{terrain}-{robot}-v0",
                entry_point="isaaclab.envs:ManagerBasedRLEnv",
                disable_env_checker=True,
                kwargs={
                    "env_cfg_entry_point": f"{__name__}.generic:{terrain}_{robot}_EnvCfg",
                    "rsl_rl_cfg_entry_point": f"{__name__}.generic:{terrain}_{robot}_PPORunnerCfg",
                },
            )


_register_generic()
