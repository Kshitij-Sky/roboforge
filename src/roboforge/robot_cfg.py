"""Robot package -> Isaac Lab ``ArticulationCfg`` (layer 3 of the P1 plan). Imports Isaac Lab.

Built at runtime from the package's built URDF, its sidecar and the motor catalog, so there is
no generated Python to go stale:
  spawn       robot_lab's UNITREE_B2W_CFG converter settings with our URDF swapped in
              (rigid-body props, solver iterations, self-collision off, URDF drive gains 0) [CFG].
              The same settings for every package keep the B2-W gate a pure swap of source.
  init_state  sidecar init_state (urdf packages) or the spec's stand pose (parametric)
  actuators   one group per contract role, joints by role regex, fields from model/actuation.py
"""

from __future__ import annotations

from roboforge.model import actuation, motors
from roboforge.model.build import built_urdf, role_regex
from roboforge.model.package import load_package

SOFT_LIMIT_FACTOR = 0.9  # [CFG] robot_lab default for every quadruped


def init_state(pkg) -> tuple[tuple[float, float, float], dict[str, float]]:
    if pkg.kind == "parametric":
        from roboforge.model import parametric_quad, spec

        s = spec.load(pkg.sidecar)
        pose = parametric_quad.stand_pose(s)
        z = pose["base_z"] + parametric_quad.SPAWN_DZ
        return (0.0, 0.0, z), {f".*_{r}_joint": float(pose[r]) for r in ("hip", "thigh", "calf", "wheel")}
    init = pkg.data.get("init_state") or {}
    pos = tuple(float(v) for v in init["pos"])
    return pos, {k: float(v) for k, v in (init.get("joint_pos") or {}).items()}


def actuator_settings(pkg) -> dict[str, actuation.ActuatorSettings]:
    if pkg.kind == "parametric":
        from roboforge.model import spec

        return actuation.from_spec(spec.load(pkg.sidecar))
    cat = motors.load_catalog()
    v_bus = (pkg.data.get("power") or {}).get("v_bus_nominal")
    return {role: actuation.resolve(cfg, cat, v_bus=v_bus) for role, cfg in (pkg.data.get("actuators") or {}).items()}


def articulation_cfg(name: str, prim_path: str = "{ENV_REGEX_NS}/Robot"):
    from isaaclab.assets.articulation import ArticulationCfg
    from isaaclab.utils import replace
    from robot_lab.assets.unitree import UNITREE_B2W_CFG

    pkg = load_package(name)
    urdf = built_urdf(pkg)
    if not urdf.exists():
        raise FileNotFoundError(f"{urdf} not built: run `uv run rf build {pkg.name}`")
    pos, joint_pos = init_state(pkg)
    rx = role_regex(pkg)
    acts = {role: actuation.to_isaac_cfg(st, [rx[role]]) for role, st in actuator_settings(pkg).items()}
    soft = float(pkg.data.get("soft_joint_pos_limit_factor") or SOFT_LIMIT_FACTOR)
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=replace(UNITREE_B2W_CFG.spawn, asset_path=str(urdf)),
        init_state=ArticulationCfg.InitialStateCfg(pos=pos, joint_pos=joint_pos, joint_vel={".*": 0.0}),
        soft_joint_pos_limit_factor=soft,
        actuators=acts,
    )
