"""Yaw probe on the b2w_stairs task, flat ground, no policy (findings: benchmarks/TRACKER.md B4, 2026-12-04).

    uv run python scripts/yaw_probe.py [physics] [wheel_damping|-] [mesh|cyl] [mu]
    e.g. uv run python scripts/yaw_probe.py newton_mjwarp - cyl 0.5

A) Does a yaw command written the way `rf play` writes it reach the policy observation?
B) Can the robot skid-steer on its wheels? Legs held at the default pose (zero leg actions),
   wheel velocity targets set open-loop per env; measure body yaw rate and forward speed.
"""

import sys

import torch

from roboforge import terrains
from roboforge.isaac_session import as_torch, session, static_conditions

physics = sys.argv[1] if len(sys.argv) > 1 else "newton_mjwarp"
WHEEL_DAMPING = float(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-" else None  # None: robot_lab's 1.0
CYLINDER = len(sys.argv) > 3 and sys.argv[3] == "cyl"  # round wheels instead of the convex-hull mesh
MU = float(sys.argv[4]) if len(sys.argv) > 4 else None  # robot AND ground friction (Newton combines by max)


def cylinder_package():
    """unitree_b2w package with cylinder wheels: r 0.114, w 0.050 [URDF mesh], centred +-0.0432 m on the axle."""
    import re
    import xml.etree.ElementTree as ET

    from roboforge.model import build, package

    src = package.load_package("unitree_b2w")
    d = src.dir / "build" / "whatif_cyl"  # generated, gitignored
    d.mkdir(exist_ok=True)
    text = src.sidecar.read_text(encoding="utf-8").replace(
        "collision: {}", "collision: {wheel: {shape: cylinder, radius: 0.114, width: 0.050}}  # [URDF] mesh extents")
    (d / "robot.yaml").write_text(text, encoding="utf-8")
    pkg = package.load_package(d)
    out = build.build(pkg)[0]
    tree = ET.parse(out)
    for lk in tree.getroot().findall("link"):
        if re.fullmatch(r"(FL|FR|RL|RR)_foot", lk.get("name", "")):
            y = 0.0432 if lk.get("name")[1] == "L" else -0.0432
            lk.find("collision/origin").set("xyz", f"0 {y} 0")
    tree.write(out)
    return d
TASK = "RoboForge-Velocity-Stairs-B2W-v0"
# per env: (label, wheel target rad/s for FR, FL, RR, RL)
TESTS = []
for w in (5.0, 15.0, 30.0):
    TESTS.append((f"all +{w:g}", (w, w, w, w)))
    TESTS.append((f"R+{w:g} L-{w:g}", (w, -w, w, -w)))
TESTS.append(("still", (0.0, 0.0, 0.0, 0.0)))
N = len(TESTS)


def hook(cfg):
    material = cfg.events.randomize_rigid_body_material
    static_conditions(cfg, N)
    if MU is not None:  # fixed friction on every robot body, and the same on the ground
        material.params["static_friction_range"] = (MU, MU)
        material.params["dynamic_friction_range"] = (MU, MU)
        material.params["restitution_range"] = (0.0, 0.0)
        cfg.events.randomize_rigid_body_material = material
        cfg.scene.terrain.physics_material.static_friction = MU
        cfg.scene.terrain.physics_material.dynamic_friction = MU
        print(f"friction: robot and ground mu {MU}")
    c = cfg.commands.base_velocity
    c.heading_command = False
    c.rel_standing_envs = 0.0
    c.resampling_time_range = (1.0e6, 1.0e6)
    cfg.episode_length_s = 1.0e6
    terrains.apply(cfg, "flat", 0.5, N)
    if CYLINDER:
        from roboforge.robot_cfg import articulation_cfg

        cfg.scene.robot = articulation_cfg(str(cylinder_package()))
        print("wheel collision: cylinder r 0.114 w 0.050")
    if WHEEL_DAMPING is not None:
        cfg.scene.robot.actuators["wheel"].damping = WHEEL_DAMPING
    print(f"wheel actuator: {type(cfg.scene.robot.actuators['wheel']).__name__} damping "
          f"{cfg.scene.robot.actuators['wheel'].damping} effort {cfg.scene.robot.actuators['wheel'].effort_limit_sim}")


with session(TASK, None, physics=physics, env_cfg_hook=hook) as s:
    env, robot = s.unwrapped, s.unwrapped.scene["robot"]
    am, om = env.action_manager, env.observation_manager
    term = env.command_manager.get_term("base_velocity")
    s.env.reset()

    # ---- A: command -> observation
    zero = torch.zeros(env.num_envs, am.total_action_dim, device=s.device)
    term.vel_command_b[:] = 0.0
    term.vel_command_b[:, 2] = 0.8
    s.env.step(zero)
    term.vel_command_b[:, 2] = 0.8
    obs = om.compute_group("policy")
    obs = obs["policy"] if isinstance(obs, dict) else obs
    names, dims = om.active_terms["policy"], om.group_obs_term_dim["policy"]
    off = 0
    for n, d in zip(names, dims):
        size = 1
        for x in d:
            size *= x
        if "command" in n:
            sl = obs[0, off:off + size].tolist()
            print(f"A) obs term '{n}' (dim {tuple(d)}): {[round(v, 3) for v in sl]}   (command set to [0, 0, 0.8])")
        off += size
    print(f"A) command term now: {[round(v, 3) for v in term.vel_command_b[0].tolist()]}")

    # ---- B: open-loop skid steer
    vel_term = am._terms["joint_vel"]
    wheel_names = list(vel_term.cfg.joint_names)
    scale = vel_term.cfg.scale
    pos_dim = am._terms["joint_pos"].action_dim
    print(f"B) wheel action order {wheel_names}, scale {scale}; physics {physics}; dt {env.step_dt}")
    act = torch.zeros(env.num_envs, am.total_action_dim, device=s.device)
    for i, (_, w) in enumerate(TESTS):
        act[i, pos_dim:pos_dim + 4] = torch.tensor(w, device=s.device) / scale
    term.vel_command_b[:] = 0.0
    s.env.reset()
    wid = [robot.joint_names.index(n) for n in wheel_names]
    settle, measure = round(1.0 / env.step_dt), round(3.0 / env.step_dt)
    acc = {"vx": 0, "vy": 0, "wz": 0, "wq": 0, "tau": 0}
    for k in range(settle + measure):
        s.env.step(act)
        if k >= settle:
            v = as_torch(robot.data.root_lin_vel_b)
            w = as_torch(robot.data.root_ang_vel_b)
            acc["vx"] = acc["vx"] + v[:, 0] / measure
            acc["vy"] = acc["vy"] + v[:, 1] / measure
            acc["wz"] = acc["wz"] + w[:, 2] / measure
            acc["wq"] = acc["wq"] + as_torch(robot.data.joint_vel)[:, wid] / measure
            acc["tau"] = acc["tau"] + as_torch(robot.data.applied_torque)[:, wid].abs() / measure
    print(f"{'test':<14}{'vx m/s':>8}{'vy m/s':>8}{'yaw rad/s':>11}"
          "   wheel speeds rad/s (FR FL RR RL)   |wheel torque| N*m")
    for i, (label, _) in enumerate(TESTS):
        wq = " ".join(f"{x:+6.1f}" for x in acc["wq"][i].tolist())
        tq = " ".join(f"{x:5.1f}" for x in acc["tau"][i].tolist())
        v = f"{float(acc['vx'][i]):>+8.2f}{float(acc['vy'][i]):>+8.2f}{float(acc['wz'][i]):>+11.3f}"
        print(f"{label:<14}{v}   {wq}   {tq}")
