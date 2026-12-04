"""Yaw probe on the b2w_stairs task, flat ground, no policy (findings: benchmarks/TRACKER.md B4).

A) Does a yaw command written the way `rf play` writes it reach the policy observation?
B) Can the robot skid-steer on its wheels? Wheel velocity targets set open-loop per env; the
   legs either get zero actions (they sag under the training gains) or, with --hold, an
   integral correction on their targets that holds them at the default pose with the training
   gains unchanged. Measures yaw rate, forward speed, wheel speed and torque, per-wheel normal
   load, base tilt and height, and contact force on any body that is not a wheel.

    uv run python scripts/yaw_probe.py --hold
    uv run python scripts/yaw_probe.py --physics ovphysx --wheel-damping 5 --cyl --mu 0.5
"""

import argparse
import math

import torch

from roboforge import terrains
from roboforge.isaac_session import as_torch, session, static_conditions

ap = argparse.ArgumentParser()
ap.add_argument("--physics", default="newton_mjwarp")
ap.add_argument("--wheel-damping", type=float, help="default: robot_lab's 1.0")
ap.add_argument("--wheel-effort", type=float, help="default: robot_lab's 20 N*m")
ap.add_argument("--cyl", action="store_true", help="cylinder wheels instead of the convex-hull mesh")
ap.add_argument("--mu", type=float, help="robot friction; also the ground's unless --ground-mu")
ap.add_argument("--ground-mu", type=float, help="ground friction (robot_lab: 1.0, combine multiply)")
ap.add_argument("--hold", action="store_true", help="hold the legs at the default pose (slow integral on targets)")
ap.add_argument("--leg-kp", type=float, help="leg stiffness for the probe (robot_lab: 160)")
ap.add_argument("--leg-kd", type=float, help="leg damping for the probe (robot_lab: 5)")
ap.add_argument("--speeds", default="5,15,30", help="wheel targets in rad/s")
a = ap.parse_args()

HOLD_GAIN = 0.01  # [CFG] fraction of the leg position error added to the target per control step
HOLD_CLAMP = 0.8  # [CFG] rad, largest target offset the hold may add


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
TESTS = []  # per env: (label, wheel target rad/s for FR, FL, RR, RL)
for w in (float(x) for x in a.speeds.split(",")):
    TESTS.append((f"all +{w:g}", (w, w, w, w)))
    TESTS.append((f"R+{w:g} L-{w:g}", (w, -w, w, -w)))
TESTS.append(("still", (0.0, 0.0, 0.0, 0.0)))
N = len(TESTS)


def hook(cfg):
    material = cfg.events.randomize_rigid_body_material
    static_conditions(cfg, N)
    if a.mu is not None:  # fixed friction on every robot body, and the same on the ground
        material.params["static_friction_range"] = (a.mu, a.mu)
        material.params["dynamic_friction_range"] = (a.mu, a.mu)
        material.params["restitution_range"] = (0.0, 0.0)
        cfg.events.randomize_rigid_body_material = material
        g = a.mu if a.ground_mu is None else a.ground_mu
        cfg.scene.terrain.physics_material.static_friction = g
        cfg.scene.terrain.physics_material.dynamic_friction = g
    c = cfg.commands.base_velocity
    c.heading_command = False
    c.rel_standing_envs = 0.0
    c.resampling_time_range = (1.0e6, 1.0e6)
    cfg.episode_length_s = 1.0e6
    terrains.apply(cfg, "flat", 0.5, N)
    if a.cyl:
        from roboforge.robot_cfg import articulation_cfg

        cfg.scene.robot = articulation_cfg(str(cylinder_package()))
    for role in ("hip", "thigh", "calf"):
        if a.leg_kp is not None:
            cfg.scene.robot.actuators[role].stiffness = a.leg_kp
        if a.leg_kd is not None:
            cfg.scene.robot.actuators[role].damping = a.leg_kd
    wheel = cfg.scene.robot.actuators["wheel"]
    if a.wheel_damping is not None:
        wheel.damping = a.wheel_damping
    if a.wheel_effort is not None:
        wheel.joint_effort_limit = a.wheel_effort
    print(f"physics {a.physics}; wheels {'cylinder' if a.cyl else 'mesh hull'}, {type(wheel).__name__} damping "
          f"{wheel.damping} effort {wheel.joint_effort_limit}; mu robot {a.mu} ground "
          f"{cfg.scene.terrain.physics_material.static_friction} "
          f"({cfg.scene.terrain.physics_material.friction_combine_mode}); "
          f"legs kp {cfg.scene.robot.actuators['calf'].stiffness} kd {cfg.scene.robot.actuators['calf'].damping}"
          f"{', integral hold' if a.hold else ', zero action'}")


with session(TASK, None, physics=a.physics, env_cfg_hook=hook) as s:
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
    off = 0
    for n, d in zip(om.active_terms["policy"], om.group_obs_term_dim["policy"]):
        size = math.prod(d)
        if "command" in n:
            sl = obs[0, off:off + size].tolist()
            print(f"A) obs term '{n}' (dim {tuple(d)}): {[round(v, 3) for v in sl]}   (command set to [0, 0, 0.8])")
        off += size

    # ---- B: open-loop skid steer
    pos_term, vel_term = am._terms["joint_pos"], am._terms["joint_vel"]
    wheel_names, scale = list(vel_term.cfg.joint_names), vel_term.cfg.scale
    pos_dim = pos_term.action_dim
    leg_names = list(pos_term._joint_names)
    leg_ids = [robot.joint_names.index(n) for n in leg_names]
    leg_scale = pos_term._scale  # (envs, 12): robot_lab's 0.125 hip, 0.25 thigh/calf
    wid = [robot.joint_names.index(n) for n in wheel_names]
    sensor = env.scene.sensors["contact_forces"]
    foot_ids, foot_names = sensor.find_bodies(".*_foot", preserve_order=True)
    other_ids = [i for i in range(len(sensor.body_names)) if i not in foot_ids]
    foot_cols = [foot_ids[foot_names.index(f"{n[:2]}_foot")] for n in wheel_names]  # wheel-joint order
    body_foot = [robot.body_names.index(f"{n[:2]}_foot") for n in wheel_names]
    print(f"B) wheel order {wheel_names}, scale {scale}; legs {leg_names[:3]}...; dt {env.step_dt}")

    act = torch.zeros(env.num_envs, am.total_action_dim, device=s.device)
    for i, (_, w) in enumerate(TESTS):
        act[i, pos_dim:pos_dim + 4] = torch.tensor(w, device=s.device) / scale
    term.vel_command_b[:] = 0.0
    s.env.reset()
    q0 = as_torch(robot.data.default_joint_pos)[:, leg_ids]
    settle, measure = round(2.0 / env.step_dt), round(3.0 / env.step_dt)
    acc = {}

    def add(k, v):
        acc[k] = acc.get(k, 0) + v / measure

    first = round(1.0 / env.step_dt)  # the hold starts from the sag measured after 1 s of zero action
    for k in range(settle + measure):
        if a.hold and k >= first:
            err = q0 - as_torch(robot.data.joint_pos)[:, leg_ids]
            off = (act[:, :pos_dim] * leg_scale + HOLD_GAIN * err).clamp(-HOLD_CLAMP, HOLD_CLAMP)
            act[:, :pos_dim] = off / leg_scale
        if k == settle - 1:
            e = (q0 - as_torch(robot.data.joint_pos)[:, leg_ids]).abs().max(dim=1).values
            print(f"leg error at end of settle, per env: {[round(x, 3) for x in e.tolist()]} rad")
        step = act.clone()
        if k < settle:  # settle on the legs with the wheels still, then start the wheel tests
            step[:, pos_dim:pos_dim + 4] = 0.0
        s.env.step(step)
        if k >= settle:
            add("vx", as_torch(robot.data.root_lin_vel_b)[:, 0])
            add("wz", as_torch(robot.data.root_ang_vel_b)[:, 2])
            add("wq", as_torch(robot.data.joint_vel)[:, wid])
            add("tau", as_torch(robot.data.applied_torque)[:, wid].abs())
            f = as_torch(sensor.data.net_forces_w)
            add("fz", f[:, foot_cols, 2])
            add("other", f[:, other_ids].norm(dim=-1).sum(dim=1))
            g = as_torch(robot.data.projected_gravity_b)
            add("roll", torch.rad2deg(torch.atan2(g[:, 1], -g[:, 2])))
            add("pitch", torch.rad2deg(torch.atan2(-g[:, 0], -g[:, 2])))
            add("z", as_torch(robot.data.root_pos_w)[:, 2] - env.scene.env_origins[:, 2])
            add("legerr", (q0 - as_torch(robot.data.joint_pos)[:, leg_ids]).abs().max(dim=1).values)

    # wheel geometry in the base frame, from the "still" env
    from isaaclab.utils.math import quat_apply_inverse

    i = N - 1
    root = as_torch(robot.data.root_pos_w)[i]
    quat = as_torch(robot.data.root_quat_w)[i:i + 1].expand(4, 4)
    pb = quat_apply_inverse(quat, as_torch(robot.data.body_pos_w)[i, body_foot] - root)
    L = float(pb[[0, 1], 0].mean() - pb[[2, 3], 0].mean())
    T = float(pb[[1, 3], 1].mean() - pb[[0, 2], 1].mean())
    print(f"wheel centres, base frame (still env): wheelbase L {L:.3f} m, track T {T:.3f} m, "
          f"{float(pb[:, 2].mean()):+.3f} m below base origin")

    print(f"\n{'test':<13}{'vx':>6}{'yaw':>7}  {'wheel rad/s (FR FL RR RL)':<28}{'|tau| N*m':<22}"
          f"{'Fz N (FR FL RR RL)':<24}{'other N':>8}{'roll':>6}{'pitch':>6}{'z m':>6}{'leg err':>8}")
    for i, (label, _) in enumerate(TESTS):
        wq = " ".join(f"{x:+6.1f}" for x in acc["wq"][i].tolist())
        tq = " ".join(f"{x:4.1f}" for x in acc["tau"][i].tolist())
        fz = " ".join(f"{x:5.0f}" for x in acc["fz"][i].tolist())
        print(f"{label:<13}{float(acc['vx'][i]):>+6.2f}{float(acc['wz'][i]):>+7.3f}  {wq:<28}{tq:<22}{fz:<24}"
              f"{float(acc['other'][i]):>8.0f}{float(acc['roll'][i]):>+6.1f}{float(acc['pitch'][i]):>+6.1f}"
              f"{float(acc['z'][i]):>6.3f}{float(acc['legerr'][i]):>8.3f}")
