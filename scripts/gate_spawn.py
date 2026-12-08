"""P1.3 spawn gates: a robot package must spawn in Isaac Lab as the robot it claims to be.

  props    dump the spawned articulation (names, masses, inertias, limits, drive settings,
           actuator groups) and the task config (robot excluded) for one task, as JSON
  compare  diff two dumps; exit 1 on any difference
  stand    zero actions for N steps: the robot must hold its stand (tilt, height, limits, PD sag);
           also reports the stance (wheel centres in the base frame, front/rear load), ungated

Gate 1 (pure swap of source): props of robot_lab's B2-W task == props of
RoboForge-Velocity-Flat-unitree_b2w-v0, field for field.
Gate 2: v1 holds its stand on newton_mjwarp and ovphysx.

Randomisation is switched off (startup mass/material/CoM events, reset gain randomisation,
pushes; the base resets upright and still via isaac_session.validation_conditions), so the numbers
are the asset's own. The reset-joints event stays: robot_lab's is already deterministic (scale 1,
velocity 0) and it is what writes the default pose at reset; without it the joints start at 0,
outside the calf limit, and the solver throws the robot. Few envs, headless: safe to run while a
training run holds the GPU.

    uv run python scripts/gate_spawn.py props --task RobotLab-Isaac-Velocity-Flat-Unitree-B2W-v0 --out a.json
    uv run python scripts/gate_spawn.py props --task RoboForge-Velocity-Flat-unitree_b2w-v0 --out b.json
    uv run python scripts/gate_spawn.py compare a.json b.json
    uv run python scripts/gate_spawn.py stand --task RoboForge-Velocity-Flat-v1_wheeled_quad-v0 --physics ovphysx
    uv run python scripts/gate_spawn.py stand --task RoboForge-Velocity-Stairs-B2W-Reach-v0 --flat
    uv run python scripts/gate_spawn.py stand --task RoboForge-Velocity-Stairs-B2W-Reach-v0 --flat --leg-kp 1000 --leg-kd 40

At robot_lab's B2-W gains (Kp 160) zero action is a squat: the rear legs sag ~0.4 rad and the
base tilts ~15 deg on both stairs stances `[MEAS]` 2026-12-04, so the tilt check fails; a
trained policy holds its stance with an action offset. --leg-kp (probe only) holds the default
pose so the stance report shows the designed stance's load split.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROBOT_FIELDS = (
    "default_mass", "default_inertia", "default_joint_pos", "default_joint_vel", "default_root_pose",
    "joint_pos_limits", "soft_joint_pos_limits", "joint_vel_limits", "joint_effort_limits",
    "joint_stiffness", "joint_damping", "joint_armature", "joint_friction_coeff",
)
ACT_FIELDS = (
    "joint_names_expr", "effort_limit", "velocity_limit", "effort_limit_sim", "velocity_limit_sim",
    "saturation_effort", "stiffness", "damping", "armature", "friction",
)
def _quiet(n_envs: int):
    def hook(cfg):
        from roboforge.isaac_session import static_conditions

        static_conditions(cfg, n_envs)
        cfg._gate_cfg = _cfg_dump(cfg)  # after the hook, before the sim mutates anything

    return hook


def _cfg_dump(cfg) -> dict:
    from isaaclab.utils.dict import class_to_dict

    d = class_to_dict(cfg)
    d["scene"].pop("robot", None)
    d.pop("_gate_cfg", None)
    return json.loads(json.dumps(d, default=str))


def _tolist(x):
    from roboforge.isaac_session import as_torch

    return as_torch(x)[0].detach().cpu().double().tolist()


def cmd_props(a) -> int:
    from roboforge.isaac_session import session

    holder = {}

    def hook(cfg):
        _quiet(2)(cfg)
        holder["cfg"] = cfg._gate_cfg
        del cfg._gate_cfg

    with session(a.task, None, physics=a.physics, env_cfg_hook=hook) as s:
        robot = s.unwrapped.scene["robot"]
        out = {
            "task": a.task, "physics": a.physics,
            "joint_names": list(robot.joint_names), "body_names": list(robot.body_names),
            "robot": {f: _tolist(getattr(robot.data, f)) for f in ROBOT_FIELDS},
            # the configured groups (newton_mjwarp runs them as native actuators without a cfg);
            # what the joints actually got is in "robot" above
            "actuators": {g: {"type": type(c).__name__,
                              **{f: json.loads(json.dumps(getattr(c, f, None), default=str)) for f in ACT_FIELDS}}
                          for g, c in robot.cfg.actuators.items()},
            "cfg": holder["cfg"],
        }
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {a.out}: {len(out['joint_names'])} joints, {len(out['body_names'])} bodies, "
          f"total mass {sum(out['robot']['default_mass']):.3f} kg")
    return 0


def _diff(a, b, path, out, rtol=1e-6, atol=1e-9):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k}: only in {'first' if k in a else 'second'}")
            else:
                _diff(a[k], b[k], f"{path}.{k}", out, rtol, atol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                _diff(x, y, f"{path}[{i}]", out, rtol, atol)
    elif isinstance(a, float) or isinstance(b, float):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))) or not (
                math.isclose(a, b, rel_tol=rtol, abs_tol=atol) or (math.isinf(a) and a == b)):
            out.append(f"{path}: {a!r} != {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")


# Fields that must differ between the two tasks: their names, and the registry-derived class names.
EXPECTED = ("task", "cfg.ui_window_class_type")


def cmd_compare(a) -> int:
    x, y = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a.first, a.second))
    out: list[str] = []
    _diff(x, y, "", out)
    out = [d for d in out if not d.lstrip(".").startswith(EXPECTED)]
    for d in out:
        print(d.lstrip("."))
    print(f"{'PASS' if not out else 'FAIL'}: {len(out)} difference(s) "
          f"({x['task']} vs {y['task']}, physics {x['physics']}/{y['physics']})")
    return 0 if not out else 1


def cmd_stand(a) -> int:
    """Zero actions = hold the default pose. Holding = upright, not sinking, no joint parked on a
    limit, and every leg joint held by its configured actuator: static PD error == tau / Kp.

    The size of the sag is reported, not gated: it is set by the PD stiffness (estimated for v1),
    which is a gains question, not a spawn fault.
    """
    import torch

    from roboforge.isaac_session import as_torch, session

    def hook(cfg):
        _strip_gate(_quiet(a.envs))(cfg)
        if a.flat:
            from roboforge import terrains

            terrains.apply(cfg, "flat", 0.5, a.envs)
        if a.leg_kp is not None:
            for name, act in cfg.scene.robot.actuators.items():
                if not re.search(r"wheel|foot", name):
                    act.stiffness, act.damping = a.leg_kp, a.leg_kd

    with session(a.task, None, physics=a.physics, env_cfg_hook=hook) as s:
        env, robot = s.unwrapped, s.unwrapped.scene["robot"]
        dt = env.step_dt
        names = list(robot.joint_names)
        legs = [i for i, n in enumerate(names) if not re.search(r"wheel|foot", n)]
        kp = torch.zeros(len(names))
        for c in robot.cfg.actuators.values():
            for i, n in enumerate(names):
                if any(re.fullmatch(e, n) for e in c.joint_names_expr):
                    k = c.stiffness
                    kp[i] = next(v for e, v in k.items() if re.fullmatch(e, n)) if isinstance(k, dict) else k
        q0 = as_torch(robot.data.default_joint_pos).clone()
        z0 = float(as_torch(robot.data.default_root_pose)[0, 2])
        lim = as_torch(robot.data.soft_joint_pos_limits)
        zero = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=s.device)
        s.env.reset()
        height = lambda: (as_torch(robot.data.root_pos_w)[:, 2] - env.scene.env_origins[:, 2])  # noqa: E731
        print(f"{a.task} on {a.physics}: {env.num_envs} envs, {a.steps} steps x {dt * 1e3:.0f} ms, spawn z {z0:.3f} m")
        tilt_max, z_settle, on_limit = 0.0, None, False
        for k in range(a.steps):
            s.env.step(zero)
            if k == 0:
                _report_stance(env, robot, "at the default pose (first step, in the air)", load=False)
            g = as_torch(robot.data.projected_gravity_b)
            tilt = torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1))).max().item()
            q = as_torch(robot.data.joint_pos)
            err = (q[:, legs] - q0[:, legs]).abs().max().item()
            if k == a.settle:
                z_settle = height().mean().item()
            if k >= a.settle:
                tilt_max = max(tilt_max, tilt)
                ql = q[:, legs]
                on_limit |= bool(((ql - lim[:, legs, 0]) < 1e-3).any() or ((lim[:, legs, 1] - ql) < 1e-3).any())
            if k % max(1, a.steps // 10) == 0 or k == a.steps - 1:
                print(f"  t={k * dt:5.2f}s  z={height().mean().item():.3f} m  tilt={tilt:5.2f} deg  leg err={err:.4f} rad")
        z_end = height().mean().item()
        q = as_torch(robot.data.joint_pos).cpu()
        tau = as_torch(robot.data.applied_torque).cpu()
        q0c = q0.cpu()
        print("  static sag per leg joint (mean over envs): error | tau | tau/Kp")
        pd_worst = 0.0
        for i in legs:
            e = (q0c[:, i] - q[:, i]).mean().item()
            tq = tau[:, i].mean().item()
            pred = tq / kp[i].item() if kp[i] > 0 else float("nan")
            pd_worst = max(pd_worst, abs(e - pred))
            print(f"    {names[i]:<16} {e:+.4f} rad  {tq:+7.2f} N*m  {pred:+.4f} rad  (Kp {kp[i].item():g})")
        _report_stance(env, robot, f"after {a.steps * dt:.0f} s of zero action")
        sink = z_settle - z_end
        checks = {
            f"tilt {tilt_max:.2f} deg < {a.max_tilt}": tilt_max < a.max_tilt,
            f"height loss after settling {sink * 100:+.2f} cm < {a.max_sink * 100:g}": sink < a.max_sink,
            "no leg joint on a soft limit": not on_limit,
            f"PD-consistent (|error - tau/Kp| {pd_worst:.4f} rad < {a.pd_tol})": pd_worst < a.pd_tol,
        }
        for c, ok in checks.items():
            print(f"  {'ok  ' if ok else 'FAIL'} {c}")
        ok = all(checks.values())
        print(f"{'PASS' if ok else 'FAIL'}: final height {z_end:.3f} m ({z_end - z0:+.3f} vs spawn)")
    return 0 if ok else 1


def _report_stance(env, robot, when: str, load: bool = True) -> None:
    """Wheel centres (the foot links) in the base frame and the share of weight on the front pair."""
    from isaaclab.utils.math import quat_apply_inverse

    from roboforge.isaac_session import as_torch
    from roboforge.tasks.locomotion.stair_climb import wheel_bodies

    try:  # FL, FR, RL, RR: the task's foot_link_name (B2-W '.*_foot', v1 '.*_wheel')
        feet = wheel_bodies(robot.body_names, getattr(env.cfg, "foot_link_name", ".*_foot"))
    except ValueError:
        return
    ids = [robot.body_names.index(n) for n in feet]
    root = as_torch(robot.data.root_pos_w)[:, None]
    quat = as_torch(robot.data.root_quat_w)[:, None].expand(-1, 4, -1)
    p = quat_apply_inverse(quat, as_torch(robot.data.body_pos_w)[:, ids] - root).mean(0).cpu()
    print(f"  stance {when}, base frame (mean over envs): wheel centre x / y / z, m")
    for n, (x, y, z) in zip(feet, p.tolist()):
        print(f"    {n:<8} {x:+.3f} {y:+.3f} {z:+.3f}")
    print(f"    wheelbase {float(p[:2, 0].mean() - p[2:, 0].mean()):.3f} m, "
          f"track {float(p[[0, 2], 1].mean() - p[[1, 3], 1].mean()):.3f} m")
    sensor = env.scene.sensors.get("contact_forces") if hasattr(env.scene, "sensors") else None
    if load and sensor is not None:
        cid = [sensor.body_names.index(n) for n in feet]
        fz = as_torch(sensor.data.net_forces_w)[:, cid, 2].mean(0).cpu()
        total = float(fz.sum())
        if total > 0:
            print(f"    normal load FL FR RL RR {', '.join(f'{v:.0f}' for v in fz.tolist())} N; "
                  f"front pair {float(fz[:2].sum()) / total:.1%} of {total:.0f} N")


def _strip_gate(hook):
    def h(cfg):
        hook(cfg)
        del cfg._gate_cfg

    return h


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("props")
    p.add_argument("--task", required=True)
    p.add_argument("--physics", default="newton_mjwarp")
    p.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("first")
    c.add_argument("second")
    s = sub.add_parser("stand")
    s.add_argument("--task", required=True)
    s.add_argument("--physics", default="newton_mjwarp")
    s.add_argument("--envs", type=int, default=4)
    s.add_argument("--steps", type=int, default=250)       # 5 s at robot_lab's 20 ms control step
    s.add_argument("--settle", type=int, default=50)       # spawn drop: 1 s
    s.add_argument("--max-tilt", type=float, default=5.0)    # [CFG] gate threshold, deg
    s.add_argument("--max-sink", type=float, default=0.01)   # [CFG] gate threshold, m over 4 s
    s.add_argument("--pd-tol", type=float, default=0.01)     # [CFG] gate threshold, rad
    s.add_argument("--flat", action="store_true", help="flat ground instead of the task's terrain")
    s.add_argument("--leg-kp", type=float, help="probe only: leg stiffness, to hold the default pose")
    s.add_argument("--leg-kd", type=float, default=50.0, help="leg damping with --leg-kp")
    a = ap.parse_args(argv)
    return {"props": cmd_props, "compare": cmd_compare, "stand": cmd_stand}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
