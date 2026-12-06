"""Joint torque a policy needs to hold its pose and to climb, against the actuator limits.

Per joint type (hip, thigh, calf, wheel), front and rear legs apart: mean |torque|, RMS of the
worst motor (the thermal load, compared with the continuous rating), 95th percentile and peak
|torque|, and how often the DC-motor model clipped the command (torque-speed limit). Plus the pose
that produced it (base height, thigh and calf angles) and leg mechanical power.

  --terrain flat   a true ground plane (not the task's grid), one group of robots per pinned
                   command: standing still is the hold torque
  --terrain grid   the task's own stairs grid, robots spread over every row and facing +x, one
                   pinned command; results per tile type and row (riser height)
  --zero-action    no policy: every joint held at the default pose, wheels at zero speed (the
                   reference a pose-holding penalty pulls toward; flat only)

    uv run python scripts/torque_probe.py b2w_stairs_climb_physx                     # hold, drive, turn
    uv run python scripts/torque_probe.py b2w_stairs_climb_physx --zero-action --cmds 0,0,0
    uv run python scripts/torque_probe.py b2w_stairs_climb_physx --terrain grid --checkpoint 6000

Limits are the actuator config's [CFG] peaks. Continuous is not published by any vendor: assume
55-60 % of peak for an air-cooled machine (CLAUDE.md rule 2) [EST]. Upright starts, no pushes.
Writes <run>/eval/<checkpoint>_<physics>_torque_<flat|grid>[_zero].json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math

LEGS = ("FL", "FR", "RL", "RR")
JOINTS = ("hip", "thigh", "calf", "foot")
CONT_FRACTION = (0.55, 0.60)  # [EST] continuous / peak, air-cooled, until measured (CLAUDE.md rule 2)
CLIP_NM = 0.5  # computed - applied above this: the actuator model clipped the command


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument("--checkpoint", default="latest")
    ap.add_argument("--physics", default=None, help="default: the engine the run trained on")
    ap.add_argument("--terrain", choices=("flat", "grid"), default="flat")
    ap.add_argument("--cmds", nargs="+", default=None,
                    help="'vx,vy,yaw' per group (flat default: stand, drive 1 m/s, turn 1 rad/s; grid: 0.5,0,0)")
    ap.add_argument("--envs", type=int, default=None, help="robots per command (flat 32) or in all (grid 512)")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--settle-seconds", type=float, default=2.0)
    ap.add_argument("--zero-action", action="store_true")
    a = ap.parse_args(argv)
    flat = a.terrain == "flat"
    if a.zero_action and not flat:
        ap.error("--zero-action is for --terrain flat")
    cmds = [tuple(float(v) for v in c.split(",")) for c in (a.cmds or (
        ["0,0,0", "1,0,0", "0,0,1"] if flat else ["0.5,0,0"]))]
    if not flat and len(cmds) != 1:
        ap.error("--terrain grid takes one command")
    per = a.envs or (32 if flat else 512)
    n_env = per * len(cmds) if flat else per

    import torch

    from roboforge import terrains
    from roboforge.isaac_session import as_torch, session, tilted, validation_conditions
    from roboforge.runs import REPO, find_run
    from roboforge.tasks.locomotion import stair_climb as C

    run = find_run(a.run)
    model = run.checkpoint(a.checkpoint)
    run = run.owner_of(model)
    m = run.manifest
    physics = a.physics or m["physics"]

    def hook(cfg):
        cfg.scene.num_envs = n_env
        cfg.episode_length_s = a.seconds + 5.0
        c = cfg.commands.base_velocity
        c.heading_command = False
        c.rel_standing_envs = 0.0
        c.resampling_time_range = (1.0e6, 1.0e6)
        validation_conditions(cfg)
        t = cfg.scene.terrain
        if flat:  # a true plane: `rf play --terrain flat` keeps a generator task's own grid
            t.terrain_type, t.terrain_generator, t.max_init_terrain_level = "plane", None, None
            if getattr(cfg.curriculum, "terrain_levels", None) is not None:
                cfg.curriculum.terrain_levels = None
            if getattr(cfg.terminations, "terrain_out_of_bounds", None) is not None:
                cfg.terminations.terrain_out_of_bounds = None
        else:
            t.max_init_terrain_level = t.terrain_generator.num_rows - 1  # robots spread over every row

    with session(m["task"], model, physics=physics, overrides=run.play_args(), env_cfg_hook=hook) as s:
        u = s.unwrapped
        dev = s.device
        robot = u.scene["robot"]
        term = u.command_manager.get_term("base_velocity")
        jn = list(robot.joint_names)
        idx = {(lg, j): jn.index(f"{lg}_{j}_joint") for lg in LEGS for j in JOINTS}
        leg_j = [idx[(lg, j)] for lg in LEGS for j in JOINTS[:3]]
        limits = {}  # peak torque per joint type from the actuator cfg (a DC motor's joint limit is 1e9)
        for acfg in u.cfg.scene.robot.actuators.values():  # the cfg: 3.0's runtime actuators carry no .cfg
            peak = next((getattr(acfg, f) for f in ("saturation_effort", "actuator_effort_limit",
                                                     "joint_effort_limit", "effort_limit")
                         if isinstance(getattr(acfg, f, None), (int, float))), None)
            for j in JOINTS:
                if peak is not None and any(f"_{j}_joint" in e for e in acfg.joint_names_expr):
                    limits[j] = float(peak)
        assert set(limits) == set(JOINTS), limits
        q0 = as_torch(robot.data.default_joint_pos)[0].clone()
        scanner = u.scene.sensors.get("height_scanner_base") if hasattr(u.scene.sensors, "get") else None

        if flat:
            group = torch.arange(len(cmds), device=dev).repeat_interleave(per)
            labels = [f"cmd {c[0]:+.1f},{c[1]:+.1f},{c[2]:+.1f}" for c in cmds]
            cmd = torch.tensor(cmds, device=dev).repeat_interleave(per, dim=0)
        else:
            cmd = torch.tensor(cmds * n_env, device=dev)
            gen = u.cfg.scene.terrain.terrain_generator
            layout = terrains.tile_layout(gen)
            kinds = list(dict.fromkeys(k for row in layout for k in row))
            kind_of = torch.tensor([[kinds.index(k) for k in row] for row in layout], device=dev)
            rows, cols = kind_of.shape
            caps = C.riser_caps(gen)
            labels = [f"{k.removeprefix('stairs_')} row {r} (riser <= {caps[r] - C.CLEARANCE_M:.2f} m)"
                      for k in kinds for r in range(rows)]

        steps, settle = int(a.seconds / u.step_dt), int(a.settle_seconds / u.step_dt)
        fallen = torch.zeros(n_env, dtype=torch.bool, device=dev)
        tau_s, clip_s, q_s, z_s, p_s, g_s, ok_s = [], [], [], [], [], [], []
        climb_m = torch.zeros(n_env, device=dev)

        def pin():
            term.vel_command_b[:] = cmd

        pin()
        obs = s.env.get_observations()
        with torch.inference_mode():
            for k in range(steps):
                pin()
                act = s.policy(obs)
                if a.zero_action:
                    act = torch.zeros_like(act)
                obs, _, dones, _ = s.env.step(act)
                s.policy.reset(dones)
                fallen |= tilted(robot)
                if k < settle:
                    continue
                st = C.state(u)
                if flat:
                    g = group
                else:
                    i, j = C.tile_index(as_torch(robot.data.root_pos_w)[:, :2], st.corner, st.size, rows, cols)
                    g = kind_of[i, j] * rows + i
                    climb_m += st.out.climb_gain.sum(1) * (~fallen).float()
                tau = as_torch(robot.data.applied_torque)
                tau_s.append(tau.abs().half())
                clip_s.append((as_torch(robot.data.computed_torque) - tau).abs() > CLIP_NM)
                q_s.append(as_torch(robot.data.joint_pos)[:, leg_j].half())
                root_z = as_torch(robot.data.root_pos_w)[:, 2]
                if scanner is not None:
                    root_z = root_z - as_torch(scanner.data.ray_hits_w)[..., 2].mean(1)
                z_s.append(root_z)
                p_s.append((tau[:, leg_j] * as_torch(robot.data.joint_vel)[:, leg_j]).abs().sum(1))
                g_s.append(g)
                ok_s.append(~fallen)
            ok = torch.stack(ok_s)  # a robot counts only until it falls
            tau_a, clip_a, q_a = torch.stack(tau_s).float(), torch.stack(clip_s), torch.stack(q_s).float()
            z_a, p_a, g_a = torch.stack(z_s), torch.stack(p_s), torch.stack(g_s)

        out_groups = []
        for gi, label in enumerate(labels):
            sel = ok & (g_a == gi)
            n = int(sel.sum())
            if n < 50:  # under one robot-second: nothing to say
                continue
            T, Cl, Q = tau_a[sel], clip_a[sel], q_a[sel]  # (n, joints)
            joints = {}
            for j in JOINTS:
                for end, legs in (("front", ("FL", "FR")), ("rear", ("RL", "RR"))):
                    cols_j = [idx[(lg, j)] for lg in legs]
                    t = T[:, cols_j]
                    rms = t.pow(2).mean(0).sqrt()
                    joints[f"{j}_{end}"] = {
                        "mean": round(float(t.mean()), 1), "rms_worst": round(float(rms.max()), 1),
                        "p95": round(float(t.flatten().quantile(0.95)), 1), "peak": round(float(t.max()), 1),
                        "rms_pct_peak": round(100 * float(rms.max()) / limits[j], 1),
                        "clip_pct": round(100 * float(Cl[:, cols_j].float().mean()), 2),
                    }
            qd = {}
            for j in ("thigh", "calf"):
                for end, legs in (("front", ("FL", "FR")), ("rear", ("RL", "RR"))):
                    cq = [leg_j.index(idx[(lg, j)]) for lg in legs]
                    qd[f"{j}_{end}_deg"] = round(math.degrees(float(Q[:, cq].mean())), 1)
                    qd[f"{j}_{end}_default_deg"] = round(math.degrees(float(q0[idx[(legs[0], j)]])), 1)
            row = {"group": label, "robot_s": round(n * u.step_dt, 1),
                   "base_height_m": round(float(z_a[sel].mean()), 3),
                   "leg_power_w": round(float(p_a[sel].mean()), 1), "pose": qd, "joints": joints}
            if flat:
                row["fall_fraction"] = round(float(fallen[group == gi].float().mean()), 3)
            out_groups.append(row)

    res = {
        "timestamp": dt.datetime.now().strftime("%Y%m%d-%H%M%S"), "run": run.id, "checkpoint": model.name,
        "physics": physics, "terrain": a.terrain, "zero_action": a.zero_action, "cmds": [list(c) for c in cmds],
        "envs": n_env, "seconds": a.seconds, "settle_seconds": a.settle_seconds,
        "fall_fraction": round(float(fallen.float().mean()), 3),
        "limits_peak_nm": limits, "continuous_fraction_est": CONT_FRACTION,
        "base_height": ("root above the mean of height_scanner_base hits" if scanner is not None
                        else "root z (plane at 0)"),
        "groups": out_groups,
        "units": "N*m, W, m, deg; rms_worst = RMS of the worst motor of the pair (thermal); "
                 "clip = actuator model clipped",
    }
    if not flat:
        res["climb_m_per_robot_min"] = round(float(climb_m.mean()) / max(a.seconds - a.settle_seconds, 1e-6) * 60, 2)
    tag = f"{model.stem}_{physics}_torque_{a.terrain}" + ("_zero" if a.zero_action else "")
    out = run.dir / "eval" / f"{tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    lim = "  ".join(f"{j} {v:.0f}" for j, v in limits.items())
    zero = ", ZERO ACTION (default pose)" if a.zero_action else ""
    print(f"\n{run.id} {model.name} on {physics}, {a.terrain}{zero}, "
          f"falls {res['fall_fraction']:.0%}.  Peak limits N*m [CFG]: {lim}; continuous ~55-60% [EST]")
    for r in out_groups:
        p = r["pose"]
        print(f"\n{r['group']}  ({r['robot_s']:.0f} robot-s)  base {r['base_height_m']:.3f} m  leg power "
              f"{r['leg_power_w']:.0f} W  thigh F/R {p['thigh_front_deg']:+.0f}/{p['thigh_rear_deg']:+.0f} deg "
              f"(default {p['thigh_front_default_deg']:+.0f}/{p['thigh_rear_default_deg']:+.0f})  calf F/R "
              f"{p['calf_front_deg']:+.0f}/{p['calf_rear_deg']:+.0f} (default {p['calf_front_default_deg']:+.0f}/"
              f"{p['calf_rear_default_deg']:+.0f})")
        print("  joint        mean  rms_worst  %peak    p95   peak  clip%")
        for name, v in r["joints"].items():
            print(f"  {name:11s} {v['mean']:5.1f} {v['rms_worst']:10.1f} {v['rms_pct_peak']:6.1f} {v['p95']:6.1f} "
                  f"{v['peak']:6.1f} {v['clip_pct']:6.2f}")
    if not flat:
        print(f"\nclimbed {res['climb_m_per_robot_min']} m per robot-minute (paid, four wheels)")
    print(f"\nsaved {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
