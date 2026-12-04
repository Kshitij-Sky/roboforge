"""How a trained wheeled policy turns: wheels, legs and contacts under pinned yaw commands.

Each group of robots holds one command (vx, vy, yaw rate) for the whole run, upright start, no
pushes, heading control off (the same conditions as `rf eval`). After a settling window it
records, per wheel: velocity target (the policy's wheel action), actual spin, applied torque,
normal load, time in contact, and the wheel centre's speed in the body frame (forward and
sideways: a skid-steer turn drags each wheel sideways at yaw rate x its distance from the
centre). Per leg: mean joint offset from the default pose, signed, so a steering or stepping
pattern shows. Plus wheel centre positions (wheelbase, track), base height, roll and pitch.

    uv run python scripts/turn_probe.py b2w_flat_default_physx
    uv run python scripts/turn_probe.py b2w_flat_default_physx --physics newton_mjwarp --friction 0.5
    uv run python scripts/turn_probe.py b2w_stairs --cmds "0,0,1" "1,0,0.5"

Writes <run>/eval/<checkpoint>_<physics>_turn[_mu<f>].json next to the `rf eval` results.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math

LEGS = ("FL", "FR", "RL", "RR")
WHEEL_R = 0.114  # [URDF] B2-W wheel radius (mesh extents), benchmarks B4


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument("--checkpoint", default="latest")
    ap.add_argument("--physics", default=None, help="default: the engine the run trained on")
    ap.add_argument("--friction", type=float, default=None, help="every contact at this mu (default: task's 0.3-1.0)")
    ap.add_argument("--cmds", nargs="+", default=["0,0,0", "0,0,0.5", "0,0,1", "1,0,0", "1,0,0.5"],
                    help="commands 'vx,vy,yaw' in m/s and rad/s, one group of robots each")
    ap.add_argument("--envs", type=int, default=32, help="robots per command")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--settle-seconds", type=float, default=3.0)
    ap.add_argument("--stochastic", action="store_true", help="sample actions (training noise) instead of the mean")
    a = ap.parse_args(argv)

    import torch

    from roboforge import terrains
    from roboforge.isaac_session import as_torch, session, tilted, validation_conditions
    from roboforge.runs import REPO, find_run

    run = find_run(a.run)
    model = run.checkpoint(a.checkpoint)
    run = run.owner_of(model)
    m = run.manifest
    physics = a.physics or m["physics"]
    cmds = [tuple(float(v) for v in c.split(",")) for c in a.cmds]
    n_env = len(cmds) * a.envs

    def hook(cfg):
        cfg.scene.num_envs = n_env
        cfg.episode_length_s = a.seconds + 5.0
        c = cfg.commands.base_velocity
        c.heading_command = False
        c.rel_standing_envs = 0.0
        c.resampling_time_range = (1.0e6, 1.0e6)
        validation_conditions(cfg)
        if a.friction is not None:
            terrains.fixed_friction(cfg, a.friction)

    from isaaclab.utils.math import euler_xyz_from_quat, quat_apply_inverse

    with session(m["task"], model, physics=physics, overrides=run.play_args(), env_cfg_hook=hook) as s:
        u = s.unwrapped
        robot = u.scene["robot"]
        sensor = u.scene.sensors["contact_forces"]
        term = u.command_manager.get_term("base_velocity")
        wheel_term = u.action_manager._terms["joint_vel"]
        dev = s.device

        jn = list(robot.joint_names)
        wj = [jn.index(f"{lg}_foot_joint") for lg in LEGS]
        legj = {lg: [jn.index(f"{lg}_{j}_joint") for j in ("hip", "thigh", "calf")] for lg in LEGS}
        act_names = list(wheel_term._joint_names)
        wa = [act_names.index(f"{lg}_foot_joint") for lg in LEGS]
        bn = list(robot.body_names)
        fb = [bn.index(f"{lg}_foot") for lg in LEGS]
        sb = [list(sensor.body_names).index(f"{lg}_foot") for lg in LEGS]
        q0 = as_torch(robot.data.default_joint_pos).clone()

        cmd = torch.tensor(cmds, device=dev).repeat_interleave(a.envs, dim=0)
        steps, settle = int(a.seconds / u.step_dt), int(a.settle_seconds / u.step_dt)
        fallen = torch.zeros(n_env, dtype=torch.bool, device=dev)
        acc: dict[str, torch.Tensor] = {}
        cnt = torch.zeros(n_env, device=dev)

        def add(k, v):
            acc[k] = acc.get(k, 0) + torch.where(ok.view(-1, *([1] * (v.dim() - 1))), v, 0.0)

        def pin():
            term.vel_command_b[:] = cmd

        policy = s.policy
        if a.stochastic:
            alg = s.runner.alg
            policy = alg.actor.act if hasattr(alg, "actor") else alg.policy.act
        pin()
        obs = s.env.get_observations()
        with torch.inference_mode():
            for k in range(steps):
                pin()
                obs, _, dones, _ = s.env.step(policy(obs))
                s.policy.reset(dones)
                fallen |= tilted(robot)
                if k < settle:
                    continue
                ok = ~fallen
                cnt += ok.float()
                root_q = as_torch(robot.data.root_quat_w)
                add("w", as_torch(robot.data.root_ang_vel_b))
                add("v", as_torch(robot.data.root_lin_vel_b))
                add("z", as_torch(robot.data.root_pos_w)[:, 2:3])
                r, p, _ = euler_xyz_from_quat(root_q)
                wrap = lambda t: torch.atan2(torch.sin(t), torch.cos(t))  # noqa: E731
                add("rp", torch.stack([wrap(r), wrap(p)], -1).abs())
                add("wt", wheel_term.processed_actions[:, wa])
                add("wq", as_torch(robot.data.joint_vel)[:, wj])
                tau = as_torch(robot.data.applied_torque)[:, wj]
                add("tau", tau)
                add("tau_abs", tau.abs())
                fz = as_torch(sensor.data.net_forces_w)[:, sb, 2]
                add("fz", fz)
                add("contact", (fz > 5.0).float())
                quat4 = root_q[:, None].expand(-1, 4, -1)
                rel = as_torch(robot.data.body_pos_w)[:, fb] - as_torch(robot.data.root_pos_w)[:, None]
                pos = quat_apply_inverse(quat4, rel)
                add("pos", pos)
                bv = getattr(robot.data, "body_lin_vel_w", None) or robot.data.body_link_lin_vel_w
                vel = quat_apply_inverse(quat4, as_torch(bv)[:, fb])
                add("wv", vel[..., :2])
                add("wv_abs", vel[..., :2].abs())
                dq = as_torch(robot.data.joint_pos) - q0
                add("dq", torch.stack([dq[:, legj[lg]] for lg in LEGS], 1))

        rows = []
        for i, c in enumerate(cmds):
            sl = slice(i * a.envs, (i + 1) * a.envs)
            nk = cnt[sl].sum().clamp(min=1)
            g = {k: (v[sl].sum(0) / nk).cpu() for k, v in acc.items()}
            rows.append({
                "cmd": list(c),
                "fall_fraction": round(float(fallen[sl].float().mean()), 3),
                "yaw_rate": round(float(g["w"][2]), 3),
                "vx": round(float(g["v"][0]), 3), "vy": round(float(g["v"][1]), 3),
                "base_z": round(float(g["z"][0]), 3),
                "roll_pitch_abs_deg": [round(math.degrees(float(x)), 1) for x in g["rp"]],
                "wheel": {lg: {
                    "target": round(float(g["wt"][j]), 2), "spin": round(float(g["wq"][j]), 2),
                    "tau": round(float(g["tau"][j]), 2), "tau_abs": round(float(g["tau_abs"][j]), 2),
                    "fz": round(float(g["fz"][j]), 1), "contact": round(float(g["contact"][j]), 3),
                    "x": round(float(g["pos"][j, 0]), 3), "y": round(float(g["pos"][j, 1]), 3),
                    "z": round(float(g["pos"][j, 2]), 3),
                    "v_fwd": round(float(g["wv"][j, 0]), 3), "v_side": round(float(g["wv"][j, 1]), 3),
                    "v_side_abs": round(float(g["wv_abs"][j, 1]), 3),
                } for j, lg in enumerate(LEGS)},
                "leg_dq": {lg: [round(float(x), 3) for x in g["dq"][j]] for j, lg in enumerate(LEGS)},
            })

    res = {
        "timestamp": dt.datetime.now().strftime("%Y%m%d-%H%M%S"), "run": run.id, "checkpoint": model.name,
        "trained_on": m["physics"], "physics": physics, "stochastic": a.stochastic,
        "friction": a.friction if a.friction is not None else "task randomisation",
        "envs_per_cmd": a.envs, "seconds": a.seconds, "settle_seconds": a.settle_seconds, "rows": rows,
        "units": "m, m/s, rad, rad/s, N, N*m; wheel v_fwd/v_side = wheel-centre velocity in the body frame",
    }
    tag = f"{model.stem}_{physics}_turn" + ("_stoch" if a.stochastic else "") + \
        ("" if a.friction is None else f"_mu{a.friction:g}")
    out = run.dir / "eval" / f"{tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"\n{run.id} {model.name}  trained on {m['physics']}, run on {physics}, "
          f"friction {res['friction']}{', stochastic' if a.stochastic else ''}")
    for r in rows:
        print(f"\ncmd vx {r['cmd'][0]:+.2f} vy {r['cmd'][1]:+.2f} yaw {r['cmd'][2]:+.2f} "
              f"-> yaw {r['yaw_rate']:+.3f} rad/s, vx {r['vx']:+.2f}, vy {r['vy']:+.2f}, z {r['base_z']:.3f}, "
              f"|roll|,|pitch| {r['roll_pitch_abs_deg']} deg, falls {r['fall_fraction']:.0%}")
        print("  wheel  target   spin    tau  |tau|     Fz  contact      x      y   v_fwd  v_side |v_side|")
        for lg, w in r["wheel"].items():
            print(f"  {lg:5} {w['target']:+7.2f} {w['spin']:+6.2f} {w['tau']:+6.2f} {w['tau_abs']:6.2f} "
                  f"{w['fz']:6.1f} {w['contact']:8.2f} {w['x']:+6.3f} {w['y']:+6.3f} "
                  f"{w['v_fwd']:+7.3f} {w['v_side']:+7.3f} {w['v_side_abs']:8.3f}")
        print("  leg offset from default (hip, thigh, calf) rad: " +
              "  ".join(f"{lg} {d[0]:+.2f} {d[1]:+.2f} {d[2]:+.2f}" for lg, d in r["leg_dq"].items()))
    print(f"\nsaved {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
