"""How a policy steps: liftoffs, lift height, foot travel round the base, and what the movement
rewards see, under pinned commands on a flat plane.

Each group of robots holds one command; the `turn-stop` group turns at +1 rad/s for the first half
and holds still for the second, so the pose it settles into after a turn shows (Sky 2026-12-06:
the rear legs sometimes stay splayed after a yaw). Per group, after a settling window:

  achieved       body-frame vx, vy, yaw rate against the command
  per wheel      time off the ground (force < CONTACT_N), time "lifted" (movement.py's gate: off the
                 ground and the wheel centre > LIFTED_M above where it last stood), liftoffs per
                 second, mean peak height above its support per stretch in the air
  foot travel    metres per second each wheel moved round the base in the commanded turn direction
                 between liftoff and touchdown, base frame: every stretch in the air, and only the
                 stretches yaw_step pays (lifted ones), so a gate that misses the steps shows
  rewards        yaw_step, yaw_wheel_spread, yaw_scrub as the reward manager sees them [/s, weighted]
  pose           signed hip, thigh and calf offset from the default pose per leg [deg]

    uv run python scripts/gait_probe.py b2w_move_physx --checkpoint 17300

Writes <run>/eval/<checkpoint>_<physics>_gait.json. Upright starts, no pushes, heading control off.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math

LEGS = ("FL", "FR", "RL", "RR")
GROUPS = {  # name -> (vx, vy, yaw) [m/s, m/s, rad/s]
    "stand": (0.0, 0.0, 0.0), "turn+1": (0.0, 0.0, 1.0), "turn-1": (0.0, 0.0, -1.0),
    "side+0.5": (0.0, 0.5, 0.0), "side-0.5": (0.0, -0.5, 0.0), "drive+1": (1.0, 0.0, 0.0),
    "drive+1 turn+0.5": (1.0, 0.0, 0.5), "turn-stop": (0.0, 0.0, 1.0),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument("--checkpoint", default="latest")
    ap.add_argument("--physics", default=None, help="default: the engine the run trained on")
    ap.add_argument("--envs", type=int, default=32, help="robots per group")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--settle-seconds", type=float, default=2.0)
    a = ap.parse_args(argv)
    names = list(GROUPS)
    n_env = a.envs * len(names)

    import torch

    from roboforge.isaac_session import as_torch, session, tilted, validation_conditions
    from roboforge.runs import REPO, find_run
    from roboforge.tasks.locomotion import movement as M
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
        if hasattr(c, "rel_turn_envs"):
            c.rel_turn_envs = 0.0
        c.resampling_time_range = (1.0e6, 1.0e6)
        validation_conditions(cfg)
        t = cfg.scene.terrain
        t.terrain_type, t.terrain_generator, t.max_init_terrain_level = "plane", None, None
        for term in ("terrain_levels",):
            if getattr(cfg.curriculum, term, None) is not None:
                setattr(cfg.curriculum, term, None)
        if getattr(cfg.terminations, "terrain_out_of_bounds", None) is not None:
            cfg.terminations.terrain_out_of_bounds = None

    with session(m["task"], model, physics=physics, overrides=run.play_args(), env_cfg_hook=hook) as s:
        u = s.unwrapped
        dev = s.device
        robot = u.scene["robot"]
        term = u.command_manager.get_term("base_velocity")
        rm = u.reward_manager
        rterms = [t for t in ("yaw_step", "yaw_wheel_spread", "yaw_scrub") if t in rm.active_terms]
        r_idx = [rm.active_terms.index(t) for t in rterms]
        jn = list(robot.joint_names)
        jidx = {(lg, j): jn.index(f"{lg}_{j}_joint") for lg in LEGS for j in ("hip", "thigh", "calf")}
        q0 = as_torch(robot.data.default_joint_pos)[0].clone()

        group = torch.arange(len(names), device=dev).repeat_interleave(a.envs)
        cmd = torch.tensor([GROUPS[k] for k in names], device=dev).repeat_interleave(a.envs, dim=0)
        stop_g = names.index("turn-stop")
        steps, settle = int(a.seconds / u.step_dt), int(a.settle_seconds / u.step_dt)
        half = steps // 2
        W = len(LEGS)
        fallen = torch.zeros(n_env, dtype=torch.bool, device=dev)
        in_air = torch.zeros(n_env, W, dtype=torch.bool, device=dev)
        lo = torch.zeros(n_env, W, 2, device=dev)
        peak = torch.zeros(n_env, W, device=dev)
        acc = {k: torch.zeros(n_env, W, device=dev) for k in ("air_s", "lifted_s", "liftoffs", "peak_sum",
                                                               "stretches", "travel_all", "travel_paid")}
        vel = torch.zeros(n_env, 3, device=dev)
        rew = torch.zeros(n_env, len(rterms), device=dev)
        pose = torch.zeros(n_env, len(jidx), device=dev)
        pose_after = torch.zeros(n_env, len(jidx), device=dev)
        n_rec = torch.zeros(n_env, device=dev)
        n_after = torch.zeros(n_env, device=dev)
        cols = [jidx[k] for k in jidx]

        def pin(k):
            c = cmd.clone()
            if k >= half:
                c[group == stop_g] = 0.0
            term.vel_command_b[:] = c
            return c

        pin(0)
        obs = s.env.get_observations()
        with torch.inference_mode():
            for k in range(steps):
                c_now = pin(k)
                obs, _, dones, _ = s.env.step(s.policy(obs))
                s.policy.reset(dones)
                fallen |= tilted(robot)
                if k < settle:
                    continue
                ok = (~fallen).float()
                cl, mv = C.state(u), M.state(u)
                f = as_torch(u.scene.sensors["contact_forces"].data.net_normal_forces_w)[:, cl.sensor_ids]
                contact = torch.linalg.norm(f, dim=-1) >= C.CONTACT_N
                air = ~contact
                root_q, root_p = as_torch(robot.data.root_quat_w), as_torch(robot.data.root_pos_w)
                wp = as_torch(robot.data.body_pos_w)[:, mv.body_ids]
                r = M._quat_rotate_inverse(root_q[:, None].expand(-1, W, -1), wp - root_p[:, None])[..., :2]
                h = wp[..., 2] - cl.climb.support_z
                start, land = air & ~in_air, contact & in_air
                lo = torch.where(start[..., None], r, lo)
                peak = torch.where(start, h, torch.maximum(peak, h))
                mid = 0.5 * (r + lo)
                tang = torch.stack([-mid[..., 1], mid[..., 0]], -1)
                tang = tang / torch.linalg.norm(tang, dim=-1, keepdim=True).clamp(min=1e-6)
                sgn = torch.sign(c_now[:, 2])[:, None]
                along = ((r - lo) * tang).sum(-1) * sgn
                okw = ok[:, None]
                acc["air_s"] += air.float() * u.step_dt * okw
                acc["lifted_s"] += cl.out.lifted.float() * u.step_dt * okw
                acc["liftoffs"] += start.float() * okw
                acc["peak_sum"] += torch.where(land, peak, torch.zeros_like(peak)) * okw
                acc["stretches"] += land.float() * okw
                acc["travel_all"] += torch.where(land, along, torch.zeros_like(along)) * okw
                acc["travel_paid"] += mv.step_pay * okw  # already signed by the turn and capped
                in_air = air
                vb = torch.cat([as_torch(robot.data.root_lin_vel_b)[:, :2],
                                as_torch(robot.data.root_ang_vel_b)[:, 2:]], 1)
                vel += vb * ok[:, None]
                if r_idx:
                    rew += rm._step_reward[:, r_idx] * ok[:, None]
                dqj = (as_torch(robot.data.joint_pos)[:, cols] - q0[cols]) * ok[:, None]
                after = (group == stop_g) & (k >= half + int(1.0 / u.step_dt))  # 1 s after the turn stopped
                before = ~((group == stop_g) & (k >= half))
                pose += dqj * before[:, None]
                n_rec += ok * before.float()
                pose_after += dqj * after[:, None]
                n_after += ok * after.float()

        out = []
        dt_s = u.step_dt
        for gi, name in enumerate(names):
            sel = group == gi
            secs = float(n_rec[sel].sum()) * dt_s
            if secs < 1.0:
                continue
            S = {kk: v[sel].sum(0) for kk, v in acc.items()}
            row = {"group": name, "command": GROUPS[name], "robot_s": round(secs, 1),
                   "fall_fraction": round(float(fallen[sel].float().mean()), 3),
                   "achieved_vx_vy_yaw": [round(float(v), 3) for v in (vel[sel].sum(0) / n_rec[sel].sum())]}
            whl = {}
            for w, lg in enumerate(LEGS):
                st = float(S["stretches"][w])
                whl[lg] = {
                    "air_pct": round(100 * float(S["air_s"][w]) / secs, 1),
                    "lifted_pct": round(100 * float(S["lifted_s"][w]) / secs, 1),
                    "liftoffs_per_s": round(float(S["liftoffs"][w]) / secs, 2),
                    "peak_height_mm": round(1000 * float(S["peak_sum"][w]) / st, 1) if st else None,
                    "travel_all_m_per_s": round(float(S["travel_all"][w]) / secs, 4),
                    "travel_paid_m_per_s": round(float(S["travel_paid"][w]) / secs, 4),
                }
            row["wheels"] = whl
            row["rewards_per_s"] = {t: round(float(rew[sel, i].sum()) / float(n_rec[sel].sum()), 4)
                                    for i, t in enumerate(rterms)}
            p = pose[sel].sum(0) / n_rec[sel].sum().clamp(min=1)
            row["pose_deg"] = {f"{lg}_{j}": round(math.degrees(float(p[i])), 1) for i, (lg, j) in enumerate(jidx)}
            if name == "turn-stop" and float(n_after[sel].sum()) > 0:
                pa = pose_after[sel].sum(0) / n_after[sel].sum()
                row["pose_after_stop_deg"] = {f"{lg}_{j}": round(math.degrees(float(pa[i])), 1)
                                              for i, (lg, j) in enumerate(jidx)}
            out.append(row)

    path = run.dir / "eval" / f"{model.stem}_{physics}_gait.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"run": run.id, "checkpoint": model.name, "physics": physics, "task": m["task"],
                                "when": dt.datetime.now().isoformat(timespec="seconds"),
                                "seconds": a.seconds, "settle_seconds": a.settle_seconds, "envs_per_group": a.envs,
                                "groups": out}, indent=1), encoding="utf-8")
    print(f"{run.id} {model.name} on {m['task']} ({physics}), flat plane, {a.envs} robots per group")
    for row in out:
        ach = row["achieved_vx_vy_yaw"]
        print(f"\n{row['group']:18s} cmd {row['command']} -> vx {ach[0]:+.2f} vy {ach[1]:+.2f} yaw {ach[2]:+.2f}  "
              f"falls {row['fall_fraction']:.2f}  rewards {row['rewards_per_s']}")
        for lg, wv in row["wheels"].items():
            print(f"  {lg} air {wv['air_pct']:5.1f}% lifted {wv['lifted_pct']:5.1f}% "
                  f"liftoffs {wv['liftoffs_per_s']:4.2f}/s peak {wv['peak_height_mm']} mm  "
                  f"travel all {wv['travel_all_m_per_s']:+.4f} paid {wv['travel_paid_m_per_s']:+.4f} m/s")
        print("  pose", {k: v for k, v in row["pose_deg"].items()})
        if "pose_after_stop_deg" in row:
            print("  pose 1 s+ after the turn stopped", row["pose_after_stop_deg"])
    print(f"\nsaved {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
