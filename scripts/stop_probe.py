"""Stop probe (headless, measurement only): what a policy does when the command goes to zero mid-flight.

Usage: uv run python scripts/stop_probe.py <run> [--checkpoint latest] [--risers 0.15 0.20 0.25] [--envs-per 24]
                                           [--out f.json]

Sky 2026-12-11 (v1_allterrain_physx model_7000): "the policy has learned to pull the robot down when it is angled on a
staircase and commands go to zero"; wanted: stop where it is if stable, small corrections only if unstable, hold even
tilted as long as the motor load is not too high.

Climb grid as scripts/posture_probe.py (one up tile = pit, one down tile = pyramid per riser), facing +x, no pushes.
Two groups per tile:
  flight  forward SPEED until the base passes the middle of the flight, then zero command for STOP_S (each robot
          stops on its own, tilted on the stairs: up tiles nose up, down tiles nose down)
  still   zero command throughout, on the platform (flat); its clock starts at SETTLE_S
Per tile and group, from each robot's own stop (t = 0):
  dx (along the command, + = on in the direction it was going), dz (+ = up), displacement at 0.5 / 1 / 2 / 4 / 8 s,
  body pitch (nose up +) and height above the height-scan mean at 0 / 1 / 8 s, mean |torque| by joint group (hip,
  thigh, calf, wheel) and the largest single-joint mean over the last TAIL_S, and every reward term (weighted, per
  second) over 0-1 s, 1-3 s and the last TAIL_S.
"""
import argparse
import json
import sys

SPEED = 0.5
STOP_S = 8.0
DRIVE_MAX_S = 12.0
SETTLE_S = 1.0
TAIL_S = 4.0
SPREAD_M = 0.3
MARKS_S = (0.5, 1.0, 2.0, 4.0, 8.0)
SNAP_S = (0.0, 1.0, 8.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--checkpoint", default="latest")
    ap.add_argument("--risers", type=float, nargs="+", default=[0.15, 0.20, 0.25])
    ap.add_argument("--envs-per", type=int, default=24)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from roboforge import terrains
    from roboforge.runs import find_run

    run = find_run(a.run)
    model = run.checkpoint(a.checkpoint)
    run = run.owner_of(model)
    m = run.manifest
    risers = sorted(a.risers)
    grid = terrains.climb_grid(risers)
    layout = terrains.tile_layout(grid)
    inner, tread, n_risers = terrains.flight(grid.sub_terrains["stairs_up"])
    mid = inner + 0.5 * (n_risers - 1) * tread  # the middle of the flight, from the tile centre
    per_tile = 2 * a.envs_per
    per_row = 2 * per_tile

    def hook(cfg):
        cfg.scene.num_envs = len(risers) * per_row
        cfg.episode_length_s = DRIVE_MAX_S + STOP_S + 2.0
        c = cfg.commands.base_velocity
        c.heading_command = False
        c.rel_standing_envs = 0.0
        c.resampling_time_range = (1.0e6, 1.0e6)
        validation_conditions(cfg)
        reset = getattr(cfg.events, "randomize_reset_base", None) or getattr(cfg.events, "reset_base", None)
        if reset is not None:
            reset.params["pose_range"] = {"x": (-SPREAD_M, SPREAD_M), "y": (-SPREAD_M, SPREAD_M)}
        t = cfg.scene.terrain
        t.terrain_type = "generator"
        t.terrain_generator = grid
        t.max_init_terrain_level = None
        if getattr(cfg.terminations, "terrain_out_of_bounds", None) is not None:
            cfg.terminations.terrain_out_of_bounds = None
        if getattr(cfg.curriculum, "terrain_levels", None) is not None:
            cfg.curriculum.terrain_levels = None

    import torch

    from roboforge.isaac_session import as_torch, session, tilted, validation_conditions

    with session(m["task"], model, physics=m["physics"], overrides=run.play_args(), env_cfg_hook=hook) as s:
        u = s.unwrapped
        dev = s.device
        robot = u.scene["robot"]
        terrain = u.scene.terrain
        scan = u.scene.sensors["height_scanner"]
        rm = u.reward_manager
        terms = list(rm.active_terms)
        n = u.num_envs
        idx = torch.arange(n, device=dev)
        row = idx // per_row
        k_in_row = idx % per_row
        up = k_in_row < per_tile
        flight = (k_in_row % per_tile) < a.envs_per
        want = ["stairs_up" if x else "stairs_down" for x in up.tolist()]
        col = torch.tensor([layout[r].index(w) for r, w in zip(row.tolist(), want)], device=dev)
        terrain.terrain_levels[:] = row
        terrain.terrain_types[:] = col
        terrain.env_origins[:] = terrain.terrain_origins[row, col]
        centre = terrain.terrain_origins[row, col][:, :2]
        term = u.command_manager.get_term("base_velocity")
        names = robot.joint_names
        groups = {g: [i for i, nm in enumerate(names) if nm.endswith(f"_{g}_joint")]
                  for g in ("hip", "thigh", "calf", "wheel")}

        dt = u.step_dt
        n_all = int((DRIVE_MAX_S + STOP_S) / dt)
        stop_k = torch.full((n,), -1, dtype=torch.long, device=dev)
        stop_k[~flight] = int(SETTLE_S / dt)
        wins = ((0, int(1.0 / dt)), (int(1.0 / dt), int(3.0 / dt)), (int((STOP_S - TAIL_S) / dt), int(STOP_S / dt)))
        w_sum = torch.zeros(len(wins), n, len(terms), device=dev)
        w_cnt = torch.zeros(len(wins), n, device=dev)
        tau_sum = {g: torch.zeros(n, len(ids), device=dev) for g, ids in groups.items()}
        tau_cnt = torch.zeros(n, device=dev)
        zero2 = torch.zeros(n, 2, device=dev)
        p0, z0 = zero2.clone(), torch.zeros(n, device=dev)
        pm = {t: zero2.clone() for t in MARKS_S}
        snap = {(q, t): torch.zeros(n, device=dev) for q in ("pitch", "h") for t in SNAP_S}
        z_end = torch.zeros(n, device=dev)
        fallen = torch.zeros(n, dtype=torch.bool, device=dev)

        def command():
            term.vel_command_b[:] = 0.0
            term.vel_command_b[flight & (stop_k < 0), 0] = SPEED

        command()
        obs, _ = s.env.reset()
        with torch.inference_mode():
            for k in range(n_all):
                command()
                obs, _, dones, _ = s.env.step(s.policy(obs))
                s.policy.reset(dones)
                fallen |= tilted(robot) | dones.bool()
                pos = as_torch(robot.data.root_pos_w)
                cheb = (pos[:, :2] - centre).abs().amax(dim=1)
                stop_k = torch.where(flight & (stop_k < 0) & (cheb >= mid), torch.full_like(stop_k, k), stop_k)
                rel = torch.where(stop_k >= 0, k - stop_k, torch.full_like(stop_k, -1))
                gx = as_torch(robot.data.projected_gravity_b)[:, 0]
                pitch = torch.rad2deg(torch.asin((-gx).clamp(-1.0, 1.0)))
                hits = as_torch(scan.data.ray_hits_w)[..., 2]
                h = pos[:, 2] - torch.nan_to_num(hits, nan=0.0, posinf=0.0, neginf=0.0).mean(dim=1)
                at0 = rel == 0
                p0 = torch.where(at0[:, None], pos[:, :2], p0)
                z0 = torch.where(at0, pos[:, 2], z0)
                for t in MARKS_S:
                    hit = rel == int(round(t / dt)) - 1 if t > 0 else at0
                    pm[t] = torch.where(hit[:, None], pos[:, :2], pm[t])
                for t in SNAP_S:
                    hit = rel == max(0, int(round(t / dt)) - 1)
                    snap[("pitch", t)] = torch.where(hit, pitch, snap[("pitch", t)])
                    snap[("h", t)] = torch.where(hit, h, snap[("h", t)])
                z_end = torch.where(rel == int(STOP_S / dt) - 1, pos[:, 2], z_end)
                sr = rm._step_reward
                for wi, (w0, w1) in enumerate(wins):
                    f = ((rel >= w0) & (rel < w1)).float()
                    w_sum[wi] += sr * f[:, None]
                    w_cnt[wi] += f
                tail = ((rel >= wins[2][0]) & (rel < wins[2][1])).float()
                tau = as_torch(robot.data.applied_torque).abs()
                for g, ids in groups.items():
                    tau_sum[g] += tau[:, ids] * tail[:, None]
                tau_cnt += tail

        done = (stop_k >= 0) & (w_cnt[2] > 0) & ~fallen

        def avg(x, sel):
            sel = sel & done
            return round(float(x[sel].mean()), 3) if bool(sel.any()) else None

        def block(sel):
            sel = sel & done
            if not bool(sel.any()):
                return None
            out = {"robots": int(sel.sum()), "dx_m": avg(pm[8.0][:, 0] - p0[:, 0], sel), "dz_m": avg(z_end - z0, sel)}
            for t in MARKS_S:
                out[f"disp_{t:g}s"] = avg((pm[t] - p0).norm(dim=1), sel)
            for (q, t), v in snap.items():
                out[f"{q}_{t:g}s"] = avg(v, sel)
            c = tau_cnt.clamp(min=1.0)[:, None]
            out["tau_tail_nm"] = {g: avg((v / c).mean(dim=1), sel) for g, v in tau_sum.items()}
            out["tau_tail_max_joint_nm"] = avg(torch.cat([v / c for v in tau_sum.values() if v.shape[1]], 1)
                                               [:, :-4].amax(dim=1), sel)  # legs only (wheels last)
            for wi, nm in enumerate(("terms_0_1s", "terms_1_3s", "terms_tail")):
                mm = (w_sum[wi][sel] / w_cnt[wi][sel].clamp(min=1.0)[:, None]).mean(0).tolist()
                out[nm] = {t: round(v, 3) for t, v in zip(terms, mm) if abs(v) >= 0.005}
            return out

        res = {"run": run.id, "checkpoint": model.name, "speed": SPEED, "mid_m": round(mid, 3), "rows": []}
        for r, hgt in enumerate(risers):
            for tile, is_up in (("up", True), ("down", False)):
                base = (row == r) & (up == is_up)
                res["rows"].append({"riser_m": hgt, "tile": tile, "flight": block(base & flight),
                                    "still": block(base & ~flight), "never_stopped": int((base & flight & (stop_k < 0))
                                                                                         .sum()),
                                    "fallen": int((fallen & base).sum())})
        txt = json.dumps(res, indent=1)
        print("PROBE_RESULT " + txt)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
