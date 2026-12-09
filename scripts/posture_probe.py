"""Posture and stop probe for a stairs policy (headless, measurement only).

Usage: uv run python scripts/posture_probe.py <run> [--checkpoint latest] [--risers 0.15 0.20 0.25]
                                              [--envs-per 32] [--out f.json]

Robots on the climb grid (one up tile = pit, one down tile = pyramid per riser), facing +x, no pushes.
Two groups per tile:
  go_stop  forward SPEED for GO_S, then zero command for STOP_S (stopped on the flight)
  still    zero command for the whole run (launch drift on the flat platform)
Reports, per riser and tile:
  base height above the height-scan mean (what base_height_l2 with a sensor sees) and leg-joint deviation
  from the default pose (mean |dq| by group hip / thigh / calf), for: still robots, go robots on the
  platform (moving, flat), go robots on the flight (moving, stairs)
  after the stop: base speed (last STOP_TAIL_S), displacement and height change from the stop to the end
  still robots: displacement and speed over the run
"""
import argparse
import json
import sys

SPEED = 0.5
GO_S = 6.0
STOP_S = 10.0
STOP_TAIL_S = 4.0
SPREAD_M = 0.3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--checkpoint", default="latest")
    ap.add_argument("--risers", type=float, nargs="+", default=[0.15, 0.20, 0.25])
    ap.add_argument("--envs-per", type=int, default=32)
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
    per_tile = 2 * a.envs_per          # go_stop + still
    per_row = 2 * per_tile             # up tile + down tile

    def hook(cfg):
        cfg.scene.num_envs = len(risers) * per_row
        cfg.episode_length_s = GO_S + STOP_S + 5.0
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
        n = u.num_envs
        idx = torch.arange(n, device=dev)
        row = idx // per_row
        k_in_row = idx % per_row
        up = k_in_row < per_tile
        go = (k_in_row % per_tile) < a.envs_per
        want = ["stairs_up" if x else "stairs_down" for x in up.tolist()]
        col = torch.tensor([layout[r].index(w) for r, w in zip(row.tolist(), want)], device=dev)
        terrain.terrain_levels[:] = row
        terrain.terrain_types[:] = col
        terrain.env_origins[:] = terrain.terrain_origins[row, col]
        centre = terrain.terrain_origins[row, col][:, :2]
        term = u.command_manager.get_term("base_velocity")
        names = robot.joint_names
        groups = {g: [i for i, nm in enumerate(names) if nm.endswith(f"_{g}_joint")] for g in ("hip", "thigh", "calf")}

        def command(moving: bool):
            term.vel_command_b[:] = 0.0
            if moving:
                term.vel_command_b[go, 0] = SPEED

        command(True)
        obs, _ = s.env.reset()
        dt = u.step_dt
        n_go, n_all = int(GO_S / dt), int((GO_S + STOP_S) / dt)
        tail0 = n_all - int(STOP_TAIL_S / dt)
        # accumulators: sum and count per env for three phases
        ph = ("still", "go_flat", "go_flight")
        h_sum = {p: torch.zeros(n, device=dev) for p in ph}
        q_sum = {p: {g: torch.zeros(n, device=dev) for g in groups} for p in ph}
        cnt = {p: torch.zeros(n, device=dev) for p in ph}
        fallen = torch.zeros(n, dtype=torch.bool, device=dev)
        p_stop = None
        p0 = None
        spd_tail = torch.zeros(n, device=dev)
        wz_tail = torch.zeros(n, device=dev)
        n_tail = 0
        with torch.inference_mode():
            for k in range(n_all):
                command(k < n_go)
                obs, _, dones, _ = s.env.step(s.policy(obs))
                s.policy.reset(dones)
                fallen |= tilted(robot) | dones.bool()
                pos = as_torch(robot.data.root_pos_w)
                if k == int(0.5 / dt):
                    p0 = pos.clone()
                hits = as_torch(scan.data.ray_hits_w)[..., 2]
                ok_hits = torch.isfinite(hits).all(dim=1) & (hits.abs().max(dim=1).values < 1e6)
                h = pos[:, 2] - torch.nan_to_num(hits, nan=0.0, posinf=0.0, neginf=0.0).mean(dim=1)
                dq = (as_torch(robot.data.joint_pos) - as_torch(robot.data.default_joint_pos)).abs()
                cheb = (pos[:, :2] - centre).abs().amax(dim=1)
                t = (k + 1) * dt
                settled = t > 1.0
                masks = {
                    "still": (~go) & settled,
                    "go_flat": go & (k < n_go) & settled & (cheb < inner - 0.45),
                    "go_flight": go & (k < n_go) & (cheb > inner + 0.45),
                }
                for p, msk in masks.items():
                    msk = msk & ok_hits & ~fallen
                    f = msk.float()
                    h_sum[p] += h * f
                    for g, ids in groups.items():
                        q_sum[p][g] += dq[:, ids].mean(dim=1) * f
                    cnt[p] += f
                if k == n_go - 1:
                    p_stop = pos.clone()
                if k >= tail0:
                    spd_tail += as_torch(robot.data.root_lin_vel_b)[:, :2].norm(dim=1)
                    wz_tail += as_torch(robot.data.root_ang_vel_b)[:, 2].abs()
                    n_tail += 1
            pos = as_torch(robot.data.root_pos_w)
            disp_stop = (pos[:, :2] - p_stop[:, :2]).norm(dim=1)
            dz_stop = pos[:, 2] - p_stop[:, 2]
            disp_still = (pos[:, :2] - p0[:, :2]).norm(dim=1)
            on_flight_at_stop = (p_stop[:, :2] - centre).abs().amax(dim=1) > inner
            spd_tail /= max(1, n_tail)
            wz_tail /= max(1, n_tail)

        def avg(x, sel):
            sel = sel & ~fallen
            return round(float(x[sel].mean()), 3) if bool(sel.any()) else None

        def phase_avg(p, sel):
            sel = sel & (cnt[p] > 0) & ~fallen
            if not bool(sel.any()):
                return None
            out = {"height_m": round(float((h_sum[p][sel] / cnt[p][sel]).mean()), 3)}
            for g in groups:
                out[f"dq_{g}_rad"] = round(float((q_sum[p][g][sel] / cnt[p][sel]).mean()), 3)
            out["robots"] = int(sel.sum())
            return out

        res = {"run": run.id, "checkpoint": model.name, "speed": SPEED, "rows": []}
        default = as_torch(robot.data.default_joint_pos)[0]
        res["default_pose"] = {nm: round(float(default[i]), 4) for i, nm in enumerate(names)
                               if not nm.endswith("wheel_joint")}
        for r, hgt in enumerate(risers):
            for tile, is_up in (("up", True), ("down", False)):
                base = (row == r) & (up == is_up)
                gsel, ssel = base & go, base & ~go
                res["rows"].append({
                    "riser_m": hgt, "tile": tile,
                    "still": phase_avg("still", ssel),
                    "go_flat": phase_avg("go_flat", gsel),
                    "go_flight": phase_avg("go_flight", gsel),
                    "stop_on_flight_share": avg(on_flight_at_stop.float(), gsel),
                    "after_stop_disp_m": avg(disp_stop, gsel & on_flight_at_stop),
                    "after_stop_dz_m": avg(dz_stop, gsel & on_flight_at_stop),
                    "after_stop_speed_mps": avg(spd_tail, gsel & on_flight_at_stop),
                    "after_stop_yaw_rps": avg(wz_tail, gsel & on_flight_at_stop),
                    "still_disp_m": avg(disp_still, ssel),
                    "still_speed_mps": avg(spd_tail, ssel),
                    "still_yaw_rps": avg(wz_tail, ssel),
                    "fallen": int((fallen & base).sum()),
                })
        txt = json.dumps(res, indent=1)
        print("PROBE_RESULT " + txt)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
