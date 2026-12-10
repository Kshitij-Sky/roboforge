"""Leg-behaviour probe (headless, measurement only): per-leg hip splay and knee load on flights, yaw mechanism.

Usage: uv run python scripts/leg_probe.py <run> [--checkpoint latest] [--risers 0.15 0.20 0.25] [--envs-per 24]
                                           [--out f.json]

Written for v1_stairs_pose_ramp_physx model_4900 (Sky 2026-12-10: splayed legs on flights, wheel-roll yaw,
creep after a stop); its numbers are in experiments/TRACKER.md, the baseline for v1_allterrain_physx.
Climb grid as scripts/posture_probe.py (one up tile = pit, one down tile = pyramid per riser), facing +x, no pushes.
Three groups per tile:
  go    forward SPEED for GO_S, then zero command for STOP_S
  still zero command throughout
  yaw   yaw left YAW_RATE rad/s for GO_S in place (start platform), then zero for STOP_S
Per tile and phase (still / go_flat / go_flight / yaw):
  per leg: hip splay, signed OUTWARD from the default (rad; + = wheel further from the body centreline),
           thigh and calf |dq| from the default, thigh and calf |applied torque| (N*m)
  go_flight: Pearson r between |hip outward| and |calf torque| per leg, pooled over robots and steps
  yaw: achieved rate / commanded, wheels off the ground (count), wheel scrub (sum over wheels in contact of
       |wheel-centre speed along the axle|, m/s), wheel spin spread (sum |spin - mean|, rad/s),
       share of steps with a non-diagonal lifted pair
  stop: displacement, speed and yaw rate over the last STOP_TAIL_S (go robots stopped on the flight; still robots)
  stop on a flight (go robots, Sky 2026-12-11: "pulls the robot down" at zero command on a staircase): travel along
       +x (the command's direction) and height change after the stop, displacement 1 / 2 / 4 s after it, body pitch
       and height above the scan at the stop and at the end, mean |torque| by joint group over the last STOP_TAIL_S,
       and each reward term (weighted, per second) over windows 0-1 s, 1-3 s and the last STOP_TAIL_S after the stop
       (still robots on the platform: the last window, for comparison)
"""
import argparse
import json
import sys

SPEED = 0.5
YAW_RATE = 1.0
GO_S = 6.0
STOP_S = 8.0
STOP_TAIL_S = 4.0
SPREAD_M = 0.3
LEGS = ("FL", "FR", "RL", "RR")
OUT_SIGN = {"FL": 1.0, "RL": 1.0, "FR": -1.0, "RR": -1.0}  # hip axis +x on every leg [URDF]: + moves the wheel to +y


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
    G = 3
    per_tile = G * a.envs_per
    per_row = 2 * per_tile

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
        for nm in ("terrain_out_of_bounds",):
            if getattr(cfg.terminations, nm, None) is not None:
                setattr(cfg.terminations, nm, None)
        if getattr(cfg.curriculum, "terrain_levels", None) is not None:
            cfg.curriculum.terrain_levels = None

    import torch
    from isaaclab.utils.math import quat_apply

    from roboforge.isaac_session import as_torch, session, tilted, validation_conditions

    with session(m["task"], model, physics=m["physics"], overrides=run.play_args(), env_cfg_hook=hook) as s:
        u = s.unwrapped
        dev = s.device
        robot = u.scene["robot"]
        terrain = u.scene.terrain
        scan = u.scene.sensors["height_scanner"]
        cs = u.scene.sensors["contact_forces"]
        n = u.num_envs
        idx = torch.arange(n, device=dev)
        row = idx // per_row
        k_in_row = idx % per_row
        up = k_in_row < per_tile
        grp = (k_in_row % per_tile) // a.envs_per  # 0 go, 1 still, 2 yaw
        go, still, yaw = grp == 0, grp == 1, grp == 2
        want = ["stairs_up" if x else "stairs_down" for x in up.tolist()]
        col = torch.tensor([layout[r].index(w) for r, w in zip(row.tolist(), want)], device=dev)
        terrain.terrain_levels[:] = row
        terrain.terrain_types[:] = col
        terrain.env_origins[:] = terrain.terrain_origins[row, col]
        centre = terrain.terrain_origins[row, col][:, :2]
        term = u.command_manager.get_term("base_velocity")
        names = robot.joint_names
        wn = "wheel" if "FL_wheel" in robot.body_names else "foot"  # v1 / robot_lab's B2-W naming
        J = {(lg, r): names.index(f"{lg}_{wn if r == 'wheel' else r}_joint") for lg in LEGS
             for r in ("hip", "thigh", "calf", "wheel")}
        wheel_b = [robot.body_names.index(f"{lg}_{wn}") for lg in LEGS]
        wheel_s = [cs.body_names.index(f"{lg}_{wn}") for lg in LEGS]
        out_sign = torch.tensor([OUT_SIGN[lg] for lg in LEGS], device=dev)
        hip_ids = [J[(lg, "hip")] for lg in LEGS]
        thigh_ids = [J[(lg, "thigh")] for lg in LEGS]
        calf_ids = [J[(lg, "calf")] for lg in LEGS]
        wheel_ids = [J[(lg, "wheel")] for lg in LEGS]
        from roboforge.tasks.locomotion.stair_stepping import WHEELS as CW
        ex_cols = [list(CW).index(lg) for lg in LEGS]

        def command(moving: bool):
            term.vel_command_b[:] = 0.0
            if moving:
                term.vel_command_b[go, 0] = SPEED
                term.vel_command_b[yaw, 2] = YAW_RATE

        command(True)
        obs, _ = s.env.reset()
        dt = u.step_dt
        n_go, n_all = int(GO_S / dt), int((GO_S + STOP_S) / dt)
        tail0 = n_all - int(STOP_TAIL_S / dt)
        rm = u.reward_manager
        terms = list(rm.active_terms)
        wins = ((n_go, n_go + int(1.0 / dt)), (n_go + int(1.0 / dt), n_go + int(3.0 / dt)), (tail0, n_all))
        w_sum = torch.zeros(len(wins), n, len(terms), device=dev)
        w_cnt = [0] * len(wins)
        marks = {int(t / dt) + n_go - 1: f"disp_{t:g}s" for t in (1.0, 2.0, 4.0)}
        p_mark = {}
        groups = {"hip": hip_ids, "thigh": thigh_ids, "calf": calf_ids, "wheel": wheel_ids}
        tau_late = {g: torch.zeros(n, device=dev) for g in groups}
        snap = {}
        ph = ("still", "go_flat", "go_flight", "yaw")
        keys = ("hip_out", "thigh_dq", "calf_dq", "hip_tau", "thigh_tau", "calf_tau", "exempt", "pitch_deg")
        acc = {p: {k: torch.zeros(n, 4, device=dev) for k in keys} for p in ph}
        cnt = {p: torch.zeros(n, device=dev) for p in ph}
        # [up, down] x (n, sx, sy, sxx, syy, sxy): go_flight |hip_out| vs calf tau
        corr = torch.zeros(2, 6, 4, device=dev)
        cmax = {p: torch.zeros(n, 4, device=dev) for p in ph}  # max |calf tau| per phase
        yawm = {k: torch.zeros(n, device=dev) for k in ("rate", "air", "scrub", "spread", "nondiag")}
        fallen = torch.zeros(n, dtype=torch.bool, device=dev)
        p_stop = None
        p0 = None
        spd_tail = torch.zeros(n, device=dev)
        wz_tail = torch.zeros(n, device=dev)
        n_tail = 0
        axle_b = torch.tensor([0.0, 1.0, 0.0], device=dev)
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
                qd = as_torch(robot.data.joint_pos) - as_torch(robot.data.default_joint_pos)
                tau = as_torch(robot.data.applied_torque).abs()
                gx = as_torch(robot.data.projected_gravity_b)[:, 0]
                pitch = torch.rad2deg(torch.asin((-gx).clamp(-1.0, 1.0)))  # nose up +
                cl = getattr(u, "_roboforge_climb", None)
                ex = cl.out.exempt.float() if cl is not None and getattr(cl, "out", None) is not None \
                    else torch.zeros(n, 4, device=dev)  # ClimbState wheel order = stair_stepping.WHEELS
                vals = {"hip_out": qd[:, hip_ids] * out_sign, "thigh_dq": qd[:, thigh_ids].abs(),
                        "calf_dq": qd[:, calf_ids].abs(), "hip_tau": tau[:, hip_ids], "thigh_tau": tau[:, thigh_ids],
                        "calf_tau": tau[:, calf_ids], "exempt": ex[:, ex_cols],
                        "pitch_deg": pitch[:, None].expand(-1, 4)}
                cheb = (pos[:, :2] - centre).abs().amax(dim=1)
                settled = (k + 1) * dt > 1.0
                moving = k < n_go
                masks = {"still": still & settled, "go_flat": go & moving & settled & (cheb < inner - 0.45),
                         "go_flight": go & moving & (cheb > inner + 0.45), "yaw": yaw & moving & settled}
                for p, msk in masks.items():
                    f = (msk & ok_hits & ~fallen).float()
                    for kk, v in vals.items():
                        acc[p][kk] += v * f[:, None]
                    cnt[p] += f
                    cmax[p] = torch.maximum(cmax[p], vals["calf_tau"] * f[:, None])
                x, y = vals["hip_out"].abs(), vals["calf_tau"]
                for ti, tm in enumerate((up, ~up)):
                    fl = (masks["go_flight"] & ok_hits & ~fallen & tm).float()[:, None]
                    for i, t in enumerate((torch.ones_like(x), x, y, x * x, y * y, x * y)):
                        corr[ti, i] += (t * fl).sum(0)
                ym = (masks["yaw"] & ~fallen).float()
                fz = as_torch(cs.data.net_forces_w)[:, wheel_s].norm(dim=-1)
                contact = fz >= 1.0
                q_w = as_torch(robot.data.body_quat_w)[:, wheel_b]
                axle = quat_apply(q_w.reshape(-1, 4), axle_b.expand(n * 4, 3)).reshape(n, 4, 3)
                bv = getattr(robot.data, "body_lin_vel_w", None)
                v_w = as_torch(bv if bv is not None else robot.data.body_link_lin_vel_w)[:, wheel_b]
                scrub = ((v_w * axle).sum(-1).abs() * contact.float()).sum(1)
                spin = as_torch(robot.data.joint_vel)[:, wheel_ids]
                spread = (spin - spin.mean(1, keepdim=True)).abs().sum(1)
                air = ~contact
                diag_ok = (air[:, 0] == air[:, 3]) & (air[:, 1] == air[:, 2])  # FL-RR, FR-RL pairs
                nondiag = (air.sum(1) >= 1) & ~diag_ok
                wz = as_torch(robot.data.root_ang_vel_b)[:, 2]
                for kk, v in (("rate", wz / YAW_RATE), ("air", air.float().sum(1)), ("scrub", scrub),
                              ("spread", spread), ("nondiag", nondiag.float())):
                    yawm[kk] += v * ym
                if k == n_go - 1:
                    p_stop = pos.clone()
                h = pos[:, 2] - torch.nan_to_num(hits, nan=0.0, posinf=0.0, neginf=0.0).mean(dim=1)
                if k in (n_go - 1, n_all - 1):
                    tag = "stop" if k == n_go - 1 else "end"
                    snap[f"pitch_{tag}"], snap[f"h_{tag}"] = pitch.clone(), h.clone()
                    snap[f"z_{tag}"] = pos[:, 2].clone()
                if k in marks:
                    p_mark[marks[k]] = pos[:, :2].clone()
                for wi, (w0, w1) in enumerate(wins):
                    if w0 <= k < w1:
                        w_sum[wi] += rm._step_reward
                        w_cnt[wi] += 1
                if k >= tail0:
                    for g, ids_ in groups.items():
                        tau_late[g] += tau[:, ids_].mean(dim=1)
                if k >= tail0:
                    spd_tail += as_torch(robot.data.root_lin_vel_b)[:, :2].norm(dim=1)
                    wz_tail += as_torch(robot.data.root_ang_vel_b)[:, 2].abs()
                    n_tail += 1
            pos = as_torch(robot.data.root_pos_w)
            disp_stop = (pos[:, :2] - p_stop[:, :2]).norm(dim=1)
            disp_still = (pos[:, :2] - p0[:, :2]).norm(dim=1)
            on_flight_at_stop = (p_stop[:, :2] - centre).abs().amax(dim=1) > inner
            spd_tail /= max(1, n_tail)
            wz_tail /= max(1, n_tail)

        def avg(x, sel):
            sel = sel & ~fallen
            return round(float(x[sel].mean()), 3) if bool(sel.any()) else None

        def phase(p, sel):
            sel = sel & (cnt[p] > 0) & ~fallen
            if not bool(sel.any()):
                return None
            c = cnt[p][sel][:, None]
            out = {kk: {lg: round(float(v), 3) for lg, v in zip(LEGS, (acc[p][kk][sel] / c).mean(0).tolist())}
                   for kk in keys}
            out["calf_tau_max"] = {lg: round(float(v), 1) for lg, v in zip(LEGS, cmax[p][sel].amax(0).tolist())}
            out["robots"] = int(sel.sum())
            return out

        def term_block(wi, sel):
            sel = sel & ~fallen
            if not bool(sel.any()) or w_cnt[wi] == 0:
                return None
            m = (w_sum[wi][sel] / w_cnt[wi]).mean(0).tolist()
            return {t: round(v, 3) for t, v in zip(terms, m) if abs(v) >= 0.005}

        def stop_block(sel):
            sel = sel & ~fallen
            if not bool(sel.any()):
                return None
            out = {"robots": int(sel.sum()),
                   "dx_m": avg(pos[:, 0] - p_stop[:, 0], sel), "dz_m": avg(snap["z_end"] - snap["z_stop"], sel)}
            for key, pm in p_mark.items():
                out[key] = avg((pm - p_stop[:, :2]).norm(dim=1), sel)
            out["disp_end_m"] = avg(disp_stop, sel)
            for key in ("pitch_stop", "pitch_end", "h_stop", "h_end"):
                out[key] = avg(snap[key], sel)
            out["tau_late_nm"] = {g: avg(v / max(1, n_tail), sel) for g, v in tau_late.items()}
            out["terms_0_1s"], out["terms_1_3s"], out["terms_late"] = (term_block(i, sel) for i in range(3))
            return out

        res = {"run": run.id, "checkpoint": model.name, "speed": SPEED, "yaw_rate": YAW_RATE, "rows": []}
        for r, hgt in enumerate(risers):
            for tile, is_up in (("up", True), ("down", False)):
                base = (row == r) & (up == is_up)
                ysel = base & yaw & (cnt["yaw"] > 0) & ~fallen
                yc = cnt["yaw"][ysel]
                res["rows"].append({
                    "riser_m": hgt, "tile": tile,
                    "still": phase("still", base & still), "go_flat": phase("go_flat", base & go),
                    "go_flight": phase("go_flight", base & go), "yaw_pose": phase("yaw", base & yaw),
                    "yaw": {kk: round(float((v[ysel] / yc).mean()), 3) for kk, v in yawm.items()} if bool(ysel.any())
                    else None,
                    "after_stop_disp_m": avg(disp_stop, base & go & on_flight_at_stop),
                    "after_stop_speed_mps": avg(spd_tail, base & go & on_flight_at_stop),
                    "after_stop_yaw_rps": avg(wz_tail, base & go & on_flight_at_stop),
                    "still_disp_m": avg(disp_still, base & still), "still_speed_mps": avg(spd_tail, base & still),
                    "still_yaw_rps": avg(wz_tail, base & still),
                    "yaw_then_stop_speed_mps": avg(spd_tail, base & yaw),
                    "yaw_then_stop_yaw_rps": avg(wz_tail, base & yaw),
                    "stop_on_flight": stop_block(base & go & on_flight_at_stop),
                    "still_terms_late": term_block(2, base & still),
                    "fallen": int((fallen & base).sum()),
                })
        for ti, nm in enumerate(("up", "down")):
            nn, sx, sy, sxx, syy, sxy = corr[ti]
            var = (nn * sxx - sx * sx).clamp(min=1e-9) * (nn * syy - sy * sy).clamp(min=1e-9)
            r_ = (nn * sxy - sx * sy) / torch.sqrt(var)
            res[f"flight_r_hipout_vs_calf_tau_{nm}"] = {lg: round(float(v), 3) for lg, v in zip(LEGS, r_.tolist())}
        res["tread_m"] = round(float(tread), 3)
        txt = json.dumps(res, indent=1)
        print("PROBE_RESULT " + txt)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
