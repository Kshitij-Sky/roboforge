"""Climb measure: can a policy get up (and down) a whole flight, per riser height?

    uv run rf climb <run> [--checkpoint latest|<iter>] [--risers 0.10 0.13 ...] [--speed 0.5] [--envs-per 32]

Why (Sky 2026-12-07): the curriculum row is not climbing. It rises when a robot ends far enough from where
it spawned, and the all-terrain v2 run sat at stair row ~2.5 while climbing less than one riser per episode
(experiments tracker). This measures the thing itself.

Grid (terrains.climb_grid): one row per riser height, exact, each with a stairs-up tile (a pit: the robot
starts on the bottom platform and must climb out) and a stairs-down tile (a pyramid: it starts on top and
must get down), the tall-stairs geometry: 0.30 m treads, 7 risers from the platform to the tile border.
Every robot starts upright on the centre platform, facing +x, with no pushes (validation conditions), within
+-0.3 m of the centre, and is pinned to one forward command (no lateral, no yaw) for the whole run. Contact
friction stays the task's per-robot randomisation (0.3-1.0) unless --friction pins it.

Per robot: the risers its REARMOST wheel has cleared (wheel centre past a riser edge, counted out from the
platform; a wheel centre cannot pass a riser edge without being over the next tread), and whether it got all
four wheels onto the landing beyond the last edge before a fall (tipped past 60 deg, or the episode ended
by the task: the run is shorter than an episode), which freezes it.
Per riser and direction: success (all four wheels on the landing, no fall), falls before that, median time
to the landing, and mean risers cleared (partial credit). "Climbs h" = success >= SUCCESS_MIN at h and at
every lower riser measured [CFG]. Cross-check on the geometry: the base's height change from SETTLE_S after
the start (the spawn drop over) to arrival on the landing, which should be about +-risers x h (the flight's
full height), give or take the body pitch and, going down, a rear wheel still rolling off the last edge.

Saves <run>/eval/<checkpoint>_<physics>_climb.json next to the run's other evaluations.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics

RISERS_M = (0.10, 0.13, 0.16, 0.19, 0.22, 0.25, 0.28, 0.31, 0.34, 0.37, 0.40)  # [CFG] terrains.GAUGE_RISER_M
SPEED_MPS = 0.5  # [CFG] forward command; the landing is ~3 m from the centre plus the body length
SUCCESS_MIN = 0.8  # [CFG] share of robots that must reach the landing for "climbs this riser"
SPREAD_M = 0.3  # [CFG] start position jitter about the tile centre, within the 2.4 m platform
SETTLE_S = 0.5  # [CFG] start height read after this: robots spawn ~0.2 m above their stance [MEAS]; the rear wheel
#                 is still on the platform (<= 0.4 m out at ~0.8 m/s, first edge 1.2 m)
WHEELS = ("FL", "FR", "RL", "RR")


def risers_cleared(s, inner: float, tread: float, risers: int):
    """Riser edges passed at Chebyshev distance ``s`` from the tile centre (any shape of tensor), 0..risers."""
    import torch

    return torch.clamp(torch.floor((s - inner) / tread + 1e-6) + 1, 0, risers)  # 1e-6: (1.5 - 1.2) / 0.3 < 1


def track(best, done_t, fallen, wheel_s, tilted_now, t: float, inner: float, tread: float, risers: int):
    """One step of the flight tracker, per robot. ``wheel_s`` (N, 4): Chebyshev distance of each wheel centre
    from its tile centre. A robot that has reached the landing is no longer tracked; one that tips over
    before it is frozen. Returns the new (best, done_t, fallen)."""
    import torch

    active = done_t < 0
    fallen = fallen | (tilted_now & active)
    ok = active & ~fallen
    cleared = risers_cleared(wheel_s, inner, tread, risers).min(dim=1).values  # the rearmost wheel
    best = torch.where(ok, torch.maximum(best, cleared), best)
    done_t = torch.where(ok & (cleared >= risers), torch.full_like(done_t, t), done_t)
    return best, done_t, fallen


def summarise(best, done_t, fallen, risers: int, dz=None) -> dict:
    """Group summary from the tracker's final tensors (one group of robots). ``dz``: each robot's base height
    change from its start to its arrival on the landing (read where ``done_t`` >= 0)."""
    n = int(best.numel())
    arrived = done_t >= 0
    times = sorted(float(x) for x in done_t[arrived].tolist())
    out = {
        "robots": n,
        "success": round(len(times) / n, 3) if n else 0.0,
        "fell": round(float(fallen.float().mean()), 3) if n else 0.0,
        "median_s": round(statistics.median(times), 2) if times else None,
        "risers_cleared": round(float(best.float().mean()), 2) if n else 0.0,
        "of_risers": risers,
    }
    if dz is not None:
        out["height_change_m"] = round(float(dz[arrived].mean()), 3) if times else None
    return out


def highest(rows: list[dict], direction: str, success_min: float = SUCCESS_MIN) -> float | None:
    """The tallest riser passed at success >= success_min, with every lower riser measured passed too."""
    top = None
    for r in sorted((r for r in rows if r["direction"] == direction), key=lambda r: r["riser_m"]):
        if r["success"] < success_min:
            break
        top = r["riser_m"]
    return top


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--checkpoint", default="latest")
    ap.add_argument("--physics", default=None, help="default: the engine the run trained on")
    ap.add_argument("--risers", type=float, nargs="+", default=list(RISERS_M), help="riser heights, m")
    ap.add_argument("--speed", type=float, default=SPEED_MPS, help="forward command, m/s")
    ap.add_argument("--envs-per", type=int, default=32, help="robots per riser height and direction")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--friction", type=float, default=None,
                    help="every contact at this friction (default: the task's randomisation, 0.3-1.0)")
    a = ap.parse_args(argv)

    from roboforge import terrains
    from roboforge.runs import REPO, find_run

    run = find_run(a.run)
    model = run.checkpoint(a.checkpoint)
    run = run.owner_of(model)  # rebuild with, and file the result under, the run that saved it
    m = run.manifest
    physics = a.physics or m["physics"]
    risers = sorted(a.risers)
    grid = terrains.climb_grid(risers)
    layout = terrains.tile_layout(grid)
    inner, tread, n_risers = terrains.flight(grid.sub_terrains["stairs_up"])
    per_row = 2 * a.envs_per

    def hook(cfg):
        cfg.scene.num_envs = len(risers) * per_row
        cfg.episode_length_s = a.seconds + 5.0
        c = cfg.commands.base_velocity
        c.heading_command = False
        c.rel_standing_envs = 0.0
        c.resampling_time_range = (1.0e6, 1.0e6)
        validation_conditions(cfg)  # upright, facing +x, no pushes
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
            cfg.curriculum.terrain_levels = None  # robots stay on their tile
        if a.friction is not None:
            terrains.fixed_friction(cfg, a.friction)

    import torch

    from roboforge.isaac_session import as_torch, session, tilted, validation_conditions

    with session(m["task"], model, physics=physics, overrides=run.play_args(), env_cfg_hook=hook) as s:
        u = s.unwrapped
        dev = s.device
        robot = u.scene["robot"]
        terrain = u.scene.terrain
        n = u.num_envs
        # robot i: riser row i // per_row, then envs_per robots on the up tile and envs_per on the down tile
        idx = torch.arange(n, device=dev)
        row = idx // per_row
        want = ["stairs_up" if k else "stairs_down" for k in ((idx % per_row) < a.envs_per).tolist()]
        col = torch.tensor([layout[r].index(w) for r, w in zip(row.tolist(), want)], device=dev)
        terrain.terrain_levels[:] = row
        terrain.terrain_types[:] = col
        terrain.env_origins[:] = terrain.terrain_origins[row, col]
        centre = terrain.terrain_origins[row, col][:, :2]
        from roboforge.tasks.locomotion.stair_climb import wheel_bodies  # after the session: imports Isaac Lab
        feet = wheel_bodies(robot.body_names, getattr(u.cfg, "foot_link_name", ".*_foot"))
        wheel_ids = robot.find_bodies(feet, preserve_order=True)[0]
        term = u.command_manager.get_term("base_velocity")

        def pin():
            term.vel_command_b[:] = 0.0
            term.vel_command_b[:, 0] = a.speed

        pin()
        obs, _ = s.env.reset()
        z0 = as_torch(robot.data.root_pos_w)[:, 2].clone()
        dz = torch.zeros(n, device=dev)
        settle = int(SETTLE_S / u.step_dt)
        best = torch.zeros(n, device=dev)
        done_t = torch.full((n,), -1.0, device=dev)
        fallen = torch.zeros(n, dtype=torch.bool, device=dev)
        steps = int(a.seconds / u.step_dt)
        with torch.inference_mode():
            for k in range(steps):
                pin()
                obs, _, dones, _ = s.env.step(s.policy(obs))
                s.policy.reset(dones)
                if k + 1 == settle:
                    z0 = as_torch(robot.data.root_pos_w)[:, 2].clone()
                wheel_xy = as_torch(robot.data.body_pos_w)[:, wheel_ids, :2]
                wheel_s = (wheel_xy - centre[:, None]).abs().amax(dim=-1)
                # a fall: tipped past 60 deg, or ended by the task (reset to the platform before we look)
                down = tilted(robot) | dones.bool()
                was = done_t < 0
                best, done_t, fallen = track(best, done_t, fallen, wheel_s, down, (k + 1) * u.step_dt,
                                             inner, tread, n_risers)
                dz = torch.where(was & (done_t >= 0), as_torch(robot.data.root_pos_w)[:, 2] - z0, dz)
        rows = []
        for r, h in enumerate(risers):
            for direction, up in (("up", True), ("down", False)):
                sel = (row == r) & (((idx % per_row) < a.envs_per) == up)
                rows.append({"riser_m": h, "direction": direction,
                             **summarise(best[sel], done_t[sel], fallen[sel], n_risers, dz[sel]),
                             "flight_height_m": round((1 if up else -1) * n_risers * h, 3)})

    res = {
        "timestamp": dt.datetime.now().strftime("%Y%m%d-%H%M%S"),
        "run": run.id, "experiment": run.experiment, "checkpoint": model.name, "task": m["task"],
        "trained_on": m["physics"], "physics": physics, "speed_mps": a.speed, "seconds": a.seconds,
        "robots_per_riser_and_direction": a.envs_per, "height_change_from_s": SETTLE_S,
        "friction": a.friction if a.friction is not None else "task randomisation",
        "flight": {"tread_m": tread, "risers": n_risers, "first_edge_from_centre_m": inner},
        "rows": rows,
        "climbs_up_to_m": highest(rows, "up"), "descends_down_to_m": highest(rows, "down"),
        "criterion": f"success = all four wheels on the landing before a fall (tipped > 60 deg or ended by the task); "
                     f"climbs h = success >= {SUCCESS_MIN:.0%} at h and every lower riser",
    }
    out = run.dir / "eval" / (f"{model.stem}_{physics}_climb" + ("" if a.speed == SPEED_MPS else f"_v{a.speed:g}")
                              + ("" if a.friction is None else f"_mu{a.friction:g}") + ".json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"\n{run.id}  {model.name}  trained on {m['physics']}, measured on {physics}; forward {a.speed:g} m/s, "
          f"{a.envs_per} robots per riser and direction, {a.seconds:g} s, {n_risers} risers per flight")
    print(f"{'riser m':>7} | {'UP ok':>6} {'fell':>5} {'t50 s':>6} {'risers':>6} {'dz m':>6} | {'DOWN ok':>7} "
          f"{'fell':>5} {'t50 s':>6} {'risers':>6} {'dz m':>6}   (dz: base height change on arrival, "
          f"flight {n_risers} x riser)")
    for h in risers:
        up, dn = (next(r for r in rows if r["riser_m"] == h and r["direction"] == d) for d in ("up", "down"))
        cell = lambda r: (f"{r['success']:6.0%} {r['fell']:5.0%} "  # noqa: E731
                          f"{'-' if r['median_s'] is None else format(r['median_s'], '.1f'):>6} "
                          f"{r['risers_cleared']:6.1f} "
                          f"{'-' if r['height_change_m'] is None else format(r['height_change_m'], '+.2f'):>6}")
        print(f"{h:7.2f} | {cell(up)} | {cell(dn):>34}")
    print(f"climbs up to: {res['climbs_up_to_m']} m   descends down to: {res['descends_down_to_m']} m   "
          f"(success >= {SUCCESS_MIN:.0%} at every riser up to it)")
    print(f"saved {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
