"""What the diagonal stair-climb rewards see: run a checkpoint on the Climb task and measure, per tile
type and per curriculum row, metres climbed and lifted (paid), lifted-wheel time, non-diagonal lifts,
speed driven against the command, and every climb term's reward rate.

    uv run python scripts/climb_probe.py b2w_stairs_mu1 --physics ovphysx    # robot_lab-stance policy
    uv run python scripts/climb_probe.py b2w_stairs_climb_physx               # a Climb run on its own task

Farming shows as lift far above climb (lift m per climb m) or climb on DOWN tiles. Training terrain
and commands, except upright starts with no pushes (validation_conditions), robots spread over every
row, no resets. --train-conditions: the training config as-is (pre-flight). --task: any stairs task;
on one without the climb terms the detector still runs (a flat-tile control). Any checkpoint with
robot_lab's observations and actions loads (Stairs, Tall, Climb). Writes
<run>/eval/<checkpoint>_<physics>_climb_probe[_train].json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

CLIMB_TASK = "RoboForge-Velocity-StairsClimb-B2W-v0"
TERMS = ("stair_climb", "stair_lift", "stair_diagonal", "stair_reverse", "stair_air_time", "joint_pos_penalty",
         "track_lin_vel_xy_exp")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument("--checkpoint", default="latest")
    ap.add_argument("--physics", default=None, help="default: the engine the run trained on")
    ap.add_argument("--task", default=CLIMB_TASK)
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--settle-seconds", type=float, default=1.0)
    ap.add_argument("--train-conditions", action="store_true")
    a = ap.parse_args(argv)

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
        cfg.scene.num_envs = a.envs
        if a.train_conditions:
            return
        cfg.episode_length_s = a.seconds + 5.0
        cfg.scene.terrain.max_init_terrain_level = cfg.scene.terrain.terrain_generator.num_rows - 1
        validation_conditions(cfg)

    with session(a.task, model, physics=physics, overrides=run.play_args(), env_cfg_hook=hook,
                 play_mode=not a.train_conditions) as s:
        u = s.unwrapped
        dev = s.device
        robot = u.scene["robot"]
        gen = u.cfg.scene.terrain.terrain_generator
        kinds = list(gen.sub_terrains)
        layout = terrains.tile_layout(gen)
        kind_of_tile = torch.tensor([[kinds.index(n) for n in row] for row in layout], device=dev)
        rows, cols = kind_of_tile.shape
        names = list(u.reward_manager.active_terms)
        tcol = {t: names.index(t) for t in TERMS if t in names}
        K = len(kinds)
        z = lambda *shape: torch.zeros(*shape, device=dev, dtype=torch.float64)  # noqa: E731
        acc = {k: z(K) for k in ("env_steps", "climb_m", "lift_m", "lifted", "airborne", "over_grace", "diag",
                                  "diag_any", "against", "moving_steps")}
        sensor = u.scene.sensors["contact_forces"]
        rew = z(K, len(TERMS))
        row_acc = {k: z(rows) for k in ("env_steps", "climb_m", "lift_m", "diag")}
        fallen = torch.zeros(a.envs, dtype=torch.bool, device=dev)

        steps, settle = int(a.seconds / u.step_dt), int(a.settle_seconds / u.step_dt)
        obs = s.env.get_observations()
        with torch.inference_mode():
            for k in range(steps):
                obs, _, dones, _ = s.env.step(s.policy(obs))
                s.policy.reset(dones)
                st = C.state(u)  # already advanced this step on a Climb task; built here on any other
                fallen |= tilted(robot)
                if k < settle:
                    continue
                ok = (~fallen).double()
                xy = as_torch(robot.data.root_pos_w)[:, :2]
                i, j = C.tile_index(xy, st.corner, st.size, rows, cols)
                kind = kind_of_tile[i, j]
                v = as_torch(robot.data.root_lin_vel_b)[:, :2]
                moving = st.moving.double() * ok
                against = (-(v * st.cmd_dir_b).sum(1)).clamp(min=0.0).double() * moving
                diag = C.diagonal_violations(st.out.lifted).double() * ok
                vals = {"env_steps": ok, "climb_m": st.out.climb_gain.sum(1).double() * ok,
                        "lift_m": st.out.lift_gain.sum(1).double() * ok,
                        "lifted": st.out.lifted.sum(1).double() * ok, "diag": diag,
                        "over_grace": (st.out.air_excess > 0).sum(1).double() * ok,
                        "airborne": (torch.linalg.norm(as_torch(sensor.data.net_normal_forces_w)[:, st.sensor_ids],
                                                       dim=-1) < C.CONTACT_N).sum(1).double() * ok,
                        "diag_any": (diag > 0).double(), "against": against, "moving_steps": moving}
                for key, val in vals.items():
                    acc[key].index_add_(0, kind, val)
                stair = ok * (st.stair_tile[i, j].double() if st.stair_tile is not None else 1.0)
                for key in row_acc:
                    row_acc[key].index_add_(0, i, vals[key] * stair)
                sr = u.reward_manager._step_reward
                for t, c in tcol.items():
                    rew[:, TERMS.index(t)].index_add_(0, kind, sr[:, c].double() * ok)

        dtm = u.step_dt / 60.0
        per_kind = {}
        for c, name in enumerate(kinds):
            n = float(acc["env_steps"][c])
            if n == 0:
                continue
            climb, lift = float(acc["climb_m"][c]), float(acc["lift_m"][c])
            per_kind[name] = {
                "robot_minutes": round(n * dtm, 2),
                "climb_m_per_min": round(climb / (n * dtm), 3),
                "lift_m_per_min": round(lift / (n * dtm), 3),
                "lift_per_climb": round(lift / climb, 2) if climb > 0 else None,
                "wheels_lifted_pct": round(100 * float(acc["lifted"][c]) / (4 * n), 2),
                "wheels_airborne_pct": round(100 * float(acc["airborne"][c]) / (4 * n), 2),
                "wheels_air_over_grace_pct": round(100 * float(acc["over_grace"][c]) / (4 * n), 2),
                "non_diagonal_time_pct": round(100 * float(acc["diag_any"][c]) / n, 2),
                "speed_against_cmd_mps": round(float(acc["against"][c]) / max(float(acc["moving_steps"][c]), 1), 3),
                "reward_rate_per_s": {t: round(float(rew[c, TERMS.index(t)]) / n, 4) for t in tcol},
            }
        caps = C.riser_caps(gen)
        per_row = []
        for r in range(rows):
            n = float(row_acc["env_steps"][r])
            if n == 0:
                continue
            per_row.append({"row": r, "riser_cap_m": round(caps[r], 3), "robot_minutes": round(n * dtm, 2),
                            "climb_m_per_min": round(float(row_acc["climb_m"][r]) / (n * dtm), 3),
                            "lift_m_per_min": round(float(row_acc["lift_m"][r]) / (n * dtm), 3),
                            "non_diagonal_pairs_per_min": round(float(row_acc["diag"][r]) / (n * dtm), 2)})

    out = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"), "run": run.id, "checkpoint": model.name,
        "task": a.task, "trained_on": m["physics"], "physics": physics, "envs": a.envs, "seconds": a.seconds,
        "train_conditions": a.train_conditions, "fall_fraction": round(float(fallen.double().mean()), 3),
        "weights": C.WEIGHTS, "per_tile_type": per_kind, "stairs_per_row": per_row,
    }
    path = run.dir / "eval" / f"{model.stem}_{physics}_climb_probe{'_train' if a.train_conditions else ''}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n{run.id} {model.name} on {a.task} ({physics}), {a.envs} robots x {a.seconds:g} s, "
          f"falls {100 * out['fall_fraction']:.0f}%")
    print(f"{'tile':12s} {'rob-min':>7s} {'climb m/min':>11s} {'lift m/min':>10s} {'lift/climb':>10s} "
          f"{'air%':>6s} {'air>0.3s%':>9s} {'lifted%':>7s} {'nondiag%':>8s} {'against':>7s}  reward rates /s")
    for name, r in per_kind.items():
        rates = "  ".join(f"{t.replace('stair_', '')} {v:+.3f}" for t, v in r["reward_rate_per_s"].items())
        lpc = "-" if r["lift_per_climb"] is None else f"{r['lift_per_climb']:.2f}"
        print(f"{name:12s} {r['robot_minutes']:7.1f} {r['climb_m_per_min']:11.3f} {r['lift_m_per_min']:10.3f} "
              f"{lpc:>10s} {r['wheels_airborne_pct']:6.1f} {r['wheels_air_over_grace_pct']:9.2f} "
              f"{r['wheels_lifted_pct']:7.2f} "
              f"{r['non_diagonal_time_pct']:8.2f} "
              f"{r['speed_against_cmd_mps']:7.3f}  {rates}")
    if per_row:
        print("\nby curriculum row")
        print(f"{'row':>3s} {'cap m':>6s} {'rob-min':>7s} {'climb m/min':>11s} {'lift m/min':>10s} "
              f"{'nondiag/min':>11s}")
        for r in per_row:
            print(f"{r['row']:3d} {r['riser_cap_m']:6.3f} {r['robot_minutes']:7.1f} {r['climb_m_per_min']:11.3f} "
                  f"{r['lift_m_per_min']:10.3f} {r['non_diagonal_pairs_per_min']:11.2f}")
    print(f"\nsaved {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
