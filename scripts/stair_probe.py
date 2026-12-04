"""What the stair-stepping rewards see: run a checkpoint on the Step task and count, per tile type,
how often wheels latch as blocked, how far they lift, how many land a step higher, and the speed
driven against the command.

    uv run python scripts/stair_probe.py b2w_stairs_physx            # the baseline, scored by the Step rewards
    uv run python scripts/stair_probe.py b2w_stairs_step_physx       # a Step run on its own task

Training terrain and commands (random, heading control on), except: upright start with no pushes
(validation_conditions), robots spread over every curriculum row, no resets during the probe.
Reach checkpoints load on the Step task: same observations and actions, only rewards differ.
Writes <run>/eval/<checkpoint>_<physics>_stairs_probe.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

STEP_TASK = "RoboForge-Velocity-Stairs-B2W-Step-v0"
TERMS = ("stair_lift", "stair_step_up", "stair_reverse", "joint_pos_penalty", "track_lin_vel_xy_exp")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument("--checkpoint", default="latest")
    ap.add_argument("--physics", default=None, help="default: the engine the run trained on")
    ap.add_argument("--task", default=STEP_TASK)
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--settle-seconds", type=float, default=1.0)
    ap.add_argument("--train-conditions", action="store_true",
                    help="pre-flight: the training config as-is (random reset pose, pushes, observation noise, "
                         "start rows), e.g. --envs 4096 --seconds 5")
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

    def hook(cfg):
        cfg.scene.num_envs = a.envs
        if a.train_conditions:
            return
        cfg.episode_length_s = a.seconds + 5.0
        gen = cfg.scene.terrain.terrain_generator
        cfg.scene.terrain.max_init_terrain_level = gen.num_rows - 1
        validation_conditions(cfg)

    with session(a.task, model, physics=physics, overrides=run.play_args(), env_cfg_hook=hook,
                 play_mode=not a.train_conditions) as s:
        from roboforge.tasks.locomotion import stair_stepping as SS

        u = s.unwrapped
        dev = s.device
        robot = u.scene["robot"]
        gen = u.cfg.scene.terrain.terrain_generator
        kinds = list(gen.sub_terrains)
        layout = terrains.tile_layout(gen)
        kind_of_tile = torch.tensor([[kinds.index(n) for n in row] for row in layout], device=dev)
        rows, cols = kind_of_tile.shape
        names = list(u.reward_manager.active_terms)
        term_idx = {t: names.index(t) for t in TERMS if t in names}
        K = len(kinds)
        z = lambda *shape: torch.zeros(*shape, device=dev, dtype=torch.float64)  # noqa: E731
        acc = {k: z(K) for k in ("env_steps", "wheel_blocked", "latch_starts", "step_ups", "lift_m", "against",
                                  "moving_steps", "fback_over", "wheel_steps", "fz_contact", "contact_steps")}
        rew = z(K, len(TERMS))
        row_acc = {k: z(rows) for k in ("env_steps", "latch_starts", "step_ups", "lift_m")}
        fallen = torch.zeros(a.envs, dtype=torch.bool, device=dev)

        steps, settle = int(a.seconds / u.step_dt), int(a.settle_seconds / u.step_dt)
        obs = s.env.get_observations()
        prev = None
        with torch.inference_mode():
            for k in range(steps):
                obs, _, dones, _ = s.env.step(s.policy(obs))
                s.policy.reset(dones)
                st = u._roboforge_stairs
                fallen |= tilted(robot)
                blocked = st.latch.blocked.clone()
                started = blocked & ~prev if prev is not None else torch.zeros_like(blocked)
                prev = blocked
                if k < settle:
                    continue
                ok = (~fallen).double()
                i, j = SS.tile_index(as_torch(robot.data.root_pos_w)[:, :2], st.corner, st.size, rows, cols)
                kind = kind_of_tile[i, j]
                v = as_torch(robot.data.root_lin_vel_b)[:, :2]
                cmd = u.command_manager.get_command("base_velocity")[:, :2]
                moving = (torch.linalg.norm(cmd, dim=1) > SS.CMD_MIN).double() * ok
                against = (-(v * st.cmd_dir_b).sum(1)).clamp(min=0).double() * moving
                contact = (st.f_z > 5.0).double() * ok[:, None]

                def add(key, val, idx=kind, table=acc):
                    table[key].index_add_(0, idx, val.double())

                add("env_steps", ok)
                add("wheel_blocked", blocked.double().sum(1) * ok)
                add("latch_starts", started.double().sum(1) * ok)
                add("step_ups", st.step_up.double().sum(1) * ok)
                add("lift_m", st.gain.double().sum(1) * ok)
                add("against", against)
                add("moving_steps", moving)
                add("fback_over", ((st.f_back > SS.BLOCK_N).double() * ok[:, None]).sum(1))
                add("wheel_steps", ok * 4)
                add("fz_contact", (st.f_z.double() * contact).sum(1))
                add("contact_steps", contact.sum(1))
                for t, c in term_idx.items():
                    rew[:, TERMS.index(t)].index_add_(0, kind, u.reward_manager._step_reward[:, c].double() * ok)
                on_stairs = st.on_stairs.double() * ok
                for key, val in (("env_steps", on_stairs), ("latch_starts", started.double().sum(1) * on_stairs),
                                 ("step_ups", st.step_up.double().sum(1) * on_stairs),
                                 ("lift_m", st.gain.double().sum(1) * on_stairs)):
                    row_acc[key].index_add_(0, i, val)

        sec = u.step_dt
        per_kind = {}
        for c, name in enumerate(kinds):
            n = float(acc["env_steps"][c])
            if n == 0:
                continue
            minutes = n * sec / 60
            per_kind[name] = {
                "robot_minutes": round(minutes, 2),
                "latch_starts_per_min": round(float(acc["latch_starts"][c]) / minutes, 2),
                "wheel_time_blocked_pct": round(100 * float(acc["wheel_blocked"][c]) / (4 * n), 2),
                "step_ups_per_min": round(float(acc["step_ups"][c]) / minutes, 2),
                "lift_m_per_min": round(float(acc["lift_m"][c]) / minutes, 3),
                "speed_against_cmd_mps": round(float(acc["against"][c]) / max(float(acc["moving_steps"][c]), 1), 3),
                "wheel_time_fback_over_block_pct":
                    round(100 * float(acc["fback_over"][c]) / max(float(acc["wheel_steps"][c]), 1), 2),
                "mean_fz_in_contact_N": round(float(acc["fz_contact"][c]) / max(float(acc["contact_steps"][c]), 1), 1),
                "reward_rate_per_s": {t: round(float(rew[c, TERMS.index(t)]) / n, 4) for t in term_idx},
            }
        lo, hi = terrains.STEP_HEIGHT_M
        per_row = []
        for r in range(rows):
            n = float(row_acc["env_steps"][r])
            if n == 0:
                continue
            minutes = n * sec / 60
            per_row.append({
                "row": r, "riser_m": [round(lo + (hi - lo) * r / rows, 3), round(lo + (hi - lo) * (r + 1) / rows, 3)],
                "robot_minutes": round(minutes, 2),
                "latch_starts_per_min": round(float(row_acc["latch_starts"][r]) / minutes, 2),
                "step_ups_per_min": round(float(row_acc["step_ups"][r]) / minutes, 2),
                "lift_m_per_min": round(float(row_acc["lift_m"][r]) / minutes, 3),
            })

    res = {
        "timestamp": dt.datetime.now().strftime("%Y%m%d-%H%M%S"), "run": run.id, "checkpoint": model.name,
        "task": a.task, "trained_on": m["physics"], "physics": physics, "envs": a.envs, "seconds": a.seconds,
        "train_conditions": a.train_conditions,
        "fall_fraction": round(float(fallen.float().mean()), 3),
        "thresholds": {"block_N": SS.BLOCK_N, "release_N": SS.RELEASE_N, "support_N": SS.SUPPORT_N,
                       "max_latch_s": SS.MAX_LATCH_S, "step_up_m": SS.STEP_UP_M},
        "per_tile_type": per_kind, "stairs_per_row": per_row,
        "notes": "latch counts are on stairs tiles only by design; fback_over is the raw detector on every tile",
    }
    out = run.dir / "eval" / f"{model.stem}_{physics}_stairs_probe{'_train' if a.train_conditions else ''}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"\n{run.id} {model.name} on {a.task} ({physics}), {a.envs} robots x {a.seconds:g} s, "
          f"falls {res['fall_fraction']:.0%}")
    print(f"{'tile':12s} {'rob-min':>7s} {'latch/min':>9s} {'blocked%':>8s} {'stepup/min':>10s} {'lift m/min':>10s} "
          f"{'against m/s':>11s} {'F>50N %':>7s} {'Fz N':>6s}  reward rates /s")
    for name, r in per_kind.items():
        rates = "  ".join(f"{t.replace('stair_', '')} {v:+.3f}" for t, v in r["reward_rate_per_s"].items())
        print(f"{name:12s} {r['robot_minutes']:7.1f} {r['latch_starts_per_min']:9.2f} "
              f"{r['wheel_time_blocked_pct']:8.2f} "
              f"{r['step_ups_per_min']:10.2f} {r['lift_m_per_min']:10.3f} {r['speed_against_cmd_mps']:11.3f} "
              f"{r['wheel_time_fback_over_block_pct']:7.2f} {r['mean_fz_in_contact_N']:6.1f}  {rates}")
    print("\nstairs tiles by curriculum row")
    print(f"{'row':>3s} {'riser m':>13s} {'rob-min':>7s} {'latch/min':>9s} {'stepup/min':>10s} {'lift m/min':>10s}")
    for r in per_row:
        print(f"{r['row']:3d} {r['riser_m'][0]:.3f}-{r['riser_m'][1]:.3f} {r['robot_minutes']:7.1f} "
              f"{r['latch_starts_per_min']:9.2f} {r['step_ups_per_min']:10.2f} {r['lift_m_per_min']:10.3f}")
    print(f"\nsaved {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
