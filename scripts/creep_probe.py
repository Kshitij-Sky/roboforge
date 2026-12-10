"""Creep probe (headless, measurement only): a policy on a plane at zero command for HOLD_S, clean reset, no pushes. Where does the creep come from?

Usage: uv run python scripts/creep_probe.py <run> [--checkpoint latest] [--envs 64] [--out f.json]
Per 1 s window: base forward speed (body x), wheel speed (mean of 4, rad/s) and wheel speed x radius, the policy's
wheel velocity target (processed action), the wheel torque (signed mean), leg joint offset from default by group,
and body pitch.
Sky 2026-12-11 (v1_allterrain_physx model_7000, `rf play`): forward +0.11 m/s at zero command.
"""
import argparse
import json
import sys

HOLD_S = 10.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--checkpoint", default="latest")
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from roboforge.runs import find_run

    run = find_run(a.run)
    model = run.checkpoint(a.checkpoint)
    run = run.owner_of(model)
    m = run.manifest

    def hook(cfg):
        cfg.scene.num_envs = a.envs
        cfg.episode_length_s = HOLD_S + 2.0
        c = cfg.commands.base_velocity
        c.heading_command = False
        c.rel_standing_envs = 0.0
        c.resampling_time_range = (1.0e6, 1.0e6)
        validation_conditions(cfg)
        t = cfg.scene.terrain
        t.terrain_type = "plane"
        t.terrain_generator = None
        if getattr(cfg.curriculum, "terrain_levels", None) is not None:
            cfg.curriculum.terrain_levels = None
        if getattr(cfg.terminations, "terrain_out_of_bounds", None) is not None:
            cfg.terminations.terrain_out_of_bounds = None

    import torch

    from roboforge.isaac_session import as_torch, session, validation_conditions

    with session(m["task"], model, physics=m["physics"], overrides=run.play_args(), env_cfg_hook=hook) as s:
        u = s.unwrapped
        robot = u.scene["robot"]
        names = list(robot.joint_names)
        wheel = [i for i, nm in enumerate(names) if nm.endswith("_wheel_joint")]
        groups = {g: [i for i, nm in enumerate(names) if nm.endswith(f"_{g}_joint")] for g in ("hip", "thigh", "calf")}
        legs = {w: [names.index(f"{w}_{g}_joint") for g in ("hip", "thigh", "calf")] for w in ("FL", "FR", "RL", "RR")}
        am = u.action_manager
        wterm = next(am.get_term(n) for n in am.active_terms if "vel" in n)
        term = u.command_manager.get_term("base_velocity")
        dt = u.step_dt
        per = int(round(1.0 / dt))
        n_all = int(HOLD_S / dt)
        q0 = as_torch(robot.data.default_joint_pos)
        rows, acc = [], None
        obs, _ = s.env.reset()
        with torch.inference_mode():
            for k in range(n_all):
                term.vel_command_b[:] = 0.0
                obs, _, dones, _ = s.env.step(s.policy(obs))
                s.policy.reset(dones)
                v_b = as_torch(robot.data.root_lin_vel_b)[:, 0]
                gx = as_torch(robot.data.projected_gravity_b)[:, 0]
                pitch = torch.rad2deg(torch.asin((-gx).clamp(-1, 1)))
                jv = as_torch(robot.data.joint_vel)
                jp = as_torch(robot.data.joint_pos) - q0
                tau = as_torch(robot.data.applied_torque)
                tgt = as_torch(wterm.processed_actions)
                vals = {"vx": v_b, "pitch": pitch, "w": jv[:, wheel].mean(1), "w_tgt": tgt.mean(1),
                        "w_tau": tau[:, wheel].mean(1), "w_tau_abs": tau[:, wheel].abs().mean(1)}
                for g, ids in groups.items():
                    vals[f"d{g}"] = jp[:, ids].mean(1)
                for w, ids in legs.items():
                    vals[f"thigh_{w}"] = jp[:, ids[1]]
                    vals[f"calf_{w}"] = jp[:, ids[2]]
                if acc is None:
                    acc = {kk: 0.0 for kk in vals}
                for kk, v in vals.items():
                    acc[kk] += float(v.mean())
                if (k + 1) % per == 0:
                    rows.append({kk: round(v / per, 4) for kk, v in acc.items()})
                    acc = {kk: 0.0 for kk in vals}
        wheel_r = float(rows[-1]["vx"] / rows[-1]["w"]) if rows and abs(rows[-1]["w"]) > 1e-3 else None
        res = {"run": run.id, "checkpoint": model.name, "wheel_order": [names[i] for i in wheel],
               "vx_over_w_m": wheel_r, "per_second": rows}
        txt = json.dumps(res, indent=1)
        print("PROBE_RESULT " + txt)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
