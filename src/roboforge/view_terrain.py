"""Look at an experiment's training terrain in Newton's viewer before training on it.

    uv run rf terrain <experiment> [--envs 64] [--physics P]

Builds the experiment's task the way `rf train` would (same overrides, same engine), with robots
standing still in the default pose: zero actions, no policy, no checkpoint. They spawn where
training starts them: the curriculum's start rows, spread across the columns. Prints the grid
first (tile types by column, risers by row). Close the window to stop.
"""

from __future__ import annotations

import argparse
import time


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment")
    ap.add_argument("--envs", type=int, default=64, help="robots to place (where training starts them)")
    ap.add_argument("--physics", default=None, help="default: the experiment's engine")
    a = ap.parse_args(argv)

    import torch

    from roboforge import terrains
    from roboforge.isaac_session import as_torch, session, validation_conditions
    from roboforge.play import _aim_camera, _gl_viewer
    from roboforge.runs import load_experiment, ordering_args

    exp = load_experiment(a.experiment)
    physics = a.physics or exp.physics
    lines: list[str] = []

    def hook(cfg):
        cfg.scene.num_envs = a.envs
        cfg.episode_length_s = 1.0e6
        validation_conditions(cfg)
        t = cfg.scene.terrain
        gen = t.terrain_generator
        if gen is None:
            lines.append("terrain: one flat plane")
        else:
            lines.extend(terrains.describe(gen))
            start = t.max_init_terrain_level
            lines.append(f"robots start in rows 0-{gen.num_rows - 1 if start is None else start}; "
                         "the curriculum then moves each one a row up or down after every episode")
        print(f"[rf terrain] {exp.name}: {exp.task} on {physics}")
        for ln in lines:
            print("  " + ln)

    with session(exp.task, None, physics=physics, overrides=[*exp.override_args(), *ordering_args(physics)],
                 viz="newton_gl", env_cfg_hook=hook) as s:
        u = s.unwrapped
        robot = u.scene["robot"]
        zeros = torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=s.device)
        viz = viewer = None
        for _ in range(200):  # the viewer starts with the first rendered steps
            with torch.inference_mode():
                s.env.step(zeros)
            viz, viewer = _gl_viewer(u)
            if viewer is not None:
                break
        if viewer is None:
            print("[rf terrain] Newton viewer not found; is a display available?")
            return 1
        st = {"env": 0, "pending": None}
        _aim_camera(viz, robot, 0, offset=(9.0, -9.0, 7.0))

        def panel(imgui):
            imgui.separator()
            imgui.text("RoboForge terrain")
            imgui.text(f"{exp.name}  |  {physics}")
            imgui.text("robots stand still (no policy)")
            for ln in lines:
                imgui.text(ln)
            if imgui.button("Next robot"):
                st["pending"] = "next"
            imgui.same_line()
            if imgui.button("Overview"):
                st["pending"] = "overview"
            p = [float(x) for x in as_torch(robot.data.root_pos_w)[st["env"]]]
            imgui.text(f"robot {st['env']} at x {p[0]:+.1f}, y {p[1]:+.1f}, z {p[2]:+.2f} m")

        viewer.register_ui_callback(panel, position="side")
        print("[rf terrain] viewer open; the panel is in the side bar (close the window to stop)")
        while viewer.is_running():
            t0 = time.time()
            todo, st["pending"] = st["pending"], None
            if todo == "next":
                st["env"] = (st["env"] + 1) % u.num_envs
                _aim_camera(viz, robot, st["env"], offset=(9.0, -9.0, 7.0))
            elif todo == "overview" and hasattr(viz, "set_camera_view"):
                origins = u.scene.terrain.terrain_origins
                c = [float(x) for x in origins.reshape(-1, 3).mean(0)] if origins is not None else [0.0, 0.0, 0.0]
                viz.set_camera_view([c[0] - 70.0, c[1] - 30.0, c[2] + 60.0], c)
            with torch.inference_mode():
                s.env.step(zeros)
            time.sleep(max(0.0, u.step_dt - (time.time() - t0)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
