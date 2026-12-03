"""``rf inspect <robot>``: the converted robot standing in Newton's viewer, with what it costs to stand.

    uv run rf inspect v1_wheeled_quad [--physics newton_mjwarp|ovphysx] [--motor calf=robstride_04 ...]
    uv run rf inspect v1_wheeled_quad --report      same numbers, no window

The robot is what Isaac Lab trains: the package's built URDF converted to USD, its actuators from
the motor catalog, robot_lab's task around it (``RoboForge-Velocity-Flat-<robot>-v0``), one robot,
zero actions (= hold the default pose), every randomisation off.

Window: collision shapes, centres of mass and joint axes are on at start; Isaac Lab's own panel
toggles them and the inertia boxes. The "RoboForge inspect" panel shows
  * stand load per joint against the motor's continuous and peak torque (mean of the last second)
  * spawned body masses and inertias against the built URDF
  * a motor picker per role: an instant what-if against the measured stand torque, and
    "Respawn with these motors", which rebuilds a copy of the package in build/whatif/ and
    relaunches. robot.yaml is never written; the panel prints the line to change.
  * the `rf check` readiness list
Numbers it prints are measurements in the sim [MEAS], from estimated inputs wherever robot.yaml
says [EST].
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque

RESPAWN = 75            # exit code: relaunch with the motors in build/whatif/respawn.json
CAMERA_OFFSET = (1.6, -1.6, 0.9)  # m, eye relative to the robot: front-right, above
WINDOW_S = 1.0          # s, stand torque = mean over the last second
SETTLE_S = 1.0          # s, spawn drop before measuring (report mode)

GREEN, YELLOW, ORANGE, RED, GREY = (0.5, 0.9, 0.5), (1.0, 0.9, 0.3), (1.0, 0.6, 0.2), (1.0, 0.35, 0.3), (0.7, 0.7, 0.7)


def _colour(load) -> tuple[float, float, float]:
    v = load.verdict
    if v.startswith("OVER PEAK") or v.startswith("OVER CONT"):
        return RED
    if v.startswith("close"):
        return YELLOW
    return GREY if v.startswith("not rated") else GREEN


def _parse(argv):
    ap = argparse.ArgumentParser(prog="rf inspect", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("robot")
    ap.add_argument("--physics", default="newton_mjwarp")
    ap.add_argument("--motor", action="append", default=[], metavar="ROLE=NAME",
                    help="what-if: spawn with another catalog motor or preset for a role (robot.yaml unchanged)")
    ap.add_argument("--report", action="store_true", help="no window: print the numbers and exit")
    ap.add_argument("--seconds", type=float, default=5.0, help="report mode: how long to stand")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = _parse(argv)
    from roboforge import inspection as I
    from roboforge.model import build, check
    from roboforge.model.package import load_package

    pkg = load_package(a.robot)
    build.build(pkg)  # always show the current robot.yaml
    choices = I.parse_motor_args(a.motor)
    spawn = I.override_package(pkg, choices) if choices else pkg
    u_model = I.built_model(spawn)
    rep = check.check(spawn.dir)
    task = f"RoboForge-Velocity-Flat-{pkg.name}-v0"
    tag = f"{pkg.name}" + (f"  WHAT-IF {', '.join(f'{r}={m}' for r, m in choices.items())} (robot.yaml unchanged)"
                           if choices else "")
    print(f"[rf inspect] {tag}  on {a.physics}  ({task})")

    import torch

    from roboforge.isaac_session import as_torch, session, static_conditions

    def hook(cfg):
        static_conditions(cfg, 1)
        cfg.episode_length_s = 1.0e6  # never time out; the robot stands until the window closes
        if choices:
            from roboforge.robot_cfg import articulation_cfg

            cfg.scene.robot = articulation_cfg(str(spawn.dir))

    viz = "none" if a.report else "newton_gl"
    with session(task, None, physics=a.physics, viz=viz, env_cfg_hook=hook) as s:
        env, robot = s.unwrapped, s.unwrapped.scene["robot"]
        dt = env.step_dt
        joints = list(robot.joint_names)
        q0 = as_torch(robot.data.default_joint_pos)[0].detach().cpu().clone()
        zero = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=s.device)
        window: deque = deque(maxlen=max(1, round(WINDOW_S / dt)))

        def step():
            s.env.step(zero)
            window.append(as_torch(robot.data.applied_torque)[0].detach().cpu().clone())

        def loads():
            tau = torch.stack(list(window)).mean(0).tolist()
            sag = (q0 - as_torch(robot.data.joint_pos)[0].detach().cpu()).tolist()
            return I.stand_loads(joints, tau, sag, spawn)

        masses = I.body_mass_check(u_model, list(robot.body_names),
                                   as_torch(robot.data.default_mass)[0].tolist(),
                                   as_torch(robot.data.default_inertia)[0].tolist())
        s.env.reset()

        if a.report:
            for _ in range(round((SETTLE_S + a.seconds) / dt)):
                step()
            ld = loads()
            print(f"\nstand hold, zero actions: mean torque over the last {WINDOW_S:g} s of "
                  f"{SETTLE_S + a.seconds:g} s; height {float(as_torch(robot.data.root_pos_w)[0, 2]):.3f} m")
            print("\n".join(I.load_table(ld)))
            print("\nworst joint per role:")
            for role, w in I.worst_per_role(ld).items():
                print(f"  {role:<6} {w.joint:<16} {abs(w.tau):6.1f} N*m = {I._pct(w.of_cont)} of continuous, "
                      f"{I._pct(w.of_peak)} of peak  ({w.rating.source if w.rating else '?'}): {w.verdict}")
            print(f"\nbody masses: {I.mass_summary(masses)}")
            print("\n".join(I.mass_table(masses)))
            print("\n" + rep.render())
            return 0

        return _window(s, a, pkg, spawn, choices, masses, rep, step, loads, robot, tag)


def _window(s, a, pkg, spawn, choices, masses, rep, step, loads, robot, tag) -> int:
    from roboforge import inspection as I
    from roboforge.model.check import BLOCKER, FIDELITY, TRAINING
    from roboforge.play import _aim_camera, _gl_viewer

    u = s.unwrapped
    viz = viewer = None
    for _ in range(200):  # the viewer starts with the first rendered steps
        step()
        viz, viewer = _gl_viewer(u)
        if viewer is not None:
            break
    if viewer is None:
        print("[rf inspect] Newton viewer not found; is a display available? (try --report)")
        return 1
    viewer.show_collision = True
    viewer.show_com = True
    viewer.show_joints = True
    _aim_camera(viz, robot, offset=CAMERA_OFFSET)

    options = I.motor_options(spawn)
    usable = [n for n, why in options if not why]
    unusable = [f"{n} ({why})" for n, why in options if why]
    orig = I.current_choice(pkg)
    picked = dict(I.current_choice(spawn))
    level_colour = {BLOCKER: RED, TRAINING: YELLOW, FIDELITY: GREY}
    st = {"loads": [], "whatif": {}, "pending": {}, "respawn": None, "follow": False}

    def recompute_whatif():
        worst = I.worst_per_role(st["loads"])
        st["whatif"] = {}
        for role, name in picked.items():
            if name != I.current_choice(spawn).get(role) and role in worst:
                try:
                    w = I.what_if(spawn, role, name, abs(worst[role].tau))
                    st["whatif"][role] = w.lines() + ["  robot.yaml line: " + w.yaml_line.strip()]
                except ValueError as e:
                    st["whatif"][role] = [f"{role}: {name} cannot be used here: {e}"]

    def panel(ui):
        """Runs inside the viewer's UI pass (main thread); the viewer passes its imgui module."""
        def text(c, msg):
            ui.text_colored(ui.ImVec4(*c, 1.0), msg)

        def header(label):
            try:
                return ui.collapsing_header(label, ui.TreeNodeFlags_.default_open)
            except (AttributeError, TypeError):
                return ui.collapsing_header(label)

        ui.separator()
        ui.text("RoboForge inspect")
        ui.text(tag)
        ui.text(f"{spawn.source_kind}, fidelity {rep.fidelity}, on {a.physics}; zero actions = hold the default pose")
        if ui.button("Reset robot"):
            st["pending"]["reset"] = True
        ui.same_line()
        if ui.button("Camera to robot"):
            st["pending"]["camera"] = True
        ui.same_line()
        _, st["follow"] = ui.checkbox("Follow", st["follow"])

        if header("Stand load vs motor rating"):
            ui.text(f"mean applied torque over the last {WINDOW_S:g} s; standing is a continuous load")
            ui.text(f"{'joint':<16}{'tau N*m':>9}{'of cont':>9}{'of peak':>9}  sag rad")
            for ld in st["loads"]:
                text(_colour(ld), f"{ld.joint:<16}{ld.tau:>+9.2f}{I._pct(ld.of_cont):>9}{I._pct(ld.of_peak):>9}"
                                  f"  {ld.sag:+.3f}  {ld.verdict if ld.verdict != 'ok' else ''}")
            if not st["loads"]:
                ui.text("(measuring...)")

        if header("Motor picker (what-if)"):
            ui.text("Pick a motor per role. Respawn rebuilds a copy in build/whatif/; robot.yaml is never written.")
            for role in picked:
                names = sorted(set(usable) | {picked[role]})
                idx = names.index(picked[role]) if picked[role] in names else 0
                changed, idx = ui.combo(f"{role}", idx, names)
                if changed:
                    picked[role] = names[idx]
                    recompute_whatif()
            for lines in st["whatif"].values():
                for ln in lines:
                    text(ORANGE, ln)
            if unusable:
                text(GREY, "not usable here: " + "; ".join(unusable))
            want = {r: m for r, m in picked.items() if m != orig.get(r)}
            if want != choices and ui.button("Respawn with these motors"):
                st["respawn"] = want
            if choices and ui.button("Back to robot.yaml motors"):
                st["respawn"] = {}

        if header("Body masses: spawned vs built URDF"):
            ok = all(c.ok for c in masses)
            text(GREEN if ok else RED, I.mass_summary(masses))
            for c in masses:
                flags = {None: "", True: "  inertia ok", False: "  INERTIA MISMATCH"}
                inert = "  massless" if c.massless else flags[c.inertia_ok]
                text(GREEN if c.ok else RED, f"{c.body:<18}{c.got:>9.4f} kg (URDF {c.expected:.4f}){inert}"
                                            + (f"  + {', '.join(c.merged)}" if c.merged else ""))

        if header("Readiness (rf check)"):
            for ln in rep.render().splitlines():
                lvl = ln.split(" ", 1)[0]
                text(level_colour.get(lvl, GREY if not ln.startswith(("READY", "NOT")) else
                                      (GREEN if ln.startswith("READY") else RED)), ln)

    viewer.register_ui_callback(panel, position="side")
    print("[rf inspect] viewer open: 'RoboForge inspect' panel in the side bar; close the window to stop")

    t_last = time.time()
    while True:
        t0 = time.time()
        todo, st["pending"] = st["pending"], {}
        if todo.get("reset"):
            u.reset()
            todo["camera"] = True
        if todo.get("camera") or st["follow"]:
            _aim_camera(viz, robot, offset=CAMERA_OFFSET)
        step()
        if time.time() - t_last > 0.5:
            st["loads"] = loads()
            recompute_whatif()
            t_last = time.time()
        if st["respawn"] is not None:
            req = I.whatif_dir(pkg) / "respawn.json"
            req.parent.mkdir(parents=True, exist_ok=True)
            req.write_text(json.dumps({"motor": st["respawn"]}), encoding="utf-8")
            print(f"[rf inspect] respawning with {st['respawn'] or 'robot.yaml motors'}")
            return RESPAWN
        if not viewer.is_running():
            return 0
        time.sleep(max(0.0, u.step_dt - (time.time() - t0)))


if __name__ == "__main__":
    raise SystemExit(main())
