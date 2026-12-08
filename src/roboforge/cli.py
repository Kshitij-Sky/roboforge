"""`rf` — the RoboForge experiment tool.

    uv run rf experiments                      list experiment files
    uv run rf new <name> --from <experiment>   copy an experiment to edit
    uv run rf train <experiment> [--set k=v ...] [--iterations N] [--physics P] [--detach] [--note "..."]
    uv run rf resume <run> [--checkpoint N] [--iterations N] [--detach] [--note "..."]
                                               continue a run: same environment, N more iterations
    uv run rf runs [experiment]                every run: status, progress, metrics, latest eval
    uv run rf play <run> [--checkpoint N] [--physics P]   watch + drive it in Newton's viewer window
    uv run rf eval <run> [--axis forward|lateral|yaw] [--checkpoint N] [--physics P] [--speeds ...]
    uv run rf climb <run> [--checkpoint N] [--physics P] [--risers 0.10 0.13 ...] [--speed 0.5]
                                               up and down whole flights, per riser height: success, falls
    uv run rf compare <run> <run> ...
    uv run rf terrain <experiment> [--envs 64]  its training terrain in Newton's viewer, robots standing
    uv run rf adopt <run_dir> --experiment <name>   register a run trained without rf
    uv run rf check [robot ...]                 robot package readiness: BLOCKER / TRAINING / FIDELITY
    uv run rf build [robot ...]                 write build/<robot>.urdf (+ MJCF for parametric robots)
    uv run rf inspect <robot> [--motor role=name ...] [--report]
                                               the converted robot standing in Newton's viewer: stand
                                               torque vs motor ratings, masses, motor picker, readiness

<run> is "experiment/run_id", a run_id, or an experiment name (= its latest run).
Training, playing and evaluating can run at the same time on one GPU (8 GB is enough for one
4096-env training plus one playback); the training just slows down a little.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path

from . import runs as R


def _fmt(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def cmd_experiments(_a) -> int:
    for name in R.list_experiments():
        e = R.load_experiment(name)
        n_runs = len(R.all_runs(name))
        print(f"{name:32s} {e.physics:14s} {e.max_iterations:6d} it  runs:{n_runs:<3d} {e.description[:60]}")
    return 0


def cmd_new(a) -> int:
    src = R.EXPERIMENTS / f"{a.source}.yaml"
    dst = R.EXPERIMENTS / f"{a.name}.yaml"
    if dst.exists():
        sys.exit(f"{dst.name} already exists")
    text = src.read_text(encoding="utf-8")
    dst.write_text(f"# copied from {a.source} on {dt.date.today()}\n{text}", encoding="utf-8")
    print(f"created {dst.relative_to(R.REPO)} — edit it, then: uv run rf train {a.name}")
    return 0


def cmd_train(a) -> int:
    """A fresh run, or a fine-tune: ``init_from: <run>[:<checkpoint>]`` in the experiment (or
    ``--init-from``) loads that checkpoint (policy, value function, optimizer, iteration count) into
    this experiment's task, which must have the same observations and actions."""
    exp = R.load_experiment(a.experiment)
    physics = a.physics or exp.physics
    iters = a.iterations or exp.max_iterations
    init = a.init_from or exp.init_from
    ckpt, extra, target = None, None, iters
    if init:
        run_ref, _, ck = init.partition(":")
        ckpt = R.find_run(run_ref).checkpoint(ck or "latest")
        src = R.find_run(run_ref).owner_of(ckpt)
        start = int(ckpt.stem.split("_")[1])
        target = start + iters
        extra = {"initialised_from": {"run": src.id, "checkpoint": ckpt.name, "iteration": start}}
    return _launch(
        experiment=exp.name, task=exp.task, physics=physics, envs=a.envs or exp.num_envs,
        iters=iters, target=target, seed=a.seed or exp.seed, overrides=[*exp.override_args(), *a.set],
        ordering=R.ordering_args(physics), experiment_yaml=exp.raw_text, note=a.note, detach=a.detach,
        checkpoint=ckpt, extra=extra,
    )


def cmd_resume(a) -> int:
    """Continue a run from one of its checkpoints, rebuilt from the run's frozen manifest.

    Isaac Lab's trainer loads the checkpoint's policy, value function, optimizer state and
    iteration counter, then trains N more iterations into a NEW run folder (the parent stays
    frozen). Checkpoint lookup follows the chain, so the new run still finds every earlier
    checkpoint (``runs.Run.checkpoints``). Not in the checkpoint: the terrain curriculum. Robots
    restart at the task's starting row and climb back up.
    """
    ckpt = R.find_run(a.run).checkpoint(a.checkpoint)  # anywhere in the run's resume chain
    parent = R.find_run(a.run).owner_of(ckpt)  # the run that saved it: its settings, its id
    m = parent.manifest
    start = int(ckpt.stem.split("_")[1])
    iters = a.iterations or int(m.get("iterations_added") or m.get("max_iterations") or 0)
    if iters <= 0:
        sys.exit(f"{parent.id}: say how many more iterations with --iterations N")
    if drift := R.code_drift(parent):
        print(f"[rf] code drift since {parent.id} trained: {', '.join(drift)}")
        print("[rf] the resumed run is built from the CURRENT code with the parent's settings")
    for k in ("experiment", "task", "physics", "num_envs", "seed"):
        if m.get(k) in (None, ""):
            sys.exit(f"{parent.id}: manifest has no '{k}', cannot rebuild its environment")
    return _launch(
        experiment=m["experiment"], task=m["task"], physics=m["physics"], envs=m["num_envs"],
        iters=iters, target=start + iters, seed=m["seed"], overrides=list(m.get("overrides", [])),
        ordering=list(m.get("ordering_overrides") or R.ordering_args(m["physics"])),
        experiment_yaml=m.get("experiment_yaml", ""), note=a.note or f"resumed from {parent.id} @ {start}",
        detach=a.detach, checkpoint=ckpt,
        extra={"resumed_from": {"run": parent.id, "checkpoint": ckpt.name, "iteration": start}},
    )


def _rel(p: Path) -> Path:
    try:
        return p.relative_to(R.REPO)
    except ValueError:
        return p


def _launch(*, experiment: str, task: str, physics: str, envs: int, iters: int, target: int, seed: int,
            overrides: list[str], ordering: list[str], experiment_yaml: str, note: str, detach: bool,
            checkpoint: Path | None = None, extra: dict | None = None) -> int:
    """Start one training process and write its frozen manifest. ``target`` = last iteration number
    (``iters`` for a fresh run, start + iters for a resumed one)."""
    exe = shutil.which("isaaclab") or sys.exit("`isaaclab` not found — run through `uv run rf ...`")
    run_id, run_dir = R.new_run_dir(experiment)
    code = R.code_state()
    code["relevant_diff_sha1"] = R.relevant_diff_sha1(task)
    diff = code.pop("_diff")
    if diff:
        (run_dir / "code.patch").write_text(diff, encoding="utf-8")
    cmd = [exe, "train", "--rl_library", "rsl_rl", "--task", task, "--num_envs", str(envs),
           "--max_iterations", str(iters), "--seed", str(seed), "--viz", "none",
           "--run_timestamp", run_id]
    if checkpoint is not None:
        cmd += ["--checkpoint", str(checkpoint)]
    cmd += [f"physics={physics}", f"agent.experiment_name={experiment}", *overrides, *ordering]
    manifest = {
        "run_id": run_id, "experiment": experiment, "task": task, "physics": physics,
        "num_envs": envs, "max_iterations": target, "iterations_added": iters, "seed": seed,
        "overrides": overrides, "ordering_overrides": ordering, "note": note,
        "experiment_yaml": experiment_yaml, "started": dt.datetime.now().isoformat(timespec="seconds"),
        "code": code, "command": cmd, "pid": None, **(extra or {}),
    }
    R.write_manifest(run_dir, manifest)
    log = run_dir / "train.log"
    span = f"{iters} it" if target == iters else f"{iters} more it, {target - iters} -> {target}"
    print(f"[rf] run {experiment}/{run_id}  ({physics}, {envs} envs, {span})")
    if checkpoint is not None:
        print(f"[rf] from {checkpoint.parent.parent.name}/{checkpoint.parent.name}/{checkpoint.name}")
    print(f"[rf] folder {_rel(run_dir)}   log {log.name}")
    if diff:
        print("[rf] note: uncommitted changes recorded in code.patch")

    if detach:
        # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP: the trainer gets a hidden console, so no window
        # appears that could be closed by accident (closing it killed a run on 2026-12-03), and
        # Ctrl+C in this terminal does not reach it.
        flags = 0x08000000 | 0x00000200 if sys.platform == "win32" else 0
        with open(log, "a", encoding="utf-8") as fh:
            p = subprocess.Popen(cmd, cwd=R.REPO, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 env=R.env_for_subprocess(), creationflags=flags,
                                 start_new_session=sys.platform != "win32")
        manifest["pid"] = p.pid
        R.write_manifest(run_dir, manifest)
        print(f"[rf] training in background (pid {p.pid}). Watch: uv run rf runs   Play: uv run rf play {experiment}")
        return 0

    p = subprocess.Popen(cmd, cwd=R.REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", env=R.env_for_subprocess())
    manifest["pid"] = p.pid
    R.write_manifest(run_dir, manifest)
    try:
        with R.tee_to(log) as fh:
            for line in p.stdout:
                fh.write(line)
                if "Learning iteration" in line or "Mean reward" in line or "Error" in line or "Traceback" in line:
                    sys.stdout.write(line)
    except KeyboardInterrupt:
        p.terminate()
        print("\n[rf] stopped by user; checkpoints so far are kept")
    return p.wait()


def cmd_runs(a) -> int:
    runs = R.all_runs(a.experiment)
    if not runs:
        print("no runs yet — `uv run rf train <experiment>`")
        return 0
    hdr = f"{'RUN':40s} {'STATUS':8s} {'PHYSICS':14s} {'ITER':>11s} {'REWARD':>7s} {'TRK_LIN':>7s} {'CKPT':>6s}  EVAL max-tracked/real"
    print(hdr)
    for r in runs:
        m = r.metrics()
        ck = r.checkpoints()
        ev = r.evals()
        last_ev = ev[-1] if ev else None
        unit = (last_ev or {}).get("unit", "m/s")  # a yaw sweep is in rad/s
        ev_s = (f"{_fmt(last_ev['max_tracked_speed_mps'])}/{_fmt(last_ev.get('real_rated_max_speed_mps'))} {unit} "
                f"({last_ev['physics']}, {last_ev['checkpoint']})") if last_ev else "-"
        it = f"{m.get('iteration', '-')}/{r.manifest.get('max_iterations', '?')}"
        print(f"{r.id:40s} {r.status():8s} {r.manifest.get('physics', '?'):14s} {it:>11s} "
              f"{_fmt(m.get('Mean reward'), 1):>7s} {_fmt(m.get('Episode_Reward/track_lin_vel_xy_exp')):>7s} "
              f"{(ck[-1][0] if ck else '-'):>6}  {ev_s}")
        if r.manifest.get("note"):
            print(f"{'':40s} note: {r.manifest['note']}")
        if r.manifest.get("resumed_from"):
            span = f"{ck[0][0]}-{ck[-1][0]}" if ck else "-"
            print(f"{'':40s} chain: {r.chain()} ({len(ck)} checkpoints, {span})")
    return 0


def cmd_play(a) -> int:
    from .play import main as play_main

    argv = [a.run, "--checkpoint", a.checkpoint, "--envs", str(a.envs)]
    if a.physics:
        argv += ["--physics", a.physics]
    if a.vmax:
        argv += ["--vmax", str(a.vmax)]
    if a.train_conditions:
        argv += ["--train-conditions"]
    argv += ["--terrain", a.terrain, "--difficulty", str(a.difficulty)]
    if a.friction is not None:
        argv += ["--friction", str(a.friction)]
    return play_main(argv)


def cmd_terrain(a) -> int:
    from .view_terrain import main as terrain_main

    return terrain_main([a.experiment, "--envs", str(a.envs)] + (["--physics", a.physics] if a.physics else []))


def cmd_eval(a) -> int:
    from .evaluate import main as eval_main

    argv = [a.run, "--checkpoint", a.checkpoint, "--envs-per-speed", str(a.envs_per_speed), "--seconds", str(a.seconds), "--axis", a.axis]
    if a.physics:
        argv += ["--physics", a.physics]
    if a.speeds:
        argv += ["--speeds", *map(str, a.speeds)]
    if a.set:
        argv += ["--set", *a.set]
    if a.friction is not None:
        argv += ["--friction", str(a.friction)]
    return eval_main(argv)


def cmd_climb(a) -> int:
    from .climb_measure import main as climb_main

    argv = [a.run, "--checkpoint", a.checkpoint, "--speed", str(a.speed), "--envs-per", str(a.envs_per),
            "--seconds", str(a.seconds)]
    if a.physics:
        argv += ["--physics", a.physics]
    if a.risers:
        argv += ["--risers", *map(str, a.risers)]
    if a.friction is not None:
        argv += ["--friction", str(a.friction)]
    return climb_main(argv)


def cmd_compare(a) -> int:
    rs = [R.find_run(k) for k in a.runs]
    rows = [("run", [r.id for r in rs]), ("experiment", [r.experiment for r in rs]),
            ("physics", [r.manifest.get("physics") for r in rs]),
            ("status", [r.status() for r in rs])]
    ms = [r.metrics() for r in rs]
    for key, label in (("iteration", "iteration"), ("Mean reward", "mean reward"),
                       ("Mean episode length", "episode length"),
                       ("Episode_Reward/track_lin_vel_xy_exp", "track lin"),
                       ("Episode_Reward/track_ang_vel_z_exp", "track yaw")):
        rows.append((label, [_fmt(m.get(key)) for m in ms]))
    all_ov = sorted({o.split("=")[0] for r in rs for o in r.manifest.get("overrides", [])})
    for k in all_ov:
        vals = [next((o.split("=", 1)[1] for o in r.manifest.get("overrides", []) if o.startswith(k + "=")), "-") for r in rs]
        rows.append((k, vals))
    for r_i, r in enumerate(rs):
        for e in r.evals():
            f = e.get("friction")  # a number, or "task randomisation"
            mu = f" mu {f:g}" if isinstance(f, (int, float)) else ""
            label = f"eval {e['checkpoint']} {e.get('axis', 'forward')}{mu} on {e['physics']}"
            vals = ["-"] * len(rs)
            vals[r_i] = " ".join(f"{row['cmd_mps']:g}->{row['achieved_mps']:.2f}" for row in e["rows"])
            rows.append((label, vals))
    w = max(len(lbl) for lbl, _ in rows)
    for lbl, vals in rows:
        print(f"{lbl:<{w}}  " + "  |  ".join(str(v) for v in vals))
    return 0


def cmd_adopt(a) -> int:
    d = Path(a.run_dir).resolve()
    if (d / R.MANIFEST).exists():
        sys.exit("already has a manifest")
    rj = json.loads((d / "run.json").read_text(encoding="utf-8")) if (d / "run.json").exists() else {}
    task = a.task or rj.get("task") or sys.exit("task unknown — pass --task")
    agent_yaml = (d / "params" / "agent.yaml").read_text(encoding="utf-8") if (d / "params" / "agent.yaml").exists() else ""
    iters = next((int(l.split(":")[1]) for l in agent_yaml.splitlines() if l.startswith("max_iterations:")), None)
    conv = R.ordering_for(a.physics)
    R.write_manifest(d, {
        "run_id": d.name, "experiment": a.experiment, "task": task, "physics": a.physics,
        "max_iterations": iters, "overrides": [], "note": a.note or "adopted (trained without rf)",
        # trained without explicit ordering = the training engine's native order
        "ordering_overrides": [f"env.scene.robot.joint_ordering={conv}", f"env.scene.robot.body_ordering={conv}"],
        "started": rj.get("created_at"), "code": {"commit": a.commit}, "adopted": True,
    })
    print(f"adopted {d.relative_to(R.REPO)} as experiment '{a.experiment}'")
    return 0


def cmd_motors(a) -> int:
    from .model import actuation, motors, spec

    cat = motors.load_catalog()
    blank = lambda v: "-" if v is None else f"{v:g}"  # noqa: E731
    print(f"physical motors ({cat.path.name}) - values at the motor output shaft")
    print(f"  {'name':<16}{'peak':>7}{'cont':>7}{'vel':>7}{'@V':>6}{'corner':>8}{'N':>6}{'J_rotor':>9}"
          f"{'J_out':>8}{'kg':>7}")
    for m in cat.motors.values():
        print(f"  {m.name:<16}{blank(m.tau_peak):>7}{blank(m.tau_cont):>7}{blank(m.vel_max):>7}"
              f"{blank(m.vel_max_at_v):>6}{blank(m.vel_peak):>8}{blank(m.gear_ratio):>6}{blank(m.rotor_inertia):>9}"
              f"{blank(m.inertia_out):>8}{blank(m.mass):>7}")
    print("presets (robot_lab sim settings, joint level)")
    for p in cat.presets.values():
        eff = p.params.get("saturation_effort", p.params.get("joint_effort_limit"))
        vel = p.params.get("actuator_velocity_limit", p.params.get("joint_velocity_limit"))
        print(f"  {p.name:<26}{p.model:<10} effort {blank(eff):>6}  vel {blank(vel):>6}")
    if a.robot:
        s = spec.load(a.robot)
        print(f"\n{s.name}: Isaac Lab actuator fields (bus {s.power.get('v_bus_nominal')} V)")
        for j, st in actuation.from_spec(s).items():
            fields = ", ".join(f"{k}={v:.4g}" for k, v in st.params.items() if k != "joint_effort_limit")
            print(f"  {j:<6} {st.model:<9} {st.source:<22} {fields}")
            print(f"         tau_cont {blank(st.tau_cont)} (not an Isaac Lab field)"
                  + (f" | missing: {', '.join(st.missing)}" if st.missing else "")
                  + (f" | {'; '.join(st.notes)}" if st.notes else ""))
    return 0


def cmd_build(a) -> int:
    from .model import build, check, package

    for i, n in enumerate(a.robots or package.list_packages()):
        if i:
            print()
        for p in build.build(n):
            print(f"[rf] wrote {_rel(p)}")
        names = build.robot_names(n)
        print(f"[rf] base {names.base_link}; wheels {', '.join(names.wheel_links) or '-'}")
        rep = check.check(n)
        print(rep.render().splitlines()[-1])
    return 0


def cmd_inspect(a) -> int:
    """Run the inspector in a child process; when its motor picker asks for a respawn (exit code
    RESPAWN), relaunch it with the picked motors. Isaac Lab starts one simulation per process."""
    from .inspector import RESPAWN
    from .inspection import whatif_dir
    from .model.package import load_package

    base = [a.robot, "--physics", a.physics] + (["--report", "--seconds", str(a.seconds)] if a.report else [])
    motors = list(a.motor)
    req = whatif_dir(load_package(a.robot)) / "respawn.json"
    while True:
        req.unlink(missing_ok=True)
        argv = base + [x for m in motors for x in ("--motor", m)]
        rc = subprocess.call([sys.executable, "-m", "roboforge.inspector", *argv], cwd=R.REPO,
                             env=R.env_for_subprocess())
        if rc != RESPAWN or not req.exists():
            return rc
        motors = [f"{r}={n}" for r, n in json.loads(req.read_text(encoding="utf-8"))["motor"].items()]


def cmd_check(a) -> int:
    from .model import check, package

    names = a.robots or package.list_packages()
    worst = 0
    for i, n in enumerate(names):
        rep = check.check(n)
        if i:
            print()
        print(rep.render())
        worst = max(worst, 0 if rep.ready else 1)
    return worst


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rf", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("experiments").set_defaults(fn=cmd_experiments)
    p = sub.add_parser("new"); p.add_argument("name"); p.add_argument("--from", dest="source", required=True); p.set_defaults(fn=cmd_new)
    p = sub.add_parser("train")
    p.add_argument("experiment"); p.add_argument("--set", nargs="*", default=[], help="extra overrides, e.g. env.rewards.upward.weight=0")
    p.add_argument("--iterations", type=int); p.add_argument("--envs", type=int); p.add_argument("--physics"); p.add_argument("--seed", type=int)
    p.add_argument("--note", default=""); p.add_argument("--detach", action="store_true", help="run in the background")
    p.add_argument("--init-from", default="",
                   help="fine-tune: start from <run>[:<checkpoint>] (overrides the experiment's)")
    p.set_defaults(fn=cmd_train)
    p = sub.add_parser("build", help="write a robot package's URDF (and MJCF) into its build/ folder")
    p.add_argument("robots", nargs="*", help="robot package names (default: all in robots/)")
    p.set_defaults(fn=cmd_build)
    p = sub.add_parser("inspect", help="the converted robot standing in Newton's viewer, with stand torque vs motor ratings")
    p.add_argument("robot"); p.add_argument("--physics", default="newton_mjwarp")
    p.add_argument("--motor", action="append", default=[], metavar="ROLE=NAME",
                   help="what-if: another catalog motor or preset for a role; robot.yaml is not changed")
    p.add_argument("--report", action="store_true", help="no window: print the numbers and exit")
    p.add_argument("--seconds", type=float, default=5.0, help="report mode: how long to stand")
    p.set_defaults(fn=cmd_inspect)
    p = sub.add_parser("check", help="robot package readiness for Isaac Lab")
    p.add_argument("robots", nargs="*", help="robot package names (default: all in robots/)")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("resume", help="continue a run from a checkpoint into a new run folder")
    p.add_argument("run"); p.add_argument("--checkpoint", default="latest", help="iteration number or 'latest'")
    p.add_argument("--iterations", type=int, help="how many MORE iterations (default: the parent run's budget)")
    p.add_argument("--note", default=""); p.add_argument("--detach", action="store_true", help="run in the background")
    p.set_defaults(fn=cmd_resume)
    p = sub.add_parser("runs"); p.add_argument("experiment", nargs="?"); p.set_defaults(fn=cmd_runs)
    p = sub.add_parser("play"); p.add_argument("run"); p.add_argument("--checkpoint", default="latest")
    p.add_argument("--physics"); p.add_argument("--envs", type=int, default=1); p.add_argument("--vmax", type=float)
    p.add_argument("--train-conditions", action="store_true", help="keep random-flip resets and pushes")
    p.add_argument("--terrain", default="flat"); p.add_argument("--difficulty", type=float, default=0.5)
    p.add_argument("--friction", type=float, help="every contact at this friction (default: the task's 0.3-1.0)")
    p.set_defaults(fn=cmd_play)
    p = sub.add_parser("eval"); p.add_argument("run"); p.add_argument("--checkpoint", default="latest"); p.add_argument("--physics")
    p.add_argument("--axis", choices=("forward", "lateral", "yaw"), default="forward")
    p.add_argument("--speeds", type=float, nargs="+"); p.add_argument("--envs-per-speed", type=int, default=64)
    p.add_argument("--seconds", type=float, default=10.0); p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--friction", type=float, help="every contact at this friction (default: the task's 0.3-1.0)")
    p.set_defaults(fn=cmd_eval)
    p = sub.add_parser("climb", help="up and down whole flights, one riser height per row: success, falls, time")
    p.add_argument("run"); p.add_argument("--checkpoint", default="latest"); p.add_argument("--physics")
    p.add_argument("--risers", type=float, nargs="+", help="riser heights, m (default 0.10-0.40 in 0.03 steps)")
    p.add_argument("--speed", type=float, default=0.5, help="forward command, m/s")
    p.add_argument("--envs-per", type=int, default=32, help="robots per riser height and direction")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--friction", type=float, help="every contact at this friction (default: the task's 0.3-1.0)")
    p.set_defaults(fn=cmd_climb)
    p = sub.add_parser("compare"); p.add_argument("runs", nargs="+"); p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("terrain", help="an experiment's training terrain in Newton's viewer, robots standing still")
    p.add_argument("experiment"); p.add_argument("--envs", type=int, default=64); p.add_argument("--physics")
    p.set_defaults(fn=cmd_terrain)
    p = sub.add_parser("adopt"); p.add_argument("run_dir"); p.add_argument("--experiment", required=True)
    p.add_argument("--physics", default="newton_mjwarp"); p.add_argument("--task"); p.add_argument("--commit", default=None)
    p.add_argument("--note", default=""); p.set_defaults(fn=cmd_adopt)
    p = sub.add_parser("motors"); p.add_argument("--robot"); p.set_defaults(fn=cmd_motors)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
