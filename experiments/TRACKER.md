# experiments/ — sub-tracker (experiment log)

← [Master tracker](../TRACKER.md) · One YAML file per experiment: base task, physics engine,
budget, and overrides (reward weights, command ranges, actuator limits, network size). Runs of an
experiment live in `logs/rsl_rl/<experiment>/<run_id>/` (git-ignored). The `rf` tool ties them
together.

## Workflow

Run everything from `D:\RoboForge\roboforge` in PowerShell, after `. .\scripts\env.ps1`.

| To… | Command |
|---|---|
| See experiments / runs | `uv run rf experiments` · `uv run rf runs` |
| Make a variant | `uv run rf new my_variant --from b2w_stairs`, then edit `experiments/my_variant.yaml` |
| Train (only when Sky says so) | `uv run rf train my_variant [--detach] [--note "why"]` |
| Train more after a run ends | `uv run rf resume <run> [--iterations 3000] [--checkpoint 4000] [--detach]` |
| Short smoke run first | `uv run rf train b2w_stairs --iterations 50 --envs 1024 --note "smoke"` |
| Try one change without a new file | `uv run rf train b2w_stairs --set env.rewards.upward.weight=0.0 --note "..."` |
| Train on PhysX instead | `uv run rf train b2w_stairs --physics ovphysx` |
| Watch + drive a policy (native viewer, RoboForge side panel) | `uv run rf play <run> [--envs 9] [--train-conditions]`. Keys: I/K forward/back, J/L sideways, U/O turn. With no `--terrain`, a rough/stairs run plays on its own training grid; the camera starts on robot 0 ("Camera to robot", "Follow robot" in the panel) |
| …on terrain (needs a relaunch) | `--terrain stairs\|stairs_up\|stairs_down\|rough\|slope_up\|slope_down\|boxes\|mixed --difficulty 0..1`: a 5 × 5 (or larger) grid of 8 m tiles |
| Benchmark a checkpoint (speed sweep, flat) | `uv run rf eval <run> [--axis forward\|lateral\|yaw] [--checkpoint 1000] [--physics ovphysx]` |
| …at a known friction | `--friction 0.5` on `rf play` or `rf eval`: every contact at that μ. Default: the task's random 0.3–1.0 per body |
| Side-by-side | `uv run rf compare <run> <run>` |

**Rules that keep it unconfusing:**
- An experiment file is edited freely. A **run** is frozen. Its manifest (`roboforge_run.json`)
  stores the experiment text at launch, every override, the joint/body ordering, the git commit
  and a patch of uncommitted changes.
- `rf play` and `rf eval` rebuild the environment from the run's frozen manifest, not from the
  current experiment file. Playing an old run after editing rewards is safe.
- If code that defines a run's environment changed since it trained, `rf play` and `rf eval`
  print a **code drift** warning. Unrelated edits stay silent. `terrains.py` counts for
  RoboForge tasks.
- A training in progress is unaffected by edits: its config was resolved at launch. Checkpoints
  land every `save_interval` iterations (default 100), and `rf play` can open them mid-training
  ("Refresh checkpoints" in the panel).
- Evaluations are saved inside the run: `<run>/eval/<checkpoint>_<physics>.json`.
- `rf resume <run>` continues training from a checkpoint (default: the latest) into a **new** run
  folder; the parent stays frozen. It rebuilds the environment from the parent's manifest, not the
  current experiment file, and warns on code drift. Restored: policy, value function, optimizer
  state, action noise, iteration counter (checkpoint names continue, e.g. 4999 -> 7998). Not
  restored: the terrain curriculum. Robots restart at row 3 and climb back up within the first
  stretch of iterations, so expect a dip in `Curriculum/terrain_levels` right after resuming.
  `--iterations` means *more* iterations (default: the parent's budget again).
- A resume chain behaves as one training. Every lookup follows `resumed_from`:
  `rf play`/`rf eval`/`rf resume <latest run> --checkpoint 4700`, the play panel's checkpoint
  list, and `rf runs` (which prints the chain).
  - An ancestor contributes only checkpoints up to the iteration its child resumed from. Later
    ones belong to an abandoned branch.
  - A checkpoint replays with the manifest of the run that saved it, and its evaluation is filed
    in that run's folder.
  - Folders stay separate on purpose. Training into the parent folder would overwrite the
    abandoned branch's checkpoints after a resume from an earlier one, and would mix two
    processes' manifests, code patches and configs in one folder.
- `--detach` gives the trainer a hidden console. There is no window; closing one killed a run on
  2026-12-03. Watch progress with `rf runs` or TensorBoard:
  `uv run tensorboard --logdir logssl_rl2w_stairs`.

**Where policies come from:** every checkpoint listed by `rf runs` was trained on this laptop.
"default" in an experiment name means robot_lab's task config unchanged; it does **not** mean a
pre-trained policy. robot_lab ships no checkpoints.

**Terrain in training:** Flat tasks train on a plane. Rough and stairs tasks train on a
10 × 20 grid of 8 m tiles (80 m × 160 m), with difficulty rising row by row and a curriculum that
moves each robot between rows. robot_lab's rough grid is 40% stairs; our stairs grid is 70%, with
up (pit) and down (pyramid) tiles alternating in a checkerboard.

## Experiments

| Experiment | Question it answers | Runs | Result |
|---|---|---|---|
| `b2w_flat_default` | How good is robot_lab's B2-W, unchanged, on Newton? | `unitree_b2w_flat/2026-11-12_19-47-06` (adopted, 1500 it) | Forward 0.5→4.17 m/s tracked (+4–8%), 0 falls; sideways from 0.5 m/s; **does not turn in place**; drives at ~20–25% speed on PhysX (benchmarks B4/B5) |
| `b2w_flat_default_physx` | Same, trained on PhysX: which engine learns to drive? | 2026-11-12 attempt **crashed at iteration 122** (CUDA error 999 in OVPhysX's GPU contact view, then hung until timeout); see benchmarks known issues | ⬜ needs a retry (Sky's go) |
| `b2w_flat_realrange` | Does the real envelope (4.17 m/s, 40 N·m) raise top speed? | — (the 110-it run started without OK was deleted 2026-12-03) | ⬜ waiting for Sky's go |
| `go2w_flat_default` | Go2-W baseline (second robot class) | — | ⬜ waiting for Sky's go |
| `b2w_stairs` | Can B2-W climb and descend stairs (risers 5→25 cm by curriculum) **blind**? Critic sees the height scan | Chain `20261203-183721` (0→203) → `20261203-185231` (200→9742; killed by a Windows-update reboot at 03:19 on 4 Dec) → `20261204-060208` (9700→9841, stopped by Sky to fix yaw). Latest checkpoint **9800**. Sky: behaves well, but **does not turn**: yaw 0.00 rad/s at every command. Root cause: Newton pins wheel friction at 1.0, where B2-W's 20 N·m wheels cannot skid-steer (benchmarks B4, root cause 2026-12-04). Friction fix and random treads (0.20–0.40 m per tile) in the task since 2026-12-04 | ⏸ fine-tune waits on the front-reach pose decision |
| `b2w_stairs_perceptive` | Same with the 1.6 × 1.0 m height scan in the actor: how much does seeing the steps help? | — | ⬜ waiting for Sky's go |

## Done

- 2026-12-04 Stair treads drawn per tile, 0.20–0.40 m `[CFG]` (Sky: margin either side of the
  0.254 m IRC / 0.279 m IBC minimums `[3P]`); robot_lab's 0.30 m was fixed on every tile.
  - Risers were already random per tile within their row's band (5–25 cm across rows).
  - Every step within one flight stays the same, as on a real stair.
  - Training and playback grids both. Tests 67/67: per-tile draw, same seed gives the same
    grid, the mesh follows the tread.
- 2026-12-04 Friction fix: robot_lab's 0.3–1.0 robot friction is now the contact friction on
  Newton too (ground 0.3, combine max), in the stairs and generic tasks. `--friction` on
  `rf play`/`rf eval`. Tests 64/64.
- 2026-12-04 Resume chains: checkpoints resolve across `resumed_from` (Sky's
  `rf play b2w_stairs --checkpoint 4700` failed because 4700 is in the parent folder). Tests 61/61.
- 2026-12-03 `rf resume` (continue a run from a checkpoint) and hidden-console `--detach`. Tested
  with the launch replaced (command, checkpoint path, iteration bookkeeping, manifest); a real
  resumed training has not been run yet.
- 2026-12-03 Stairs tiles alternate up/down in a checkerboard (Sky's request after seeing
  them in blocks of columns). `src/roboforge/terrain_gen.py` subclasses Isaac Lab's generator;
  the tile-type layout was printed and checked for play (5 × 5) and training (10 × 20, flat and
  rough columns kept). The stairs task builds and steps.
- 2026-12-03 Stairs.
  - `RoboForge-Velocity-Stairs-B2W-v0` and `…-Perceptive-v0` (`src/roboforge/tasks/locomotion/stairs.py`).
  - `terrains.py` now builds regular grids for training and playback; new `stairs` play preset.
  - Both tasks build and step on Newton (64 envs). Actor inputs: 57 blind, 244 with the height scan.
  - Play grids `stairs` (5 × 5) and `mixed` (5 × 6) build.
  - Height scan: no self-hits on flat ground on either engine.
  - Visual check of the terrain is Sky's.
- 2026-12-03 Fixed mis-encoded characters in this file (committed that way on 2026-11-13).
- 2026-11-13 `rf` tool:
  - experiments + frozen run manifests
  - `play` (native Newton viewer + RoboForge side panel: command sliders, checkpoint picker, readout)
  - `eval` saved per run, `compare`, `adopt`
  - Four experiment files.
