# benchmarks/ — sub-tracker (existing robots on this machine vs the real machines)

← [Master tracker](../TRACKER.md) · What can this laptop train, how well, and how does it
compare with what the real robots do?

Files in this folder:
- `reference_robots.yaml`: real-robot values (`[U]`/`[3P]`/`[OBS]`) next to what the robot_lab sim configs assume (`[CFG]`).
- `results/`: one `.json` + `.log` per run from `scripts/bench_training.py`, plus `summary.csv`.

## Protocol

| ID | What | How | Status |
|---|---|---|---|
| B0 | Smoke: each task loads and steps on each backend | `isaaclab zero_agent`, 4 envs, 100 steps | ✅ B2-W flat, both backends |
| B1 | Throughput and memory at 1024 / 2048 / 4096 / 8192 envs | `bench_training.py`, 30 iterations, `newton_mjwarp` and `ovphysx` | ✅ |
| B2 | Sustained (thermal) throughput | One ≥ 30 min run; compare first-quarter vs last-quarter steps/s | ✅ |
| B3 | Training to a usable policy | Flat B2-W and Go2-W, time-boxed; record wall time to plateau | 🟨 B2-W flat (Newton) done; Go2-W ⬜ |
| B4 | Capability vs real (`rf eval --axis forward\|lateral\|yaw`) | Command sweep up to the *real* top speed (slope/step tests later). "Real-range" variant `RoboForge-Velocity-Flat-B2W-RealRange-v0`: commands to 4.17 m/s, wheels 40 N·m `[U]` | ✅ default policy (valid re-run); real-range ⬜ |
| B5 | Cross-engine | Train on `newton_mjwarp`, play on `ovphysx`, and the reverse | ✅ NP fails to drive; PN drives and turns (2026-12-04) |

**Benchmark robots:** Unitree B2-W (our class: 85 kg `[U]`) and Go2-W (18 kg `[U]`), with
robot_lab v3.0.0 tasks unchanged.

**Already known before running anything** (from `reference_robots.yaml`): robot_lab's default
commands are ±1 m/s, but the real B2-W is rated 4.17 m/s and the Go2-W 2.5 m/s `[U]`. Its B2-W
wheel torque limit is 20 N·m `[CFG]` against 40 N·m real `[U]`. Default-config policies
therefore can't show real top-speed capability; B4 exists to measure that gap.

## Version and backend compatibility matrix

| Isaac Lab | robot_lab | Physics | B0 | B1 | B3 | Notes |
|---|---|---|---|---|---|---|
| v3.0.0 | v3.0.0 | `newton_mjwarp` | ✅ | ✅ | ✅ flat | Pinned pair (default) |
| v3.0.0 | v3.0.0 | `ovphysx` | ✅ | ✅ | ⬜ | PhysX lineage = the engine with the long sim-to-real record. Needs `roboforge/compat.py` (importer schema clash, upstream bug) |
| v3.0.0 | v3.0.0 | `isaacsim_physx` | — | — | — | Needs full Isaac Sim 6.2 (16 GB VRAM / 32 GB RAM plan `[3P]`) — AWS only |
| 3.1.0 (branch `release/3.1.0`, **not released**) | none yet | — | — | — | — | Checked 2026-12-03: no v3.1.0 tag or GitHub release (latest is v3.0.0, 2026-10-20); robot_lab has no 3.1 branch (last commit 2026-10-20). Lockfile jumps: MuJoCo/MuJoCo-Warp 3.12 → **4.1** (major), Newton 1.6.1 → **1.9.0.dev0** (pre-release), OVPhysX 0.6 → 0.8, Warp 1.17 → 1.20. Removes the deprecated actuator aliases (`effort_limit_sim`, …); robot_lab v3.0.0 and our code use none of them. Try it with `upstream.py try` once tagged **and** robot_lab supports it |
| v2.3.2 | v2.3.2 | PhysX (Isaac Sim 5.1) | — | — | — | Different Python (3.11) and API; needs full Isaac Sim — AWS only if ever needed |

Switch versions with `scripts/upstream.py try ...` (its own branch). Merge only if it beats the
pinned pair on B1/B3/B5.

## Known upstream issues that affect fidelity (v3.0.0)

| Issue | Effect | Our mitigation |
|---|---|---|
| [IsaacLab #8869](https://github.com/isaac-sim/IsaacLab/issues/8869) (open) | MJWarp combines friction with **max**: terrain μ=1.0 masks robot-friction randomization, so friction DR is silently a no-op on Newton | Randomize terrain friction, or set terrain μ to the bottom of the DR range. Fix PR #8877 not merged |
| [IsaacLab #8796](https://github.com/isaac-sim/IsaacLab/issues/8796) (closed 10-29, after v3.0.0) | Newton ray caster hits the robot's own geometry → corrupt height scans; reported on a **wheeled quadruped** | Check height scans on flat ground in B0; compare with `ovphysx` |
| IsaacLab #8634 (fixed on main 10-30, after v3.0.0) | Additive observation-noise bias accumulates across resets | Pick up via `upstream.py try` once a 3.0.x tag ships; until then, noise DR results are suspect |
| IsaacLab #8978 (open) | Startup screen raises UnicodeEncodeError when stdout is redirected on non-UTF-8 Windows locales | `bench_training.py` forces `PYTHONUTF8=1` |
| *(found by us, 2026-11-12)* | **PhysX training crash:** B2-W flat, 4096 envs, `ovphysx`, iteration 122: `CUDA error: unknown error` in `GpuRigidContactView.cpp:261`, then Warp CUDA error 999; the process hung afterwards | Unknown: Windows driver reset (TDR) on the hot GPU, or an OVPhysX bug. Retry with fewer envs, and watch temperature (needs Sky's go). `bench_training.py` should also kill on CUDA errors instead of hanging |
| *(found by us, not yet filed)* | `importers` + `ovphysx` in one env: robot_lab imports the URDF importer at load, which registers `physxSchemaFallback`; OVPhysX then fails to register `physxSchema` (`Tf.ErrorException`). Isaac Lab main has the same name-based check | `roboforge/compat.py` registers OVPhysX's schemas first, only when `ovphysx` is requested |

## Results

### B1 — throughput on the RTX 3070 Ti Laptop `[MEAS]` (2026-11-12, 30 PPO iterations each)

One iteration = num_envs × 24 steps. Steps/s is the median of the second half of the run.
VRAM is the nvidia-smi peak, including ~0.2 GB idle.

| Task (robot_lab v3.0.0) | Physics | Envs | Steps/s | VRAM GB | RAM GB | Peak °C | s / iteration |
|---|---|---|---|---|---|---|---|
| B2-W flat | newton_mjwarp | 1024 | 23 592 | 0.9 | 2.4 | 64 | 1.04 |
| B2-W flat | newton_mjwarp | 2048 | 35 149 | 1.5 | 2.4 | 67 | 1.40 |
| B2-W flat | newton_mjwarp | 4096 | **55 951** | 2.7 | 2.6 | 72 | 1.76 |
| B2-W flat | newton_mjwarp | 8192 | 73 458 | 4.9 | 2.8 | 78 | 2.68 |
| B2-W flat | ovphysx | 4096 | 55 838 | 4.4 | 5.3 | 71 | 1.76 |
| B2-W rough | newton_mjwarp | 4096 | **27 152** | 3.2 | 3.4 | 82 | 3.62 |
| B2-W rough | ovphysx | 4096 | 19 227 | 5.5 | 5.8 | 85 | 5.11 |
| Go2-W flat | newton_mjwarp | 4096 | 55 119 | 2.4 | 2.6 | 82 | 1.78 |
| Go2-W rough | newton_mjwarp | 4096 | 25 680 | 3.2 | 2.9 | 85 | 3.83 |

**What this means at robot_lab's default training budgets** (4096 envs, no throttling assumed):

| Run | Default iterations `[CFG]` | Newton | PhysX |
|---|---|---|---|
| B2-W / Go2-W flat | 5 000 | ≈ 2.4 h | ≈ 2.4 h |
| B2-W rough | 20 000 | ≈ 20 h | ≈ 28 h |
| Go2-W rough | 20 000 | ≈ 21 h | — |

**Findings:**
- **Memory is not the limit.** 8 GB fits 8 192 flat envs. The GPU's compute and **heat** are the limits: 85 °C within 3 minutes on rough terrain.
- **Newton = PhysX on flat ground; Newton is 1.4× faster on rough** (terrain mesh + ray caster), with ~40% less VRAM and half the RAM.
- **Rough-terrain training at robot_lab's default budget is an overnight-plus job here.** Whether that budget is needed is what B3 measures.

### B2 — sustained throughput `[MEAS]` (B2-W flat, Newton, 4096 envs, 1 500 iterations)

| Wall time | Median steps/s | vs 30-iteration burst | Peak °C | VRAM | RAM |
|---|---|---|---|---|---|
| 51.5 min | 49 340 | −12% (burst 55 951) | 87 | 3.1 GB | 2.6 GB |

The GPU sits at its thermal limit (86–87 °C, ~97–121 W) and loses ~12% throughput. Plan with
the **sustained** numbers: ≈ 2.0 s/iteration flat, so robot_lab's default 5 000 flat
iterations ≈ 2.8 h.

### B3 — learning curve, B2-W flat on Newton (robot_lab defaults, seed 42)

| Iteration | 0 | 50 | 200 | 400 | 600 | 1000 | 1500 |
|---|---|---|---|---|---|---|---|
| Wall time | 0 | ~2 min | ~7 min | ~14 min | ~20 min | ~34 min | 51.5 min |
| Mean episode length (of 1000) | 12 | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 |
| Linear tracking reward | 0.00 | 0.16 | 0.45 | 1.11 | 1.35 | 1.62 | 1.72 |
| Yaw tracking reward | 0.00 | 0.18 | 0.29 | 0.39 | 0.34 | 0.39 | 0.44 |

No falls after ~50 iterations. Tracking is still rising at 1 500 (not plateaued). One seed only.

### B4 — capability vs the real B2-W (policy above, 384 robots, 10 s per speed)

> ⚠ **Superseded measurement (2026-11-13).** Robots were reset in random flips and robot_lab never
> terminates on a flip, so the "0% falls" counted nothing and the speeds include self-righting
> time. Re-run with `uv run rf eval b2w_flat_default --speeds 0.5 1 1.5 2 3 4.17`, which starts
> upright with no pushes and counts tilt > 60° as a fall.

| Command (m/s) | 0.5 | 1.0 | 1.5 | 2.0 | 3.0 | 4.17 (real rated `[U]`) |
|---|---|---|---|---|---|---|
| Achieved on Newton (m/s) | 0.38 | 0.69 | 1.16 | 1.33 | 1.81 | 1.82 |
| Falls | 0% | 0% | 0% | 0% | 0% | 0% |

- The sim policy undershoots by 25–30% even inside its ±1 m/s training range, and **tops out at
  ~1.8 m/s**, against the real machine's rated **4.17 m/s**.
- Expected causes, in order:
  1. Trained on ±1 m/s commands only `[CFG]`.
  2. Wheel torque at half the real value (20 vs 40 N·m).
  3. Training not converged (1 500 of the default 5 000 iterations).
- The real-range variant isolates causes 1 and 2.

### B4 (re-run, valid) — `rf eval`, upright start, no pushes, falls = tilt > 60°, 64 robots × 10 s per value

Run by Sky, 2026-11-13. Policy: B2-W flat, robot_lab defaults, Newton, 1 500 iterations.

| Forward cmd (m/s) | 0.5 | 1.0 | 1.5 | 2.0 | 3.0 | 4.17 (real rated `[U]`) |
|---|---|---|---|---|---|---|
| Achieved (m/s) | 0.54 | 1.08 | 1.61 | 2.08 | 3.04 | 4.35 |
| RMSE (m/s) | 0.05 | 0.09 | 0.12 | 0.12 | 0.08 | 0.26 |
| Falls | 0% | 0% | 0% | 0% | 0% | 0% |

| Lateral cmd (m/s) | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|
| Achieved | 0.07 | 0.37 | 0.73 | 0.97 |

| Yaw cmd (rad/s), turn in place | 0.25 | 0.5 | 1.0 | 1.5 |
|---|---|---|---|---|
| Achieved | 0.01 | 0.01 | 0.01 | 0.01 |
| …with wheel limit raised to the real 40 N·m (eval only) | 0.01 | 0.01 | 0.01 | 0.01 |

**Corrections:**
- The first B4 ("tops out at 1.8 m/s") was an artifact. The robots started in random flips,
  the speed window included self-righting time, and the fall count could never trigger.
- **In sim, this policy tracks forward speed to the real rated 4.17 m/s** (+4–8% overshoot), even
  though it trained only on ±1 m/s. The wheels are velocity-controlled, so a larger command maps
  almost linearly to wheel speed.
- **This is optimistic about the real robot.** The sim wheel is an ideal velocity drive capped at
  50 rad/s, with no motor torque-speed droop, rolling resistance or drag. It reaches 4.35 m/s
  using wheels at half the real torque (20 vs 40 N·m).

**Turning in place is not learned at all.**
- The policy sees the yaw command ([0, 0, 1] in its observation).
- But it keeps its wheel torques ≤ 4 N·m, far from any limit, and the wheels barely move.
- Claude first guessed the 20 N·m wheel cap (μ·N·r ≈ 22.7 N·m `[EST]`). **Refuted:** raising the
  limit to 40 N·m changes nothing.
- Likely causes, untested:
  1. Training stopped at 1 500 of robot_lab's 5 000 iterations, and yaw reward was still rising.
  2. robot_lab trains yaw only through a heading P-controller (gain 0.5), so commanded yaw rates
     are mostly small.
- Fixing it needs training (Sky's call): resume to 5 000 iterations, or train with direct yaw
  commands and/or a higher yaw-tracking weight.

**Update 2026-12-04 (`b2w_stairs`, 9 800 iterations): cause 1 is refuted.** Yaw is still
0.00 rad/s at every command, from 0.25 to 1.5 (`rf eval --axis yaw`, checkpoint 9800 `[MEAS]`).
- **The command reaches the policy:** `[0, 0, 0.8]` in its observation, written the way
  `rf play` writes it. Our code is not the cause.
- **The policy never learned yaw in training.** Yaw error stayed at 0.65–0.70 rad/s from
  iteration 200 to 9742 `[MEAS]`.
  - A policy that never turns would score 0.68 rad/s and about 29% of the yaw reward `[EST]`
    (heading P-gain 0.5, ±1 rad/s cap). Measured: 25%.
  - Exploration has not collapsed: action std is 1.1–1.6 on the legs and 2.2 on the wheels.
- **Open-loop skid-steer, ~~legs held at the default pose~~ legs at zero action** (retracted
  wording, see the root cause below: the robot squatted, 17.6° tilt) (`scripts/yaw_probe.py`,
  flat ground, 3 s, `[MEAS]`): right wheels forward and left wheels back turns the robot at
  ≤ 0.2 rad/s.
  - This holds on both engines, with polygon or cylinder wheels, wheel damping 1–20, and
    friction 0.3–1.0. At μ 0.3 some turns go the wrong way.
  - In most turn tests one side's wheels carry about 0.1 N·m, as if unloaded. *(Explained below:
    a turn rocks the stance onto one diagonal and the unloaded wheels spin free.)*
  - Cylinder wheels (r 0.114 m, w 0.050 m `[URDF]` mesh extents) do fix straight-line slip on
    newton_mjwarp: 2.5 m/s at a 30 rad/s target, against 0.34 m/s with the convex hull.
- **Reading:** in this sim B2-W cannot turn on its wheels alone, so turning would need the
  legs, and PPO has not found that.
  - Newton combines friction by max, so robot_lab's 0.3–1.0 wheel-friction randomisation is
    pinned at the ground's 1.0. ~~Lower μ alone did not unlock turning.~~ Retracted: measured
    in the squat. With the legs held, it does (below).

**Root cause, 2026-12-04 (no training): on Newton, B2-W never gets the friction robot_lab
trains it with, and at μ 1.0 its wheels are too weak to skid-steer.**
- **An in-place turn is torque-limited.** Coulomb estimate per wheel:
  τ = μ·N·r·L/√(L²+T²) = 1.0 × 202 N × 0.114 m × 0.65/0.78 ≈ **19 N·m** `[EST]`.
  - Inputs: N from 82.4 kg `[URDF]`; r 0.114 m `[URDF]`; wheel-centre wheelbase L 0.65 m and
    track T 0.43 m in the held stance `[MEAS]`.
  - robot_lab's wheel drive gives 1.0 N·m per rad/s of speed error, capped at 20 N·m `[CFG]`.
    So a turn at μ 1.0 needs ≥ 19 rad/s of speed error on every wheel, which is the cap.
- **Newton pins μ at 1.0.** It takes the larger of the two shapes' friction
  (`newton/_src/solvers/mujoco/kernels.py`, `contact_params`: `wp.max`), and the ground is 1.0.
  - robot_lab samples the robot's μ from 0.3–1.0 and sets the ground to 1.0 with *multiply*:
    on PhysX that is μ 0.3–1.0 (needs ≈ 6–19 N·m `[EST]`), so many envs can turn with ordinary
    actions. On Newton every env is at 1.0.
  - Isaac Lab's Newton event samples one μ per shape from `static_friction_range`; the dynamic
    range is ignored.
- **Measured, legs held** (probe-only leg gains kp 1000, kd 40: leg error 0.04 rad, tilt
  ≤ 0.5°, no body touching the ground; newton_mjwarp, robot_lab wheel gains, yaw rad/s `[MEAS]`):

  | Wheels R / L | μ 1.0 (training) | μ 0.5 | robot 0.5, ground 1.0 |
  |---|---|---|---|
  | ±5 rad/s | 0.007 (stalled at 5 N·m) | 0.007 (needs ≈ 10 N·m) | 0.007 |
  | ±15 rad/s | 0.24 | **0.96** | 0.23 |
  | ±30 rad/s | 0.55 | **1.81** | 0.58 |

  - The last column matches μ 1.0: the robot's own friction has no effect on Newton.
  - At μ 1.0, wheel damping 5 gives 0.44–0.81 rad/s and damping 5 with a 40 N·m cap gives up
    to 1.28, which is torque again. At ±30 rad/s these runs tip over: the stiff probe legs
    make a rigid table that rocks onto one diagonal (one wheel's load falls to 7–30 N). The
    0.1 N·m wheels above are this effect.
- **The rewards are not the cause.** `stand_still`, `joint_pos_penalty` and
  `feet_contact_without_cmd` gate on the norm of the whole command, yaw included, so a pure-yaw
  command counts as moving. `joint_pos_penalty` (−1.0) does keep the legs near the default pose
  always, so turning has to come from the wheels.
- **robot_lab:** its own Newton backend ([PR #121](https://github.com/fan-ziqi/robot_lab/pull/121),
  merged 2026-10-20) lists "B2W in-place yaw tracking is weak" as a known limitation, with
  no cause given. On PhysX, robot_lab's default, B2-W policies do turn: rl_sar deploys one with
  yaw on the stick. So this is a Newton problem, not one in robot_lab's normal setup.
- **Fix applied 2026-12-04 (Sky's go), engine-independent:** the ground gets the bottom of
  the robot's ranges (0.3 `[CFG]`) with combine mode *max* (`terrains.robot_lab_friction`, in
  the stairs and generic tasks).
  - Newton: max(robot, 0.3) = robot. PhysX uses the higher-ranked mode of a pair (max), so
    the same. The sim default material stays robot_lab's 1.0, multiply.
  - Newton model after the fix, 16 envs `[MEAS]`: ground 0.3; robot shapes 0.30–1.00, mean
    0.67. 39% of contacts are below 0.6.
  - Turning with robot μ pinned and the task's ground (legs held, yaw rad/s `[MEAS]`):

    | Robot μ | newton R/L ±15 | newton ±30 | ovphysx ±15 | ovphysx ±30 |
    |---|---|---|---|---|
    | 0.5 | 0.95 | 2.04 | 0.59 | 1.09 |
    | 1.0 | 0.24 | 0.72 | 0.04 | 0.58 |

    Newton matches the pure-μ runs above. On ovphysx, μ 1.0 stalls at ±15: multiply, min or
    average would have given 0.3–0.65 and turned freely, so max is what PhysX applied.
  - Checkpoint 9800 at μ 0.5 everywhere still turns at 0.00 rad/s at every command `[MEAS]`
    (`rf eval --axis yaw --friction 0.5`): the physics now allows it, the policy never learned
    it. Next (Sky 2026-12-04): a fresh `b2w_stairs` run with the front-reach stance instead of a
    fine-tune. The old run is now `b2w_stairs_mu1` (final 9700; 9800 deleted).
  - Prediction, not yet shown: yaw error drops below 0.68 rad/s, the level of a policy that
    never turns.
  - `rf play`/`rf eval --friction μ` pin every contact at μ. Without it, playback gets the
    task's random 0.3–1.0 per body.
- **Side finding:** on ovphysx the convex-hull wheel stalls even in a straight line at
  5 N·m (0.0 rad/s), where newton_mjwarp rolls at 3.6 rad/s.

**Revised 2026-12-04, after a PhysX training run: friction pinning is not what stops Newton.
Newton-trained policies never find the turn; Newton physics can do it.**
- robot_lab's B2-W flat task, unchanged, trained on PhysX (`b2w_flat_default_physx/20261204-095014`,
  2000 iterations, seed 42). Its config differs from the Newton run `unitree_b2w_flat/2026-11-12_19-47-06`
  only in the physics block `[CFG]`. So on PhysX the robot's μ is 0.3–1.0; Newton pins it at 1.0.

  | Iteration | 500 | 1000 | 1500 | 1999 |
  |---|---|---|---|---|
  | Yaw error, Newton (rad/s) | 0.683 | 0.693 | 0.674 | — |
  | Yaw error, PhysX | 0.599 | 0.503 | 0.254 | 0.221 |
  | xy error, Newton / PhysX (m/s) | 0.535 / 0.710 | 0.446 / 0.613 | 0.414 / 0.295 | — / 0.249 |
  | Action std, Newton / PhysX | 1.45 / 2.78 | 1.37 / 2.57 | 1.31 / 1.20 | — / 1.02 |

  All `[MEAS]`, 20-iteration means. A policy that never turns scores 0.68.
- **The PhysX policy turns on Newton too** (`scripts/turn_probe.py`, checkpoint 1999, 32 robots per
  command, 5 s window after 3 s, yaw rad/s `[MEAS]`):

  | Engine, μ | cmd 0.5 | cmd 1.0 | 1 m/s + 0.5 rad/s |
  |---|---|---|---|
  | PhysX, task 0.3–1.0 | 0.200 | 0.533 | 0.273 |
  | PhysX, 1.0 | 0.158 | 0.397 | 0.227 |
  | PhysX, 0.5 | 0.250 | 0.716 | 0.287 |
  | Newton, 1.0 (task) | 0.187 | 0.333 | 0.170 |
  | Newton, 0.5 | 0.189 | 0.277 | 0.182 |

  The Newton flat policy at the same commands: 0.008 / 0.018 / 0.021. Its wheel targets and leg
  offsets at a 1.0 command match standing still: it ignores the yaw command.
- **How it turns** (PhysX, task friction, cmd 1.0 → 0.53 rad/s):
  - Skid-steer: left wheels back (targets −14 / −17 rad/s), right forward (+10 / +7); 6–10 N·m per
    wheel, under the 20 N·m cap. Wheels slide sideways at 0.16–0.24 m/s.
  - Hips twist the footprint: front −0.25 / −0.52 rad, rear +0.28 / +0.51 rad, so both front wheels
    move right and both rear wheels left.
  - Wheels in contact 74–90% of the time (100% standing); base 9 cm lower (0.619 → 0.533 m).
- **Corrections:**
  - The root cause above is overstated. Friction pinning does stop a legs-held, wheels-only turn at
    μ 1.0, but a policy that uses its legs turns on Newton at μ 1.0 (0.33 rad/s), and μ 0.5 does not
    improve that (0.28).
  - My prediction that the friction fix gets yaw error below 0.68 was wrong: the fresh reach run on
    Newton stayed at 0.684–0.697 to iteration 1890.
- **What differs is training.** PhysX's exploration noise rose to 2.6–2.8 (wheels 3.7, ≈ ±18 rad/s
  targets) while yaw error fell below 0.68 (from ~iteration 300); Newton's stayed at 1.3–1.5 (wheels
  ~2.0). Why PPO widens the noise on PhysX is not established. Unconfirmed lead: PhysX's convex-hull
  wheels bounce (in contact 77–92% even at 1 m/s straight, against 95–96% on Newton), so wheel noise
  costs less tracking reward early in training.
- **Sky's visual check (2026-12-04, `[OBS]`):** the PhysX policy follows yaw commands on both
  engines, but on Newton it behaves very differently. Turning feels heavily resisted, as if friction
  were too high, and it answers keyboard commands with large movements in the opposite direction. On
  PhysX it is stable. **Parked for a deeper study (Sky); nothing measured so far explains it.** The
  stairs policy trains on PhysX meanwhile (`b2w_stairs_physx`).
- **Yaw solved on PhysX (Sky 2026-12-04, `[OBS]`):** the 10 000-iteration PhysX stairs policy
  (`b2w_stairs_physx/20261204-114306_baseline-backs-off-risers`) "yaws perfectly". Training on
  PhysX is the fix. The Newton behaviour stays parked.

**Lateral motion works from 0.5 m/s.** robot_lab zeroes commands below 0.2 m/s in training, so
small commands go nearly untracked.

### B5 — cross-engine (same checkpoint played on PhysX)

**Re-run, valid (2026-11-13, upright start, no pushes):** PhysX forward speed is 0.08 / 0.21 /
0.43 / 0.64 / 1.03 m/s at commands 0.5 / 1 / 2 / 3 / 4.17. That is **~20–25% of commanded**,
with 7.8% / 1.6% falls at 0.5 / 1.0 m/s. The gap is real, not a reset artifact.

New lead: the B2-W URDF's **wheel collision is a mesh** (`FL_foot.dae`), not a cylinder, so each
engine builds its own approximation of the wheel. G2.3 should test this first.
Detail found 2026-11-16: Isaac Lab's URDF converter turns mesh collisions into a **convex hull**
by default (`UrdfConverterCfg.collision_type = "Convex Hull"`), so the simulated wheel is a
polygon, not a circle. Our own robots override wheel collision with a cylinder (P1.3).

*Earlier B5 table (random-flip resets), kept for the record:*

| Command (m/s) | 0.5 | 1.0 | 2.0 | 4.17 |
|---|---|---|---|---|
| Newton (trained here) | 0.38 | 0.69 | 1.33 | 1.82 |
| PhysX, default ordering | 0.06 | 0.06 | 0.12 | 0.24 |
| PhysX, `mjwarp` joint/body ordering | 0.04 | 0.05 | 0.14 | 0.27 |
| PhysX, ordering + robot friction pinned to 1.0 | 0.06 | 0.07 | 0.19 | 0.27 |

Result files, in table order: `20261112-203941` (Newton), `-204106`, `-204326`, `-204654`.
Later eval files also record their full argv.

- **The Newton-trained policy does not transfer to PhysX.** It stays upright (0 falls) but barely
  drives.
- **Ruled out:** joint/body ordering. Both engines report identical joint and body lists with the
  override.
- **Not sufficient alone:** the friction max-vs-multiply difference (Isaac Lab #8869; robot_lab
  randomizes robot μ 0.3–1.0, which Newton masks to 1.0).
- **Wheels spin at similar speeds and torques on both engines**, so the remaining suspects are
  wheel–ground contact (cylinder vs convex representation, contact softness) and drive semantics.
- Gate G2.3 (constant-torque wheel test, both engines) is the controlled experiment that isolates
  this. Until it passes, **no wheeled policy is trusted on either engine alone**.
- **PN (2026-12-04):** the PhysX-trained flat policy (`b2w_flat_default_physx`, 1999) drives on
  Newton: 1.27 m/s at a 1.0 m/s command (1.14 on PhysX), and turns 0.33 rad/s at a 1.0 rad/s command
  (0.53 on PhysX) `[MEAS]` (`scripts/turn_probe.py`). Transfer works PhysX → Newton, not Newton →
  PhysX. Only PhysX has learned to turn (B4). On Newton its turning is resisted and it pushes back
  against commands (Sky `[OBS]`, B4).

## Done

- 2026-11-12 B2 (sustained −12%), B3 (B2-W flat learning curve), B4 (tops out at 1.8 vs 4.17 m/s real), B5 NP (does not transfer; ordering ruled out).
- 2026-11-12 B0 (both backends) and B1 (9 configurations) on the pinned pair.
- 2026-11-12 Protocol, reference data and harness (`scripts/bench_training.py`) written.
