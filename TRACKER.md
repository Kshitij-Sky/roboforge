# RoboForge — master tracker

The **only** status document in this repo. It is the at-a-glance view; details live in the
linked sub-trackers. **Update protocol:** when you finish a task, tick it in its sub-tracker,
update its row in the status board here and add a line to the Done log. All three go in the
same commit.

**Last updated:** 2026-12-03

---

## Snapshot

**Where we are:** the training stack and experiment tools run on the laptop; the robot
description pipeline (P1) has started.
- Isaac Lab 3.0.0 + robot_lab 3.0.0 are pinned as submodules; both physics engines train
  Windows-native.
- Benchmarks (our own 52-min, 1 500-iteration B2-W run; robot_lab ships no checkpoints):
  - Flat ground trains at 49k steps/s sustained, rough at ~26k (4096 envs, ≤ 3.2 GB VRAM).
    Heat is the limit (87 °C, −12%).
  - Forward speed tracks to the real rated 4.17 m/s in sim. *Correction: the earlier "tops out
    at 1.8 m/s" was a reset artifact, retracted 2026-11-13.* Turning in place is never learned on Newton.
  - On PhysX the same policy drives at ~20–25% of the command. Lead: the wheel collision is a
    mesh that the converter turns into a convex hull (G2.3).
- PhysX trains (2 000-iteration B2-W flat run, 2026-12-04) and learns to turn in place; with the same
  config Newton never does (B4). Stairs move to PhysX (`b2w_stairs_physx`).
- **Yaw is solved by training on PhysX** (Sky 2026-12-04: the stairs policy "yaws perfectly").
- The PhysX stairs run (10 000) drives but backs off when a riser stops a wheel (Sky). robot_lab's B2-W
  rewards pay nothing for lifting a leg. The stair-stepping run (10 000) came out worse: legs keep
  rising and falling, and it slips (Sky). Too many changes at once since `b2w_stairs_mu1`, so next was
  robot_lab's task on a stairs-only grid (risers 0.10–0.40 m); it still backs off (Sky). The diagonal
  stair-climb rewards (`b2w_stairs_climb_physx`) took the curriculum level from 0.27 to ~6.5 by
  iteration 2000 `[MEAS]` and climb with the diagonal alternation (Sky). Stopped at 15309: very low
  pose; climbing loads the rear thigh at 54–60% of peak RMS and uses 3.1–3.5 kW of leg power
  `[MEAS, torque_probe]`. In playback it climbs risers 0.3–0.7 of the range but will not descend
  (turns round to climb), rolls down a slope with no command, crouches on any command and yaws on a
  tilted, splayed wheel (Sky). The movement fine-tune (`b2w_move_physx`, 3000 iterations on half
  flat, half rough) fixed that: diagonal-stepping yaw, wheel yaw gone, pose holds (Sky); wheel-yaw
  penalties −82%, yaw tracking 0.61 → 0.90 of 1.5, plateau from ~17300 `[MEAS]`. It lost climbing
  (barely difficulty 0.3), the right side-step is weaker than the left and the rear legs sometimes
  stay splayed after a turn (Sky). Sky picked `model_17300` (stepping yaw, even side-steps, still
  ~difficulty 0.3 stairs). It turns at 6 rad/s when a 1 rad/s yaw command is held, because training
  only ever used heading control `[MEAS, gait_probe]`. The all-terrain fine-tune
  (`b2w_allterrain_physx`) was stopped at 20,100: its held yaw rates made it forget the yaw (Sky,
  19.9k playback). Its run folder is in the Recycle Bin (Sky). The v1 task
  (Move run's yaw, climb and descent pay capped at the commanded speed) trained from scratch
  overnight (`b2w_allterrain_scratch_physx/20261206-192723`) and was stopped by Sky at ~6,200. It was stuck from 1000: the robots
  right themselves only to just under the hard upright gate on the movement penalties (−g_z 0.70) and stay
  tilted ~50° `[MEAS, probe]`. v2 takes the gate off the penalties
  (Sky: pays and latches keep it) and trains from scratch as `b2w_allterrain_scratch_physx_v2`:
  it stood upright, drove and turned, and was stopped at 5500 by Sky. Playback (Sky): no stair climbing;
  5500 drags a rear leg turning, 4000 yaws better. My "stairs broke out" read was wrong: under one riser
  climbed per episode `[MEAS]`; the curriculum row is not climbing. Folder in the Recycle Bin (Sky).
  Split into two tasks, ready to train: flat + rough (`b2w_flatrough_physx`: 10 x 10 grid, 1 tile in 5
  flat and scattered, the rough field's top rising 0.04 -> 0.24 m by row, bump spacing per tile) and stairs only (`b2w_stairsonly_physx`: tall stairs, one
  riser per staircase, v2's climb settings). Both trained 10 000 iterations (2026-12-08). Sky: a success for what
  they were taught, the terrains too extreme (risers to 0.40 m `[MEAS]`). B2-W experiments closed (D-015); next
  is v1.
- P1: motor catalog (P1.1), robot packages + `rf check` (P1.2) and `rf build` + generic tasks (P1.3)
  done. `rf inspect` (P1.4) built; waiting on Sky's visual check.
- Stairs tasks ready to train (blind and height-scan actor) on a 10 × 20 tile grid, 70% stairs.
- Isaac Lab 3.1 is not released yet (branch only); we stay on 3.0.0 until it is tagged and
  robot_lab supports it.

**Next actions**

| # | Who | Action | Sub-tracker |
|---|---|---|---|
| 1 | Sky | Visually check the new `rf play` viewer and `rf eval` (commands in [experiments](experiments/TRACKER.md#workflow)); give feedback | [experiments](experiments/TRACKER.md) |
| 2 | Sky | Say which training runs to start, if any: `b2w_flat_realrange` (B4), `go2w_flat_default` | [experiments](experiments/TRACKER.md#experiments) |
| 3 | Sky | Add what you have seen real B2-W / Go2-W do to `benchmarks/reference_robots.yaml` → `observed_by_sky` (`[OBS]`) | [benchmarks](benchmarks/TRACKER.md) |
| 4 | Claude | G2.3: constant-torque wheel roll test on both engines (no training needed) | [tools](tools/TRACKER.md) |
| 5 | Sky | Request an AWS G-instance quota (rough-terrain budgets are ~20 h locally) | [scripts](scripts/TRACKER.md#aws) |
| 6 | — | (closed 2026-12-03: RS04 uses its datasheet torque-speed corner) | [robots](robots/TRACKER.md#motor-catalog--robotsmotorsyaml) |
| 7 | Sky | **Visually check `rf inspect`** (P1.4 gate): `uv run rf inspect v1_wheeled_quad`, then `uv run rf inspect unitree_b2w`; try the motor picker's Respawn. Headless numbers: add `--report` | [robots](robots/TRACKER.md#p1-plan--robot-package--isaac-lab-adopted-2026-11-16-master-d-014) |
| 8 | — | (closed 2026-12-08: B2-W split tasks finished; Sky: both a success, the terrains too extreme; B2-W experiments closed, D-015; flatrough kept for rubble; stair risers now 0.15–0.25 m) | [experiments](experiments/TRACKER.md#experiments) |
| 9 | — | **Parked (Sky 2026-12-04): Newton yaw behaviour.** The PhysX policy on Newton turns against heavy resistance and answers keyboard commands with large opposite motions; on PhysX it is stable. Study in depth later | [benchmarks](benchmarks/TRACKER.md) | [experiments](experiments/TRACKER.md#experiments) |
| 10 | Sky | **v1 first task ready (2026-12-08):** hip and thigh now 180 N·m (RS04 × 1.5, Sky); six basic movements on a plane, `v1_moves_physx` + `b2w_moves_physx` as its reference (same task, same settings); live per-motor torque in `rf play`. `v1_moves_physx` trained to 6000 (Sky's go) and plateaued: every move tracked at 0.95–0.99 of command, unwanted yaw ~9°/s left, no resume; Sky's playback: "a perfect policy"; torque readout recorded (all rms under continuous, FR abduction hottest at 52%). **`v1_stairsonly_physx` finished 10 000 on 2026-12-09 16:36 (run `20261208-233954`, 16.9 h). Sky's playback: climbs, but in a low, splayed crawl once moving and does not stop at zero command (probe: body 0.16 m lower and hips 0.6 rad out when moving; 0.3 m/s drift at zero command); fix proposed as `v1_stairs_pose_physx` (six moves, body height, hip splay, stand-still motion), blind actor kept (Sky); from scratch it held the posture but never found climbing, stopped at 2000 on Sky's instruction; warm start from v1_stairsonly model_1900 at full posture weights gave up climbing by 2400 (stopped); `v1_stairs_pose_ramp_physx` (same start, height and hip-splay weights ramped in) climbed and held the height but, at 4900 (stopped at 4971 by a Windows update), splays the legs on the higher steps of a flight, yaws by skid-steer and creeps after a stop on a flight (Sky's playback, leg probe); `v1_allterrain_physx` (from its model_4900: all-terrain grid, b2w_move's stepping-yaw and hold terms, hips priced, pitch free on stairs) ran to 7011, when a power cut stopped it. Sky's playback of model_7000: climbs with no splay and keeps its height, but has no yaw, and at zero command tilted on a staircase it goes down the flight. Stop probe: it holds on 26.6° flights and goes to the bottom on 33.7° / 39.8° ones. `v1_hold_physx` (from model_7000: a penalty on motion at zero command, released past a steady 40° tilt) stopped at 9067 after an action-noise runaway; **model_7800 picked**: holds on 33.7 / 39.8° up flights (0.30 / 0.35 m, was 1.2 / 2.1 m back down), down-flight slide halved, no descent falls; the flat creep is barely reduced (0.107 m/s). The noise runaway also started in model_7000's run; fix it before the next term (Sky's call). v1_stairsonly:** b2w_stairsonly_physx's 23 reward terms and grid on v1, risers 0.15–0.25 m, the front-pitched stair stance as the default pose (front wheels lead the body by 0.100 m, was 0.045 m). Rows plateaued at ~6 (0.21–0.22 m risers) from 2000; climbing peaked at 8000; checkpoints to weigh 8000 / 9999 / 6000. `b2w_moves_physx` optional, on Sky's go. Robot profile (S1) done. Later: S3–S4 for the movement terms; v1's rough top | [robots](robots/TRACKER.md#v1-training-readiness-2026-12-08) |

## Status board

⬜ not started · 🟨 in progress · ✅ done (all gates pass) · ⛔ blocked

| Phase | What | Status | Gates | Sub-tracker |
|---|---|---|---|---|
| P0 | Toolchain + machine qualification (local vs AWS) | 🟨 | G0.1 ✅ · G0.2 🟨 (time) · G0.3 ✅ · G0.4–G0.5 ⬜ | [scripts/](scripts/TRACKER.md) |
| E | Experiment workflow: `rf` train / runs / play (native viewer) / eval / compare; stairs tasks | 🟨 implemented; stairs terrain awaiting Sky's visual check | — | [experiments/](experiments/TRACKER.md) |
| B | Benchmarks: existing robots on this machine vs the real machines | 🟨 | B0 ✅ · B1 ✅ · B2 ✅ · B3 🟨 · B4 🟨 · B5 🟨 | [benchmarks/](benchmarks/TRACKER.md) |
| P1 | Robot package → Isaac Lab: parametric ✅ · motor catalog ✅ · package + `rf check` ✅ · `rf build` ✅ · `rf inspect` 🟨 · sensors ⬜ · SolidWorks ⬜ | 🟨 | G1.1 ✅ · P1.1 ✅ · P1.2 ✅ · P1.3 ✅ · P1.4 🟨 (Sky's check) · G1.2 ⬜ · G1.3 🟨 | [robots/](robots/TRACKER.md), [tools/](tools/TRACKER.md) |
| P2 | Model validation: conversion round-trip, RL-grade vs MBD-grade, PhysX equivalence | ⬜ | G2.1–G2.3 | [tools/](tools/TRACKER.md) |
| P3 | Actuator + sensor models (incl. thermal) | ⬜ | G3.1–G3.3 | [src/roboforge/](src/roboforge/TRACKER.md) |
| P4 | Blind wheeled-legged locomotion (B2-W reference → v1) | ⬜ | G4.1–G4.2 | [src/roboforge/](src/roboforge/TRACKER.md) |
| P5 | Cross-engine evaluation harness | 🟨 `rf eval` speed sweep, `rf climb` stair flights | G5 | [src/roboforge/](src/roboforge/TRACKER.md) |
| P6 | Depth perception (height-scan teacher → depth student) | ⬜ | G6 | [src/roboforge/](src/roboforge/TRACKER.md) |
| P7 | Deploy runtime + sim-in-the-loop | ⬜ | G7.1–G7.3 | [deploy/](deploy/TRACKER.md) |
| P8 | Real-to-sim loop (MCAP logs, sysid, refit) | ⬜ | — | [tools/](tools/TRACKER.md) |
| P9 | Humanoid generality check | ⬜ | — | [src/roboforge/](src/roboforge/TRACKER.md) |

## Needs from Sky

| # | Question | Blocks | Default until answered |
|---|---|---|---|
| N4 | SolidWorks version (2021 / 2024 / 2025 / 3DEXPERIENCE)? | P1 SolidWorks path | Try the official exporter first |
| N5 | Depth camera model, mount position and tilt? | P6 | RealSense D435i-class, front, pitched down |
| N6 | Onboard computer and OS (Jetson Orin? x86? ROS 2?) | P7 | Generic Linux + onnxruntime |
| N8 | AWS region and monthly cap | Cloud runs | ap-south-1 if G-instances are available there |
| N9 | What you've observed real B2-W / Go2-W do (speed, slopes, steps, payload) | B4 comparison | Unitree spec sheet `[U]` only |

Closed: N1/N2 (fresh public repo `Kshitij-Sky/roboforge`), N3 (long paths enabled, uv installed), N7 (MIT PD legs, velocity-loop wheels, confirmed 2026-12-03).

## Building blocks — what we reuse vs build

| Gap the pipeline needs | Covered by | Coverage | Our work |
|---|---|---|---|
| RL framework, multi-engine (MuJoCo-Warp ↔ PhysX), RSL-RL, distillation, ray caster, depth cameras, ONNX/LEAPP export | **Isaac Lab 3.0.0** (submodule) | ✅ | Configure |
| Isaac Lab 3.0 external-project template; wheeled-legged velocity tasks (B2-W, Go2-W, M20, Tita…) and MDP terms; humanoid tasks | **robot_lab v3.0.0** (submodule) | ✅ | Subclass for v1 |
| Robot-side runtime, MuJoCo/Gazebo sim-to-sim, real Unitree deploys (libtorch/onnxruntime) | **rl_sar** | 🟨 Linux/ROS, no latency or golden obs tests | Evaluate in P7 |
| Fair cross-robot benchmarking, multi-seed analysis | **quadrrl** (Isaac Lab 2.3.2) | 🟨 needs port to 3.0 | Port the idea in P5 |
| Robot contract, parametric model, provenance enforcement | ours | ✅ M0 done | — |
| Training/hardware benchmark, capability-vs-real eval, experiment/run management, native-viewer playback | ours (`bench_training.py`, `rf`) | ✅ first version | Extend in B4/B5 |
| Motor catalog → Isaac Lab actuator cfgs (incl. robot_lab presets) | ours (`robots/motors.yaml`, `model/actuation.py`) | ✅ | — |
| SolidWorks/parametric URDF + sidecar → `ArticulationCfg`, generic task, MJCF for MuJoCo tools | Isaac Lab URDF→USD converter | 🟨 | P1.2–P1.6 |
| Converted-model inspector (motors, readiness, sensors) | Newton GL viewer (collision/CoM/inertia/joint toggles) | ✅ toggles reused | `rf inspect` (P1.4) |
| Actuator thermal model, randomized delay, driver PD at real rate | Isaac Lab DCMotor (clamp only) | 🟨 | P3 |
| IMU / encoder / depth noise models | Isaac Lab additive noise only | 🟨 | P3/P6 |
| Golden obs-parity tests, sim-in-the-loop at MBD-grade dt | — | ❌ | P7 |
| Log format + real-to-sim refit loop | `mujoco.sysid` (fitting only) | 🟨 | P8 |

## Pinned versions

| Component | Version | How pinned |
|---|---|---|
| Isaac Lab | v3.0.0 (`e3f7d9ff1`) | submodule `third_party/IsaacLab` |
| robot_lab | v3.0.0 (`26acb22`) | submodule `third_party/robot_lab` |
| Python | 3.12.16 (uv-managed) | `pyproject.toml` |
| Newton | 1.6.1 | `uv.lock` |
| MuJoCo / MuJoCo-Warp | 3.12.0 / 3.12.0 | `uv.lock` |
| Warp | 1.17.0 | `uv.lock` |
| OVPhysX | 0.6.4 | `uv.lock` |
| PyTorch | 2.11.0+cu130 | `uv.lock` |
| RSL-RL | 5.5.1 | `uv.lock` |

Change upstreams only with `scripts/upstream.py try …`. It works on its own branch and the
change is merged only if it wins on the benchmark protocol.

## Decisions

Dated, newest first. A decided entry is never edited; it is superseded by a new one.

- **D-015 (2026-12-08)** B2-W experiments closed (Sky). Both split tasks were a success for what they
  were taught; the terrains were too extreme. `b2w_flatrough_physx` stays as it is, as the rubble and
  very-rough-ground navigation policy. Stair risers are 0.15–0.25 m by row (`terrains.STAIR_RISER_M`;
  Sky: real stairs average ~0.17 m and stay under ~0.20 m; code maxima found reach 0.22–0.23 m `[3P]`);
  `rf climb` keeps 0.10–0.40 m (`GAUGE_RISER_M`). Next: our own quadruped, v1, through a robot-generic
  task layer (robots: v1 training readiness).
- **D-014 (2026-11-16)** *Supersedes D-002's "canonical MJCF".* Isaac Lab always simulates
  USD, which it converts from a URDF at launch. robot_lab trains every robot from URDF, with
  actuators in Python `ArticulationCfg`s; no Isaac Lab or robot_lab task uses `MjcfFileCfg`.
  So training uses the URDF path, and MJCF becomes an output for MuJoCo tools (viewer, MBD,
  sim-to-sim). D-002 was wrong for training.
  - **Mass properties** come from SolidWorks (or the parametric spec before CAD).
  - **The sidecar `robot.yaml`** owns actuators, collision overrides, contact and sensors.
  - **Experiments** own sensor on/off and rewards.
  - **Motors** come from one shared catalog, `robots/motors.yaml`: physical motors from
    which limits are derived, plus robot_lab presets tagged `[CFG]`.
  - **Viewer:** `rf inspect` on the converted model in the Newton GL viewer. URDF-Forge is
    used for geometry and mate edits only.
  - Plan and gates: [robots/](robots/TRACKER.md#p1-plan--robot-package--isaac-lab-adopted-2026-11-16-master-d-014).

- **D-013 (2026-11-13)** *Supersedes D-012's viewer choice.* Policies are watched in
  **Newton's native GL viewer** (`--viz newton_gl`) with a RoboForge ImGui side panel. The
  browser/viser viewer is dropped: streaming cost a fixed ~40 ms per frame on this laptop, while
  Sky saw the native window run smoothly with 9 robots.
  - `rf play` and `rf eval` reset robots upright with no pushes; falls are measured as base tilt
    > 60°.
  - Visual checks are Sky's: Claude hands over commands and does not judge visuals.
- **D-012 (2026-11-13)** Experiments are YAML files (`experiments/`) and runs are frozen
  folders with a manifest. Playback and evaluation always rebuild a run from its own manifest
  (overrides + joint/body ordering), never from the current experiment file. Browser playback
  uses Isaac Lab's viser visualizer plus a RoboForge panel (command sliders, checkpoint picker).
- **D-011 (2026-11-12)** Every tool, cache and Python runtime lives inside the workspace folder
  (`<workspace>\.tools`, `<workspace>\.cache`), set by `scripts/env.ps1`. Reason: the Claude
  desktop app is MSIX-sandboxed, so its writes to `C:\Users\…\AppData` are redirected to a
  private store that the user's own terminal never sees.
- **D-010 (2026-11-12)** Upstream bugs are worked around in `src/roboforge/compat.py`, never by
  editing submodules. Each workaround names its target versions and is inert unless triggered.
  First entry: the importer/OVPhysX USD schema clash.
- **D-009 (2026-11-12)** Upstreams are **git submodules pinned to exact commits** in
  `third_party/`. Updating means bumping the pin; we never copy their code. robot_lab's own
  `../IsaacLab` path resolves to `third_party/IsaacLab` unchanged.
- **D-008 (2026-11-12)** Version choice: **Isaac Lab v3.0.0 + robot_lab v3.0.0** (robot_lab main
  = its v3.0.0 tag; it is the only robot_lab release for Isaac Lab 3).
  - *Why not stay on v2.3.2 for "proven" sim-to-real:* the proof lives in the **PhysX** engine,
    not the Isaac Lab version, and v3.0.0 still runs PhysX (`ovphysx` here, `isaacsim_physx`
    on AWS). v2.3.2 would need full Isaac Sim 5.1 (32 GB RAM plan vs our 16 GB), Python 3.11,
    and a later migration.
  - *Why not Isaac Lab main:* it has useful post-3.0.0 fixes (noise-bias accumulation, MJWarp
    resets) but is mid-refactor (Newton Manager redesign, Newton 1.9 bump).
  - *The "try which works best" provision* is the **physics backend** (Newton vs PhysX, same
    task code) plus `upstream.py try` for newer tags.
- **D-007 (2026-11-12)** License: Apache-2.0, "The RoboForge Authors". Third-party robot assets
  are never redistributed; they are fetched from upstream. Adapted code keeps its header and is
  credited in the README.
- **D-006 (2026-11-12)** Base on **robot_lab v3.0.0** (as a dependency), not quadrrl.
  - quadrrl is pinned to Isaac Lab 2.3.2.
  - Its wheeled-legged code is robot_lab's: the file headers say Ziqi Fan, Apache-2.0.
  - robot_lab already targets Isaac Lab 3.0 with Newton as the default backend.
  - Kept from quadrrl: the Fair-Morph benchmark idea, to be ported in P5.
- **D-005 (2026-11-12)** Robot contract uses Unitree joint naming,
  `{FL,FR,RL,RR}_{hip,thigh,calf,wheel}_joint`, so robot_lab tasks and rl_sar configs line up.
  v1 joint torque and speed limits are derived from motor datasheets.
  - This replaces the earlier hand-set targets.
  - The old hip speed target of 22 rad/s exceeded the RS04's 20.9 rad/s [3P].
- **D-004 (2026-11-12)** Model fidelity levels M0–M4 are stamped on every policy. Below M3,
  nothing goes to hardware.
- **D-003 (2026-11-12)** Single framework: **Isaac Lab 3.0**.
  - Train on `newton_mjwarp`.
  - Cross-check on `ovphysx` (kit-less PhysX).
  - Final sim gate: sim-in-the-loop against MuJoCo CPU.
  - mjlab is the fallback.
  - Isaac Sim (Kit) is not installed on the 8 GB laptop.
- **D-002 (2026-11-12)** SolidWorks is the CAD of record, exporting URDF + STL. Our importer
  turns that into the canonical MJCF; USD and URDF are generated from it. The parametric spec
  stays as the pre-CAD source.
- **D-001 (2026-11-12)** Quadruped first. Vision is depth-only. Humanoids come later in this
  same repo; VLA and world models go in separate repos.

## Rules

1. **Every number carries a provenance tag:**
   - `[U]` Unitree, `[DR]` Deep Robotics, `[3P]` third party, `[URDF]` robot description
   - `[EST]` our estimate, `[WB]` old design workbench, `[MEAS]` our bench
   - `[OBS]` observed by Sky on a real robot (informal; say where and how)
   - `[CFG]` read from an upstream sim config

   An untagged number is a bug; tests enforce this for `robot.yaml` and
   `benchmarks/reference_robots.yaml`.
2. **Peak is not continuous.** Use datasheet continuous ratings until our own bench measures them.
3. **Every public claim must be reproducible on a bench we own.**
4. **Never quote an absolute impact force from MuJoCo** without its `solref` spread.
5. **Generated files are never hand-edited:** `robots/*/build/`. Change the spec or the
   generator instead.
6. **Correct yourself out loud.** A wrong number is retracted in the Decisions or Done log, not
   quietly fixed.
7. **Third-party code** keeps its license header and gets a credits line in the README.
   Submodules are never edited.
8. **No training runs without Sky's explicit go-ahead.** Tooling is handed over as commands
   for Sky to verify visually.
9. **No new documents.** Status goes here and in the sub-trackers. Explanations go in code
   docstrings or the README.

## Done log

- **2026-12-11** `v1_hold_physx` stopped at 9067 (an action-noise runaway); probes pick model_7800 (holds on up flights, halves the down-flight slide) (experiments).

- **2026-12-11** `v1_hold_physx` built and started from model_7000 (zero-command motion penalty, slow release past 40°); creep probe added (experiments, src).

- **2026-12-11** `v1_allterrain_physx` stopped at 7011 by a power cut. Sky's playback, the TensorBoard read and a stop probe of model_7000 recorded; the cause of the zero-command descent on steep flights was traced to the reward terms, and a fix proposed (experiments).

- **2026-12-10** Ramp run stopped at 4971 (Windows update); Sky's playback and torque eval of model_4900 and a leg probe recorded; `v1_allterrain_physx` designed with Sky and built from model_4900; warm run log recycled, ramp run trimmed to model_4900, both experiment files retired (experiments, src).

- **2026-12-09** `v1_stairs_pose_warm_physx` stopped at 2400 (climbing collapsed under the full posture weights); `v1_stairs_pose_ramp_physx` (posture weights ramped in) built and started (experiments, src).

- **2026-12-09** `v1_stairs_pose_physx` stopped at 2000 (no climbing; Sky's instruction), log recycled; successor `v1_stairs_pose_warm_physx` (warm start from v1_stairsonly model_1900 + terrain curriculum fix) built and started (experiments, src).

- **2026-12-09** `v1_stairs_pose_physx` built and smoke-tested; waiting for Sky's go to train (experiments, src).

- **2026-12-09** Sky's playback of `v1_stairsonly_physx`: crawl and drift measured, cause traced, `v1_stairs_pose_physx` proposed; blind actor kept (experiments).

- **2026-12-09** `v1_stairsonly_physx` finished 10 000 and plateaued (rows ~6, climbing peak at 8000); waiting for Sky's playback (experiments).

- **2026-12-08** `v1_stairsonly_physx` designed and smoke-tested, not started (experiments); v1 stair stance (robots); Sky: v1 moves policy "perfect".

- **2026-12-08** `v1_moves_physx` finished at 6000 and plateaued (no resume): moves tracked at 0.95–0.99, unwanted yaw ~9°/s (experiments).

- **2026-12-08** maxon HEJ 50 / 70 / 90 in the motor catalog and a v1 what-if (robots); v1 six-move run read at 500 (experiments).

- **2026-12-08** v1 hip and thigh to 180 N·m (Sky, from B2-W's torque readout); v1 continuous torque and heat scaled from B2-W in robots.

- **2026-12-08** v1's first task: six basic movements on a plane for v1 and B2-W; robot profile in `rf build`; per-motor torque in `rf play`. Not trained.

- **2026-12-07** Split tasks: Isaac Lab's 20 m flat border removed (Sky); outside the grid is out of bounds.

- **2026-12-07** `rf climb`: whole stair flights per riser, up and down; 15300 climbs to 0.40 m (no descent), 17300 lost climbing `[MEAS]`.

- **2026-12-06** Sideways wheel drag priced at all times and sideways stepping paid (All-terrain v1); 17300 drags 0.97/s worth `[MEAS]`.
- **2026-12-07** Task split into flat + rough (graded rough) and stairs only, both ready; v2 scratch folder to the Recycle Bin.
- **2026-12-07** All-terrain v2 scratch run stopped at 5500 (Sky): upright, driving, stairs to row ~2.5, plateaued.
- **2026-12-07** All-terrain v2 built (upright gate off the penalties); v1 scratch run folder to the Recycle Bin.
- **2026-12-07** Scratch run cause found: random-orientation spawns + the hard upright gate on the movement penalties.
- **2026-12-07** Scratch all-terrain run stopped at ~6,200 (Sky): stuck from ~1000.
- **2026-12-06** Mistaken v0 relaunch (`20261206-191338`) moved to the Recycle Bin (Sky).
- **2026-12-06** Scratch all-terrain run started (`20261206-192723`); the mistaken v0 relaunch stopped at ~17,400.
- **2026-12-06** Climb and descent pay capped at the commanded speed; scratch all-terrain experiment built; v0 run folder to the Recycle Bin.
- **2026-12-06** All-terrain v0 stopped at 20,100 (forgot the yaw); v1 built with the Move run's yaw.
Newest first.

- **2026-12-06** All-terrain fine-tune built from movement `model_17300` (Sky's pick): flat, rough,
  stairs up and down; climb pay along the intended heading, descent paid, held yaw rates trained,
  yaw ±3 rad/s. Gait probe: a held 1 rad/s yaw command turned at 6 rad/s `[MEAS]`. Pipeline plan
  for any robot written (robots tracker).

- **2026-12-06** Movement run done: diagonal-stepping yaw, wheel yaw gone, pose holds; climbing lost
  (Sky). A2-W dry run through `rf check` / `rf build` with our motors: one blocker (the URDF's
  `world` root) and one pipeline gap (the wheel collision override has one offset for all four wheels; A2-W's tyres
  sit ±49 mm along the axle, mirrored left and right, so the cylinders land inboard).

- **2026-12-06** Movement fine-tune built (Sky): task `RoboForge-Velocity-Move-B2W-v0`, experiment
  `b2w_move_physx`, from the stair climber's `model_15300` on half flat, half rough. Hold still,
  posture ×2.5, every turn by diagonal stepping (wheel-spin spread and sideways scrub penalised).
  `rf train` gains `init_from` / `--init-from` for fine-tunes across tasks. Not started.

- **2026-12-06** Climb run stopped at 15309 (Sky). `torque_probe.py`: the low pose raises the rear
  knee torque 45% at 1 m/s and the rear thigh to 54–60% of peak RMS while climbing (the assumed
  continuous band); 3.1–3.5 kW absolute leg power on up tiles, at most 0.54 kW of it useful `[WB]`.

- **2026-12-05** Climb run at 2600 climbs with the diagonal alternation (Sky). Climb scalars added to
  TensorBoard for the next run or a resume: level per tile type, climbing and non-diagonal lifts per
  robot-minute per type, pairs per metre, lift per climb (`Curriculum/climb/*`).

- **2026-12-05** Tall-stairs run stopped at 2223 and deleted: still backs off (Sky). Diagonal
  stair-climb rewards built (`stair_climb.py`, experiment `b2w_stairs_climb_physx`, `climb_probe.py`):
  no backing off, lift a blocked wheel up to one riser, climb, diagonal support, no wheel held up past
  0.3 s; payouts gated on new ground so pumping a leg pays nothing (the first stepping rewards paid
  it: lift 26.8 vs 4.0 m/min `[MEAS]`). Ready for Sky to start.

- **2026-12-05** Tall-stairs run on a 0.20 m riser floor stalled in row 0 (curriculum level 0.09 from
  iteration 1000 `[MEAS]`); stopped and deleted (Sky). Floor lowered to 0.10 m, top 0.40 m kept,
  nothing else changed. Restarted by Sky (13:14). At 2046 the policy has settled (exploration noise
  σ ≈ 2.9 → 1.1, posture/contact/smoothness penalties 3–10× smaller, tracking 0.70 → 1.11) but the
  curriculum level is flat at 0.24 since 1250 `[MEAS]`: calmer, not yet climbing.

- **2026-12-05** Stair-stepping run finished; worse than the baseline (Sky: legs keep rising and
  falling, slips far too often). Sky: too many parameters changed at once; back to robot_lab's own
  B2-W rough task, unchanged, on PhysX. New experiment `b2w_rough_default_physx` (20 000, robot_lab's
  default). Sky then chose our stairs grid, then a new one: stairs only, half up and half down,
  risers 0.20–0.40 m, treads 0.30 m (`b2w_stairs_tall_physx`, ready to start; `rf terrain` shows it).
  Correction: Sky's 0.20–0.40 m was for risers; I had put it on treads (2026-12-04).

- **2026-12-04** Stair-stepping rewards built (Sky), on stairs tiles only: a per-wheel latch on the
  terrain pushing back, then lift and step-up rewards, the posture penalty skipped for the blocked leg,
  and a penalty on speed against the command. New experiment `b2w_stairs_step_physx`, ready to start.
  Pre-flight at 4096 robots clean. The baseline run was renamed
  `20261204-114306_baseline-backs-off-risers`. Sky: yaw is solved on PhysX.

- **2026-12-04** `b2w_stairs_physx` finished 10 000 iterations. Sky: it backs off at risers instead of
  stepping. Reward analysis in experiments; stepping-reward variant proposed.

- **2026-12-04** Stairs move to PhysX (Sky): new experiment `b2w_stairs_physx`, 10 000 iterations,
  ready to start; the task builds and spawns on PhysX. Sky's visual check: the PhysX policy turns
  on both engines but is resisted and pushes back on Newton; parked for a deeper study (B4).
  The 11 Nov-12 smoke-run folders went to the Recycle Bin (Sky); their numbers stay in B1.

- **2026-12-04** PhysX training (Sky: run robot_lab's own task, find what differs).
  - robot_lab's B2-W flat task, unchanged, learns to turn on PhysX (yaw error 0.68 → 0.22 by 2000)
    and never on Newton. The configs differ only in the engine.
  - The PhysX policy turns on Newton too (0.33 rad/s at μ 1.0), so Newton can turn the robot.
    Correction: friction pinning was not the blocker. Details in benchmarks B4/B5.
  - Fresh `b2w_stairs` stopped by Sky at 2000 (no yaw). New `scripts/turn_probe.py`; a PhysX run
    plays and evaluates without `--physics ovphysx`.

- **2026-12-04** Sky started the fresh `b2w_stairs` run (`20261204-074928`). The baseline
  `b2w_stairs_mu1` is now one run, `20261203-185231`, final 9700. The 0→203 run and the
  9700→9841 resume are in the Recycle Bin (Sky).

- **2026-12-04** Fresh stairs recipe ready (Sky chose a fresh run over a fine-tune). Not started.
  - The old runs are now the frozen baseline `b2w_stairs_mu1`, final checkpoint `20261203-185231/model_9700.pt`.
    9800 went to the Recycle Bin.
  - `b2w_stairs` now trains `RoboForge-Velocity-Stairs-B2W-Reach-v0`: front wheel centres at the body's front
    face, wheelbase 0.657 → 0.785 m, front load 51.7% → 44.7% `[MEAS]`.
  - Correction: a resume's re-saved start checkpoint no longer shadows the parent's.

- **2026-12-04** Stair treads now drawn per tile, 0.20–0.40 m (Sky), in training and playback.
  robot_lab had 0.30 m on every tile. Risers already varied per tile.

- **2026-12-04** Friction fix applied (Sky's go): the ground is now 0.3 with combine mode max,
  so a contact has the robot's randomised 0.3–1.0 on Newton as on PhysX.
  - Newton model after the fix: robot shapes 0.30–1.00, mean 0.67, ground 0.3 `[MEAS]`.
  - Turning follows the robot's μ on both engines `[MEAS]` (benchmarks B4).
  - Checkpoint 9800 still does not turn even at μ 0.5, so it needs the fine-tune.
  - `--friction` on `rf play`/`rf eval`.

- **2026-12-04** Root cause of B2-W not turning, found with no training (benchmarks B4).
  - An in-place turn needs ≈ 19 N·m per wheel at μ 1.0 `[EST]`. robot_lab's wheels give
    1 N·m per rad/s of speed error, capped at 20 N·m `[CFG]`.
  - Newton takes the larger of the two friction values, so every env trains at μ 1.0.
    robot_lab, on PhysX, trains at 0.3–1.0.
  - With the legs held, μ 0.5 turns at 0.96 / 1.81 rad/s where μ 1.0 gives 0.24 / 0.55 `[MEAS]`.
  - robot_lab's own Newton port reports weak B2-W in-place yaw too.
  - Correction: the earlier probe's "legs held" was zero leg action, a squat. Its "lower μ
    does not help" is retracted.
  - Resume chains: `rf play/eval/resume` find checkpoints in any folder of a run's chain, so
    `--checkpoint 4700` works from the latest run.

- **2026-12-04** `b2w_stairs` stopped at checkpoint 9800 (Sky).
  - A Windows-update reboot at 03:19 had killed it at 9742; Sky resumed it from 9700.
  - It climbs well but does not turn: 0.00 rad/s at every yaw command `[MEAS]`.
  - Not our code: the command is in the policy's observation.
  - It never learned yaw in training: yaw error stayed at the level of a policy that never turns.
  - Open-loop skid-steer with the legs held reaches ≤ 0.2 rad/s on both engines, whatever the
    wheel shape, wheel gain or friction `[MEAS]` (`scripts/yaw_probe.py`). Details in
    benchmarks B4.
  - Also found: the collision override takes one offset for all four wheels, but B2-W's wheel
    meshes sit at ±0.043 m (mirrored left and right).

- **2026-12-03** P1.4 built: `rf inspect <robot>` shows the converted robot standing in Newton's
  viewer (collision, CoM and joints on at start), with a side panel. Gate: Sky's visual check.
  - **Stand load vs rating:** v1's worst joint is the calf at 25.6 N·m `[MEAS]`, 43% of the
    knee motor's 60 N·m continuous `[3P]`. Hips reach 23% and thighs 13% of the RS04's 40 N·m
    `[3P]`. All on the estimated B2 gains.
  - **Spawned vs built URDF:** masses and inertias match body by body for v1 (64.944 kg) and
    B2-W (82.420 kg). This covers G1.3's mass and inertia; CoM is still open.
  - **Motor picker:** a what-if per role, plus a respawn that rebuilds a copy in `build/whatif/`.
    `robot.yaml` is never written. On v1 only the wheel motor's mass follows the catalog; the
    hip, thigh and knee motor masses are typed into `mass:`, and the panel says so.
    - Example: an RS04 at the knee would stand at 66% of its continuous rating `[MEAS]`.
  - `--report` prints the same numbers without a window. Tests 59/59.
  - Tracker fixes: G1.3 re-scoped per D-014; the MJCF → USD `convert/` plan is marked
    superseded; P4's v1 task is the P1.3 generic task.

- **2026-12-03** P1.3: `rf build` and a generic task for any robot package,
  `RoboForge-Velocity-{Flat,Rough}-<robot>-v0` (robot_lab's B2-W task with our robot swapped in).
  - v1 now has a URDF, built from the same spec as its MJCF; the test checks them body by body.
  - **Gate 1 ✅** B2-W spawned through our package equals robot_lab's own task, field for field
    (names, masses, inertias, limits, drive settings, actuator groups, and the whole task config),
    on newton_mjwarp and ovphysx. `scripts/gate_spawn.py props` + `compare`.
  - **Gate 2 ✅** v1 holds its stand under zero actions on both engines: tilt ≤ 1.3° `[MEAS]`,
    no joint on a limit, no sinking after settling.
    - It sags 0.12–0.17 rad at the calf `[MEAS]` (20–27 N·m on Kp 160 `[EST]`, B2's gains).
      That is the estimated gains, not a fault.
    - For scale, robot_lab's B2-W squats 0.45 rad and tilts 17.6° `[MEAS]` in the same test.
  - Two things to know:
    - Hip splay differs between engines: about 0.05 rad on newton_mjwarp, 0.002 on ovphysx `[MEAS]`.
    - newton_mjwarp creeps 0.8 cm in 4 s `[MEAS]`; the wheels are held by damping only, as in
      robot_lab.
  - Fixed on the way: my first gate run turned off robot_lab's reset-joints event, which is what
    writes the start pose. The joints started at 0 rad, outside the calf limit, and the solver
    threw the robot about 1 m up. Training never ran like that.
  - Tests 49/49.

- **2026-12-03** `rf play` aims the camera at robot 0 on start and after a reset, and adds a
  "Camera to robot" button and a "Follow robot" checkbox. Cause: with no `--terrain`, playback
  keeps the task's training grid, where the curriculum puts robot 0 on an edge column
  (measured (−20, −76) m), while Isaac Lab's camera looks at the world origin.
  - Training is unaffected: 4096 robots spread over all 20 columns by design, and
    `terrain_out_of_bounds` is 0.02% of episodes.
  - P1.3 paused on Sky's request, then resumed the same day; the WIP branch is deleted.

- **2026-12-03** P1.2: robot packages and `rf check` (BLOCKER / TRAINING / FIDELITY).
  - `robots/unitree_b2w/` references robot_lab's URDF (not copied).
  - B2-W reports ready to train, with robot_lab's known gaps: no armature, no friction,
    convex-hull wheels, no latency.
  - v1 reports one blocker, no URDF yet, which `rf build` (P1.3) fixes.
  - No Isaac Lab import, so it runs while training. Tests 44/44.

- **2026-12-03** `rf resume <run>` continues training from a checkpoint into a new run folder.
  `--detach` no longer opens a console window. Sky started `b2w_stairs` (blind).

- **2026-12-03** Wheel hub motor is now the RobStride 06, from RobStride's own spec document
  (36 N·m peak, 11 rated, 480 rpm at 48 V, 621 g). The catalog now carries the torque-speed
  corner (`vel_peak`), now used by both RS06 and RS04 (Sky's go). Sky's answers to the motor questions are recorded in
  [robots](robots/TRACKER.md#motor-catalog--robotsmotorsyaml).

- **2026-12-03** Stair tiles now alternate up/down in a checkerboard (`terrain_gen.py`), in
  playback and training. The tile-type layout was checked; the look is Sky's check.

- **2026-12-03** Stairs training tasks and gridded terrain.
  - Our terrain builder made only one row of tiles, one per robot. It was used by `rf play`
    only; training on robot_lab's rough task was already a 10 × 20 grid, 40% stairs.
  - `terrains.py` now builds regular grids for both. Added `RoboForge-Velocity-Stairs-B2W-v0`
    (blind actor) and `…-Perceptive-v0`, with experiments `b2w_stairs` and
    `b2w_stairs_perceptive`. Both build and step; visual check is Sky's.
  - Height scan probe: no self-hits on flat ground, Newton or PhysX (Isaac Lab #8796 does not
    affect robot_lab's ground-only scanner).
  - Isaac Lab 3.1 checked: not released (see the [compatibility matrix](benchmarks/TRACKER.md#version-and-backend-compatibility-matrix)).
  - `isaac_session.session` accepts no checkpoint, for probing scenes.

- **2026-11-16** P1 redesigned (D-014) and P1.1 done.
  - Studied robot_lab's four layers: URDF, converter settings, `ArticulationCfg`, and
    per-robot task config.
  - `robots/motors.yaml` + `model/motors.py` + `model/actuation.py` + `rf motors`.
  - robot_lab's actuator configs are rebuilt from our presets, field for field, for 7 robots
    plus G1 legs.
  - Tests 26/26.
  - **Correction:** the Snapshot still said "tops out at 1.8 m/s" after that number was
    retracted on 2026-11-13; fixed.

- **2026-11-13** `rf play --terrain flat|rough|slope_up|slope_down|stairs_up|stairs_down|boxes|mixed
  --difficulty 0..1` (`src/roboforge/terrains.py`). Headless check: robots spawn upright on each
  tile platform. The panel flags blind policies (flat tasks have no height scan).

- **2026-11-13** Native-viewer feedback round.
  - Resets in `rf play` came from robot_lab's 20 s episode limit, not tilt; playback now resets
    only on the button.
  - Keyboard driving added (I/K, J/L, U/O).
  - `rf eval --axis forward|lateral|yaw` added; pass criterion tightened.
  - **Valid B4 (Sky's run):** forward tracked 0.5→4.17 m/s with 0 falls. The earlier
    "1.8 m/s" is retracted.
  - **The policy does not turn in place.** Wheel torque ≤ 4 N·m; Claude's torque-cap guess was
    refuted by a 40 N·m eval.
  - B5 re-run: PhysX drives at ~20–25% of command. The B2-W's mesh wheel collision is the next
    suspect.

- **2026-11-13** Viewer and metric fixes after Sky's first look.
  - **Odd orientations explained:** robot_lab's B2-W resets robots in a random roll, pitch and yaw
    (±180°) to train self-righting.
  - **Correction:** robot_lab never ends an episode on a flip, so the "0% falls" in B4/B5 counted
    nothing. Speeds there include time spent self-righting. `rf eval` now starts upright with no
    pushes and counts falls as tilt > 60°; the B4/B5 numbers need a re-run (`rf eval`, no
    training).
  - **Frame rate:** the simulation runs at 9.7 ms/step. The browser viewer added ~40 ms per
    frame (per-mesh GPU→CPU copies plus websocket, independent of robot count), so it was
    replaced by the native viewer (D-013).

- **2026-11-13** `rf` experiment tool: experiments as YAML, frozen run manifests, `rf play`
  (browser viewer + command sliders + checkpoint picker), `rf eval` (saved per run),
  `rf compare`, `rf adopt`.
  - The B3 B2-W run is adopted as `b2w_flat_default`.
  - `viser` extra installed; browser viewer later dropped for the native viewer (D-013).
  - Claude started a real-range training without OK; Sky stopped it. Rule 8 added. The run
    folder is annotated "not a result".
  - **Correction:** the 2026-11-12 PhysX training was *not* cut by the reboot, as Claude first
    said. It crashed at iteration 122 (~4 min) with CUDA error 999 inside OVPhysX's GPU contact
    view, then hung ~3 h until the harness timeout. Newton ran 52 min on the same GPU. Cause
    open: a driver reset (TDR) on a hot laptop GPU, or an OVPhysX bug.

- **2026-11-12** B2–B5 on B2-W flat (Newton): sustained 49k steps/s (−12% thermal).
  - B4: tops out at 1.8 m/s vs 4.17 rated; undershoots 25–30% inside its ±1 m/s training range.
  - B5: the Newton-trained policy does not drive on PhysX. Ordering ruled out; friction pin not
    sufficient.
  - First own task `RoboForge-Velocity-Flat-B2W-RealRange-v0` registered (real envelope from
    `reference_robots.yaml`).
- **2026-11-12** Training stack and first benchmarks.
  - Submodules pinned: Isaac Lab v3.0.0, robot_lab v3.0.0.
  - `uv sync`: 184 packages, uv.lock committed. Tests 9/9 in the uv env.
  - **B0 ✅** B2-W loads and steps on Newton and on PhysX. PhysX required the compat shim for an
    upstream USD-schema clash.
  - **B1 ✅** 9 configurations (numbers in [benchmarks](benchmarks/TRACKER.md#results)).
  - `bench_training.py`, `eval_policy.py` (speed sweep vs real rated speed) and `upstream.py`
    written. The eval mechanics are verified.
  - **Found:** Isaac Lab #8869 (friction randomization is a no-op on Newton by default; the
    same max-friction rule we fixed in our own generator) and #8796 (Newton ray caster
    self-hits on a wheeled quadruped). Both are logged in benchmarks/ with mitigations.
  - **Found:** robot_lab's B2-W trains on ±1 m/s commands with 20 N·m wheels, against a real
    rated 4.17 m/s and 40 N·m `[U]`.
- **2026-11-12** Repo created at `D:\RoboForge\roboforge`.
  - Ported the parametric v1 generator from the earlier rough work, cleaned: contract names,
    IMU site, explicit inertials enforced, linkage/variant machinery dropped, motor library
    folded into `robot.yaml` with supplier prices removed.
  - **Fixed an inherited modelling bug:** MuJoCo takes the max of two geoms' friction, so the
    tyre's μ=0.8 was silently overridden by the floor's 1.0. The tyre now has contact priority,
    and a test checks it.
  - G1.1 passes. v1 at M0 = 65.06 kg [EST/3P mix].
- **2026-11-12** Framework survey and implementation plan done as rough work in `D:\Robots`.
  It is not carried over; its conclusions are D-001 to D-004.
