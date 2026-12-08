# robots/ — sub-tracker (robot models, contract, fidelity)

← [Master tracker](../TRACKER.md) · One folder per robot: `robot.yaml` (or a CAD export) plus
`build/`, which is generated and never hand-edited.

## Robot inventory

| Robot | Source | Fidelity | Contract (G1.1) | Notes |
|---|---|---|---|---|
| `v1_wheeled_quad` | parametric `robot.yaml` | **M0** | ✅ | 64.94 kg `[WB]`; 1:1 knee, hub wheels, no closed loops; `rf build` → URDF + MJCF |
| `unitree_b2w` | package referencing robot_lab v3.0.0's URDF | vendor | `rf check` ✅ ready | Gate 1 ✅: identical to robot_lab's task; P4 bring-up reference |
| Unitree Go2-W | robot_lab v3.0.0 (dependency) | vendor | n/a | Real-robot deploys exist via rl_sar. 19.52 kg `[URDF]`, a third of our class |
| Unitree A2-W | `vendor/unitree_ros-master/robots/a2w_description` (Unitree, BSD per package.xml); not in robot_lab | vendor | dry run: 1 blocker | 49.39 kg `[URDF]`, our 50–55 kg class. See [A2-W dry run](#a2-w-dry-run-2026-12-06) |
| Unitree G1 | robot_lab / Isaac Lab | vendor | n/a | P9 humanoid check |

Vendor models are used through robot_lab and never copied here (master D-007).

## A2-W dry run (2026-12-06)

Sky asked what our pipeline lacks to train an A2-W on our motors. Unitree's own description is
already on disk: `D:\Robots\vendor\unitree_ros-master\robots\a2w_description\a2_wheel.urdf` plus
16 STL meshes (12 MB). A second file, `urdf/X2-0807urdf(轮式).urdf`, is the raw SolidWorks export
(Chinese joint names, mesh collisions, zero limits): not usable.

**The robot `[URDF]`.** 49.39 kg, base 19.65 kg. Joints are already `{FL,FR,RL,RR}_{hip,thigh,calf,wheel}_joint`.
Thigh and calf 0.275 m each (B2-W 0.35). Hip x ±0.259 m, y ±0.075 m; thigh offset 0.128 m.
Wheel radius 0.0949 m, width 0.050 m (from the STL bounds). Primitive collisions on every link
except the wheels, which are meshes.

| Joint | A2-W limit `[URDF]` | Our motor `[3P]` | Comparison |
|---|---|---|---|
| hip, thigh | 120 N·m, 22 rad/s | RS04: 120 N·m peak, 40 cont; 20.9 rad/s no-load, 120 N·m flat to 10.5 rad/s at 48 V | same peak, a little slower |
| calf | 180 N·m, 14.7 rad/s | QDD 300: 300 N·m peak, 60 cont; 11.1 rad/s | +67% torque, −24% speed |
| wheel | 24.5 N·m, 114 rad/s | RS06: 36 N·m peak, 11 cont; 50.3 rad/s no-load | 4.8 m/s free at 48 V on this wheel `[WB]` |

**Dry run** (scratch package outside the repo, our three motors, `rf check` then `rf build`):
1. **Blocker:** the URDF's root is a `world` link with a `floating` joint to `base_link`. `rf check`
   reports "link world has no inertial". This is a ROS convention, not physics: Isaac Lab makes the
   root free-floating itself (`fix_base=False`), so the `world` link and its `floating` joint carry
   nothing. Fix (known, not a question): `rf build` drops a root link that has no inertial and whose
   only joint is `floating`, so `base_link` becomes the root. Done by hand in the dry run, `rf check`
   then passes apart from the known gaps (`[EST]` rotor inertias, no latency, no sensors). Not tried:
   what Isaac Sim's URDF importer does with the unstripped file (moot once stripped). Still to
   verify: the spawn and stand gate (`scripts/gate_spawn.py`), which needs the package in `robots/`.
2. **Pipeline gap:** the wheel collision override takes one `offset` for all four wheels. A2-W's
   tyres sit 49.4 mm out along the axle, +y on the left wheels and −y on the right (STL bounds;
   centres of mass ±51 mm `[URDF]`). One offset cannot express that mirror, and with none (the
   dry run) the cylinders land 49 mm inboard of the tyres. B2-W has the same convention (FL wheel
   centre of mass +51 mm `[URDF]`); it has not shown because B2-W keeps its mesh collision.
   Fix: mirror the offset's y on the right legs, or take each centre from its mesh bounds.
   **Or keep the mesh (Sky's question, yes):** with no override the converter makes each wheel STL a
   convex hull, centred where the tyre is, so the offset problem does not arise. A2-W's wheel hull:
   852 vertices, ~54 facets round the rim, flat-spot depth ~0.16 mm, radius 0.0949 m (from the STL),
   so it rolls essentially round. B2-W already trains on its mesh hull in every PhysX run. Cost: a
   hull contact is a little dearer than a primitive (not measured). Recommendation: mesh for A2-W;
   fix the mirrored offset for our own CAD wheels, whose exported meshes may be coarser.
3. **Source location:** `source.urdf` is a path inside the package or `robot_lab:`. A2-W is not in
   robot_lab, and pointing at `D:\Robots\vendor` would break the public repo. Copying the URDF
   and meshes into `robots/unitree_a2w/source/` needs an exception to master D-007 ("vendor models
   only through robot_lab"). Sky's call.
4. **Motor masses:** the URDF link masses include Unitree's own motors. Our motors change limits,
   armature and friction, not mass (the same caveat as `rf inspect`'s what-if). There is no
   "as-shipped" A2-W preset: robot_lab has no A2, so Unitree's gains are not known (`[EST]`).
5. **Start pose `[EST]`:** B2-W's angles (thigh 0.8, calf −1.5 rad) on these legs put the wheel
   centre 0.40 m below the hip, so the base stands at ~0.50 m `[WB]`. Not yet spawn-gated.
6. `rf check` still prints "actuators from robot_lab sim settings" for any vendor model, even with
   our motors (wrong text).

**What already works.** The motors go on a vendor URDF unchanged. `rf build` applies the cylinder.
`RoboForge-Velocity-{Flat,Rough}-unitree_a2w-v0` would register on build: robot_lab's B2-W task
with this robot.

**What the B2-W behaviour needs on top.** The Move and climb tasks are B2-W only:
- they subclass robot_lab's B2-W config;
- they hard-code the `{FL,..}_foot` / `_foot_joint` names (A2-W: `_wheel`, `_wheel_joint`);
- they use B2-W's 20 N·m wheel limit, the hold yaw arm (0.3 m, half B2-W's wheelbase; A2-W
  0.52 m), the 0.15 m step cap and stairs sized for 0.35 m legs.
Fix: a robot-generic Move task built on `generic.py`, with names from the built URDF and limits
from the actuator config.

Both robots have 16 joints and the same observation terms, so B2-W's `model_18299` could seed an
A2-W run. Before trying it, check that the joint order matches; the dynamics differ (49 vs 82 kg,
shorter legs) `[EST]`.

## Pipeline plan: any robot through our tasks (proposal, 2026-12-06)

Sky's goal for the repo: import our own robots and models and train them, using whatever we need
from robot_lab and Isaac Lab. Today a package gets robot_lab's generic task (`generic.py`), but every
behaviour task (Move, Climb, All-terrain) subclasses robot_lab's `UnitreeB2WRoughEnvCfg` and
hard-codes B2-W: body names `{FL,..}_foot`, the 20 N·m wheel limit, the 0.3 m hold yaw arm (half
B2-W's wheelbase), the 0.15 m step cap, stairs sized for 0.35 m legs. The plan separates what is the
robot's from what is the task's.

| Layer | Owner | What it holds |
|---|---|---|
| 1. Description | ours | `robot.yaml` + source: SolidWorks URDF, vendor URDF, or parametric spec. `rf build` normalises it: one free-floating root (strip `world` / `floating`), contract roles, collision policy per role (mesh hull by default; cylinder with a per-side offset), inertia checks |
| 2. Robot profile | ours, new | Derived at build, written to `build/profile.json`: names per role (base, wheels, joints), geometry (hip positions, thigh and calf lengths, wheel radius and width, wheelbase, track), mass, actuator limits per role, a standing pose by IK to a target height. Everything below reads it; nothing hard-codes a robot |
| 3. Base task | ours, composed from upstream parts | `WheeledQuadEnvCfg` built from the profile: scene, observations, action scales, commands, terminations, randomisation (mass ranges scaled to the robot), terrain (riser range scaled to leg length). It imports robot_lab's and Isaac Lab's MDP functions (rewards, observations, command classes, terrain generators, curricula) and copies none of them; only the composition is ours, so upstream fixes still arrive |
| 4. Behaviour modules | ours | movement, climb, all-terrain as add-ons that take the profile: names from it, thresholds scaled by it (hold yaw arm = half the wheelbase, step cap by leg length, wheel effort by the wheel actuator's limit) |
| 5. Experiments | ours, exists | robot x task x weights x engine in `experiments/*.yaml`; `init_from` (exists); cross-robot initialisation only when the profiles' joint order and observation sizes match |

Upstream we keep: Isaac Lab (simulation, managers, URDF converter, RSL-RL wrapper, terrain
generator) and robot_lab (MDP functions, PPO configs, command classes, and its B2-W task as the
reference the gates compare against). We stop subclassing robot-specific environment configs.

| Step | What | Gate |
|---|---|---|
| S1 | `rf build`: strip a floating root; mirrored collision offsets; write `profile.json` | A2-W `rf check` ready; B2-W's profile matches its known URDF numbers |
| S2 | A2-W package (needs Sky's D-007 decision on copying vendor files) | spawns and stands on PhysX (`gate_spawn.py stand`) |
| S3 | `WheeledQuadEnvCfg` from the profile | B2-W through it identical to robot_lab's task (`gate_spawn.py props` + `compare`: 0 differences, as P1.3); A2-W and v1 spawn and stand |
| S4 | Port Move / Climb / All-terrain onto the profile | B2-W versions identical to today's configs (same compare); A2-W and v1 versions build |
| S5 | First non-B2-W training: A2-W all-terrain, from scratch or from a B2-W checkpoint if the profiles match | Sky's go |
| S6 | SolidWorks import (P1.6): our own robot through the same path | first export (N4) |

Not started; this is the plan Sky asked for. S1-S4 train nothing.

## v1 training readiness (2026-12-08)

Sky 2026-12-08: the B2-W experiments are done (both split tasks a success for what they were taught;
master D-015); next is our own quadruped. What blocks it, checked today.

**v1 is already in the sim**, at fidelity M0. It is the `D:\Robots` v1.1 parametric design:
- the same numbers as `quad_platform/sim/params/v1.yaml`: thigh 0.28 m, calf 0.18 m, wheel radius 0.100 m,
  same link masses; 64.944 kg `[WB]`.
- `rf check`: ready to train, 0 blockers, 6 gaps (rotor inertias and gains `[EST]`, no latency, no
  sensors, M0) `[MEAS]`.
- Stand gate on ovphysx: tilt 1.31°, height loss 0.20 cm, base 0.434 m, pass `[MEAS]`; the same as on
  2026-12-03.
- It trains today, but only on `RoboForge-Velocity-{Flat,Rough}-v1_wheeled_quad-v0`: robot_lab's B2-W
  rewards with our robot, the task that backed off risers. None of our behaviour terms (movement,
  climb, the split tasks) reach it.

**Blockers to train v1 on our behaviours** (flat + rough, stairs). Code only, no training:

| # | Blocker | Where | Fix |
|---|---|---|---|
| 1 | The behaviour tasks subclass robot_lab's `UnitreeB2WRoughEnvCfg`: the B2-W asset, actuators and stance come with it | `tasks/locomotion/stairs.py` | S3: `WheeledQuadEnvCfg` composed from a robot profile |
| 2 | B2-W body and joint names hard-coded: `{FL,..}_foot`, `_foot_joint`; v1 has `_wheel`, `_wheel_joint` | `movement.py`, `stair_climb.py`, `stair_stepping.py` | S1/S4: names from the profile **Climb terms, `rf climb`, `gate_spawn.py`: ✅ 2026-12-08** (`stair_climb.wheel_bodies`, from the task's `foot_link_name`); `movement.py` and `stair_stepping.py` still hard-code them |
| 3 | B2-W constants: wheel effort 20 N·m (`WHEEL_TAU_MAX`; v1's RS06 36 N·m `[3P]`), step cap 0.15 m (`STEP_CAP_M`, set for 0.70 m legs), hold yaw arm 0.3 m (half B2-W's wheelbase), stand pose | `movement.py`, `stairs.py` | S1/S4: scaled from the profile |
| 4 | Terrain sized for B2-W. v1 reach 0.46 m `[WB]` vs B2-W 0.70 m `[URDF]`; wheel radius 0.100 vs 0.113 m. The new 0.15–0.25 m risers are 33–54% of v1's reach, the same share as 0.23–0.38 m on B2-W `[EST]`. The rough top (0.24 m) is 2.4 v1 wheel radii (2.1 on B2-W) | `terrains.py` | Sky's call before v1's first stairs run (the plan's layer 3 scales terrain by leg length) **✅ Sky 2026-12-08: the realistic risers, 0.15–0.25 m, not scaled by leg length** (`v1_stairsonly_physx`) |
| 5 | Sky's stair stance: front legs pitched forward so the wheels meet a face before the body does | new | a stance target in the stairs module; not designed yet **✅ 2026-12-08** `model/stance.py`: front wheel centre under the body's front-most point (abduction housing, +0.335 m), 9.3° front thigh pitch, lead 0.045 → 0.100 m `[WB]` |
| 6 | The converted v1 has not had Sky's visual check (P1.4 gate, master board 7) | Sky | `uv run rf inspect v1_wheeled_quad` |

**Order:** the pipeline plan without the A2-W steps.
1. S1 ✅ 2026-12-08: `rf build` writes `build/profile.json` (`model/profile.py`): names, per-leg geometry
   (hip position, abduction offset, thigh, calf, wheel centre at zero), wheelbase, track, mass, wheel size
   (cylinder collision, else mesh bounds), per-role peak / continuous torque and velocity limit, stand pose.
   Gates: v1 reads its spec (0.28 / 0.18 m, 64.944 kg, wheel 0.100 × 0.055 m); B2-W reads its URDF
   (0.35 / 0.35 m, 82.42 kg, wheel 0.113 m from the mesh bounds) `[MEAS]`.
2. S3: `WheeledQuadEnvCfg`. Gates: B2-W through it equals today's robot_lab task (0 differences, as P1.3);
   v1 spawns and stands.
3. S4: port movement, climb, flat + rough and stairs-only onto the profile. Gates: B2-W versions equal
   today's configs; v1 versions build.
4. First v1 run, on Sky's go. Expect ~10 h per 10 000 iterations locally (B2-W: 9.8–11.6 h `[MEAS]`).

**First v1 task (Sky 2026-12-08), ahead of S3/S4:** "a completely flat terrain learning all 6 basic
movements. Keep it simple". `RoboForge-Velocity-Moves-<robot>-v0` (`tasks/locomotion/moves.py`): the
generic Flat task with only the command changed (forward, backward, left, right, yaw left, yaw right,
stand; one per robot per 10 s, 0.2–1.0 m/s or rad/s). It runs on robot_lab's rewards, so it needs none of
blockers 1–5. B2-W gets the same task as the reference (experiments `v1_moves_physx` / `b2w_moves_physx`).
Live per-motor torque in `rf play` (`torque_record.py`) reads both. Blocker 6 still stands: the first
playback of the v1 run is also the first look at the converted v1.

Recommendation: drop S2/S5 (A2-W). They need a D-007 exception, and the B2-W reference already gates
the composition. Sky's call.

**v1 hip and thigh to 180 N·m (Sky 2026-12-08)**, after B2-W's torque readout in `rf play` (flatrough
`model_9000` on its own grid, 144 s; stairsonly `model_9999` on stairs difficulty 0.5, 36 s):
- `robot.yaml`: hip and thigh = RobStride 04 + a 1.5:1 external stage (`transmission: 1.5`), the 180 N·m route
  from our catalog: 180 / 60 N·m peak / continuous, 14.6 rad/s no-load at 50.4 V (was 21.9), full torque held to
  7.3 rad/s, armature × 2.25 `[EST]`. Stage mass, efficiency and backlash not modelled. Knee (QDD 300 / 60) and
  wheel (RS06 36 / 11) unchanged. Stand gate on ovphysx still passes: tilt 1.34°, height loss 0.26 cm, base
  0.433 m `[MEAS]`.
- RS06 speed checked: 480 rpm ±10% no-load at 48 V `[3P]` (RobStride spec via Seeed; aifitlab, Robotics Center
  agree) = 50.3 rad/s. On the 0.100 m wheel: 5.3 m/s at 50.4 V nominal, 6.2 m/s at 58.8 V charged, 4.4 m/s at
  42 V empty; the full 36 N·m holds only to ~250 rpm (≈2.7 m/s) `[EST]`, voltage-scaled.
- **Correction:** I told Sky that holding the stand costs v1's abduction 21.5 N·m, 54% of continuous, from one
  leg's moment (weight/4 × the 0.135 m wheel offset). The stand gate measures 0.10–0.13 N·m on all four
  abduction joints `[MEAS]`: with four wheels down, sideways wheel friction carries that moment. The knees hold
  24.1–29.6 N·m at the stand `[MEAS]` (estimate was 22.0). Abduction load is set by the stance a policy picks:
  B2-W's policies hold 17–23 N·m (flatrough) and 34–66 N·m (stairs, spider stance) on average.
- **v1 continuous torque and heat, scaled from B2-W `[EST]`** (to be replaced by the v1 run's own readout).
  Scale v1/B2-W: thigh and knee by weight × reach (0.52) up to the stand-knee ratio (0.65); abduction by weight
  × hip height (0.58) up to weight × wheel offset (0.89); wheel by weight × wheel radius (0.70). From the worst
  leg's RMS. Steady heat = (RMS / continuous)² of the allowed temperature rise. Copper loss = (τ / (n·N))² / km2
  per motor (`motors.yaml`).

  | Joint (v1 rating) | Flat + rough RMS → % of cont → heat | Stairs 0.25 m RMS → % of cont → heat |
  |---|---|---|
  | Abduction (180 / 60) | 21–32 N·m → 35–54% → 12–29% | 43–65 N·m → 71–109% → 51–119% |
  | Hip pitch (180 / 60) | 24–31 N·m → 41–51% → 17–26% | 37–46 N·m → 61–77% → 38–60% |
  | Knee (300 / 60) | 34–43 N·m → 57–72% → 33–51% | 42–53 N·m → 70–87% → 49–76% |
  | Wheel (36 / 11) | 6.1 N·m → 55% → 31% | 12 N·m → 109% → 119% (a floor: B2-W's wheel is capped at 20 N·m in sim) |

  Copper loss, all 16 motors at the high scale: 264 W on flat + rough, 681 W on stairs. Overloads are bursts:
  from the datasheet overload points (RS04 50 N·m for 300 s, RS06 17 N·m for 200 s) a first-order time constant
  of ~290–370 s `[EST]`, so 109% of continuous takes ~7–10 min to reach the limit from flat-duty heat, against
  ~36 s for the flight in the readout (the hard-burst points, 120 N·m for 10 s and 36 N·m for 4 s, fit 41–85 s:
  one time constant flatters short, hard overloads). Peaks: B2-W hit its caps (clipped up to 10% of steps on stairs), so
  scaled peak needs are floors: abduction 116–178, hip pitch 104–130, knee 166–208, wheel 14 N·m. At 120 N·m
  the hip and thigh were under the abduction floor; 180 covers it. Ratings are at an unstated ambient: at 45 °C
  the continuous falls ~11–14% (winding limit 100–120 °C assumed) `[EST]`.

**Gaps that do not block training, but block trusting v1's numbers:**
- Masses and inertias are M0: lumped or section estimates; 19 of 38 `robot.yaml` numbers are `[EST]`.
  M1 needs the SolidWorks export: N4 (SolidWorks version) is unanswered, the P1.C conventions are not
  agreed, and the P1.6 importer is not built.
- Actuators (P3 ⬜):
  - rotor inertias `[EST]` (armature rests on them), friction and damping `[EST]`, no latency;
  - no continuous or thermal limit: the knee's 300 N·m peak is available indefinitely in the sim
    against 60 N·m continuous `[3P]`. G4.2 requires the thermal state never to saturate, so P3's
    thermal model gates G4.2.
- Model validation (P2 ⬜): G2.1–G2.3; the wheel roll test is master board 4.
- Sensors (P1.5 ⬜): blind only. That is enough for these two tasks (both B2-W policies were blind);
  perceptive stairs need P1.5 and P6 (N5, camera).
- Hardware candidates need ≥ M3 (D-004).

## Robot contract

Implemented and enforced in [`src/roboforge/model/contract.py`](../src/roboforge/model/contract.py):
- joints `{FL,FR,RL,RR}_{hip,thigh,calf,wheel}_joint`
- free-floating `base` with an `imu` site
- explicit `<inertial>` on every body
- an actuator and armature > 0 on every leg joint

Humanoid joint map: ⬜, to be defined in P9.

## Fidelity levels

| Level | Model content | Gate to enter |
|---|---|---|
| M0 | Parametric spec, lumped / section inertia | contract passes |
| M1 | SolidWorks mass properties | G1.2 |
| M2 | M1 + every link weighed `[MEAS]` | masses within ±2% of the scale `[EST]` |
| M3 | M2 + actuator models fitted to bench data | G3.3 |
| M4 | M3 + whole-robot sysid from logs | P8 refit |

**Only ≥ M3 policies are hardware candidates** (master D-004).

## P1 plan — robot package → Isaac Lab (adopted 2026-11-16, master D-014)

How robot_lab makes a URDF trainable, and what we supply for each layer:

| Layer | robot_lab (B2-W) | Ours |
|---|---|---|
| 1. URDF + meshes | `b2w_description.urdf` | SolidWorks export (M1) or the parametric spec (M0) |
| 2. URDF→USD converter settings | `UrdfFileCfg` in `assets/unitree.py`; mesh collisions become **convex hulls** by default | Generated from `robot.yaml` (collision overrides: wheel = cylinder) |
| 3. `ArticulationCfg`: start pose, soft limits, actuator groups | `DCMotorCfg` / `ImplicitActuatorCfg`, hand-typed values | **Motor catalog** `robots/motors.yaml` → `model/actuation.py` |
| 4. Task config: body/joint names, action/obs scales, DR, rewards | `rough_env_cfg.py` per robot | Names from the robot contract; weights from `experiments/*.yaml` |

Gaps in robot_lab's B2-W we close as data arrives: no armature, no joint friction, no latency,
DCMotor torque-speed line only (no continuous/thermal limit), IMU = perfect root state + uniform
noise, polygon (convex-hull) wheel collision.

| Step | What | Gate | Status |
|---|---|---|---|
| P1.1 | Motor catalog + Isaac Lab field mapping + `rf motors` | Presets rebuild robot_lab's actuator cfgs field for field (7 robots + G1 legs) | ✅ |
| P1.2 | Robot package schema (`source/` + sidecar) + `rf check` (BLOCKER / TRAINING / FIDELITY) | v1 and a vendor URDF report correctly | ✅ |
| P1.3 | `rf build`: URDF writer for v1, collision overrides, `articulation_cfg(robot)`, generic `RoboForge-Velocity-*-<robot>` task | **B2-W rebuilt through our package spawns with identical joint/actuator properties**; v1 spawns and holds its stand on both engines | ✅ 2026-12-03 (both gates on newton_mjwarp and ovphysx; see below) |
| P1.4 | `rf inspect`: Newton GL on the converted model (collision/CoM/inertia/joints), motor picker, readiness list, stand-hold torque vs continuous/peak | Sky's visual check | 🟨 built 2026-12-03; waiting on Sky's check (see below) |
| P1.5 | Sensor block: IMU / camera / LiDAR, any number of units, blank allowed, `off/log/on+dropout` per experiment | — | ⬜ |
| P1.6 | SolidWorks import + `rf import-edits` (URDF-Forge edits → `overrides:`) | First export (N4) | ⬜ |

Nothing here trains a policy (master rule 8).

## Robot packages and `rf check` (P1.2)

- **The package.** `robots/<name>/robot.yaml` is the sidecar; schema in
  `src/roboforge/model/package.py`. There are two kinds:
  - **parametric** (v1): the sidecar holds the geometry and masses.
  - **urdf**: `source.urdf` points at a URDF we never edit. That is a SolidWorks export in
    `source/`, or `robot_lab:<path>` for a vendor model.
- **The sidecar adds** contract roles (regex → joints), actuators (motor or preset), start pose,
  collision overrides, `imu_link`, `latency_ms` and `sensors`. A blank value means "not known".
- **`uv run rf check [robot ...]`** reports three classes of finding and exits 1 on any blocker:
  - **BLOCKER:** broken tree or loops, missing or unphysical inertia, missing or unreadable mesh,
    a joint without an actuator, a role that doesn't match one joint per leg, no start pose,
    a start angle outside its limits, untagged numbers, no URDF.
  - **TRAINING:** `[EST]` rotor inertia, `[EST]` gains, preset settings, no armature or friction,
    convex-hull wheel, no latency, no sensors, massless fixed links, joints defaulting to 0 rad.
  - **FIDELITY:** the level (M0–M4 or vendor) and the next measurement.
- **It does not judge physics.** It checks the description is complete and consistent; spawning and
  stand-hold are the P1.3 and P1.4 gates.
- **Current results:**
  - `unitree_b2w`: ready, 6 gaps, 82.42 kg `[URDF]`.
  - `v1_wheeled_quad`: ready once built, 6 gaps, M0.

## `rf build` and generic tasks (P1.3)

- **`uv run rf build [robot ...]`** writes `robots/<name>/build/`:
  - parametric: `<name>.urdf` plus `model.xml` / `model_scene.xml` for MuJoCo tools, all from
    one spec;
  - urdf: a copy of the source with absolute mesh paths and the sidecar's collision overrides,
    e.g. `collision: {wheel: {shape: cylinder, radius, width}}` replaces the convex-hull wheel.
- **The v1 URDF leaves out** armature, friction and gains: those live in the actuator config
  (`robot_cfg.articulation_cfg`), as in robot_lab.
- **`RoboForge-Velocity-{Flat,Rough}-<robot>-v0`** exists for every wheeled package that is
  built.
  - It is robot_lab's B2-W task: same rewards, observations, terrain and curriculum.
  - What changes is the robot: the converted URDF, actuators per role from the catalog, the start
    pose, and names taken from the built URDF.
  - Reward weights stay robot_lab's until an experiment changes them.
- **Spawn gates** (`scripts/gate_spawn.py`, headless, 2–4 envs; safe while training runs):
  - `props` dumps the spawned robot and the task config with randomisation off; `compare` diffs
    two dumps. B2-W through our package vs robot_lab's own task: **0 differences** on
    newton_mjwarp and ovphysx.
    - Checked the check: it catches a 0.01% mass change and a single reward weight.
  - `stand`: zero actions for 5 s. Pass = tilt < 5° `[CFG]`, no sinking after settling
    (< 1 cm `[CFG]`), no leg joint on a soft limit, and every leg joint held by its actuator
    (static error = τ/Kp within 0.01 rad `[CFG]`).
    - The size of the sag is reported, not gated: it measures the gains.

| Robot, engine | Tilt | Calf sag (τ) | Hip splay | Height loss after settling | Result |
|---|---|---|---|---|---|
| v1, newton_mjwarp | 0.83° | 0.12–0.16 rad (20–25 N·m) | ±0.04–0.05 rad | 0.82 cm | ✅ |
| v1, ovphysx | 1.31° | 0.16–0.17 rad (25–27 N·m) | ±0.002 rad | 0.20 cm | ✅ |
| B2-W (robot_lab's own settings), newton_mjwarp | 17.6° | 0.12–0.45 rad (19–72 N·m) | ±0.003–0.03 rad | −0.36 cm (rose) | reference only |

All values in the table are `[MEAS]`, from 4 envs and 250 steps of 20 ms, on 2026-12-03.
- **Gains are B2's 160 / 5 `[EST]`.** v1's calf sag is 0.12–0.17 rad at these gains. Under a
  zero-action command robot_lab's own B2-W does worse, so a policy is expected to correct with
  its action offsets. Stiffer gains are a choice for Sky; `rf inspect` (P1.4) will show the
  stand torque against continuous and peak.
- **Engine difference:** newton_mjwarp lets the hips splay about 25× more than ovphysx.
  - This is lateral wheel contact, the same area as the PhysX speed gap (G2.3).
  - To be pinned with a cylinder wheel collision override.

## `rf inspect` (P1.4)

- **`uv run rf inspect <robot>`** opens the robot that Isaac Lab trains in Newton's viewer:
  the built URDF converted to USD, catalog actuators, robot_lab's flat task, one robot, zero
  actions, randomisation off.
  - Collision shapes, centres of mass and joint axes are on at start. Isaac Lab's own panel
    toggles them and the inertia boxes.
- **The "RoboForge inspect" panel:**
  - stand load per joint against continuous and peak torque, as a mean over the last second;
  - spawned body masses and inertias against the built URDF;
  - a motor picker;
  - the `rf check` list.
- **Motor picker:**
  - Choosing a motor shows an instant what-if against the measured stand torque.
  - "Respawn with these motors" writes a copy of the package to `build/whatif/`, rebuilds it
    and relaunches. `robot.yaml` is never written; the panel prints the line to change.
  - Also from the command line: `--motor calf=robstride_04`.
- **v1 mass caveat:** only the wheel motor's mass follows the catalog (`wheel_body_mass`).
  The hip, thigh and knee motor masses are typed into `mass:`, so a swapped motor there
  changes limits, armature and friction but not mass. The what-if says so.
- **`--report`** prints the same numbers without a window.
- **Massless placeholder links** (below 1e-6 kg `[CFG]`; B2-W has seven at about 4e-15 kg)
  are not compared for inertia. The engine gives them a placeholder, and `rf check` already
  reports them.

| Robot | Worst stand load per role (zero actions) | Masses vs URDF |
|---|---|---|
| v1 | calf 25.6 N·m = 43% of 60 cont `[3P]`; hip 9.0 = 23% of 40; thigh 5.2 = 13% of 40; wheel ≈ 0 | 64.944 kg, every body ✅ |
| v1, what-if knee = RS04 | calf 26.5 N·m = 66% of 40 cont `[3P]`, 22% of peak (knee motor mass not swapped) | ✅ |
| B2-W (robot_lab settings) | thigh 60.4 N·m, calf 71.5 N·m = 30% / 22% of peak; no continuous rating (preset) | 82.420 kg, every body ✅ |

Loads are `[MEAS]` in the sim on newton_mjwarp, 2026-12-03, at the estimated gains.
- **Gate:** Sky's visual check of the window: model, overlays, panel, respawn.

## Motor catalog — `robots/motors.yaml`

- **Physical motors** (datasheet, at the motor output): `robstride_04` (hip, abduction),
  `qdd_s100_300` (knee), `robstride_06` (wheel hub); `maxon_hej_50`, `maxon_hej_70`, `maxon_hej_90` (candidates,
  not picked). Joint limits, armature `(n·N)²·J_rotor` (or `n²·inertia_out`) and friction derive from
  them. Blank fields stay blank and are reported, never defaulted.
- **Presets** (robot_lab v3.0.0 sim settings, `[CFG]`): Unitree A1, Go2, Go2-W, B2, B2-W wheel,
  G1 motor classes (7520-14, 7520-22, 5020, 4010), Deep Robotics M20 and Lite3. For robots whose
  masses come from their own URDF; a parametric spec refuses them (no motor mass).
- A joint is `{motor: …, transmission, model: dc_motor|implicit, gains}` or `{preset: …}`.
  Gains are `{stiffness, damping}` or robot_lab's G1 rule `{natural_freq_hz, damping_ratio}`.
- `rf motors [--robot v1_wheeled_quad]` prints the catalog and the Isaac Lab fields per joint.
- **Wheel hub: RobStride 06** (Sky, 2026-12-03: a realistic catalogue motor, not a final pick).
  Source: RobStride's own product specification document (2025-06-26, RS06 page).
  - 36 N·m peak and 11 N·m rated `[3P]`, 480 rpm no-load at 48 V, 9:1, 621 g, 88 × 88 × 49 mm.
  - Kt 1.1 N·m/Arms, R_line 0.23 Ω. The rotor inertia is unpublished (`[EST]` 1.5e-4 kg·m²).
  - Its 48 V torque-speed curve holds 36 N·m to at least 250 rpm. The new `vel_peak` field
    carries that corner, so Isaac Lab's DCMotor is flat to the corner and linear to no-load
    (`saturation_effort` 75.1, effort limit 36).
  - At the 50.4 V sim bus `[WB]`:
    - 36 N·m up to 2.75 m/s.
    - 15.8 N·m at 4.17 m/s.
    - 5.28 m/s free; 6.16 m/s at 58.8 V.
  - Compared with the placeholder (25 N·m, 6.3 m/s, 0.65 kg): more torque, slower top end,
    29 g lighter per wheel. v1 total is now 64.944 kg `[WB]`.
  - Not published: the bearing's radial-load rating. The motor carries the wheel load directly.
- **Confirmed by Sky 2026-12-03** (the motor question list; every default accepted):
  - RS04's 200 rpm is no-load.
  - QDD 300: 106 rpm is no-load; no voltage scaling (quote voltage unknown).
  - QDD: natural cooling, 60 N·m continuous.
  - The RS04 brake is not modelled.
  - Rotor inertias stay `[EST]`.
  - The QDD's 300 N·m is available in sim; the stand-hold test flags time spent above continuous.
  - Sim bus 50.4 V.
  - MIT-mode PD on the legs, velocity loop on the wheels, 50 Hz policy, no latency model.
  - Leg gains kp 160 / kd 5 (robot_lab B2-W).
  - 1:1 knee and wheel transmissions.
  - Older motors from the bench were not ported: detailed data for them is not available online.
- **RS04 curve corner adopted** (Sky, 2026-12-03). The datasheet's 48 V curve holds 120 N·m flat to
  ~100 rpm, then falls linearly to 0 at 200 rpm. The DCMotor now follows it: `saturation_effort`
  240.5 and effort limit 120. At the 50.4 V sim bus `[WB]`, 120 N·m is available to 11.0 rad/s. The
  old straight line gave 60 N·m at 100 rpm, half the datasheet value. Hip and thigh have more torque
  at speed than in any earlier run; earlier B2-W runs are unaffected (they use robot_lab presets).
- **maxon HEJ 50 / 70 / 90 added** (Sky 2026-12-08: compare with RobStride), from maxon's Jun 2026 datasheets
  `[3P]` (sources in `motors.yaml`; where the landing-page table differs, the datasheet wins: HEJ 50 is 28 N·m and
  0.53 kg, HEJ 70 is 63 N·m, 1.04 kg and 17.8 rad/s).
  - maxon publishes no gear ratio or rotor inertia, but does publish the total inertia at the joint and the
    backdriving torque. Two new optional fields take them: `inertia_out` (armature = n²·inertia_out, used first)
    and `friction_out` (replaces the Katz `[EST]` friction, which needs N and efficiency).
  - Continuous is rated with stated conditions (indefinitely, no forced air, free space, 2 rad/s, 25 °C):
    39 / 43 / 54% of peak. RobStride's "rated" is 31–33% of peak, conditions not stated.
  - Corner: the datasheet curve is concave, the DC model is a line; `vel_peak` puts the line through a listed
    48 V operating point, conservative elsewhere (HEJ 90 gives 74 N·m at 8 rad/s against a listed 100).
  - Also recorded: stall loss tables, winding thermal resistance and time constant, fatigue impact ratings
    (HEJ 90: 12e6 at 180 N·m, 1e3 at 320), lifetime hours, bearing ratings, backlash 0.5°.
- **What-if on v1** (CPU; limits `[WB]` at the 50.4 V bus against the `[EST]` demand scaled from B2-W in the heat
  table above; motor mass per unit, not applied to the model):

  | Joint | Motor | Peak / cont N·m | No-load / corner rad/s | τ at 8 rad/s | Armature kg·m² | Friction N·m | kg | Stairs RMS, % of cont | Peak ÷ scaled peak floor |
  |---|---|---|---|---|---|---|---|---|---|
  | Abduction | RS04 × 1.5 | 180 / 60 | 14.6 / 7.3 | 163 | 0.082 `[EST]` | 4.4 `[EST]` | 1.42 + stage | 72–108% | 1.01–1.55 |
  | Abduction | HEJ 90 | 140 / 75 | 10.9 / 6.1 | 85 | 0.045 | 1.5 | 2.006 | 57–87% | 0.79–1.21 |
  | Hip pitch | RS04 × 1.5 | 180 / 60 | 14.6 / 7.3 | 163 | 0.082 `[EST]` | 4.4 `[EST]` | 1.42 + stage | 62–77% | 1.38–1.73 |
  | Hip pitch | HEJ 90 | 140 / 75 | 10.9 / 6.1 | 85 | 0.045 | 1.5 | 2.006 | 49–61% | 1.08–1.35 |
  | Knee | QDD 300 | 300 / 60 | 11.1 / – | 84 | 0.162 `[EST]` | 8.7 `[EST]` | 1.675 | 70–88% | 1.44–1.81 |
  | Knee | HEJ 90 | 140 / 75 | 10.9 / 6.1 | 85 | 0.045 | 1.5 | 2.006 | 56–71% | 0.67–0.84 |
  | Knee | HEJ 90 × 1.5 | 210 / 112.5 | 7.3 / 4.1 | 0 | 0.101 | 2.25 | 2.006 + stage | 37–47% | 1.01–1.27 |
  | Wheel | RS06 | 36 / 11 | 52.8 / 27.5 | 36 | 0.012 `[EST]` | 0.5 `[EST]` | 0.621 | 109% | 2.57 |
  | Wheel | HEJ 50 | 28 / 11 | 22.1 / 13.2 | 28 | 0.0056 | 0.8 | 0.53 | 109% | 2.00 |
  | Wheel | HEJ 70 | 63 / 27 | 18.7 / 8.4 | 63 | 0.0112 | 1.0 | 1.04 | 44% | 4.50 |

  - HEJ 90 on abduction and hip pitch: cooler and a third of the friction, but half the torque at 8 rad/s and
    none above 10.9 rad/s; its 140 N·m is under the top of the abduction peak floor (178). +0.59 kg per motor
    before the RS04 stage's mass (not modelled), +4.7 kg on all eight.
  - Knee: HEJ 90 direct is short on peak; with a 1.5:1 stage it has the peak but 7.3 rad/s no-load (QDD 11.1).
  - Wheel: HEJ 50 / 70 reach 2.2 / 1.9 m/s on the 0.100 m wheel. Keep RS06.
  - Deciding unknown: v1's joint-speed demand. `rf play` records torque, not speed. Price: not published.
- **Correction (rule 2 fallback):** maxon's measured nominal is 39–54% of peak, so the 55% fallback
  (`torque_record.CONT_FRACTION`, CLAUDE.md rule 2) sits at or above the top of real data. B2-W's "% of
  continuous" readouts in `rf play` use it and are likely optimistic; v1's use catalog ratings and are not affected.
- Open items:
  - Overload tables (RS04, RS06) are recorded as comments in `motors.yaml`; they feed the P3
    thermal limit.

## SolidWorks → model (P1.C) — CAD conventions for Sky

- [ ] Agree these conventions (one-time), then export:
  1. One sub-assembly per link, named per the contract (`base`, `FL_hip`, `FL_thigh`, …).
  2. A named reference coordinate system at each joint origin, with the joint axis as a named reference axis.
  3. Assign a material on **every** part. SolidWorks silently uses 1000 kg/m³ otherwise, and the importer will reject unassigned parts.
  4. Purchased parts (motors, battery, electronics): use **Override Mass Properties** with datasheet mass and CoM.
  5. Base frame X forward, Z up (SolidWorks defaults to Y-up; set it in the exporter). Units m.
- [ ] Export with the SolidWorks URDF Exporter 1.6.1 (MIT). If it fails on our SolidWorks version, fall back to our own pywin32 extractor (see [tools/](../tools/TRACKER.md)).
- [ ] Create `robots/v1_wheeled_quad_cad/`: `source/` (URDF + STL) + `robot.yaml` sidecar (actuators, collision primitives, sensors) → M1.

## Hardware data the models can consume (format contracts, not a schedule)

| Data | Raises fidelity to | Minimum content |
|---|---|---|
| Link weights | M2 | Per-link mass; CoM by suspension if practical |
| Actuator bench, per motor type | M3 | Torque vs current; torque-speed corners at 50.4 V and 58.8 V; slow-sweep friction; step responses at deployment kp/kd; winding temperature vs time at constant torque |
| Control-loop latency | M3 | Timestamped command-out vs motion onset |
| IMU / encoder static logs | M3 | ≥ 10 min stationary |
| Robot logs (MCAP) | M4 | Suspended-leg swings, standing, rolling |

## Known model limits (v1, M0)

- Inertias are section/lumped estimates. CAD replaces them at M1.
- Hub motor is RobStride 06 from its datasheet; the curve corner was read off the plot (±1 N·m, ±10 rpm).
- Rotor inertias are `[EST]` for all motors, and armature depends on them directly.
- The 1:1 knee transmission (belt or link) is modelled rigid: no compliance, no backlash.
- Friction and damping are `[EST]` placeholders until bench data.

## Done

- 2026-12-08 v1 stairs-only task ready (Sky): b2w_stairsonly_physx on v1 through the generic layer, realistic risers, the front-pitched stair stance (`model/stance.py`); readiness blockers 4 and 5 closed, 2 closed for the climb terms. On PhysX the stance holds (front wheels +0.335 m, front pair 43.8% vs 48.0% in the stand pose) `[MEAS]`. Experiment `v1_stairsonly_physx` waits for Sky's go. Tests 183.

- 2026-12-08 maxon HEJ 50 / 70 / 90 in the motor catalog (Sky); new optional fields `inertia_out` and
  `friction_out` for suppliers that publish the joint-side values; CPU what-if on v1 (catalog section). Tests 176.
- 2026-12-03 P1.2 robot packages + `rf check`.
  - New modules: `model/urdf.py` (standard-library URDF reader), `model/package.py`, `model/check.py`.
  - New `robots/unitree_b2w/` package.
  - Tests: v1, B2-W, and a synthetic URDF broken 10 ways (each yields its blocker).
- 2026-12-03 Wheel hub motor: RobStride 06 from RobStride's specification document replaces the
  `wheel_hub` placeholder. Added `vel_peak` (torque-speed corner) to the catalog and the DCMotor
  mapping. Fixed the `km2` formula label (it is R_line, not R_phase; the values were right).
  Recorded Sky's motor answers. v1 rebuilt (64.944 kg, contract passes); tests 27/27.
  RS04 then got its datasheet corner too (100 rpm), on Sky's go.
- 2026-11-16 P1.1 motor catalog.
  - `robots/motors.yaml`: v1's motors moved out of `robot.yaml`, plus 16 robot_lab presets.
  - `model/motors.py` loads it; `model/actuation.py` maps it to Isaac Lab actuator fields.
  - `rf motors` prints it.
  - v1 build unchanged: 65.060 kg, same armatures, contract passes.
  - Tests 26/26: catalog provenance; mapping; blank data reported; robot_lab equivalence.
- 2026-11-12 `v1_wheeled_quad/robot.yaml`: cleaned from the earlier parametric spec.
  - Contract joint names.
  - Motor-derived joint limits.
  - Supplier prices removed.
  - Every number tagged (test-enforced).
