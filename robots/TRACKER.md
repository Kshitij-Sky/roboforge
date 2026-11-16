# robots/ — sub-tracker (robot models, contract, fidelity)

← [Master tracker](../TRACKER.md) · One folder per robot: `robot.yaml` (or a CAD export) plus
`build/`, which is generated and never hand-edited.

## Robot inventory

| Robot | Source | Fidelity | Contract (G1.1) | Notes |
|---|---|---|---|---|
| `v1_wheeled_quad` | parametric `robot.yaml` | **M0** | ✅ | 65.06 kg; 1:1 knee, hub wheels, no closed loops |
| Unitree B2-W | robot_lab v3.0.0 (dependency) | vendor | n/a (robot_lab cfg) | P4 bring-up reference |
| Unitree Go2-W | robot_lab v3.0.0 (dependency) | vendor | n/a | Real-robot deploys exist via rl_sar |
| Unitree G1 | robot_lab / Isaac Lab | vendor | n/a | P9 humanoid check |

Vendor models are used through robot_lab and never copied here (master D-007).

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
| P1.2 | Robot package schema (`source/` + sidecar) + `rf check` (BLOCKER / TRAINING / FIDELITY) | v1 and a vendor URDF report correctly | ⬜ |
| P1.3 | `rf build`: URDF writer for v1, collision overrides, `articulation_cfg(robot)`, generic `RoboForge-Velocity-*-<robot>` task | **B2-W rebuilt through our package spawns with identical joint/actuator properties**; v1 spawns and holds its stand on both engines | ⬜ |
| P1.4 | `rf inspect`: Newton GL on the converted model (collision/CoM/inertia/joints), motor picker, readiness list, stand-hold torque vs continuous/peak | Sky's visual check | ⬜ |
| P1.5 | Sensor block: IMU / camera / LiDAR, any number of units, blank allowed, `off/log/on+dropout` per experiment | — | ⬜ |
| P1.6 | SolidWorks import + `rf import-edits` (URDF-Forge edits → `overrides:`) | First export (N4) | ⬜ |

Nothing here trains a policy (master rule 8).

## Motor catalog — `robots/motors.yaml`

- **Physical motors** (datasheet, at the motor output): `robstride_04`, `qdd_s100_300`,
  `wheel_hub` (placeholder). Joint limits, armature `(n·N)²·J_rotor` and friction derive from
  them. Blank fields stay blank and are reported, never defaulted.
- **Presets** (robot_lab v3.0.0 sim settings, `[CFG]`): Unitree A1, Go2, Go2-W, B2, B2-W wheel,
  G1 motor classes (7520-14, 7520-22, 5020, 4010), Deep Robotics M20 and Lite3. For robots whose
  masses come from their own URDF; a parametric spec refuses them (no motor mass).
- A joint is `{motor: …, transmission, model: dc_motor|implicit, gains}` or `{preset: …}`.
  Gains are `{stiffness, damping}` or robot_lab's G1 rule `{natural_freq_hz, damping_ratio}`.
- `rf motors [--robot v1_wheeled_quad]` prints the catalog and the Isaac Lab fields per joint.
- Open items:
  - Is RS04's 20.9 rad/s no-load or rated speed? The DC model treats it as no-load.
  - The QDD 300 and the hub motor have no quote voltage, so no speed scaling to 50.4 V.
  - v1 leg gains are robot_lab's B2-W values `[EST]`, not tuned for v1.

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
- Hub motor `wheel_hub` is a placeholder (`[EST]`/`[WB]` values); the real motor is not selected.
- Rotor inertias are `[EST]` for all motors, and armature depends on them directly.
- The 1:1 knee transmission (belt or link) is modelled rigid: no compliance, no backlash.
- Friction and damping are `[EST]` placeholders until bench data.

## Done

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
