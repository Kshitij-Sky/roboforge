# src/roboforge/ — sub-tracker (model · P3 actuators/sensors · P4 tasks · P5 eval · P6 depth · P9 humanoid)

← [Master tracker](../../TRACKER.md) · The Python package. `model/` must never import Isaac
Lab; everything else may.

| Module | Phase | Status |
|---|---|---|
| `model/` | P1 source A: spec, parametric MJCF, robot contract | ✅ (M0) |
| `actuators/` | P3 | ⬜ |
| `sensors/` | P3 / P6 | ⬜ |
| `tasks/locomotion/` | P4 / P6 | 🟨 stairs tasks (blind, front-reach stance 2026-12-04); generic `RoboForge-Velocity-{Flat,Rough}-<robot>-v0` (P1.3) and `-Moves-` (six basic movements on a plane, `moves.py`, 2026-12-08); robot_lab's contact friction on Newton (`terrains.robot_lab_friction`, 2026-12-04) |
| `cli.py` `runs.py` `play.py` `evaluate.py` `climb_measure.py` `isaac_session.py` | `rf` experiment tool: train/runs/play/eval/climb/compare | 🟨 implemented; awaiting Sky's visual check |
| `torque_record.py` | `rf play` "Motor torque" panel: per motor now / mean / RMS / peak / asked, limit, continuous, clip %; saved to `<run>/eval/` | 🟨 2026-12-08, smoke-tested headless on both robots; the panel awaits Sky's look |
| `eval/` | P5 | 🟨 speed sweep in `evaluate.py`; stair flights per riser in `climb_measure.py` (`rf climb`); scenario suite later |

## P3 — Actuator and sensor models

Approach:
- Explicit Isaac Lab actuator classes (`use_newton_actuators=False`), so **identical Python runs on both engines**.
- The native Newton path fixes the delay (no per-episode randomization).
- MuJoCo-Warp does not enforce `joint_velocity_limit`; the speed limit lives in our torque-speed envelope.

- [ ] Driver PD (MIT law τ = kp(q*−q) + kd(q̇*−q̇) + τ_ff) at the physics rate.
- [ ] Four-quadrant torque-speed envelope from `tau_peak`, `vel_max` and bus voltage (50.4 V nominal / 58.8 V charged).
- [ ] Coulomb + viscous friction (from `robot.yaml`, `[EST]` until bench).
- [ ] Command delay randomized per episode in [0, d_max]; d_max = 20 ms `[EST]` until measured.
- [ ] **Thermal model**: winding RC with P_cu = (τ / (N·η))² / km2, derated toward T_max. Calibrated so steady state at `tau_cont` lands on T_max, which makes continuous torque a simulated constraint.
- [ ] Sensors: IMU noise / bias walk / latency; encoder quantization (14-bit `[3P]`) and noise.

| Gate | Criterion `[EST]` |
|---|---|
| G3.1 | Unit tests reproduce stall torque and no-load speed within 2%; thermal steady state at `tau_cont` hits T_max within 5% |
| G3.2 | Same state input gives bit-identical torque on both backends |
| G3.3 | With bench data: step-response fit RMSE ≤ 5% of step size; latency identified → fidelity M3 |

## P4 — Blind wheeled-legged locomotion

- [ ] Run robot_lab `RobotLab-Isaac-Velocity-{Flat,Rough}-Unitree-B2W-v0` unchanged on `newton_mjwarp`. This is the baseline.
  - robot_lab's B2-W config sets no armature; expect MuJoCo-Warp to need it.
- [x] Task for v1: the generic `RoboForge-Velocity-{Flat,Rough}-v1_wheeled_quad-v0` (P1.3), robot_lab's
  wheeled velocity env with our robot.
  - v1 asset from the built URDF (`robots/v1_wheeled_quad/build/v1_wheeled_quad.urdf`), per D-014.
  - Our P3 actuators.
  - Actions: 12 leg position targets + 4 wheel velocity targets.
- [ ] Domain randomization: friction, mass and CoM offset, motor strength, kp/kd, delay, pushes; terrain curriculum.
  - On Newton, randomize **terrain** friction (or lower terrain μ). Isaac Lab #8869: max-combine makes robot-friction DR a no-op.
- [ ] Command ranges up to the real robot's rated speed. robot_lab defaults to ±1 m/s; see benchmarks B4.
- [ ] Rewards stay config-only: one term per function, weights in config, per-term sums logged.

| Gate | Criterion `[EST]`, recalibrated against the B2-W baseline |
|---|---|
| G4.1 | B2-W: flat tracking RMSE ≤ 0.15 m/s at 1 m/s; falls ≤ 2% of 20-s episodes at terrain level ≥ 5; 3 seeds |
| G4.2 | v1: same, and thermal state never saturated over the eval set |

## P5 — Cross-engine evaluation harness

- [ ] Fixed scenario suite, runnable on any backend: command sweep, terrain levels, pushes, held-out DR.
  - Metrics: tracking RMSE, fall rate, cost of transport, joint torque RMS/peak, thermal headroom, slip.
  - Output: an HTML report.
- [ ] Policy transfer per Isaac Lab's procedure: explicit `joint_ordering` / `body_ordering`, identical MDP.
- [ ] Calibrate first: train Isaac Lab's Go2 on `newton_mjwarp`, evaluate on `ovphysx`, record degradation Δ_ref.
- [ ] Port quadrrl's Fair-Morph idea: matched reward weights and agents for v1 vs B2-W vs Go2-W comparisons.

**G5:** degradation on the second engine ≤ max(1.5·Δ_ref, 20%) in tracking RMSE; fall rate +≤ 5 pp `[EST]`.

**"Too complicated" rule:** if the v1 model cannot be made equivalent in PhysX after one
bounded attempt (G2.3 fails structurally), drop the PhysX rung for that robot. Replace it with
sim-in-the-loop (P7) plus a ±30% out-of-range parameter stress test, and log the decision in
the master tracker.

## P6 — Depth perception (after G4.2)

- [ ] Teacher = P4 policy + privileged height scan (Warp ray caster, works on both backends).
- [ ] Student = proprioception history + depth, trained by RSL-RL distillation. Defaults from Isaac Lab's G1 depth policy: 64×38 depth, 87° × 58.8° FOV, 3-frame stack.
- [ ] Depth noise model on from the start; camera pose and FOV from Sky's camera choice (master N5).

**G6:** student ≥ 90% of the teacher's terrain success with noise on, on both engines `[EST]`.

## P9 — Humanoid generality check (later)

- [ ] Run robot_lab's G1 velocity task through our robot folder, contract and eval harness. Proves nothing in `model/`, `eval/` or `deploy/` is quadruped-locked.

## Done

- 2026-12-17 Removed never-run task code: `real_range.py` (`RoboForge-Velocity-Flat-B2W-RealRange-v0`) and `B2WStairsPerceptiveEnvCfg` (`RoboForge-Velocity-Stairs-B2W-Perceptive-v0`). A perceptive actor comes back through P6 on the generic tasks.

- 2026-12-11 v1 zero-command hold (Sky): `tasks/locomotion/hold.py` (`hold_motion`: base speed + 0.3 m × yaw rate at zero command, upright-gated; released after 2 s at a body tilt of 40° or more, the first 0.1 m/s free; `Curriculum/hold/*` read-outs; pure `motion_excess`, `hold_bins`, `hold_rates` tested). `generic.py` AllTerrainHold (AllTerrain + hold.apply, posture at full weight, no ramp), registered for v1. `movement.py`: `tilt_timer`; `hold_step(release=...)` lets the anchor follow; MoveState reads `move_hold_free_tilt_deg` / `move_hold_free_after_s` (off by default: AllTerrain and B2-W unchanged). `scripts/stop_probe.py` (stop mid-flight: travel, dz, pitch, height, hold torque, per-term rewards) and `scripts/creep_probe.py` (zero command on a plane: speed, wheel targets and torque, leg offsets). Tests: 208.

- 2026-12-10 v1 all-terrain (Sky): `tasks/locomotion/all_terrain.py` (`apply`: the all-terrain grid, movement.py's terms at b2w_move_physx's weights, `hip_straight` and `hip_splay_turn_free`, `upward_stairs`; pure `turning`, `straight`, `upright_pitch_free` tested), `generic.py` AllTerrain (StairsPose + all_terrain.apply, parametric only; `move_hold_settle_s` and `move_wheel_tau_max` from the actuator cfg on the class), registered for v1. `movement.MoveState` reads the task's wheel links and joints (`wheel_joints`; robot_lab's B2-W `_foot` names unchanged) and an optional `move_wheel_tau_max` (B2-W keeps 20 N·m). `pose.posture` takes `from_weights` (`ramped_weight`: each term from its own start). `scripts/leg_probe.py`: per-leg splay, thigh / calf offset and hip / thigh / calf torque by phase on the climb grid, body pitch, posture-exempt share, splay against calf torque per tile type, the yaw mechanism (wheel-spin spread, sideways drag, wheels in the air, non-diagonal lifts), the stop. Tests: 202.

- 2026-12-09 `pose.posture` curriculum term (StairsPose and StairsPoseRamp): ramps the height and hip-splay weights (`ramp_scale`; StairsPoseRamp 0 → full over 4000 iterations, StairsPose full throughout) and logs `Curriculum/posture/{scale, height_dev_m, height_rms_m, hip_dq_rad}` over upright robots (`posture_readout`, no GPU sync). Task StairsPoseRamp registered for v1. Tests: 195.

- 2026-12-09 `moves.terrain_levels_moves` (StairsPose's terrain curriculum): the six-move command accumulates each episode's commanded travel and the travel achieved along it (`travel_step`), and a robot is demoted below half of it (`level_moves`); Isaac Lab's read only the command at the reset and never demoted after a yaw or stand move. Tests: 191.

- 2026-12-09 v1 stairs with the stance held (Sky): `tasks/locomotion/pose.py` (`apply`: the six-move command, robot_lab's `base_height_l2` on the 1.6 x 1.0 m height scan at 0.42 m, `hip_splay_l1` never exempt, `stand_still_motion` at zero command; pure `still_motion` and `upright_scale` tested), `generic.py` StairsPose (StairsOnly + pose.apply, parametric only), registered for v1; `scripts/posture_probe.py` (height above the scan mean, |dq| by joint group, drift after a stop and from launch). Tests: 188.

- 2026-12-08 v1 stairs-only task (Sky): `model/stance.py` (stair stance: front wheel centre under the body's front-most collision point by IK at the stand hip height; the body front from the URDF's base and abduction-link collisions, primitive shapes only); `model/urdf.py` reads collision and visual origins (`Geometry.xyz`, `.rpy`); `tasks/locomotion/stairs.stairs_only` (b2w_stairsonly_physx's changes on any robot_lab rough cfg) and `STAIRS_ONLY_FLAGS`; `generic.py` StairsOnly for parametric packages (`RoboForge-Velocity-StairsOnly-v1_wheeled_quad-v0`); `stair_climb.wheel_bodies`: the climb terms, `rf climb` and `scripts/gate_spawn.py` find the wheels from the task's `foot_link_name` (B2-W's `_foot` names were hard-coded; B2-W unchanged, tests). Tests 183.

- 2026-12-08 `model/motors.py`: optional `inertia_out` / `friction_out` (joint-side values a supplier publishes instead of N and J_rotor) and `Motor.armature(n)`; `spec.parametric_missing` accepts either route; `actuation`, `inspection` and `rf motors` follow (maxon HEJ, robots tracker).
- 2026-12-08 Robot profile (`model/profile.py`, written by `rf build`); six-move task (`tasks/locomotion/moves.py`,
  `RoboForge-Velocity-Moves-<robot>-v0`); per-motor torque record in `rf play` (`torque_record.py`). Smoke test
  on PhysX, both robots, 70 robots × 13 s, untrained policy `[MEAS]`: all 7 moves drawn, 0 multi-axis
  commands, magnitudes 0.20–0.99, rewards finite, 18 `Curriculum/moves/*` keys; every joint's torque read.
  B2-W Moves vs Flat (`gate_spawn compare`): 7 differences, all in the command and its log term. Tests: 174.
- 2026-11-12 `compat.py`: OVPhysX/importer USD-schema workaround (master D-010).
- 2026-11-12 `model/` ported and tested (8/8): spec, kinematics, inertia, parametric generator, contract.
