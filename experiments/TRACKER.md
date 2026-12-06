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
| Fine-tune another run's checkpoint on this experiment's task (same observations and actions) | `init_from: <run>[:<checkpoint>]` in the experiment, or `uv run rf train my_variant --init-from <run>:<checkpoint>`. Loads policy, value function, optimizer and iteration count; a fresh run folder, `initialised_from` in its manifest |
| Train more after a run ends | `uv run rf resume <run> [--iterations 3000] [--checkpoint 4000] [--detach]` |
| Short smoke run first | `uv run rf train b2w_stairs --iterations 50 --envs 1024 --note "smoke"` |
| Try one change without a new file | `uv run rf train b2w_stairs --set env.rewards.upward.weight=0.0 --note "..."` |
| Train on PhysX instead | `uv run rf train b2w_stairs --physics ovphysx` |
| Watch + drive a policy (native viewer, RoboForge side panel) | `uv run rf play <run> [--envs 9] [--train-conditions]`. Keys: I/K forward/back, J/L sideways, U/O turn. With no `--terrain`, a rough/stairs run plays on its own training grid; the camera starts on robot 0 ("Camera to robot", "Follow robot" in the panel) |
| …on terrain (needs a relaunch) | `--terrain stairs\|stairs_up\|stairs_down\|rough\|slope_up\|slope_down\|boxes\|mixed --difficulty 0..1`: a 5 × 5 (or larger) grid of 8 m tiles |
| Benchmark a checkpoint (speed sweep, flat) | `uv run rf eval <run> [--axis forward\|lateral\|yaw] [--checkpoint 1000] [--physics ovphysx]` |
| Compare the fresh stairs run with the baseline | same command for both, e.g. `uv run rf eval b2w_stairs_mu1 --axis yaw --friction 0.5` and `uv run rf eval b2w_stairs --axis yaw --friction 0.5`; then `uv run rf compare` |
| …at a known friction | `--friction 0.5` on `rf play` or `rf eval`: every contact at that μ. Default: the task's random 0.3–1.0 per body |
| Side-by-side | `uv run rf compare <run> <run>` |
| See an experiment's training terrain before training | `uv run rf terrain <experiment> [--envs 64]`: its task on its engine in Newton's viewer, robots standing still where training starts them; prints tile types by column and risers by row |
| Climb scalars in TensorBoard, for runs started or resumed from now on (not the running `20261205-155458`): `Curriculum/climb/level_up` and `level_down` (mean row per tile type), `climb_m_per_min_<type>`, `diag_s_per_min_<type>`, `diag_pairs_per_m`, `lift_per_climb` | curriculum term `climb` in `stair_climb.add_terms` (Climb task); decayed sums over every robot and step, about one iteration; ratios capped at 10 |
| How a policy steps under pinned commands on a flat plane: achieved vx, vy, yaw rate; per wheel time off the ground, time lifted (movement.py's 2 cm gate), liftoffs per second, peak lift height, foot travel round the base (every stretch in the air, and only what `yaw_step` pays); the movement rewards; signed joint offsets per leg, and the pose 1 s after a turn stops | `uv run python scripts/gait_probe.py <run> --checkpoint N --physics ovphysx [--envs 32] [--seconds 12]`: groups stand, turn ±1, side ±0.5, drive 1, drive 1 + turn 0.5, turn-then-stop. Saved to `<run>/eval/<ckpt>_<physics>_gait.json` |
| Joint torque against the actuator limits, per joint type, front and rear: mean, worst-motor RMS (thermal; % of peak), p95, peak, clip % (DC-motor torque-speed limit), plus base height, thigh and calf angles and leg mechanical power | `uv run python scripts/torque_probe.py <run> --physics ovphysx [--checkpoint N] [--terrain flat|grid] [--cmds vx,vy,yaw ...] [--zero-action]`: flat = a true plane, one group per pinned command (default stand, 1 m/s, 1 rad/s); grid = the task's stairs grid, robots on every row facing +x at 0.5 m/s, per tile type and row. Pass `--physics ovphysx` explicitly (USD schema clash otherwise). Saved to `<run>/eval/<ckpt>_<physics>_torque_<flat|grid>[_zero].json` |
| What the diagonal climb rewards see, per tile type and per row: metres climbed and lifted (paid), lift per climb, wheels airborne and over the 0.3 s grace, non-diagonal lifts, speed against the command, every climb term's rate | `uv run python scripts/climb_probe.py <run> [--physics P] [--task T]` (any checkpoint with robot_lab's observations; on a task without the climb terms the detector still runs, e.g. a flat-tile control). Pre-flight: `--train-conditions --envs 4096 --seconds 5`. Saved to `<run>/eval/<ckpt>_<physics>_climb_probe[_train].json` |
| What the stair-stepping rewards see, per tile type and per curriculum row: wheel latches, lift, step-ups, speed against the command, reward rates | `uv run python scripts/stair_probe.py <run>` (any stairs run; a Reach run is scored on the Step task). Pre-flight at training size: `--train-conditions --envs 4096 --seconds 5`. Saved to `<run>/eval/<ckpt>_<physics>_stairs_probe[_train].json` |
| How a policy turns: per-wheel target, spin, torque, load, contact, sideslip; leg offsets | `uv run python scripts/turn_probe.py <run> [--physics newton_mjwarp] [--friction 0.5] [--cmds "0,0,1" "1,0,0.5"]`; saved to `<run>/eval/<checkpoint>_<physics>_turn.json` |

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
  `uv run tensorboard --logdir logs/rsl_rl` (every run; filter by name in the left panel).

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
| `b2w_flat_default_physx` | Same, trained on PhysX: which engine learns to drive? | `20261204-095014` (2000 it, 2026-12-04, Sky's go; robot_lab's task unchanged). The 2026-11-12 attempt crashed at iteration 122 (benchmarks known issues; folder deleted 2026-12-04) | ✅ **learns to turn**: yaw error 0.68 → 0.22 rad/s by 2000, where the same config on Newton stays at 0.68 `[MEAS]`; xy error 0.25. Turns 0.53 rad/s at a 1.0 command with skid-steer plus legs; the same checkpoint turns 0.33 rad/s on Newton at μ 1.0 (benchmarks B4, B5). Sky's visual check 2026-12-04 `[OBS]`: it turns on both engines, but on Newton it behaves very differently: turning feels heavily resisted, as if friction were too high, and it answers keyboard commands with large movements in the opposite direction. On PhysX it is stable. Parked for a deeper study. Its speed is not a throughput measurement: the GPU was also playing video |
| `b2w_flat_realrange` | Does the real envelope (4.17 m/s, 40 N·m) raise top speed? | — (the 110-it run started without OK was deleted 2026-12-03) | ⬜ waiting for Sky's go |
| `go2w_flat_default` | Go2-W baseline (second robot class) | — | ⬜ waiting for Sky's go |
| `b2w_stairs` | Fresh 2026-12-04 (Sky): does B2-W climb better, and turn, with robot_lab's 0.3–1.0 contact friction, treads drawn per tile (0.20–0.40 m) and the **front-reach stance** (front wheel centres at the body's front face, wheelbase 0.657 → 0.785 m `[MEAS]`)? Blind actor. Task `RoboForge-Velocity-Stairs-B2W-Reach-v0` | `20261204-074928` (Sky; stopped by Sky at 2000) | ⏹ **did not learn to turn**: yaw error 0.684–0.697 rad/s from iteration 200 to 1890, the never-turns level, same as the baseline `[MEAS]` (benchmarks B4) |
| `b2w_stairs_mu1` | **Frozen baseline** (was `b2w_stairs`, renamed 2026-12-04): blind stairs with every contact at μ 1.0, fixed 0.30 m treads, robot_lab's stance | `20261203-185231` (resumed at 200, trained to 9742; killed by a Windows-update reboot at 03:19 on 4 Dec). **Final: `model_9700.pt`** (Sky). The 0→203 run before it and the 9700→9841 resume after it (with 9800 and its yaw evals, numbers kept in benchmarks B4) were deleted 2026-12-04 (Sky; Recycle Bin) | ✅ climbs well (Sky), **does not turn**: yaw 0.00 rad/s at every command (benchmarks B4). No experiment file: retraining it under today's code would not reproduce it; each run keeps its frozen copy |
| `b2w_stairs_physx` | Sky 2026-12-04: the stairs policy on PhysX, 10 000 iterations, because only PhysX has learned to turn (benchmarks B4). Same task as `b2w_stairs`: front-reach stance, risers 0.05–0.25 m by curriculum row, treads 0.20–0.40 m per tile, 35% stairs up + 35% down + 15% flat + 15% mild rough, contact μ 0.3–1.0 per body | `20261204-114306_baseline-backs-off-risers` (started by Sky 2026-12-04, 11:43; folder renamed after the result, Sky) | ✅ finished 10 000 (`model_9999.pt`): **the baseline for `b2w_stairs_step_physx`**. Yaws perfectly (Sky `[OBS]`): the yaw problem is solved by training on PhysX. Drives but does not step up. Sky `[OBS]`: when a riser stops a wheel it drives against the command (forward commanded, it backs off), taking the load off the wheel. Logs `[MEAS]`: mean curriculum row 5.2 by iteration 2000, 5.0–5.4 to the end; xy tracking error 0.48–0.55 m/s from 1000 on; no falls (every episode times out). The row mixes all tile types. Sky `[OBS]`: the policy kept improving after the row stopped: 9999 picks up speed more confidently than 5000 and its back-off is firmer, larger and quicker. `stair_probe` on the Step task `[MEAS]` (512 robots × 20 s, all rows): speed against the command 0.112 m/s on stairs-up tiles, 0.017 stairs-down, 0.002 flat; wheel step-ups per robot-minute fall from 42.7 at row 0 (risers 0.05–0.07 m) to 5.7 at row 9 (0.23–0.25 m). Reward analysis and the stepping-reward proposal: see Done. The task builds and spawns on PhysX (256 robots; stance as designed: front wheel x +0.431 m, wheelbase 0.785 m `[MEAS]`) |
| `b2w_stairs_step_physx` | Sky 2026-12-04: the stairs task with stair-stepping rewards, 10 000 iterations from scratch on PhysX, to compare with the baseline above. Task `RoboForge-Velocity-Stairs-B2W-Step-v0` = Reach + `stair_stepping.py`, on stairs tiles only (flat and rough tiles keep robot_lab's rewards, because the behaviour wanted there differs). Per wheel, a latch starts when the terrain pushes the wheel back against the commanded direction with > 50 N of normal force. While latched, the leg is exempt from the posture penalty and the wheel's rise pays `stair_lift` +4 per m. Landing > 4 cm higher pays `stair_step_up` +1 per wheel. On stairs tiles, `stair_reverse` costs −2 per m/s against the command. All thresholds and weights `[CFG]` | `20261204-215247` (started by Sky 2026-12-04, 21:52) | ✅ finished 10 000. **Worse than the baseline** (Sky `[OBS]`): the legs keep rising and falling, and it slips far too often. The rewards I designed made things worse. Sky judges `b2w_stairs_mu1` 9700 (Newton) the best stair behaviour so far. Not pursued: Sky 2026-12-05, back to robot_lab's implementation on PhysX (`b2w_rough_default_physx`). Pre-flight `[MEAS]`: 4096 robots under training conditions, no errors. The detector essentially never fires on flat tiles (0.02–0.04% of wheel time above 50 N) and would fire 17.6–19.5% of the time on rough ones, so it is limited to stairs tiles. Wheel vertical force 268–297 N in contact (sign checked). Baseline's rates on stairs-up tiles: lift +0.27/s, step-up +0.36/s, reverse −0.21/s, against tracking +1.70/s |
| `b2w_rough_default_physx` | Sky 2026-12-05: robot_lab's own B2-W rough task, unchanged, on PhysX. Too many parameters changed at once since `b2w_stairs_mu1` (the friction fix, treads per tile, front-reach stance, our stairs grid, stepping rewards), so only the engine changes. mu1 climbed best but never turned on Newton, and PhysX turns. Terrain: Isaac Lab's ROUGH_TERRAINS_CFG (40% stair pyramids up and down, risers 0.05–0.23 m, 0.30 m treads; boxes, rough, slopes). 20 000 iterations, robot_lab's default | — | ⏭ not run: Sky chose our stairs grid instead (`b2w_stairs_default_physx`) |
| `b2w_stairs_tall_physx` | Sky 2026-12-05: the terrain is the suspect. robot_lab's B2-W rough task, unchanged, on a **stairs-only grid**, PhysX. Task `RoboForge-Velocity-StairsTall-B2W-v0` (`B2WStairsTallEnvCfg`): robot_lab's rewards, stance, actuators, commands, randomisation and start rows (0–5); terrain `stairs_tall`: 50% stairs up, 50% down (checkerboard), no flat or rough; risers **0.10–0.40 m** by row (row 0 0.10–0.13, row 9 0.37–0.40); treads 0.30 m everywhere; 7 risers per flight (0.7–2.8 m tall). Only row 0 is near the 0.113 m wheel radius. Look first: `uv run rf terrain b2w_stairs_tall_physx`. 20 000 iterations, robot_lab's default (renamed from `b2w_stairs_default_physx` before any run). First run `20261205-105706` on a 0.20 m floor: curriculum level 3.5 → 0.09 by iteration 1000, flat to 2107; forward tracking 0.67 of 3.0 `[MEAS]`; stopped and deleted (Sky), floor lowered to 0.10 m | — (`20261205-131455`, started by Sky 13:14, stopped at 2223 and deleted, Sky) | ❌ stopped: still backs off at risers (Sky). Final `[MEAS]`: `terrain_levels` 0.25, forward tracking 1.16 of 3.0. At 2046 `[MEAS]`: `terrain_levels` 3.5 → 0.13 (500) → 0.24, flat since 1250, so still mostly row 0 (0.10–0.13 m). At 1000–1250 the policy settled: entropy 37.8 → 24.8, i.e. exploration noise σ ≈ 2.9 → 1.1 (derived from entropy, 16 actions); action_rate −2.0 → −0.55, joint_pos_penalty −1.9 → −0.54, undesired_contacts −0.45 → −0.04, forward tracking 0.70 → 1.11 of 3.0. The 0.20 m-floor run never settled (σ ≈ 2.3 at 2107, penalties flat, tracking 0.67). Calmer and tracks better, not yet climbing. Gate: `terrain_levels` under 0.5 at ~4 000, or Sky sees no attempt at row-0 risers → stop; next single change is the height scan in the actor |
| `b2w_stairs_climb_physx` | Sky 2026-12-05: the tall-stairs policy still backs off when a riser pushes on a wheel. Wanted: no backing off; lift the blocked wheel until the riser is cleared and climb; **diagonal support** (front-left lifted → front-right and rear-left stay down, rear-right may lift if it has a step too; then the other diagonal); do not hold a wheel up. Task `RoboForge-Velocity-StairsClimb-B2W-v0` (`B2WStairsClimbEnvCfg`) = the Tall task (robot_lab's B2-W rough task, stairs only, risers 0.10–0.40 m, 0.30 m treads) + `stair_climb.py`: `stair_climb` +5/m, `stair_lift` +2/m (blocked wheel, up to one riser + 0.03 m), `stair_diagonal` −2 per non-diagonal lifted pair per s, `stair_reverse` −2 per m/s against the command, `stair_air_time` −2 per wheel-second off the ground beyond 0.3 s; posture penalty skips a blocked or lifted leg `[CFG]`. Every payout is a high-water mark that resets only after 0.15 m of new ground along the command, so pumping a leg, rocking on a nosing or backing off and re-approaching pays nothing new. 20 000 iterations | `20261205-155458` (started by Sky 2026-12-05, 15:54) | ⏹ **final, stopped at 15309 by Sky (last checkpoint `model_15300`). Sky's playback of `model_15300` (2026-12-06) `[OBS]`:** climbs every riser tried from difficulty 0.3 to 0.7 without hitting a nosing, body very close to the steps ("the climbing goal is perfectly met"); holds the standing pose when stationary but drops into a low knees-bent stance on any movement command (every movement still works); yaws by pitching one leg outside the stance and spinning a tilted wheel (yaw left: right leg), slower than lifting legs to turn; **will not descend**: commanded down, it turns round and climbs back up; with no command on a slope it rolls down to stable ground. Cause of the descent refusal (mine): the climb gate pays progress along the command in the robot's own frame, so climbing pays whichever way it faces, and nothing pays going down. It yaws by bending and splaying the wheels out and keeps a very low pose (Sky). **Torque at `model_15300` vs `model_6000` (`scripts/torque_probe.py`, PhysX, deterministic, upright, no pushes) `[MEAS]`; limits hip/thigh 200, calf 320, wheel 20 N·m `[URDF]`, continuous assumed 55–60% of peak `[EST]`.** Flat, standing: both near the default pose (base 0.60 m), but 15300 fidgets (88 vs 39 W leg power) and its rear wheels run 15.5 N·m RMS = 78% of peak, above the continuous band (6000: 36%). Flat, 1 m/s: base 0.43 vs 0.51 m, calf −113/−119° vs −102/−104° (default −86°), rear knee mean 78 vs 54 N·m (+45%; statics alone gives +18% `[WB]`), still ≤ 27% of peak RMS. Turning 1 rad/s: base 0.41 vs 0.49 m, rear calf peak 303.5 N·m (95% of 320). Climbing, up tiles rows 4–8 at 0.5 m/s: rear thigh RMS 108–119 N·m = 54–60% of peak, at the continuous band (6000: 86–90, 44–45%), rear calf clipped by the DC-motor torque-speed limit 37–48% of the time (6000: 41–43%), absolute leg power 3.1–3.5 kW (6000: 2.6–2.8 kW); lifting 82.4 kg `[URDF]` at the steepest the grid allows (0.40/0.30 m at 0.5 m/s) needs at most 0.54 kW `[WB]`. Climb rate over the grid 59.1 vs 34.6 m per robot-minute (four wheels). `joint_power` −1e-5 `[CFG]` prices 3.5 kW at 0.035/s against climb +2.1/s. Zero-action reference unusable: robot_lab's PD (Kp 160) cannot hold the default pose without the policy, 41% fell. **At 15221 `[MEAS]`, 500-iteration means, 6000 → 14722: a trade from ~6500, not convergence.** Gained: climb pay 1.05 → 2.10/s (metres climbed per episode about doubled), non-diagonal pair-seconds per metre climbed 0.79 → 0.58 (1.07 at 2000), lift per climb 0.74 → 0.61, forward tracking 1.12 → 1.29 of 3.0, speed against the command 0.032 → 0.021 m/s. Lost: yaw tracking 0.78 → 0.50 of 1.5 (yaw error 0.51 → 0.88 rad/s; `Metrics/success_rate` 0 since ~10000 because it needs a yaw error under 0.4 rad/s), posture −1.15 → −1.50, action rate −1.49 → −2.11, torques −0.74 → −0.99, `terrain_levels` 6.05 → 5.11 (falling since 7000), `Policy/mean_std` 1.96 → 2.28. Total reward flat (~186 at 2000 and now). The losses are not progress: value loss rose 0.51 → 0.84 when the behaviour changed and is easing (0.78) as the critic catches up; the surrogate going more negative (−0.010 → −0.016) means larger policy steps; entropy rising means noisier actions. Likely cause `[EST]`: the climb gate counts new ground along the command in the robot's own frame, so climbing pays whichever way the robot faces; only `track_ang_vel_z_exp` (1.5) asks it to turn, and climbing at 5/m outbids it (+1.05/s climb against −0.28/s yaw). entropy_coef 0.01, adaptive KL 0.01 `[CFG]`: σ is not settling. **Sky at `model_2600`: climbs amazingly, alternating diagonal legs as intended; the pose does not hold well and the body runs very close to the stairs (early, Sky).** Nothing in the reward asks for body height: robot_lab's `base_height_l2` (terrain-relative, target 0.60 m) has weight 0 on the B2-W `[CFG]`. Correction: I read "diagonal rule not learned" from flat non-diagonal pairs per metre; that counts overlaps on every tile (down tiles too), not the gait, and Sky sees the gait. Level plateau ~6.5 since ~2000 (Sky). At 2577 `[MEAS]`, 200-iteration means, window 1600 → 2400: `terrain_levels` 4.68 → 6.54 (flat 6.45–6.54 since 2000); climbed per robot-episode 4.51 → 3.35 m (falling 26% at a flat level); non-diagonal lifted pairs 0.240 → 0.179, but per metre climbed they are flat at 1.07–1.10 since 1400, so the gait has not changed, it just climbs less; lift/climb flat at 0.84–0.88 (no farming); posture penalty −1.32 → −1.19 and `joint_mirror` −0.045 → −0.032, the only terms still improving; forward tracking flat at ~1.0 of 3.0; `Policy/mean_std` rising 1.80 → 1.95; adaptive learning rate ~4.8e-4. Correction: at 1848 σ was 1.91 by `Policy/mean_std`, not the 1.75 I took from the entropy (that is the geometric mean over joints). At 1848 `[MEAS]`: `terrain_levels` fell to 0.10 by 400, stayed in row 0 until ~1100, then 0.27 (1200) → 2.05 (1400) → 3.91 (1600) → 5.62 (1848); row 5–6 risers are 0.25–0.31 m `[CFG]`. The grid is half up, half down tiles, so the mean does not say which type is promoting. Per robot-episode, summed over the four wheels: 4.1 m climbed, 3.5 m lifted (lift below climb: no sign of farming). `stair_diagonal` flat at ~0.21 non-diagonal lifted pairs on average since 600: the diagonal rule is not learned yet. Air time beyond the grace is small (−0.05/s). Speed against the command 0.023 → 0.048 m/s as it reaches taller rows. σ ≈ 1.75 (entropy 31.6), down from 2.7 at 800, so deterministic play will differ from training. Watch `Episode_Reward/stair_lift` against `stair_climb` (lift far above climb = farming) and `Curriculum/terrain_levels`. **If it fails, Sky's next idea:** staged curriculum: train with the smallest risers everywhere until the terrain level settles as high as it goes, stop, raise the risers and resume (`rf resume`), repeat up to the tallest, then let the other rewards settle for a firmer response |
| `b2w_move_physx` | Sky 2026-12-06, after playing `model_15300` of the climb run: it climbs every riser tried (0.3–0.7 of the range), but crouches (knees bent, body low) on any movement command, yaws by pitching one leg outside the stance and spinning a tilted wheel, will not descend (turns round to climb back up: my climb gate pays progress along the command in the robot's own frame, whichever way it faces) and, with no command on a slope, rolls down until it finds stable ground. Sky's plan: fine-tune on **half flat, half rough** to hold the pose and learn the yaw, then fine-tune onto stairs. Wanted: hold still with no command, wheels idle; keep the standing pose while moving; **every turn** (in place or while driving) by diagonal stepping: yaw left = FL and RR lift and land further round the body in the turn direction (outward allowed, not required), then FR and RL; lifted legs only ever a diagonal. Task `RoboForge-Velocity-Move-B2W-v0` (`B2WMoveEnvCfg`) = the Tall task's robot, observations and actions (so the checkpoint loads whole) on terrain mix `move` (flat 0.5, rough 0.5) + `movement.py`: `move_hold` −5 per metre of drift from where the command stopped (+0.3 m per radian of heading drift, capped 1 m), `move_hold_effort` −1 per Σ(wheel torque/20 N·m)² while holding, `yaw_wheel_spread` −0.1 per rad/s of wheel-spin spread and `yaw_scrub` −2 per m/s of sideways wheel drag while yaw is commanded, `yaw_step` +2 per metre a lifted foot lands further round the base in the turn direction (±0.15 m per step, so stepping back undoes it), `diagonal` −2 and `air_time` −2 (stair_climb's, on every tile), posture `joint_pos_penalty` −1.0 → −2.5 with lifted or blocked legs left out and the hips left out while turning `[CFG]`. Calibration: model_15300 turning in place at 1 rad/s spreads its wheel spin by ~23 rad/s and drags wheels sideways at ~0.80 m/s `[MEAS, turn probe]`, so the wheel trick now costs ~3.9/s against the 0.62/s its yaw tracking earns; at −1.0 the crouch cost 1.5/s at 15 000 while linear tracking paid 1.29/s `[MEAS, TensorBoard]`, ×2.5 prices it at 3.75/s. Commands: 20% of robots turn in place (zero linear command, steer to the new heading), 15% stand (robot_lab: ~3% and 2%) `[CFG]`. `joint_power` unchanged (−1e-5). Expect yaw tracking to dip before stepping appears (the wheel habit is 15 000 iterations deep) and climbing may fade (`model_15300` stays). 3000 iterations `[CFG]` | `20261206-091342` (started by Sky 2026-12-06 09:13; 15300 → 18299, 2 h 34 min, 4096 robots) | ✅ **done. `model_17300` is the pick (Sky 2026-12-06) `[OBS]`:** it yaws with the same confidence and balance as 18299, side-steps well and evenly both ways (could be quicker and more confident), and still manages difficulty 0.3 stairs (weaker than `model_15300`), without 18299's downsides. **Gait probe of `model_17300` (`scripts/gait_probe.py`, PhysX, flat plane, 32 robots per command, deterministic, 10 s after 2 s) `[MEAS]`:** a held yaw command is not tracked: 1 rad/s gives 5.99, −1 gives −5.96, and 1 m/s + 0.5 rad/s gives 2.87 rad/s (with vx 0.64, vy −0.28). Cause: robot_lab puts every moving robot under heading control (`rel_heading_envs` 1.0), where the yaw command is 0.5 × heading error clipped to ±1, so it fades as the turn closes and a held rate never occurs in training; `rf play` sends a held rate. Sky finds 6 rad/s controllable (2026-12-06), so the fix trains rate tracking and widens the yaw range rather than capping it. Driving at 1 m/s gives 1.39 m/s. Sideways ±0.5 m/s gives +0.44 / −0.45 (even). Turning steps: each wheel off the ground 42–92% of the time, 3.6–6.6 liftoffs/s, peak lifts 16–139 mm; `yaw_step`'s 2 cm lift gate counted ~25% of the swing travel and it paid 0.07–0.70/s, more for faster spinning (its own correction above stands: the penalties taught the stepping). After a turn stops the hips are within ±5° (no rear splay at 17300). Driving straight, the wheels read under 1 N of contact 21–47% of the time with < 2 mm of lift: contact flicker, not explained. Standing: 0.04 m/s mean creep. **Sky's playback of `model_18299` (2026-12-06) `[OBS]`:** yaws "amazingly" by diagonal stepping as intended; the wheel-spin yaw is completely gone; holds the pose well and no longer goes low; side-stepping is good to the left, weaker to the right; after a turn the rear legs sometimes stay splayed (the pose is not restored); **climbing is lost**: it barely manages difficulty 0.3 stairs (`model_15300` climbed 0.3–0.7). **TensorBoard `[MEAS]`, 100–200-iteration means, start (15300) → end (18100):** wheel-spin spread −1.01 → −0.18/s and sideways scrub −0.37 → −0.07/s (both −82%); yaw tracking 0.61 → 0.90 of 1.5 (yaw error 0.53 → 0.44 rad/s), linear tracking 1.35 → 1.90 of 3.0 (xy error 0.43 → 0.35 m/s), `Metrics/success_rate` 0.06 → 0.29; posture −1.85 → −1.41 (weight −2.5, so the joint offset fell ~24%); hold-still drift −0.44 → −0.50 and wheel effort −0.12 → −0.13 (flat); non-diagonal lifts −0.28 → −0.26; episode length 792 → 1000 steps (no falls); value loss 0.97 → 0.64; `Policy/mean_std` 2.13 → 1.88; rough-tile `terrain_levels` 5.67. **Plateau:** total reward 177.2 at 17300 and 176.8 at 18100, yaw and linear tracking and posture flat since ~17300, so more iterations of this reward are unlikely to fix the rear splay or the right side-step on their own. **Corrections (mine):** `yaw_step` paid only 0.002–0.008/s all run, about 100× below what stepping turns should earn by my own sizing `[EST]` (a 1 rad/s turn: 4 feet × 0.41 m/s × weight 2 ≈ 3.3/s per turning robot): the step reward never taught the stepping. The wheel penalties plus yaw tracking did, or my step measure misses the steps it takes (not probed). I also predicted yaw tracking would dip before stepping appeared; it rose from the first window. Pre-flight `[MEAS]` (inference only, `model_15300`, 4096 robots, PhysX, deterministic, rates over 250 steps after 50 to settle): the checkpoint loads into the task whole; 15.8% standing, 34.8% with a zero linear command. Reward rates /s: posture −3.30 (above linear tracking +1.87); wheel yaw −2.52 (spread −1.49, scrub −1.03) against yaw tracking +1.02; `yaw_step` +0.005 (it does not step to turn yet); `move_hold` −0.53, `move_hold_effort` −0.16; `diagonal` −0.013, `air_time` −0.047; robot_lab's `upward` +11.8, so staying up outweighs every penalty and ending an episode early does not pay. |
| `b2w_allterrain_physx` | Sky 2026-12-06: one policy for flat, rough and stairs, holding the pose, fine-tuned from `b2w_move_physx` `model_17300` (stepping yaw, even side-steps, still ~difficulty 0.3 stairs). Task `RoboForge-Velocity-AllTerrain-B2W-v0` (`B2WAllTerrainEnvCfg`): terrain `all_terrain` = a quarter each of flat, rough (0.02–0.10 m), stairs up and stairs down (checkerboard), risers 0.10–0.40 m by row, 0.30 m treads `[CFG]`. Rewards: the Move task's on every tile (hold drift −5/m, wheel effort while holding −1, wheel-spin spread −0.1 and sideways scrub −2 while turning, non-diagonal lifts −2, air time past 0.3 s −2, posture −2.5 with lifted legs and turning hips exempt), plus the climb terms on stairs tiles: `stair_climb` +5/m, `stair_lift` +2/m, `stair_reverse` −2 per m/s, and new `stair_descend` +5/m (going down pays like going up) `[CFG]`. Fixes from the earlier runs: progress counts along the INTENDED heading (the heading target, or for yaw-rate robots the heading at the resample advanced by the commanded rate), so turning round to climb back up no longer pays, and `stair_reverse` prices speed against that direction; `yaw_step` dropped (gait probe); stair_climb's diagonal and air-time terms dropped as duplicates; the hold anchor follows the robot for 1 s after the command stops, so braking is not drift `[CFG]`. Commands: 20% turn in place, 15% stand, half the moving robots on a yaw RATE held for 10 s (robot_lab: all on heading control), yaw range ±3 rad/s (Sky; robot_lab ±1), linear ±1 m/s unchanged `[CFG]`. New TensorBoard group `Curriculum/behaviour/*`: hold drift, facing-away % and speed ratio per tile type, base height moving / holding, rear hip offset while not turning, yaw-rate ratio and error for rate robots, sideways error left / right (facing-away % on flat is the baseline, ~25% from turning to each new heading target; turning round on stairs shows as stairs above flat); `Curriculum/climb/*` gains `descend_m_per_min_<type>`. Fixed for every climb task: the climb anchor is the first tread a wheel stands on after a reset, not its spawn height (the landing paid as descent in the first pre-flight). 4000 iterations `[CFG]` from 17300; checkpoints every 100 | — | ⬜ built, waiting for Sky's go. Pre-flight `[MEAS]` (inference only, `model_17300`, 4096 robots, PhysX, deterministic, training conditions, 7 s after 1 s): the checkpoint loads whole; 50% heading-controlled, 15% standing, yaw commands to ±3 rad/s. Reward rates /s: posture −1.58; wheel yaw −1.69 (spread −1.07, scrub −0.61) against yaw tracking +0.75; linear tracking +1.49; `stair_descend` +0.48, `stair_climb` +0.06; `move_hold` −0.25; `upward` +11.5. Climb log: 1.26 m/min climbed on up tiles, 15.4 m/min descended on down tiles. Behaviour log: yaw-rate ratio 2.16 (rate robots turn ~2× the command); speed ratio flat 0.68, up 0.18 (it barely climbs), down 0.52; base height 0.59 m moving, 0.62 m holding; rear hip 4.2° when not turning; sideways error left 0.40, right 0.46 m/s; hold drift flat 0.69, rough 0.18, up 0.49, down 0.66 m; facing away 24–26% on every tile type (the baseline). The first pre-flight caught two measurement errors, fixed before this one: the landing after a spawn paid as descent (up tiles 2.7 → 0.7 m/min) and braking counted as hold drift (rough 0.65 → 0.18 m). |
| `b2w_stairs_perceptive` | Same with the 1.6 × 1.0 m height scan in the actor: how much does seeing the steps help? | — | ⬜ waiting for Sky's go |

## Done

- 2026-12-06 All-terrain fine-tune built (Sky: from `model_17300`, flat + rough + stairs, hold the pose): task
  `RoboForge-Velocity-AllTerrain-B2W-v0`, experiment `b2w_allterrain_physx`; `stair_climb.py` gains descent pay and the
  intended heading (off for the Climb task); `movement.py` gains `Curriculum/behaviour/*`; `scripts/gait_probe.py`.
  Gait probe of `model_17300` `[MEAS]`: a held 1 rad/s yaw command turns at 6 rad/s (never trained: heading control
  only), 1 m/s drives at 1.39, side-steps even. Tests: 130. Pre-flight `[MEAS]` (inference only, `model_17300`, 4096 robots, PhysX, deterministic, training conditions, 7 s after 1 s): the checkpoint loads whole; 50% heading-controlled, 15% standing, yaw commands to ±3 rad/s. Reward rates /s: posture −1.58; wheel yaw −1.69 (spread −1.07, scrub −0.61) against yaw tracking +0.75; linear tracking +1.49; `stair_descend` +0.48, `stair_climb` +0.06; `move_hold` −0.25; `upward` +11.5. Climb log: 1.26 m/min climbed on up tiles, 15.4 m/min descended on down tiles. Behaviour log: yaw-rate ratio 2.16 (rate robots turn ~2× the command); speed ratio flat 0.68, up 0.18 (it barely climbs), down 0.52; base height 0.59 m moving, 0.62 m holding; rear hip 4.2° when not turning; sideways error left 0.40, right 0.46 m/s; hold drift flat 0.69, rough 0.18, up 0.49, down 0.66 m; facing away 24–26% on every tile type (the baseline). The first pre-flight caught two measurement errors, fixed before this one: the landing after a spawn paid as descent (up tiles 2.7 → 0.7 m/min) and braking counted as hold drift (rough 0.65 → 0.18 m).
- 2026-12-06 Movement run `20261206-091342` done (3000 iterations from `model_15300`): stepping yaw learned, wheel yaw gone, pose holds;
  right side-step weaker than left, rear legs sometimes stay splayed after a turn, climbing lost (barely difficulty 0.3) (Sky).
  Wheel-yaw penalties −82%, yaw tracking 0.61 → 0.90 of 1.5, plateau from ~17300 `[MEAS]`. Climb run `20261205-155458`
  marked final with Sky's playback of `model_15300` (climbs 0.3–0.7, will not descend, rolls down slopes, crouches on the move).
- 2026-12-06 Movement fine-tune built (Sky, after playing `model_15300`): `movement.py` (hold still,
  stepping yaw, wheel-yaw penalties, diagonal and air time on every tile, posture ×2.5 with hips free
  while turning), `move_command.py` (20% turn in place, 15% stand), task
  `RoboForge-Velocity-Move-B2W-v0`, experiment `b2w_move_physx` from `model_15300`, `rf train`
  `init_from` / `--init-from`. Tests: 11 in `test_movement.py`. Pre-flight `[MEAS]` (inference only, `model_15300`, 4096 robots, PhysX, deterministic, rates over 250 steps after 50 to settle): the checkpoint loads into the task whole; 15.8% standing, 34.8% with a zero linear command. Reward rates /s: posture −3.30 (above linear tracking +1.87); wheel yaw −2.52 (spread −1.49, scrub −1.03) against yaw tracking +1.02; `yaw_step` +0.005 (it does not step to turn yet); `move_hold` −0.53, `move_hold_effort` −0.16; `diagonal` −0.013, `air_time` −0.047; robot_lab's `upward` +11.8, so staying up outweighs every penalty and ending an episode early does not pay.
  Stage B (stairs fine-tune, not built): measure progress along the heading target, not the robot's
  facing; pay riser traversal down as well as up; hold still on a slope with no command.
- 2026-12-06 Climb run stopped at 15309 (Sky: yaws by splaying the wheels, very low pose; 2–3 fps
  playback while training). `scripts/torque_probe.py` built and run on 15300, 6000 and 2600 (flat) and
  15300, 6000 (stairs grid). The low pose costs torque: rear knee +45% at 1 m/s on flat, rear thigh
  RMS 54–60% of peak climbing (at the assumed continuous band; 44–45% at 6000), rear calf clipped
  37–48% of climbing time, 3.1–3.5 kW absolute leg power on up tiles `[MEAS]`.
- 2026-12-05 Climb scalars in TensorBoard (Sky: the plateau at level ~6.5 could not be read from the
  mean level or the episode rewards): curriculum term `climb` logs the level per tile type (up, down),
  metres climbed and non-diagonal pair-seconds per robot-minute per type, non-diagonal pairs per metre
  climbed and lift per climb (`Curriculum/climb/*`). Tests: 24 in `test_stair_climb.py`.
  Live check `[MEAS]`: `model_2500`, 32 robots, training conditions, 6 s, inference only (alongside the running run): every key logs at every reset. It caught a bug in `ClimbState`: RSL-RL starts with random episode lengths, so on the first step no robot read as just reset, and one spawned on a pyramid top was paid its height above zero (down tiles 29.9 m/min on the first log). Now the first step is fresh for every robot: 0.0 at first, ~0.8 m/min on down tiles after, 16–29 on up tiles. It hit the running run once per robot at iteration 0 only.
- 2026-12-05 Diagonal stair-climb rewards (Sky): `stair_climb.py`, task
  `RoboForge-Velocity-StairsClimb-B2W-v0`, experiment `b2w_stairs_climb_physx`, `scripts/climb_probe.py`,
  tests (22: pumping, rocking, backing off, descending, the diagonal rule, air time, caps, task = Tall +
  terms). Tall run `20261205-131455` stopped at 2223 and deleted (Sky).
  Why the first stepping rewards failed, measured: probe of `b2w_stairs_step_physx` model_9999 against
  its baseline on up tiles `[MEAS, stair_probe]`: lift 26.8 vs 4.0 m/min, 0.31 m lifted per
  "step-up" (the 0.30 m cap every time), 44 "step-ups"/min on DOWN tiles, posture penalty −1.0 vs
  −0.57/s. Lift was paid per latch and a new latch started every time a wheel dropped back, so pumping
  paid. The reverse penalty did work: speed against the command 0.112 → 0.009 m/s.
  Detector check `[MEAS, climb_probe]`: with mu1 (Newton-trained) on PhysX, 33% of wheel time read as
  lifted even on flat tiles; with the PhysX-trained baseline, a non-diagonal pair is lifted 0.24% of
  the time on flat, 3.5% on up tiles, 8% on down tiles. So mu1 hops on PhysX; the detector holds.
  Contact force reads under 1 N on 25% of wheel time on flat even for the baseline (flicker), hence
  "lifted" also needs 2 cm of height and air time has a 0.3 s grace.
  Pre-flight `[MEAS]`: the Climb task builds and steps at 4096 robots on PhysX (5 s, training conditions) and all five climb terms log; mu1 falls 92% there, so its rates only show the terms fire. Air time past the 0.3 s grace on flat tiles (baseline): 0.15% of wheel time.
- 2026-12-05 `stairs_tall` riser floor 0.20 → 0.10 m (top stays 0.40). The first run stalled in row 0:
  `Curriculum/terrain_levels` 3.5 → 0.52 (iteration 250) → 0.09 (1000), flat to 2107; forward tracking
  0.67 of 3.0; every episode a timeout, so robots stuck, not falling `[MEAS]`. Why 0.20 m was too high a
  first rung: the PhysX baseline on the old grid (front-reach stance task; *correction:* I first wrote
  "same robot_lab task", it was not) made 43 step-ups/min at
  0.05–0.07 m risers, 23 at 0.11–0.13, 16 at 0.15–0.17, 9 at 0.19–0.21, 6 at 0.21–0.25 `[MEAS,
  stair_probe]`. Now rows 0–2 (0.10–0.19 m) are heights that policy climbs, rows 3–9 Sky's range. Run
  `20261205-105706` stopped and moved to the Recycle Bin (Sky). Only the floor changed. If it stalls
  near 0.20 m again, the next lever is the blind actor (height scan), not the terrain.
  *Correction:* the old grid's mean level ~5.2 included the 30% flat and rough columns, which promote
  freely; on stairs alone it was likely lower than the ~0.15–0.17 m risers I quoted.
- 2026-12-05 Stairs-only terrain `stairs_tall` (Sky): half up, half down, risers 0.20–0.40 m by row,
  0.30 m treads; task `RoboForge-Velocity-StairsTall-B2W-v0` = robot_lab's rough task with only that
  terrain; experiment `b2w_stairs_tall_physx`; `rf terrain <experiment>` shows a training terrain before
  training. The old `stairs` grid is unchanged, so old runs replay as before. Tests 88/88.
  *Correction:* the 0.20–0.40 m range was meant for risers. I asked about treads (2026-12-04, "tread
  randomisation 25–35 cm?"), read Sky's "go 20-40" as the tread range, and drew treads from 0.20–0.40 m
  while risers stayed 0.05–0.25 m.
  Where the old grid trained: robots started in rows 0–3 (risers 0.05–0.13 m; rows 0–2 are at or below
  the 0.113 m wheel radius and can be rolled up), and the curriculum's mean row stopped at ~5.2
  (risers ~0.15–0.17 m) from iteration 2000 `[MEAS]`, with 30% of tiles flat or rough. So it trained on
  risers up to ~0.19 m.
- 2026-12-04 Stair-stepping rewards built (Sky): `tasks/locomotion/stair_stepping.py`, task `RoboForge-Velocity-Stairs-B2W-Step-v0`,
  experiment `b2w_stairs_step_physx`, `scripts/stair_probe.py`, tests (latch, tile lookup against the real
  generator, posture penalty). `terrains.tile_layout` now gives the tile grid to both the generator and
  the rewards, with the same layout as before (terrain tests pass). The baseline run's folder was renamed
  `20261204-114306_baseline-backs-off-risers`, and its manifest note records the result.
  *Correction:* I told Sky its last 8 000 iterations "added nothing" because the curriculum row stayed flat.
  Wrong: Sky sees firmer, faster responses at 9999 than at 5000, and the logs agree: tracking reward
  1.45 → 1.70/s, entropy 27.2 → 24.6 between iterations 2000 and 9999 `[MEAS]`. Tests 84/84.
- 2026-12-04 Why `b2w_stairs_physx` backs off at risers (robot_lab's B2-W rewards `[CFG]`): nothing pays for
  lifting a leg (air time, foot height, stumble, gait all weight 0); the posture penalty (−1.0 × norm of leg
  deviation from default) charges −0.58/s for a front wheel held 0.15 m up (IK `[WB]`); with 1 m/s commanded,
  standing still earns 0.055/s of tracking and reversing at 0.5 m/s 0.0004/s `[WB]`, so reversing costs only
  0.055/s; wheel force above 100 N costs 1.5e-4/s per N, so pushing on a riser costs and backing off pays.
  The actor is blind. Wheel ≈ 0.113 m radius (mesh 226 mm `[URDF]`): risers above it (row ≥ 3) touch above
  the axle and cannot be rolled up. Proposed (not built): a stepping variant with a per-wheel blocked
  detector, a lift reward while blocked, a height-gain bonus, the posture penalty waived for that leg, and
  a penalty on speed against the command.
- 2026-12-04 `rf runs` crashed on a run holding turn-probe reports (KeyError); `rf compare` crashed on
  any eval made without `--friction`. Both fixed: `Run.evals()` returns only `rf eval` sweeps (test).
  Tests 74/74.
- 2026-12-04 New experiment `b2w_stairs_physx` (Sky: stairs on PhysX, 10 000 iterations). Spawn check on
  PhysX passes the build (256 robots on the stairs grid). Sky's visual check of the PhysX flat policy
  on Newton noted and parked (benchmarks B4). Fixed the TensorBoard command above (its backslashes had
  turned into control characters).
- 2026-12-04 Nov-12 smoke runs deleted (Sky; Recycle Bin): 11 folders, the B1 throughput runs
  (30 iterations each; B2-W flat ×6, rough ×2, Go2-W flat, rough) and the PhysX attempt that crashed
  at 122. Their numbers stay in benchmarks B1. Kept: the Newton flat 1 500 run and the PhysX flat
  2 000 run, the reference pair for the parked Newton yaw study.
- 2026-12-04 `b2w_flat_default_physx` trained (Sky: run robot_lab's own task and find what differs).
  - Config diff: our stairs task = robot_lab's rough task except terrain, ground friction, stance and the
    mirror term; the PhysX and Newton flat runs differ only in the physics block `[CFG]`.
  - PhysX learns to turn by ~1500 iterations; Newton never does. The PhysX policy turns on Newton too.
    Numbers and how it turns: benchmarks B4 (revised) and B5.
  - Fresh `b2w_stairs` stopped by Sky at 2000: no yaw.
  - New `scripts/turn_probe.py`. `rf play`/`rf eval`/the probe on a PhysX run no longer need
    `--physics ovphysx` on the command line (the early schema registration now follows the run's engine).
- 2026-12-04 `b2w_stairs_mu1` cut down to its one useful run, `20261203-185231`, final 9700
  (Sky). Runs `20261203-183721` (0→203) and `20261204-060208` (9700→9841) are in the Recycle
  Bin. A run whose parent folder is gone keeps its own checkpoints (test). Tests 72/72.
- 2026-12-04 Fresh stairs recipe (Sky: fresh run rather than a fine-tune).
  - The old runs are now `b2w_stairs_mu1`, with folder and manifests renamed. Final checkpoint:
    `20261203-185231/model_9700.pt`, where that run ended. `model_9800.pt` went to the Recycle Bin.
  - Chain rule corrected: where a resume re-saves its start iteration, the ancestor's file is
    served. RSL-RL saves `model_<start>` again after one more update; the two 9700 files differ
    by up to 1.6% in actor weights `[MEAS]`. Earlier I had the newer copy win.
  - New task `RoboForge-Velocity-Stairs-B2W-Reach-v0`: front thigh 0.80 → 0.532 rad, front calf
    −1.50 → −1.460 rad `[WB]`, rear legs unchanged. Mirror reward taken about the default pose (robot_lab's
    raw-angle term would charge the stance 0.073 per step). The old task is unchanged, so old
    checkpoints replay.
  - Stance measured on the spawned model, Newton, legs held with probe gains Kp 1000 / Kd 40 `[MEAS]`:

    | | front wheel x | wheelbase | front load | front calf τ | front thigh τ | rear calf τ |
    |---|---|---|---|---|---|---|
    | robot_lab stance | +0.303 m | 0.657 m | 51.7% | 41–44 N·m | ~1 N·m | 37–41 N·m |
    | reach stance | +0.431 m | 0.785 m | 44.7% | 46–48 N·m | 25–29 N·m | 39–44 N·m |

    The body is level at the default pose in both (all four wheels 0.511–0.512 m below the hips).
  - At robot_lab's Kp 160, zero action is a squat in both stances (rear legs sag ~0.4 rad, tilt
    14–17° `[MEAS]`). A trained policy holds its stance with an action offset.
  - `scripts/gate_spawn.py stand` now reports the stance; new `--flat` and probe-only `--leg-kp`.
    Tests 71/71.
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
