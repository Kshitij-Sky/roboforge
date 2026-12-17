# RoboForge

**A pipeline from your own robot design to a locomotion policy you can trust on hardware.**
You describe a wheeled-legged robot: a parametric spec today, a SolidWorks export later.
RoboForge turns it into an Isaac Lab simulation model, trains velocity-tracking policies with
reinforcement learning, and measures what they actually do. It is built on Isaac Lab 3.0 and
robot_lab.

The first robot is our own wheeled quadruped, **v1**. The goal is a robot-generic pipeline: any
wheeled quadruped, and later humanoids, through the same tasks and tools. That code is built up
gradually, one robot at a time.

> **Status (2026-12-17):** v1 trains on blind locomotion tasks (six basic moves, stairs, all
> terrain, holding still at zero command) at fidelity M0, on PhysX. Actuator models, model
> validation, deployment and system identification are not started. The live status, decisions
> and rules are in **[TRACKER.md](TRACKER.md)**.

---

## Why this exists

Good GPU simulators and RL frameworks already exist. What is missing is a plug-and-play path from
*your own robot* to *a policy that works on your own hardware*, with enough evidence along the way
to trust it. Most sim-to-real failures come from the parts every framework leaves to you:
- wrong mass properties
- an idealised actuator (no torque-speed limit, friction, latency or heating)
- unmodelled sensor noise and delay
- observation mismatches between the training code and the robot code

RoboForge is the layer that handles those.

## How it works

```
robot.yaml (parametric spec, or later a SolidWorks URDF)  +  robots/motors.yaml (motor catalog)
        │
        ▼  rf check / rf build
robots/<robot>/build/: URDF (for Isaac Lab), MJCF (for MuJoCo tools), profile.json (names, geometry, limits)
        │
        ▼  Isaac Lab 3.0 converts the URDF to USD at launch
task (robot_lab's wheeled velocity task + our behaviour terms)  ×  experiment (experiments/*.yaml)
        │
        ▼  rf train  (PhysX via OVPhysX, 4096 robots, RSL-RL PPO)
run folder: checkpoints + frozen manifest  ──▶  rf play / eval / climb, probe scripts
```

Planned beyond this: an actuator and thermal model, a second-engine check, an ONNX deploy runtime
tested against a fine-timestep MuJoCo simulator with latency and noise, and system identification
from robot logs.

**Physics engine.** Training runs on PhysX (`ovphysx`, kit-less). Newton / MuJoCo-Warp is in the
stack too, and `rf play` and `rf inspect` use Newton's viewer, but policies trained on Newton did
not learn to turn in place because of friction differences, so PhysX is the training engine for
now (TRACKER D-016).

**Model fidelity.** Every policy is stamped with the fidelity of the model it was trained on. Only
M3 and above are hardware candidates.

| Level | Model contents |
|---|---|
| M0 | Parametric spec, lumped or section inertia (v1 today) |
| M1 | SolidWorks mass properties |
| M2 | Every link weighed |
| M3 | Actuators fitted to bench data |
| M4 | Whole-robot system identification |

## The v1 robot

A 64.94 kg `[WB]` wheeled quadruped with Unitree joint naming
(`{FL,FR,RL,RR}_{hip,thigh,calf,wheel}_joint`), defined in
[`robots/v1_wheeled_quad/robot.yaml`](robots/v1_wheeled_quad/robot.yaml):
- thigh 0.28 m and calf 0.18 m `[EST]`, wheel radius 0.100 m `[WB]`
- hip and thigh: RobStride 04 with a 1.5:1 stage, 180 N·m peak `[EST]`
- knee: a 300 N·m QDD actuator `[3P]`; wheels: RobStride 06 hub motors, 36 N·m peak `[3P]`

Unitree's B2-W was the reference robot: we reproduced robot_lab's B2-W behaviour on our stack,
then moved the tasks over to v1.

## Repository layout

```
TRACKER.md          the single status document; each folder has a linked sub-tracker
robots/             one folder per robot (robot.yaml; build/ is generated, never hand-edited)
  motors.yaml       motor catalog: datasheet motors and robot_lab presets
src/roboforge/
  cli.py            the `rf` command
  model/            spec, URDF/MJCF generation, robot contract, profile, stance (no Isaac Lab import)
  tasks/locomotion/ Isaac Lab tasks: generic.py (any robot package) and behaviour terms
                    (moves, stair_climb, movement, pose, all_terrain, hold); stairs.py (B2-W tasks)
  runs.py play.py evaluate.py climb_measure.py torque_record.py inspector.py terrains.py ...
  actuators/ sensors/ eval/   placeholders for the planned actuator, sensor and evaluation work
experiments/        one YAML per experiment (task, engine, budget, overrides, init_from)
scripts/            setup, robot build, training benchmark, upstream switching, probe scripts
benchmarks/         real-robot reference values and benchmark results on our hardware
deploy/ tools/      planned: robot-side runtime; CAD import, validation and sysid tools
third_party/        git submodules, pinned: Isaac Lab, robot_lab (never edited)
tests/
```

Training logs land in `logs/rsl_rl/<experiment>/<run_id>/`, which is not in git.

## Quickstart

You need an NVIDIA GPU (Turing or newer), uv, and Python 3.12 (uv fetches it). Development
happens on Windows 11; Linux works too.

```bash
git clone --recursive https://github.com/Kshitij-Sky/roboforge.git && cd roboforge
bash scripts/setup_workspace.sh          # Windows: powershell -File scripts\setup_workspace.ps1
# Windows, every new terminal:  . .\scripts\env.ps1   (uv, caches and Python live in the workspace)
uv run pytest -q
```

Robot model:

```bash
uv run rf check v1_wheeled_quad          # readiness for Isaac Lab: blockers, training gaps, fidelity gaps
uv run rf build v1_wheeled_quad          # URDF + MJCF + profile.json into robots/v1_wheeled_quad/build/
uv run rf inspect v1_wheeled_quad        # the converted robot standing in Newton's viewer, motor load vs rating
uv run rf motors --robot v1_wheeled_quad # the motors behind each joint
```

Experiments and runs:

```bash
uv run rf experiments                    # experiment files
uv run rf train v1_moves_physx --detach  # train one (runs land in logs/rsl_rl/)
uv run rf runs                           # every run: status, progress, resume chains
uv run rf resume <run> --iterations 2000 # continue into a new run folder
uv run rf play <run> --envs 9            # watch and drive it (I/K, J/L, U/O); live motor torque panel
uv run rf eval <run> --axis yaw          # speed sweep against the command
uv run rf climb <run>                    # whole stair flights up and down, per riser height
uv run rf terrain <experiment>           # look at an experiment's training terrain first
```

The full command list, with the probe scripts, is in
[experiments/TRACKER.md](experiments/TRACKER.md#workflow). A run is frozen: playback and evaluation
rebuild it from its own manifest, not from the current experiment file.

Upstream versions: `python scripts/upstream.py status`; `try` tests a newer tag on its own branch.

---

## Built on — credits

RoboForge stands on the work of these projects and authors. Where we adapt code, the original
license header is kept in the file and the project is listed here.

| Project | Authors | License | How RoboForge uses it |
|---|---|---|---|
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab) | The Isaac Lab Project Developers (NVIDIA et al.) | BSD-3-Clause | Training framework (v3.0); `pyproject.toml` layout adapted from its external-project template |
| [robot_lab](https://github.com/fan-ziqi/robot_lab) | Ziqi Fan and contributors | Apache-2.0 | Base library: wheeled-legged velocity tasks, MDP terms, PPO configs, the B2-W reference task |
| PhysX / OVPhysX | NVIDIA | PhysX SDK BSD-3-Clause; OVPhysX under NVIDIA's terms (installed as a dependency, not redistributed) | Training physics engine (kit-less) |
| [Newton](https://github.com/newton-physics/newton) | Newton contributors; a Linux Foundation project initiated by Disney Research, Google DeepMind and NVIDIA | Apache-2.0 | Second physics backend; GL viewer for `rf play` and `rf inspect` |
| [MuJoCo](https://github.com/google-deepmind/mujoco) / [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) | Google DeepMind (MuJoCo Warp with NVIDIA) | Apache-2.0 | Newton's solver; CPU model checks; planned validation and `mujoco.sysid` |
| [RSL-RL](https://github.com/leggedrobotics/rsl_rl) | ETH Zurich (Robotic Systems Lab) and NVIDIA | BSD-3-Clause | PPO |
| [rl_sar](https://github.com/fan-ziqi/rl_sar) | Ziqi Fan and contributors | Apache-2.0 | Reference for robot-side deployment and sim-to-sim (planned) |
| [quadrrl](https://github.com/lbnmahs/quadrrl) | Laban Njoroge, Manal Helal | BSD-3-Clause | Fair-Morph matched-reward benchmarking idea (planned) |
| [mjlab](https://github.com/mujocolab/mjlab) | Kevin Zakka, Qiayuan Liao, Brent Yi, Louis Le Lay, Koushil Sreenath, Pieter Abbeel | Apache-2.0 | Fallback framework |
| [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) / [reaf-sim](https://github.com/google-deepmind/reaf-sim) | Google DeepMind | Apache-2.0 | Design inspiration: hardware/task layer split (no code used) |
| [legged_gym](https://github.com/leggedrobotics/legged_gym) | Nikita Rudin, ETH Zurich and NVIDIA | BSD-3-Clause | Lineage of massively parallel locomotion RL (no code used) |
| [SolidWorks to URDF Exporter](https://github.com/ros/solidworks_urdf_exporter) | ROS community | MIT | Planned CAD export path |

Methods we build on:
- J. Hwangbo et al., *Learning agile and dynamic motor skills for legged robots*, Science
  Robotics 2019 (actuator modelling for sim-to-real).
- N. Rudin et al., *Learning to Walk in Minutes Using Massively Parallel Deep RL*, CoRL 2021.
- C. Rucker & P. Wensing, *Smooth Parameterization of Rigid-Body Inertia*, IEEE RA-L 2022
  (physically consistent inertia identification, planned through `mujoco.sysid`).

## License

RoboForge's own code is licensed under the **Apache License 2.0** ([LICENSE](LICENSE)),
Copyright 2026 The RoboForge Authors.

- Third-party code adapted into this repository keeps its original license header (BSD-3-Clause, MIT
  or Apache-2.0). All are compatible with Apache-2.0.
- **Third-party robot models and meshes** (e.g. Unitree, Deep Robotics, ANYbotics descriptions
  shipped with robot_lab) are **not redistributed** here. They are fetched from their upstream
  repositories by the setup scripts and remain under their owners' terms.
- NVIDIA Isaac Sim is optional and not included; if you install it, its own license terms apply.
- Robot and company names are trademarks of their respective owners. Their use here is for
  identification only and implies no affiliation or endorsement.
