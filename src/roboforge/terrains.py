"""Terrains: one place for the sub-terrain recipes used by playback and by training tasks.

Built from Isaac Lab's terrain generator. The ground is a regular grid of 8 m x 8 m tiles laid
edge to edge in both directions (Isaac Lab's ROUGH_TERRAINS_CFG layout), so features repeat at
8 m intervals across the whole area. Each stairs/slope tile is a pyramid around a 3 m flat
centre platform:
  stairs_down / slope_down : centre on top, the terrain falls away outward (a pyramid)
  stairs_up   / slope_up   : centre in a pit, the terrain rises outward (inverted pyramid)
Neighbouring tiles meet at ground level, so crossing tiles means going down one flight and up
the next. Wherever a preset has both stairs_up and stairs_down, they alternate tile by tile in
a checkerboard (roboforge.terrain_gen), so pits and pyramids sit next to each other.

Stair size: the riser follows difficulty (``STEP_HEIGHT_M``); each tile also draws a random value
within its row's band, so risers differ tile to tile. The tread is drawn per tile from
``STEP_WIDTH_M``. Within one flight every step is the same, like a real stair (US codes allow
3/8 in of variation in a flight).

Two users:
  * ``apply(cfg, name, difficulty)``: playback (`rf play --terrain ...`). Fixed difficulty, a
    rows x cols grid (default 5 x 5 = 40 m x 40 m), every tile type laid out in columns.
  * ``training_generator(name)``: training tasks. 10 difficulty rows x 20 columns (80 m x 160 m),
    difficulty rising row by row 0 -> 1; the terrain curriculum moves each robot up a row when it
    covers enough distance and down when it does not (robot_lab / Isaac Lab ``terrain_levels_vel``).

Changing terrain needs a relaunch: the ground is part of the physics scene built at startup.
"""

from __future__ import annotations

import copy
import dataclasses
import math

PRESETS = ("flat", "rough", "slope_up", "slope_down", "stairs", "stairs_up", "stairs_down", "boxes", "mixed")

TILE_M = 8.0                  # [CFG] Isaac Lab ROUGH_TERRAINS_CFG tile size
STEP_HEIGHT_M = (0.05, 0.25)  # [CFG] riser height across difficulty 0 -> 1 (robot_lab: 0.05-0.23)
STEP_WIDTH_M = (0.20, 0.40)   # [CFG] tread depth, uniform per tile. Sky 2026-12-04: margin either side of
#                               real stairs (code minimums 0.254 m IRC, 0.279 m IBC [3P]). robot_lab: 0.30 fixed
PLATFORM_M = 3.0              # [CFG] flat centre platform where robots spawn


def _recipes() -> dict:
    """name -> factory for one sub-terrain cfg (proportion set later)."""
    from isaaclab import terrains as tg

    stairs = dict(step_height_range=STEP_HEIGHT_M, step_width=sum(STEP_WIDTH_M) / 2, platform_width=PLATFORM_M,
                  border_width=1.0, holes=False)  # step_width is redrawn per tile by the generator
    slope = dict(slope_range=(0.0, 0.6), platform_width=PLATFORM_M, border_width=0.25)  # 0.6 = ~31 deg
    return {
        "flat": lambda: tg.MeshPlaneTerrainCfg(proportion=1.0),
        "rough": lambda: tg.HfRandomUniformTerrainCfg(proportion=1.0, noise_range=(0.02, 0.10), noise_step=0.02,
                                                      border_width=0.25),
        "slope_down": lambda: tg.HfPyramidSlopedTerrainCfg(proportion=1.0, **slope),
        "slope_up": lambda: tg.HfInvertedPyramidSlopedTerrainCfg(proportion=1.0, **slope),
        "stairs_down": lambda: tg.MeshPyramidStairsTerrainCfg(proportion=1.0, **stairs),
        "stairs_up": lambda: tg.MeshInvertedPyramidStairsTerrainCfg(proportion=1.0, **stairs),
        "boxes": lambda: tg.MeshRandomGridTerrainCfg(proportion=1.0, grid_width=0.45, grid_height_range=(0.05, 0.20),
                                                     platform_width=PLATFORM_M),
    }


# Playback presets: recipe -> share of the tiles.
_MIXES = {
    "rough": {"rough": 1.0},
    "slope_up": {"slope_up": 1.0},
    "slope_down": {"slope_down": 1.0},
    "stairs_up": {"stairs_up": 1.0},
    "stairs_down": {"stairs_down": 1.0},
    "boxes": {"boxes": 1.0},
    "stairs": {"stairs_up": 0.5, "stairs_down": 0.5},
    "mixed": {k: 1.0 / 6 for k in ("rough", "slope_up", "slope_down", "stairs_up", "stairs_down", "boxes")},
}

# Training mixes. Stairs: 70% stair tiles (half up, half down), so flights recur every 8 m in
# both directions; 15% flat for turning and recovery; 15% mild rough so the policy does not
# overfit perfect floors.
TRAINING_MIXES = {
    "stairs": {"stairs_up": 0.35, "stairs_down": 0.35, "flat": 0.15, "rough": 0.15},  # [CFG]
}


def sub_terrains(mix: dict[str, float]) -> dict:
    recipes = _recipes()
    out = {}
    for key, share in mix.items():
        cfg = recipes[key]()
        cfg.proportion = float(share)
        out[key] = cfg
    return out


ALTERNATE = ("stairs_up", "stairs_down")  # laid out as a checkerboard wherever both are present


def tile_layout(gen_cfg) -> list[list[str]]:
    """Sub-terrain name of every tile, ``[row][col]``, in a curriculum grid.

    The layout of ``terrain_gen.AlternatingTerrainGenerator`` (which calls this): tile types fill
    columns by proportion (Isaac Lab's rule), and the ``alternate`` pair shares its columns as a
    checkerboard by the parity of row + col. Rows run along x, columns along y. Also read by the
    stairs-only rewards (tasks/locomotion/stair_stepping.py) to know which tile a robot is on.
    """
    subs = gen_cfg.sub_terrains
    names = list(subs)
    pair = tuple(getattr(gen_cfg, "alternate", None) or ())
    if not set(pair) <= set(names):
        raise ValueError(f"alternate {pair} not among sub_terrains {names}")
    groups: list[tuple[str, ...]] = []  # the pair counts as one group, at the first pair key
    for n in names:
        if n in pair:
            if pair not in groups:
                groups.append(pair)
        else:
            groups.append((n,))
    props = [sum(subs[n].proportion for n in g) for g in groups]
    total = sum(props)
    cum, acc = [], 0.0
    for p in props:
        acc += p / total
        cum.append(acc)
    cols, rows = gen_cfg.num_cols, gen_cfg.num_rows
    col_group = [next((k for k, c in enumerate(cum) if i / cols + 0.001 < c), len(cum) - 1) for i in range(cols)]
    return [[groups[col_group[c]][(r + c) % 2] if len(groups[col_group[c]]) == 2 else groups[col_group[c]][0]
             for c in range(cols)] for r in range(rows)]


def _generator(mix: dict, rows: int, cols: int, difficulty_range: tuple[float, float]):
    from roboforge.terrain_gen import AlternatingTerrainGeneratorCfg

    # curriculum=True lays tile types out in columns (by proportion) and difficulty along rows,
    # so the pattern is regular rather than a random scatter. Stairs up/down share their columns
    # and alternate tile by tile (roboforge.terrain_gen).
    return AlternatingTerrainGeneratorCfg(
        size=(TILE_M, TILE_M), border_width=20.0, num_rows=rows, num_cols=cols,
        horizontal_scale=0.1, vertical_scale=0.005, slope_threshold=0.75, use_cache=False,
        curriculum=True, difficulty_range=difficulty_range, sub_terrains=sub_terrains(mix),
        alternate=ALTERNATE if set(ALTERNATE) <= set(mix) else None, step_width_range=STEP_WIDTH_M,
    )


def training_generator(name: str, rows: int = 10, cols: int = 20):
    """Terrain for a training task: difficulty 0 -> 1 down the rows, tile types across the columns."""
    if name not in TRAINING_MIXES:
        raise ValueError(f"unknown training terrain '{name}' (have: {', '.join(TRAINING_MIXES)})")
    return _generator(TRAINING_MIXES[name], rows, cols, (0.0, 1.0))


def grid_for(num_envs: int, minimum: int = 5) -> tuple[int, int]:
    """Playback grid: at least minimum x minimum tiles, and at least one tile per robot."""
    n = max(minimum, math.ceil(math.sqrt(max(1, num_envs))))
    return n, n


# --------------------------------------------------------------------------- contact friction

def robot_lab_friction(cfg) -> bool:
    """Make the robot's randomised friction the contact friction on every engine (benchmarks B4).

    robot_lab samples each robot body's friction from ``static_friction_range`` (0.3-1.0) and
    gives the ground 1.0 with combine mode *multiply*, so on PhysX a contact has the robot's
    value. Newton has no combine modes: it takes the larger of the two shapes' friction
    (``newton/_src/solvers/mujoco/kernels.py``, ``contact_params``), so every contact was 1.0 and
    the randomisation did nothing. At 1.0, B2-W cannot skid-steer with robot_lab's wheel gains.

    Fix: the ground gets the bottom of the robot's ranges with combine mode *max*. Newton gives
    max(robot, bottom) = robot. PhysX uses the higher-ranked mode of a pair, which is max, and
    gives the same. The simulation's default material, which robot bodies keep when the
    randomisation is off (``rf inspect``), stays robot_lab's 1.0, so those contacts stay at 1.0.

    Changes nothing and returns False unless the task has robot_lab's ground (1.0, multiply) and
    its material randomisation: the case where the two are exactly equivalent.
    """
    ev = getattr(getattr(cfg, "events", None), "randomize_rigid_body_material", None)
    ground = cfg.scene.terrain.physics_material
    if ev is None or (ground.friction_combine_mode, ground.static_friction, ground.dynamic_friction) != (
            "multiply", 1.0, 1.0):
        return False
    cfg.sim.physics_material = copy.deepcopy(ground)  # robot_lab shares one object for both
    cfg.scene.terrain.physics_material = dataclasses.replace(
        ground, friction_combine_mode="max",
        static_friction=float(ev.params["static_friction_range"][0]),
        dynamic_friction=float(ev.params["dynamic_friction_range"][0]))
    return True


def fixed_friction(cfg, mu: float) -> None:
    """Playback: every robot body and the ground at friction ``mu``, so every contact is ``mu``."""
    ev = getattr(getattr(cfg, "events", None), "randomize_rigid_body_material", None)
    if ev is None:
        raise ValueError("this task has no robot material randomisation to pin")
    ev.params["static_friction_range"] = (mu, mu)
    ev.params["dynamic_friction_range"] = (mu, mu)
    t = cfg.scene.terrain
    t.physics_material = dataclasses.replace(t.physics_material, friction_combine_mode="max",
                                             static_friction=mu, dynamic_friction=mu)


# --------------------------------------------------------------------------- playback terrain

def apply(cfg, name: str, difficulty: float, num_envs: int = 1, grid: tuple[int, int] | None = None) -> None:
    """Playback: swap the scene's ground for a tiled terrain grid at one difficulty (no-op for 'flat')."""
    if name == "flat":
        return
    if name not in _MIXES:
        raise ValueError(f"unknown terrain '{name}' (have: {', '.join(PRESETS)})")
    d = min(max(difficulty, 0.0), 1.0)
    rows, cols = grid or grid_for(num_envs)
    cols = max(cols, len(_MIXES[name]))  # one column per tile type at least, or a type goes missing
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = _generator(_MIXES[name], rows, cols, (d, d))
    cfg.scene.terrain.max_init_terrain_level = None
    # playback never ends an episode at the edge or moves robots between rows
    terms = getattr(cfg, "terminations", None)
    if terms is not None and getattr(terms, "terrain_out_of_bounds", None) is not None:
        terms.terrain_out_of_bounds = None
    curr = getattr(cfg, "curriculum", None)
    if curr is not None and getattr(curr, "terrain_levels", None) is not None:
        curr.terrain_levels = None
