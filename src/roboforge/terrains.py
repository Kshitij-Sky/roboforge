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

PRESETS = ("flat", "rough", "slope_up", "slope_down", "stairs", "stairs_up", "stairs_down", "boxes", "mixed",
           "stairs_tall", "stairs_tall_up", "stairs_tall_down", "rough_graded", "flat_rough")

TILE_M = 8.0                  # [CFG] Isaac Lab ROUGH_TERRAINS_CFG tile size
STEP_HEIGHT_M = (0.05, 0.25)  # [CFG] riser height across difficulty 0 -> 1 (robot_lab: 0.05-0.23)
STEP_WIDTH_M = (0.20, 0.40)   # [CFG] tread depth, uniform per tile. Sky 2026-12-04: margin either side of
#                               real stairs (code minimums 0.254 m IRC, 0.279 m IBC [3P]). robot_lab: 0.30 fixed
PLATFORM_M = 3.0              # [CFG] flat centre platform where robots spawn

# Stair risers (Sky 2026-12-08): 0.15-0.25 m by difficulty, one standard tread everywhere; row r draws
# 0.15 + 0.01 r to 0.16 + 0.01 r m. Sky: real stairs average ~0.17 m and stay under ~0.20 m; the B2-W runs
# trained to 0.40 m, and on 0.25 m stairs the stairs-only policy took 2-3 steps at a time. Building-code
# maxima [3P, secondary sources, primary texts not read]: IBC 0.178 m, IRC 0.197 m, India NBC 2016 0.19 m
# residential / 0.15 m public, Canada 0.20 m, UK Approved Document K 0.17 m general access / 0.22 m private,
# Japan ~0.23 m residential. A measured global average was not found. 0.25 m covers every maximum found.
STAIR_RISER_M = (0.15, 0.25)  # [CFG] Sky 2026-12-08
# rf climb's riser range: the B2-W stair range (Sky 2026-12-05, floor lowered from 0.20 m the same day after
# robot_lab's task stalled in row 0 [MEAS, run deleted]), kept so the gauge measures past the training
# range. 0.40 m is 3.5x the B2-W wheel radius (0.113 m [URDF]).
GAUGE_RISER_M = (0.10, 0.40)  # [CFG] Sky 2026-12-05
STANDARD_TREAD_M = 0.30       # [CFG] robot_lab / Isaac Lab; code minimums 0.254 m IRC, 0.279 m IBC [3P]

# Graded rough (Sky 2026-12-07: flat + rough, the rough as rough as possible). Isaac Lab's random-uniform
# field ignores difficulty (hf_terrains.random_uniform_terrain), so the "rough" tiles are the same
# 0.02-0.10 m field on every row and their curriculum row says nothing about roughness. "rough_graded"
# (terrain_gen.RoughGradedTerrainCfg) is the same field with its top height rising with difficulty: heights
# drawn from ROUGH_FLOOR_M to the top in ROUGH_STEP_M steps, the top 0.04 m at difficulty 0 and 0.24 m at 1,
# one step per row. The "rough" field (top 0.10 m) is row 3. Top row about twice the wheel radius
# (0.113 m [URDF]), past what wheels can roll over, so the curriculum finds the limit [EST].
# Bump spacing (Sky 2026-12-07: vary the roughness): drawn per tile, 0.10-0.40 m between height samples. At
# 0.10 m (Isaac Lab's, the grid) the field is sharp-edged blocks narrower than the wheel (0.226 m diameter
# [URDF]); at 0.40 m it is rolling bumps wider than the wheel, the same heights with gentler slopes [EST].
ROUGH_FLOOR_M = 0.02          # [CFG] Isaac Lab / robot_lab rough field
ROUGH_STEP_M = 0.02           # [CFG] Isaac Lab / robot_lab rough field
ROUGH_TOP_M = (0.04, 0.24)    # [EST] top height across difficulty 0 -> 1, see above
ROUGH_SPACING_M = (0.10, 0.40)  # [EST] bump spacing drawn per tile, see above


def rough_top_m(top_range: tuple[float, float], floor: float, step: float, difficulty: float) -> float:
    """Graded rough: the field's top height at ``difficulty``, on the ``step`` grid above ``floor`` and at
    least one step above it (so the field is never flat)."""
    top = top_range[0] + min(max(difficulty, 0.0), 1.0) * (top_range[1] - top_range[0])
    return floor + step * max(1, round((top - floor) / step))


def _recipes(riser: tuple[float, float] = STEP_HEIGHT_M, tread: float | tuple[float, float] = STEP_WIDTH_M) -> dict:
    """name -> factory for one sub-terrain cfg (proportion set later). ``riser``: stair height range over
    difficulty 0 -> 1; ``tread``: one depth, or a range the generator draws from per tile."""
    from isaaclab import terrains as tg

    from roboforge.terrain_gen import RoughGradedTerrainCfg

    width = sum(tread) / 2 if isinstance(tread, tuple) else float(tread)  # a range is redrawn per tile
    stairs = dict(step_height_range=tuple(riser), step_width=width, platform_width=PLATFORM_M,
                  border_width=1.0, holes=False)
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
        "rough_graded": lambda: RoughGradedTerrainCfg(proportion=1.0, noise_range=(ROUGH_FLOOR_M, ROUGH_TOP_M[1]),
                                                      noise_step=ROUGH_STEP_M, border_width=0.25,
                                                      top_range=ROUGH_TOP_M, spacing_range=ROUGH_SPACING_M),
    }


# Playback presets: recipe -> share of the tiles.
_MIXES = {
    "rough": {"rough": 1.0},
    "slope_up": {"slope_up": 1.0},
    "slope_down": {"slope_down": 1.0},
    "stairs_up": {"stairs_up": 1.0},
    "stairs_down": {"stairs_down": 1.0},
    "boxes": {"boxes": 1.0},
    "rough_graded": {"rough_graded": 1.0},
    "flat_rough": {"flat": 0.2, "rough_graded": 0.8},  # flat scattered among the rough (SCATTER)
    "stairs": {"stairs_up": 0.5, "stairs_down": 0.5},
    "mixed": {k: 1.0 / 6 for k in ("rough", "slope_up", "slope_down", "stairs_up", "stairs_down", "boxes")},
    "stairs_tall": {"stairs_up": 0.5, "stairs_down": 0.5},
    "stairs_tall_up": {"stairs_up": 1.0},
    "stairs_tall_down": {"stairs_down": 1.0},
}
_PRESET_SIZES = {k: (STAIR_RISER_M, STANDARD_TREAD_M) for k in ("stairs_tall", "stairs_tall_up", "stairs_tall_down")}

# Training mixes. Stairs: 70% stair tiles (half up, half down), so flights recur every 8 m in
# both directions; 15% flat for turning and recovery; 15% mild rough so the policy does not
# overfit perfect floors.
TRAINING_MIXES = {
    "stairs": {"stairs_up": 0.35, "stairs_down": 0.35, "flat": 0.15, "rough": 0.15},  # [CFG]
    # Sky 2026-12-05: stairs only, half up and half down, risers STAIR_RISER_M, standard tread
    "stairs_tall": {"stairs_up": 0.5, "stairs_down": 0.5},
    # Sky 2026-12-06: fine-tune the stair climber on flat + rough ground to hold the pose and learn the
    # stepping yaw. Rough is the 0.02-0.10 m random-uniform field, the same on every row.
    "move": {"flat": 0.5, "rough": 0.5},
    # Sky 2026-12-06: one policy for everything, fine-tuned from the movement policy: a quarter each of flat,
    # rough, stairs up and stairs down (the stairs share columns as a checkerboard), tall risers as in
    # stairs_tall, where model_15300 learned to climb.
    "all_terrain": {"flat": 0.25, "rough": 0.25, "stairs_up": 0.25, "stairs_down": 0.25},
    # Sky 2026-12-07: flat + rough, the rough as rough as possible, only 20% flat. The rough is graded by
    # curriculum row (ROUGH_TOP_M), not the fixed field of "move" and "all_terrain". Sky, same day, on the
    # first grid (flat in a block of columns, 80 m x 160 m): too big, mostly flat. Now the flat tiles are
    # scattered among the rough ones like the stairs checkerboard (SCATTER), on a 10 x 10 grid (TRAINING_GRIDS).
    "flat_rough": {"flat": 0.2, "rough_graded": 0.8},
}
# Tile types placed on every k-th tile, staggered so no two touch (terrain_gen.AlternatingTerrainGeneratorCfg)
SCATTER = {"flat_rough": ("flat", 5)}
TRAINING_GRIDS = {"flat_rough": (10, 10)}  # rows x cols; the others are Isaac Lab's 10 x 20
TRAINING_SIZES = {  # name -> (riser range over difficulty, tread)
    "stairs": (STEP_HEIGHT_M, STEP_WIDTH_M),
    "stairs_tall": (STAIR_RISER_M, STANDARD_TREAD_M),
    "move": (STEP_HEIGHT_M, STEP_WIDTH_M),  # no stairs: unused
    "all_terrain": (STAIR_RISER_M, STANDARD_TREAD_M),
    "flat_rough": (STEP_HEIGHT_M, STEP_WIDTH_M),  # no stairs: unused
}


def sub_terrains(mix: dict[str, float], riser: tuple[float, float] = STEP_HEIGHT_M,
                 tread: float | tuple[float, float] = STEP_WIDTH_M) -> dict:
    recipes = _recipes(riser, tread)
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
    scatter = getattr(gen_cfg, "scatter", None)
    if scatter:
        name, k = scatter
        if name not in subs or abs(subs[name].proportion - 1.0 / k) > 1e-6:
            raise ValueError(f"scatter {scatter}: needs sub-terrain '{name}' with proportion 1/{k}")
        rest = copy.copy(gen_cfg)
        rest.sub_terrains = {n: c for n, c in subs.items() if n != name}
        rest.scatter = None
        base = tile_layout(rest)
        return [[name if (c + 2 * r) % k == 0 else base[r][c] for c in range(gen_cfg.num_cols)]
                for r in range(gen_cfg.num_rows)]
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


def _generator(mix: dict, rows: int, cols: int, difficulty_range: tuple[float, float],
               riser: tuple[float, float] = STEP_HEIGHT_M, tread: float | tuple[float, float] = STEP_WIDTH_M,
               scatter: tuple[str, int] | None = None):
    from roboforge.terrain_gen import AlternatingTerrainGeneratorCfg

    # curriculum=True lays tile types out in columns (by proportion) and difficulty along rows,
    # so the pattern is regular rather than a random scatter. Stairs up/down share their columns
    # and alternate tile by tile (roboforge.terrain_gen).
    return AlternatingTerrainGeneratorCfg(
        size=(TILE_M, TILE_M), border_width=20.0, num_rows=rows, num_cols=cols,
        horizontal_scale=0.1, vertical_scale=0.005, slope_threshold=0.75, use_cache=False,
        curriculum=True, difficulty_range=difficulty_range, sub_terrains=sub_terrains(mix, riser, tread),
        alternate=ALTERNATE if set(ALTERNATE) <= set(mix) else None,
        step_width_range=tuple(tread) if isinstance(tread, tuple) else None,
        scatter=scatter,
    )


def training_generator(name: str, rows: int | None = None, cols: int | None = None):
    """Terrain for a training task: difficulty 0 -> 1 down the rows, tile types across the columns (or
    scattered, SCATTER). Grid size: TRAINING_GRIDS, else 10 x 20."""
    if name not in TRAINING_MIXES:
        raise ValueError(f"unknown training terrain '{name}' (have: {', '.join(TRAINING_MIXES)})")
    riser, tread = TRAINING_SIZES[name]
    r0, c0 = TRAINING_GRIDS.get(name, (10, 20))
    return _generator(TRAINING_MIXES[name], rows or r0, cols or c0, (0.0, 1.0), riser, tread, SCATTER.get(name))


def describe(gen_cfg) -> list[str]:
    """Plain-text summary of a terrain grid: tile types by column, stair sizes by row."""
    layout = tile_layout(gen_cfg)
    rows, cols = gen_cfg.num_rows, gen_cfg.num_cols
    sx, sy = gen_cfg.size
    out = [f"{rows} rows x {cols} columns of {sx:g} x {sy:g} m tiles ({rows * sx:g} m x {cols * sy:g} m); "
           "difficulty rises along the rows (x)"]
    if gen_cfg.border_width <= 0:
        out.append("no border: the tiles are the whole map, outside them is out of bounds")
    scatter = getattr(gen_cfg, "scatter", None)
    if scatter:
        name, k = scatter
        out.append(f"{name}: every {k}th tile, staggered, no two touching "
                   f"({sum(row.count(name) for row in layout)} of {rows * cols} tiles)")
        layout = [[None if n == name else n for n in row] for row in layout]
    runs, start = [], 0
    for c in range(1, cols + 1):
        if c == cols or {layout[r][c] for r in range(rows)} != {layout[r][start] for r in range(rows)}:
            kinds = sorted({layout[r][start] for r in range(rows)} - {None})
            board = " (checkerboard)" if len(kinds) == 2 else ""
            runs.append(f"columns {start}-{c - 1}: {' / '.join(kinds)}{board}")
            start = c
    out += runs
    stairs = [s for s in gen_cfg.sub_terrains.values() if hasattr(s, "step_height_range")]
    if stairs:
        lo, hi = stairs[0].step_height_range
        d0, d1 = gen_cfg.difficulty_range
        tread = getattr(gen_cfg, "step_width_range", None) or stairs[0].step_width
        out.append(f"stair tread: {tread} m" + (" (drawn per tile)" if isinstance(tread, tuple) else " (every tile)"))
        s0 = stairs[0]
        n = None
        if not isinstance(tread, tuple):  # Isaac Lab's pyramid: steps between border and platform, plus the platform
            n = int((sx - 2 * s0.border_width - s0.platform_width) // (2 * tread) + 1) + 1
            out.append(f"each flight: {n} risers from the tile edge to the centre platform")
        for r in range(rows):
            a = lo + (hi - lo) * (d0 + (d1 - d0) * r / rows)
            b = lo + (hi - lo) * (d0 + (d1 - d0) * (r + 1) / rows)
            flight = f", flight {n * a:.2f}-{n * b:.2f} m tall" if n else ""
            out.append(f"  row {r}: risers {a:.3f}-{b:.3f} m{flight}")
    graded = [s for s in gen_cfg.sub_terrains.values() if hasattr(s, "top_range")]
    if graded:
        g = graded[0]
        d0, d1 = gen_cfg.difficulty_range
        floor, step = g.noise_range[0], g.noise_step
        out.append(f"rough_graded: heights from {floor:.2f} m to a top that rises with the row, {step:.2f} m steps")
        if getattr(g, "spacing_range", None):
            out.append(f"rough_graded bump spacing: {g.spacing_range} m (drawn per tile)")
        for r in range(rows):
            a = rough_top_m(g.top_range, floor, step, d0 + (d1 - d0) * r / rows)
            b = rough_top_m(g.top_range, floor, step, d0 + (d1 - d0) * (r + 1) / rows)
            out.append(f"  row {r}: rough top {a:.2f}-{b:.2f} m")
    return out


def flight(sub_cfg, tile: float = TILE_M) -> tuple[float, float, int]:
    """One Isaac Lab stairs pyramid (up or down) seen from its centre: ``(inner, tread, risers)``. ``inner`` is
    the distance from the tile centre (along x or y; the rings are square, so Chebyshev distance) of the first
    riser edge, at the platform; the edges follow every ``tread`` m, the last one, edge ``risers`` - 1, at the
    tile border. Mirrors mesh_terrains.pyramid_stairs_terrain (and the inverted one)."""
    steps = int((tile - 2 * sub_cfg.border_width - sub_cfg.platform_width) // (2 * sub_cfg.step_width) + 1)
    inner = (tile - 2 * sub_cfg.border_width) / 2 - steps * sub_cfg.step_width
    return inner, float(sub_cfg.step_width), steps + 1


def climb_grid(risers: list[float]):
    """Measurement grid for ``rf climb``: one row per riser height (exact, not drawn), each row one stairs-up
    tile (a pit: climb out) and one stairs-down tile (a pyramid: descend), the tall-stairs geometry
    (STANDARD_TREAD_M treads, PLATFORM_M platform, 1 m border)."""
    lo, hi = GAUGE_RISER_M
    cfg = _generator({"stairs_up": 0.5, "stairs_down": 0.5}, len(risers), 2, (0.0, 1.0), GAUGE_RISER_M,
                     STANDARD_TREAD_M)
    cfg.row_difficulties = tuple((h - lo) / (hi - lo) for h in risers)
    return cfg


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


def scan_reach_m(cfg) -> float:
    """Furthest height-scan ray from the base, any heading: half the grid's diagonal (the scan turns with the
    robot's yaw). B2-W: 1.6 x 1.0 m grid -> 0.94 m [CFG, robot_lab]."""
    size = cfg.scene.height_scanner.pattern_cfg.size
    return math.hypot(size[0] / 2, size[1] / 2)


def no_outer_border(cfg) -> None:
    """Sky 2026-12-07: no flat border round the grid; anything outside the tiles is out of bounds. The grid is
    the whole map (Isaac Lab's default is a 20 m flat border), and a robot is ended (as a time-out, robot_lab's
    terrain_out_of_bounds) when its base comes within the height scan's reach of the edge, rounded up to 0.1 m:
    beyond the edge there is no ground for the scan's rays to hit, and an unhit ray is not a number the
    rewards that read the scan can use."""
    cfg.scene.terrain.terrain_generator.border_width = 0.0
    cfg.terminations.terrain_out_of_bounds.params["distance_buffer"] = math.ceil(scan_reach_m(cfg) * 10) / 10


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
    riser, tread = _PRESET_SIZES.get(name, (STEP_HEIGHT_M, STEP_WIDTH_M))
    cfg.scene.terrain.terrain_generator = _generator(_MIXES[name], rows, cols, (d, d), riser, tread, SCATTER.get(name))
    cfg.scene.terrain.max_init_terrain_level = None
    # playback never ends an episode at the edge or moves robots between rows
    terms = getattr(cfg, "terminations", None)
    if terms is not None and getattr(terms, "terrain_out_of_bounds", None) is not None:
        terms.terrain_out_of_bounds = None
    curr = getattr(cfg, "curriculum", None)
    if curr is not None and getattr(curr, "terrain_levels", None) is not None:
        curr.terrain_levels = None
