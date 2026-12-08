"""Split tasks (Sky 2026-12-07): flat + rough with a graded rough field, and stairs only. Configs and terrain
meshes, no simulator."""

import pytest

from roboforge import terrains


def test_graded_rough_top_rises_one_step_per_row_and_never_goes_flat():
    top = lambda d: terrains.rough_top_m(terrains.ROUGH_TOP_M, terrains.ROUGH_FLOOR_M, terrains.ROUGH_STEP_M, d)  # noqa: E731
    assert terrains.ROUGH_TOP_M == (0.04, 0.24)
    assert top(0.0) == pytest.approx(0.04) and top(1.0) == pytest.approx(0.24)
    assert top(0.3) == pytest.approx(0.10)  # the fixed "rough" field's top: row 3
    assert top(-1.0) == pytest.approx(0.04) and top(2.0) == pytest.approx(0.24)  # clamped
    assert terrains.rough_top_m((0.0, 0.0), 0.02, 0.02, 0.5) == pytest.approx(0.04)  # at least one step


def test_flat_rough_describes_the_rough_by_row():
    cfg = terrains.training_generator("flat_rough")
    assert {n: s.proportion for n, s in cfg.sub_terrains.items()} == {"flat": 0.2, "rough_graded": 0.8}
    text = "\n".join(terrains.describe(cfg))
    assert "10 rows x 10 columns of 8 x 8 m tiles (80 m x 80 m)" in text  # Sky: the 10 x 20 grid was too big
    assert "flat: every 5th tile, staggered, no two touching (20 of 100 tiles)" in text
    assert "columns 0-9: rough_graded" in text
    assert "row 0: rough top 0.04-0.06 m" in text and "row 9: rough top 0.22-0.24 m" in text
    assert "rough_graded bump spacing: (0.1, 0.4) m (drawn per tile)" in text
    assert "risers" not in text  # no stairs


def test_flat_tiles_are_scattered_one_in_five_and_never_touch():
    """Sky 2026-12-07: flat among the rough like the stairs checkerboard, not a block of flat columns."""
    for rows, cols in ((10, 10), (5, 5)):
        cfg = terrains._generator(terrains._MIXES["flat_rough"], rows, cols, (0.0, 1.0),
                                  scatter=terrains.SCATTER["flat_rough"])
        layout = terrains.tile_layout(cfg)
        flat = {(r, c) for r in range(rows) for c in range(cols) if layout[r][c] == "flat"}
        assert len(flat) == rows * cols // 5 and all(row.count("flat") == cols // 5 for row in layout)
        assert not any((r + dr, c + dc) in flat for r, c in flat for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                       if (dr, dc) != (0, 0))
    bad = terrains._generator({"flat": 0.25, "rough_graded": 0.75}, 5, 5, (0.0, 1.0), scatter=("flat", 5))
    with pytest.raises(ValueError, match="proportion 1/5"):
        terrains.tile_layout(bad)


def test_the_move_and_all_terrain_rough_is_unchanged():
    for name in ("move", "all_terrain"):
        rough = terrains.training_generator(name).sub_terrains["rough"]
        assert type(rough).__name__ == "HfRandomUniformTerrainCfg" and rough.noise_range == (0.02, 0.10)


pytest.importorskip("isaaclab.terrains")
from roboforge.terrain_gen import AlternatingTerrainGenerator  # noqa: E402


def _tiles(cfg, monkeypatch):
    seen = []
    orig = AlternatingTerrainGenerator._add_sub_terrain

    def spy(self, mesh, origin, row, col, sub):
        seen.append({"row": row, "col": col, "type": type(sub).__name__, "mesh": mesh, "sub": sub})
        return orig(self, mesh, origin, row, col, sub)

    monkeypatch.setattr(AlternatingTerrainGenerator, "_add_sub_terrain", spy)
    AlternatingTerrainGenerator(cfg, device="cpu")
    return seen


def test_flat_rough_grid_gets_rougher_row_by_row_and_varies_tile_to_tile(monkeypatch):
    cfg = terrains.training_generator("flat_rough")
    cfg.seed = 3
    tiles = _tiles(cfg, monkeypatch)
    kinds = [t["type"] for t in tiles]
    assert kinds.count("MeshPlaneTerrainCfg") == 20 and kinds.count("RoughGradedTerrainCfg") == 80
    top = lambda d: terrains.rough_top_m(terrains.ROUGH_TOP_M, terrains.ROUGH_FLOOR_M, terrains.ROUGH_STEP_M, d)  # noqa: E731
    rough = [t for t in tiles if t["type"] == "RoughGradedTerrainCfg"]
    for t in rough:
        lo, hi = t["mesh"].bounds[:, 2]
        r = t["row"]
        assert lo == pytest.approx(0.0, abs=1e-6)  # the tile border, at ground level like every other tile
        assert terrains.ROUGH_FLOOR_M < hi <= top((r + 1) / 10) + 1e-6, (r, hi)  # never above the row's top
    by_row = {r: [t["mesh"].bounds[1, 2] for t in rough if t["row"] == r] for r in range(10)}
    assert sum(by_row[9]) / len(by_row[9]) - sum(by_row[0]) / len(by_row[0]) > 0.15
    spacing = [t["sub"].downsampled_scale for t in rough]
    assert terrains.ROUGH_SPACING_M == (0.10, 0.40)
    assert all(0.10 <= w <= 0.40 for w in spacing) and len(set(spacing)) == len(spacing)  # one per tile
    assert max(spacing) - min(spacing) > 0.25


def test_every_staircase_has_one_riser_height(monkeypatch):
    """Sky 2026-12-07: risers constant within a staircase, different staircases free within the range. Isaac
    Lab's pyramids take one riser per tile: every height level of the mesh is a whole number of risers."""
    d = 0.37
    cfg = terrains._generator(terrains._MIXES["stairs_tall"], 1, 2, (d, d), terrains.STAIR_RISER_M,
                              terrains.STANDARD_TREAD_M)
    h = terrains.STAIR_RISER_M[0] + d * (terrains.STAIR_RISER_M[1] - terrains.STAIR_RISER_M[0])
    tiles = _tiles(cfg, monkeypatch)
    assert {t["type"] for t in tiles} == {"MeshPyramidStairsTerrainCfg", "MeshInvertedPyramidStairsTerrainCfg"}
    for t in tiles:
        z = sorted({round(float(v), 5) for v in t["mesh"].vertices[:, 2]})
        steps = [b - a for a, b in zip(z, z[1:])]
        assert len(steps) >= 7 and all(s == pytest.approx(h, abs=1e-4) for s in steps), (t["type"], steps)


def _terms(cfg):
    return {n: (t.func, t.weight, repr(t.params)) for n, t in vars(cfg.rewards).items() if t is not None}


def _obs(cfg):
    return [n for n, t in vars(cfg.observations.policy).items() if t is not None and hasattr(t, "func")]


def test_flat_rough_task_is_all_terrain_v2s_movement_half():
    pytest.importorskip("robot_lab.assets.unitree")
    from roboforge.tasks.locomotion import stairs as S

    ours, v2 = S.B2WFlatRoughEnvCfg(), S.B2WAllTerrainV2EnvCfg()
    assert set(S.FLAT_ROUGH_DROPPED) == {"stair_climb", "stair_lift", "stair_reverse", "stair_descend"}
    assert _terms(ours) == {n: t for n, t in _terms(v2).items() if n not in S.FLAT_ROUGH_DROPPED}
    assert ours.commands.base_velocity.ranges == v2.commands.base_velocity.ranges
    assert ours.commands.base_velocity.rel_standing_envs == v2.commands.base_velocity.rel_standing_envs
    assert ours.penalty_upright_gate is False and ours.move_hold_settle_s == v2.move_hold_settle_s
    assert set(ours.scene.terrain.terrain_generator.sub_terrains) == {"flat", "rough_graded"}
    assert ours.curriculum.climb is not None and ours.curriculum.behaviour is not None
    assert _obs(ours) == _obs(v2)


def test_stairs_only_task_is_the_climb_task_with_v2s_climb_settings():
    pytest.importorskip("robot_lab.assets.unitree")
    from roboforge.tasks.locomotion import stair_climb as C
    from roboforge.tasks.locomotion import stairs as S

    ours, climb = S.B2WStairsOnlyEnvCfg(), S.B2WStairsClimbEnvCfg()
    mine = _terms(ours)
    assert mine.pop("stair_descend") == (C.stair_descend, S.ALL_DESCEND_WEIGHT, "{}")
    assert mine == _terms(climb)  # the climb run's rewards, posture penalty and diagonal climb terms
    assert not any(n.startswith(("move_", "yaw_", "side_")) for n in mine)  # no movement terms
    assert (ours.climb_intended_heading, ours.climb_speed_cap, ours.penalty_upright_gate) == (True, True, False)
    assert not getattr(climb, "climb_intended_heading", False)  # the climb run's task is unchanged
    assert ours.commands.base_velocity.ranges == climb.commands.base_velocity.ranges
    gen = ours.scene.terrain.terrain_generator
    assert {n: (s.proportion, s.step_height_range, s.step_width) for n, s in gen.sub_terrains.items()} == {
        "stairs_up": (0.5, (0.15, 0.25), 0.30), "stairs_down": (0.5, (0.15, 0.25), 0.30)}
    assert gen.step_width_range is None  # one tread everywhere
    assert ours.curriculum.behaviour is not None
    assert _obs(ours) == _obs(climb) == _obs(S.B2WFlatRoughEnvCfg())  # checkpoints load across the split


def test_split_tasks_have_no_flat_border_and_end_robots_at_the_grid_edge():
    """Sky 2026-12-07: no flat border round the checkerboard; outside it is out of bounds. Ended a scan's reach
    inside the edge (0.94 m for the B2-W's 1.6 x 1.0 m scan, any heading), so every ray still hits ground."""
    pytest.importorskip("robot_lab.assets.unitree")
    import math

    from roboforge.tasks.locomotion import stairs as S

    for C in (S.B2WFlatRoughEnvCfg, S.B2WStairsOnlyEnvCfg):
        cfg = C()
        gen = cfg.scene.terrain.terrain_generator
        assert gen.border_width == 0.0
        assert terrains.scan_reach_m(cfg) == pytest.approx(math.hypot(0.8, 0.5))
        oob = cfg.terminations.terrain_out_of_bounds
        assert oob.params["distance_buffer"] == 1.0 and oob.time_out  # truncated, not a failure (robot_lab)
        assert "no border: the tiles are the whole map, outside them is out of bounds" in terrains.describe(gen)
    for C in (S.B2WStairsClimbEnvCfg, S.B2WAllTerrainV2EnvCfg):  # the earlier runs' tasks are unchanged
        cfg = C()
        assert cfg.scene.terrain.terrain_generator.border_width == 20.0
        assert cfg.terminations.terrain_out_of_bounds.params["distance_buffer"] == 3.0


def test_a_borderless_grid_mesh_ends_at_the_tiles():
    cfg = terrains._generator(terrains._MIXES["flat_rough"], 5, 5, (0.0, 1.0), scatter=terrains.SCATTER["flat_rough"])
    cfg.border_width = 0.0
    lo, hi = AlternatingTerrainGenerator(cfg, device="cpu").terrain_mesh.bounds
    assert lo[:2] == pytest.approx([-20.0, -20.0]) and hi[:2] == pytest.approx([20.0, 20.0])
    cfg.border_width = 20.0
    lo, hi = AlternatingTerrainGenerator(cfg, device="cpu").terrain_mesh.bounds
    assert lo[:2] == pytest.approx([-40.0, -40.0])  # Isaac Lab's border, as before


def test_split_experiments_train_from_scratch_and_are_registered():
    import gymnasium as gym

    import roboforge.tasks.locomotion  # noqa: F401  (registers the task ids)
    from roboforge import runs

    for name, task in (("b2w_flatrough_physx", "RoboForge-Velocity-FlatRough-B2W-v0"),
                       ("b2w_stairsonly_physx", "RoboForge-Velocity-StairsOnly-B2W-v0")):
        e = runs.load_experiment(name)
        assert e.task == task and not e.init_from
        assert (e.physics, e.num_envs, e.seed, e.max_iterations) == ("ovphysx", 4096, 42, 10000)
        assert gym.spec(task) is not None
