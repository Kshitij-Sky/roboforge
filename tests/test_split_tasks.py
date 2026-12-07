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
    assert "columns 0-3: flat" in text and "columns 4-19: rough_graded" in text  # 20% of 20 columns
    assert "row 0: rough top 0.04-0.06 m" in text and "row 9: rough top 0.22-0.24 m" in text
    assert "risers" not in text  # no stairs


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
        seen.append({"row": row, "col": col, "type": type(sub).__name__, "mesh": mesh})
        return orig(self, mesh, origin, row, col, sub)

    monkeypatch.setattr(AlternatingTerrainGenerator, "_add_sub_terrain", spy)
    AlternatingTerrainGenerator(cfg, device="cpu")
    return seen


def test_flat_rough_grid_gets_rougher_row_by_row(monkeypatch):
    cfg = terrains.training_generator("flat_rough", rows=10, cols=5)
    cfg.seed = 3
    tiles = _tiles(cfg, monkeypatch)
    kinds = [t["type"] for t in tiles]
    assert kinds.count("MeshPlaneTerrainCfg") == 10 and kinds.count("RoughGradedTerrainCfg") == 40
    top = lambda d: terrains.rough_top_m(terrains.ROUGH_TOP_M, terrains.ROUGH_FLOOR_M, terrains.ROUGH_STEP_M, d)  # noqa: E731
    for t in tiles:
        if t["type"] != "RoughGradedTerrainCfg":
            continue
        lo, hi = t["mesh"].bounds[:, 2]
        r = t["row"]
        assert lo == pytest.approx(0.0, abs=1e-6)  # the tile border, at ground level like every other tile
        assert top(r / 10) - 1e-6 <= hi <= top((r + 1) / 10) + 1e-6, (r, hi)


def test_every_staircase_has_one_riser_height(monkeypatch):
    """Sky 2026-12-07: risers constant within a staircase, different staircases free within the range. Isaac
    Lab's pyramids take one riser per tile: every height level of the mesh is a whole number of risers."""
    d = 0.37
    cfg = terrains._generator(terrains._MIXES["stairs_tall"], 1, 2, (d, d), terrains.TALL_RISER_M,
                              terrains.STANDARD_TREAD_M)
    h = terrains.TALL_RISER_M[0] + d * (terrains.TALL_RISER_M[1] - terrains.TALL_RISER_M[0])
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
        "stairs_up": (0.5, (0.10, 0.40), 0.30), "stairs_down": (0.5, (0.10, 0.40), 0.30)}
    assert gen.step_width_range is None  # one tread everywhere
    assert ours.curriculum.behaviour is not None
    assert _obs(ours) == _obs(climb) == _obs(S.B2WFlatRoughEnvCfg())  # checkpoints load across the split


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
