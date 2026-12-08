"""Tall-stairs task (Sky 2026-12-05): robot_lab's B2-W rough task with only the terrain swapped for
stairs-only tiles, risers by row (terrains.STAIR_RISER_M, 0.15-0.25 m), one 0.30 m tread. Configs and meshes,
no simulator."""

import pytest

from roboforge import terrains

pytest.importorskip("isaaclab.terrains")
from roboforge.terrain_gen import AlternatingTerrainGenerator  # noqa: E402


def test_grid_is_half_up_half_down_tall_risers_one_tread(monkeypatch):
    cfg = terrains.training_generator("stairs_tall", rows=10, cols=20)
    assert cfg.step_width_range is None  # one tread, not drawn per tile
    seen = []
    orig = AlternatingTerrainGenerator._add_sub_terrain

    def spy(self, mesh, origin, row, col, sub):
        seen.append((row, col, type(sub).__name__, sub.step_height_range, sub.step_width,
                     float(mesh.bounds[1][2] - mesh.bounds[0][2])))
        return orig(self, mesh, origin, row, col, sub)

    monkeypatch.setattr(AlternatingTerrainGenerator, "_add_sub_terrain", spy)
    AlternatingTerrainGenerator(cfg, device="cpu")
    kinds = [k for _, _, k, *_ in seen]
    assert len(seen) == 200
    assert kinds.count("MeshPyramidStairsTerrainCfg") == kinds.count("MeshInvertedPyramidStairsTerrainCfg") == 100
    assert {(r, w) for *_, r, w, _ in seen} == {((0.15, 0.25), 0.30)}
    # Isaac Lab's pyramid: 6 steps of 0.30 m plus the centre platform, so 7 risers from the tile edge to
    # the platform; the mesh spans (steps + 2) risers (its boxes reach one riser below the edge)
    steps = int((terrains.TILE_M - 2 * 1.0 - terrains.PLATFORM_M) // (2 * terrains.STANDARD_TREAD_M) + 1)
    assert steps == 6
    for row, _, _, (lo, hi), _, height in seen:
        band = (lo + (hi - lo) * row / 10, lo + (hi - lo) * (row + 1) / 10)
        assert (steps + 2) * band[0] - 0.01 <= height <= (steps + 2) * band[1] + 0.01, (row, height)


def test_layout_is_a_checkerboard_and_described():
    cfg = terrains.training_generator("stairs_tall")
    layout = terrains.tile_layout(cfg)
    assert all(layout[r][c] != layout[r][c + 1] for r in range(10) for c in range(19))
    text = "\n".join(terrains.describe(cfg))
    assert "columns 0-19: stairs_down / stairs_up (checkerboard)" in text
    assert "row 0: risers 0.150-0.160 m, flight 1.05-1.12 m tall" in text
    assert "row 9: risers 0.240-0.250 m, flight 1.68-1.75 m tall" in text
    assert "each flight: 7 risers" in text
    assert "stair tread: 0.3 m (every tile)" in text


def test_old_stairs_grid_unchanged():
    cfg = terrains.training_generator("stairs")
    assert cfg.step_width_range == (0.20, 0.40)
    assert {n: s.step_height_range for n, s in cfg.sub_terrains.items() if hasattr(s, "step_height_range")} == {
        "stairs_up": (0.05, 0.25), "stairs_down": (0.05, 0.25)}


def test_tall_task_is_robot_labs_rough_task_but_the_terrain():
    pytest.importorskip("robot_lab.assets.unitree")
    from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.unitree_b2w.rough_env_cfg import (
        UnitreeB2WRoughEnvCfg,
    )

    from roboforge.tasks.locomotion import stairs as S

    ours, theirs = S.B2WStairsTallEnvCfg(), UnitreeB2WRoughEnvCfg()
    terms = lambda c: {n: (t.func, t.weight, repr(t.params)) for n, t in vars(c.rewards).items() if t is not None}  # noqa: E731
    assert terms(ours) == terms(theirs)
    assert ours.scene.robot.init_state.joint_pos == theirs.scene.robot.init_state.joint_pos
    assert ours.commands.base_velocity.ranges == theirs.commands.base_velocity.ranges
    assert ours.actions.joint_pos.scale == theirs.actions.joint_pos.scale
    assert ours.actions.joint_vel.scale == theirs.actions.joint_vel.scale
    assert ours.scene.terrain.max_init_terrain_level == theirs.scene.terrain.max_init_terrain_level == 5
    assert ours.observations.policy.height_scan is None  # blind actor, as robot_lab
    assert set(ours.scene.terrain.terrain_generator.sub_terrains) == {"stairs_up", "stairs_down"}
    ground = ours.scene.terrain.physics_material
    assert (ground.static_friction, ground.friction_combine_mode) == (0.3, "max")  # = robot_lab's contacts on PhysX
