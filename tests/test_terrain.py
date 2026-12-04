"""Training terrain: stairs tiles draw their own tread depth (Sky 2026-12-04: 0.20-0.40 m).

Generates real grids with Isaac Lab's terrain generator (meshes only, no simulator)."""

import numpy as np
import pytest

from roboforge import terrains

pytest.importorskip("isaaclab.terrains")
from roboforge.terrain_gen import AlternatingTerrainGenerator  # noqa: E402


def _generate(cfg, monkeypatch):
    seen = []
    orig = AlternatingTerrainGenerator._get_terrain_mesh

    def spy(self, difficulty, sub):
        mesh, origin = orig(self, difficulty, sub)
        seen.append({"type": type(sub).__name__, "difficulty": difficulty,
                     "tread": getattr(sub, "step_width", None), "mesh": mesh})
        return mesh, origin

    monkeypatch.setattr(AlternatingTerrainGenerator, "_get_terrain_mesh", spy)
    AlternatingTerrainGenerator(cfg, device="cpu")
    return seen


def test_training_stairs_draw_a_tread_per_tile(monkeypatch):
    cfg = terrains.training_generator("stairs", rows=4, cols=10)
    cfg.seed = 7
    tiles = _generate(cfg, monkeypatch)
    stairs = [t for t in tiles if "Stairs" in t["type"]]
    treads = [t["tread"] for t in stairs]
    assert len(stairs) == 28 and len(set(treads)) == 28  # 70% of 40 tiles, every tread different
    assert terrains.STEP_WIDTH_M == (0.20, 0.40)
    assert all(0.20 <= w <= 0.40 for w in treads)
    assert {t["type"] for t in stairs} == {"MeshPyramidStairsTerrainCfg", "MeshInvertedPyramidStairsTerrainCfg"}
    # same seed, same grid
    again = [t["tread"] for t in _generate(cfg, monkeypatch) if "Stairs" in t["type"]]
    assert again == treads


def test_playback_stairs_up_only_is_randomised_too(monkeypatch):
    cfg = terrains._generator(terrains._MIXES["stairs_up"], 3, 3, (0.5, 0.5))
    cfg.seed = 1
    treads = [t["tread"] for t in _generate(cfg, monkeypatch)]
    assert len(treads) == 9 and len(set(treads)) == 9  # no alternation pair: own code path, same draw


def test_the_mesh_follows_the_tread(monkeypatch):
    """Fewer, deeper steps for a long tread: count the distinct step levels in two tiles."""
    cfg = terrains._generator(terrains._MIXES["stairs_down"], 1, 2, (0.5, 0.5))
    cfg.step_width_range = None
    levels = {}
    for w in (0.20, 0.40):
        cfg.sub_terrains["stairs_down"].step_width = w
        mesh = _generate(cfg, monkeypatch)[0]["mesh"]
        z = np.asarray(mesh.vertices)[:, 2]
        levels[w] = len(np.unique(np.round(z, 4)))
    # 8 m tile, 1 m border, 3 m platform: 1.5 m of stairs per side -> 8 steps at 0.20, 4 at 0.40
    assert levels[0.20] > levels[0.40]
