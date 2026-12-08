"""rf climb (Sky 2026-12-07): the measurement grid, the flight geometry and the scoring. No simulator."""

import pytest

torch = pytest.importorskip("torch")

from roboforge import climb_measure as CM  # noqa: E402
from roboforge import terrains  # noqa: E402


def test_tall_flight_is_seven_risers_from_1_2_m_to_the_border():
    grid = terrains.climb_grid([0.19])
    for name in ("stairs_up", "stairs_down"):
        inner, tread, risers = terrains.flight(grid.sub_terrains[name])
        assert (inner, tread, risers) == (pytest.approx(1.2), 0.30, 7)
        assert inner + (risers - 1) * tread == pytest.approx(terrains.TILE_M / 2 - 1.0)  # last edge: the border


def test_climb_grid_one_exact_riser_per_row_and_both_directions_in_every_row():
    risers = [0.10, 0.19, 0.31, 0.40]
    grid = terrains.climb_grid(risers)
    assert (grid.num_rows, grid.num_cols) == (4, 2)
    lo, hi = terrains.GAUGE_RISER_M
    assert [lo + d * (hi - lo) for d in grid.row_difficulties] == pytest.approx(risers)
    assert all(sorted(row) == ["stairs_down", "stairs_up"] for row in terrains.tile_layout(grid))


def test_risers_cleared_counts_edges_passed_from_the_platform():
    s = torch.tensor([0.0, 1.19, 1.2, 1.49, 1.5, 2.99, 3.0, 5.0])
    assert CM.risers_cleared(s, 1.2, 0.3, 7).tolist() == [0, 0, 1, 1, 2, 6, 7, 7]


def _run(wheel_s_steps, tilted_steps):
    n = len(wheel_s_steps[0])
    best, done_t, fallen = torch.zeros(n), torch.full((n,), -1.0), torch.zeros(n, dtype=torch.bool)
    for k, (ws, tl) in enumerate(zip(wheel_s_steps, tilted_steps)):
        best, done_t, fallen = CM.track(best, done_t, fallen, torch.tensor(ws), torch.tensor(tl), float(k + 1),
                                        1.2, 0.3, 7)
    return best, done_t, fallen


def test_track_scores_the_rearmost_wheel_freezes_falls_and_keeps_a_success():
    four = lambda *s: [list(x) for x in s]  # noqa: E731  one robot per row: 4 wheel distances
    steps = [
        four((1.0,) * 4, (1.0,) * 4, (1.0,) * 4, (1.0,) * 4),
        four((3.5, 3.5, 1.6, 1.6), (2.0,) * 4, (3.5,) * 4, (1.0,) * 4),  # A: rear wheels 2 risers; C: on the landing
        four((3.5, 3.5, 3.1, 3.1), (2.6,) * 4, (5.0,) * 4, (1.0,) * 4),  # A: landing; B: 5 risers
        four((5.0,) * 4, (3.2,) * 4, (5.0,) * 4, (3.2,) * 4),  # B, C and D tip over this step
    ]
    tilted = [[False] * 4, [False] * 4, [False] * 4, [False, True, True, True]]
    best, done_t, fallen = _run(steps, tilted)
    assert best.tolist() == [7, 5, 7, 0]  # B frozen at 5 though its wheels reached the landing as it fell
    assert done_t.tolist() == [3.0, -1.0, 2.0, -1.0]
    assert fallen.tolist() == [False, True, False, True]  # C tipped after it had arrived: still a success


def test_summary_and_highest_contiguous_riser():
    best, done_t, fallen = torch.tensor([7.0, 7.0, 3.0, 0.0]), torch.tensor([4.0, 6.0, -1.0, -1.0]), \
        torch.tensor([False, False, True, False])
    s = CM.summarise(best, done_t, fallen, 7)
    assert s == {"robots": 4, "success": 0.5, "fell": 0.25, "median_s": 5.0, "risers_cleared": 4.25, "of_risers": 7}
    dz = torch.tensor([1.30, 1.36, 0.0, 9.9])  # only robots that arrived count
    assert CM.summarise(best, done_t, fallen, 7, dz)["height_change_m"] == pytest.approx(1.33)
    assert CM.summarise(best, torch.full((4,), -1.0), fallen, 7, dz)["height_change_m"] is None
    rows = [{"riser_m": h, "direction": d, "success": ok}
            for h, d, ok in ((0.10, "up", 1.0), (0.13, "up", 0.9), (0.16, "up", 0.5), (0.19, "up", 0.95),
                             (0.10, "down", 0.7), (0.13, "down", 1.0))]
    assert CM.highest(rows, "up") == 0.13  # 0.19 passes but 0.16 does not: not counted
    assert CM.highest(rows, "down") is None
    assert CM.highest(rows, "up", success_min=0.4) == 0.19


def test_rf_climb_is_wired(monkeypatch):
    from roboforge import cli

    seen = {}
    monkeypatch.setattr(CM, "main", lambda argv: seen.setdefault("argv", argv) and 0)
    assert cli.main(["climb", "some_run", "--risers", "0.19", "0.31", "--friction", "0.6"]) == 0
    assert seen["argv"][:3] == ["some_run", "--checkpoint", "latest"]
    assert seen["argv"][-5:] == ["--risers", "0.19", "0.31", "--friction", "0.6"]


pytest.importorskip("isaaclab.terrains")
from roboforge.terrain_gen import AlternatingTerrainGenerator  # noqa: E402


def test_climb_grid_meshes_have_the_exact_riser_and_edges_where_flight_says(monkeypatch):
    risers = [0.13, 0.37]
    grid = terrains.climb_grid(risers)
    seen = []
    orig = AlternatingTerrainGenerator._add_sub_terrain

    def spy(self, mesh, origin, row, col, sub):
        seen.append((row, type(sub).__name__, mesh.copy()))  # before it is moved into place
        return orig(self, mesh, origin, row, col, sub)

    monkeypatch.setattr(AlternatingTerrainGenerator, "_add_sub_terrain", spy)
    AlternatingTerrainGenerator(grid, device="cpu")
    inner, tread, n = terrains.flight(grid.sub_terrains["stairs_up"])
    edges = [round(inner + j * tread, 4) for j in range(n)]
    assert len(seen) == 4
    for row, kind, mesh in seen:
        z = sorted({round(float(v), 5) for v in mesh.vertices[:, 2]})
        gaps = [b - a for a, b in zip(z, z[1:])]
        assert len(gaps) >= n and all(g == pytest.approx(risers[row], abs=1e-4) for g in gaps), (row, kind, gaps)
        xs = {round(abs(float(v)), 4) for v in mesh.vertices[:, 0]}  # Isaac Lab centres each tile mesh on 0
        assert set(edges) <= xs, (kind, sorted(xs))
