"""Stair-stepping rewards (Sky 2026-12-04): the per-wheel blocked latch, the tile lookup, and the
posture penalty that skips a blocked leg. Pure torch, no simulator."""

from types import SimpleNamespace

import pytest
import torch

from roboforge import terrains
from roboforge.tasks.locomotion import stair_stepping as SS

DT = 0.02  # [CFG] robot_lab: 0.005 s x decimation 4
R = 0.113  # [URDF] wheel radius: wheel-centre height on a level floor


def run(frames, active=True):
    """frames: (f_back, f_z, wheel_z) for one wheel per step. Returns total lift and step-up count."""
    lt = SS.Latch.zeros(1, wheels=1)
    lift, ups, blocked = 0.0, 0, []
    for fb, fz, z in frames:
        g, up = SS.latch_step(lt, torch.tensor([[fb]]), torch.tensor([[fz]]), torch.tensor([[z]]),
                              torch.tensor([active]), DT)
        lift += float(g.sum())
        ups += int(up.sum())
        blocked.append(bool(lt.blocked[0, 0]))
    return lift, ups, blocked


def test_rolling_on_a_level_floor_never_latches():
    lift, ups, blocked = run([(0.0, 200.0, R)] * 50)
    assert (lift, ups, any(blocked)) == (0.0, 0, False)


def test_blocked_lift_and_land_one_step_higher():
    up = [(0.0, 0.0, R + 0.01 * k) for k in range(1, 19)]  # airborne, rising 0.18 m
    frames = [(80.0, 200.0, R)] + up + [(0.0, 200.0, R + 0.16)]  # lands on a 0.16 m tread
    lift, ups, blocked = run(frames)
    assert lift == pytest.approx(0.18, abs=1e-5)  # each new high once
    assert ups == 1 and blocked[0] and not blocked[-1]


def test_lifting_and_dropping_again_pays_the_height_once():
    frames = [(80.0, 200.0, R)] + [(0.0, 0.0, R + z) for z in (0.05, 0.10, 0.05, 0.02, 0.06, 0.10, 0.12)]
    lift, ups, _ = run(frames)
    assert lift == pytest.approx(0.12, abs=1e-5) and ups == 0


def test_backing_off_ends_the_latch_without_a_bonus():
    lift, ups, blocked = run([(80.0, 200.0, R), (60.0, 200.0, R), (5.0, 200.0, R)])
    assert (lift, ups) == (0.0, 0) and blocked == [True, True, False]


def test_scraping_a_riser_face_in_the_air_keeps_the_latch():
    _, _, blocked = run([(80.0, 200.0, R), (10.0, 0.0, R + 0.05), (10.0, 0.0, R + 0.08)])
    assert blocked == [True, True, True]


def test_latch_times_out_then_restarts_if_still_pressed():
    _, _, blocked = run([(80.0, 200.0, R)] * 100)
    k = blocked.index(False)
    assert abs(k * DT - SS.MAX_LATCH_S) <= 2 * DT and blocked[k + 1]


def test_no_latch_off_the_stairs_tiles():
    lift, ups, blocked = run([(80.0, 200.0, R), (0.0, 0.0, R + 0.1), (0.0, 200.0, R + 0.1)], active=False)
    assert (lift, ups, any(blocked)) == (0.0, 0, False)


def test_rise_is_capped():
    lift, _, _ = run([(80.0, 200.0, R), (0.0, 0.0, R + 0.5)])
    assert lift == pytest.approx(SS.LIFT_CAP_M)


def test_tile_layout_and_lookup_match_the_generator(monkeypatch):
    pytest.importorskip("isaaclab.terrains")
    from roboforge.terrain_gen import AlternatingTerrainGenerator

    cfg = terrains.training_generator("stairs", rows=4, cols=20)
    seen = {}
    orig = AlternatingTerrainGenerator._add_sub_terrain

    def spy(self, mesh, origin, row, col, sub):
        seen[(row, col)] = type(sub).__name__
        return orig(self, mesh, origin, row, col, sub)

    monkeypatch.setattr(AlternatingTerrainGenerator, "_add_sub_terrain", spy)
    gen = AlternatingTerrainGenerator(cfg, device="cpu")
    layout = terrains.tile_layout(cfg)
    kind = {k: type(v).__name__ for k, v in cfg.sub_terrains.items()}
    assert all(seen[(r, c)] == kind[layout[r][c]] for r in range(4) for c in range(20))
    n_stairs = sum(n in SS.STAIR_TILES for row in layout for n in row)
    assert n_stairs == 4 * 14  # 70% of 20 columns

    origins = torch.as_tensor(gen.terrain_origins, dtype=torch.float)
    corner = origins[0, 0, :2] - torch.tensor(cfg.size) / 2
    xy = origins[..., :2].reshape(-1, 2) + torch.tensor([3.9, -3.9])  # near a corner, inside each tile
    i, j = SS.tile_index(xy, corner, cfg.size, 4, 20)
    assert torch.equal(torch.stack([i, j], 1), torch.cartesian_prod(torch.arange(4), torch.arange(20)))


def _fake_env(blocked):
    names = [f"{lg}_{j}_joint" for lg in SS.WHEELS for j in ("hip", "thigh", "calf")] + \
            [f"{lg}_foot_joint" for lg in SS.WHEELS]
    q0 = torch.zeros(1, 16)
    q = q0.clone()
    q[0, 3:6] = torch.tensor([0.0, 0.2, -0.55])  # FR lifts a wheel
    q[0, 0] = 0.1  # FL hip off default
    data = SimpleNamespace(joint_pos=q, default_joint_pos=q0, root_lin_vel_b=torch.tensor([[1.0, 0.0, 0.0]]),
                           projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]))
    robot = SimpleNamespace(data=data, num_joints=16)
    st = SimpleNamespace(step=7, joint_leg={j: SS.WHEELS.index(n[:2]) for j, n in enumerate(names)
                                            if not n.endswith("_foot_joint")},
                         latch=SimpleNamespace(blocked=torch.tensor([blocked])))
    cmd = SimpleNamespace(get_command=lambda name: torch.tensor([[1.0, 0.0, 0.0]]))
    return SimpleNamespace(scene={"robot": robot}, command_manager=cmd, common_step_counter=7, _roboforge_stairs=st)


def test_posture_penalty_skips_a_blocked_leg_only():
    asset_cfg = SimpleNamespace(name="robot", joint_ids=list(range(12)))
    kw = dict(command_name="base_velocity", asset_cfg=asset_cfg, stand_still_scale=5.0,
              velocity_threshold=0.5, command_threshold=0.1)
    free = SS.joint_pos_penalty_stepping(_fake_env([False, False, False, False]), **kw)
    fr_blocked = SS.joint_pos_penalty_stepping(_fake_env([False, True, False, False]), **kw)
    assert float(free) == pytest.approx((0.1**2 + 0.2**2 + 0.55**2) ** 0.5)  # robot_lab's value
    assert float(fr_blocked) == pytest.approx(0.1)  # FR left out, FL still counted
