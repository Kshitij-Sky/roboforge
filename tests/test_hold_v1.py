"""v1 zero-command hold (Sky 2026-12-11): AllTerrain + hold.apply (hold.py, movement.py, generic.py)."""
import pytest

torch = pytest.importorskip("torch")

ROBOT = "v1_wheeled_quad"
TASK = "RoboForge-Velocity-AllTerrainHold-v1_wheeled_quad-v0"


def _h():
    return pytest.importorskip("roboforge.tasks.locomotion.hold", exc_type=ImportError)


def _m():
    return pytest.importorskip("roboforge.tasks.locomotion.movement", exc_type=ImportError)


def test_every_direction_costs_and_the_release_frees_only_slow_straight_motion():
    H = _h()
    v = torch.tensor([[0.118, 0.0], [0.0, -0.5], [0.06, 0.08], [0.3, 0.4], [0.05, 0.0]])
    w = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0])
    held = H.motion_excess(v, w, torch.zeros(5, dtype=torch.bool))
    assert held.tolist() == pytest.approx([0.118, 0.5, 0.1, 0.5, 0.35])  # forward, sideways, backward alike
    free = H.motion_excess(v, w, torch.ones(5, dtype=torch.bool))
    assert free.tolist() == pytest.approx([0.018, 0.4, 0.0, 0.4, 0.3], abs=1e-6)  # yaw still costs
    assert H.HOLD_MOTION_WEIGHT * float(held[0]) == pytest.approx(-1.18)  # model_7000's creep, per second


def test_the_release_needs_the_tilt_held_without_a_break_at_zero_command():
    M = _m()
    dt, t = 0.02, torch.zeros(3)
    tilted = torch.tensor([True, True, False])
    holding = torch.tensor([True, False, True])
    for _ in range(100):
        t = M.tilt_timer(t, tilted=tilted, holding=holding, dt=dt)
    assert t.tolist() == pytest.approx([2.0, 0.0, 0.0])
    t = M.tilt_timer(t, tilted=torch.tensor([False, True, True]), holding=holding, dt=dt)
    assert t.tolist() == pytest.approx([0.0, 0.0, 0.02])  # one level step restarts the clock


def test_a_released_hold_anchor_follows_the_robot_and_a_strict_one_does_not():
    M = _m()
    h = M.Hold.zeros(2)
    holding, fresh = torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool)
    yaw = torch.zeros(2)
    release = torch.tensor([False, True])
    for k in range(60):
        xy = torch.tensor([[0.01 * k, 0.0], [0.01 * k, 0.0]])
        d = M.hold_step(h, xy=xy, yaw=yaw, holding=holding, fresh=fresh, settle_s=0.0, dt=0.02, release=release)
    assert d.tolist() == pytest.approx([0.59, 0.0])
    h2 = M.Hold.zeros(2)  # release=None is the old behaviour
    for k in range(60):
        xy = torch.tensor([[0.01 * k, 0.0], [0.01 * k, 0.0]])
        d2 = M.hold_step(h2, xy=xy, yaw=yaw, holding=holding, fresh=fresh, settle_s=0.0, dt=0.02)
    assert d2.tolist() == pytest.approx([0.59, 0.59])


def test_read_out_bins_and_rates():
    H = _h()
    tilt = torch.tensor([3.0, 25.0, 45.0, 70.0, 3.0])
    holding = torch.tensor([True, True, True, True, False])
    free = torch.tensor([False, False, True, False, False])
    h, level, tilted, rel = H.hold_bins(tilt, holding, free)
    assert h.tolist() == [True, True, True, False, False]
    assert level.tolist() == [True, False, False, False, False]
    assert tilted.tolist() == [False, True, False, False, False]
    assert rel.tolist() == [False, False, True, False, False]
    r = H.hold_rates([4.0, 2.0, 0.24, 1.0, 0.5, 1.0])
    assert r == pytest.approx({"speed_level_mps": 0.12, "speed_tilted_mps": 0.5, "tilted_pct": 25.0, "free_pct": 25.0})


def test_v1_hold_is_all_terrain_plus_one_term_at_full_posture_weight():
    pytest.importorskip("robot_lab.assets.unitree")
    from roboforge.model import build

    build.build(ROBOT)
    from roboforge.tasks.locomotion import generic
    from roboforge.tasks.locomotion import hold as H

    ours, base = generic.AllTerrainHold_v1_wheeled_quad_EnvCfg(), generic.AllTerrain_v1_wheeled_quad_EnvCfg()

    def terms(cfg):
        return {n: (t.func.__name__, t.weight) for n, t in vars(cfg.rewards).items() if t is not None}

    assert terms(ours) == {**terms(base), "hold_motion": ("hold_motion", -10.0)}
    assert "stand_still_motion" not in terms(ours)  # All-terrain's drop stays dropped
    pc, pb = ours.curriculum.posture.params, base.curriculum.posture.params
    assert pc["weights"] == pb["weights"] == {"base_height_l2": -100.0, "hip_splay": -1.0, "hip_straight": -2.0}
    assert pc["from_weights"] is None and pc["iterations"] == 0  # no ramp: model_7000 trained at full
    assert ours.curriculum.hold.func is H.hold_log
    assert ours.curriculum.behaviour == base.curriculum.behaviour
    assert (ours.move_hold_free_tilt_deg, ours.move_hold_free_after_s) == (40.0, 2.0)
    assert not hasattr(base, "move_hold_free_tilt_deg")  # AllTerrain's hold is unchanged
    assert (ours.move_hold_settle_s, ours.move_wheel_tau_max) == (base.move_hold_settle_s, base.move_wheel_tau_max)
    for f in ("commands", "observations", "actions", "events", "terminations"):
        assert getattr(ours, f) == getattr(base, f)
    assert ours.scene.terrain.terrain_generator == base.scene.terrain.terrain_generator
    assert ours.scene.robot.init_state.joint_pos == base.scene.robot.init_state.joint_pos
    assert generic.AllTerrainHold_v1_wheeled_quad_PPORunnerCfg().algorithm == \
        generic.AllTerrain_v1_wheeled_quad_PPORunnerCfg().algorithm


def test_hold_registered_for_v1_only_and_its_experiment_starts_from_all_terrain_model_7000():
    gym = pytest.importorskip("gymnasium")
    import roboforge.tasks.locomotion  # noqa: F401
    from roboforge import runs

    assert TASK in gym.registry
    assert "RoboForge-Velocity-AllTerrainHold-unitree_b2w-v0" not in gym.registry
    e = runs.load_experiment("v1_hold_physx")
    assert (e.task, e.physics, e.num_envs, e.seed, e.max_iterations) == (TASK, "ovphysx", 4096, 42, 4000)
    assert e.init_from == "v1_allterrain_physx/20261210-200744:7000" and not e.overrides
