"""Diagonal stair-climb rewards (stair_climb.py): pure-torch state machine, no simulator.

The exploits that broke the first stepping rewards (pumping a leg, rocking on a nosing, backing off
and re-approaching) must pay nothing new; Sky's diagonal rule must count only non-diagonal pairs.
"""

import pytest
import torch

from roboforge.tasks.locomotion import stair_climb as C

R = 0.113  # wheel radius [URDF]: wheel-centre height on the floor
CAP = 0.16  # row 0 of stairs_tall: 0.13 m riser + 0.03 m


class Wheels:
    """One robot, four wheels; wheel 0 (FL) is the one driven through the scenarios."""

    def __init__(self):
        self.c = C.Climb.zeros(1)
        self.lift = self.climb = self.descend = 0.0
        self.out = None
        self.step(fresh=True)

    def step(self, z=R, *, push=0.0, fz=None, contact=None, dq=0.0, active=True, fresh=False, others_z=R):
        wheel_z = torch.tensor([[z, others_z, others_z, others_z]])
        f_back = torch.tensor([[push, 0.0, 0.0, 0.0]])
        fz0 = (200.0 if push == 0 else 0.0) if fz is None else fz
        f_z = torch.tensor([[fz0, 200.0, 200.0, 200.0]])
        f_norm = torch.tensor([[(push**2 + fz0**2) ** 0.5 if contact is None else contact, 200.0, 200.0, 200.0]])
        self.out = C.climb_step(self.c, f_back=f_back, f_z=f_z, f_norm=f_norm, wheel_z=wheel_z,
                                dq=torch.tensor([dq]), cap=torch.tensor([CAP]), active=torch.tensor([active]),
                                fresh=torch.tensor([fresh]), dt=0.02)
        self.lift += float(self.out.lift_gain[0, 0])
        self.climb += float(self.out.climb_gain[0, 0])
        self.descend += float(self.out.descend_gain[0, 0])
        return self

    def air(self, z, **kw):
        return self.step(z, fz=0.0, contact=0.0, **kw)

    def riser(self, rise, **kw):
        """Blocked, lifted to rise + 0.05, landed rise higher than the anchor tread."""
        base = float(self.c.anchor_z[0, 0])
        self.step(base, push=100.0, **kw)
        self.air(base + rise + 0.05)
        return self.step(base + rise)


def test_pumping_a_blocked_leg_pays_the_lift_once():
    w = Wheels()
    w.step(R, push=100.0)  # blocked by a riser
    w.air(R + 0.10)
    assert w.lift == pytest.approx(0.10)
    w.step(R)  # dropped back onto the same tread: the latch ends
    for _ in range(5):  # pushed again, lifted again, dropped again
        w.step(R, push=100.0)
        w.air(R + 0.10)
        w.step(R)
    assert w.lift == pytest.approx(0.10)
    assert w.climb == 0.0


def test_lift_is_capped_at_one_riser_plus_clearance():
    w = Wheels()
    w.step(R, push=100.0)
    w.air(R + 0.50)
    assert w.lift == pytest.approx(CAP)


def test_lift_pays_only_when_blocked():
    w = Wheels()
    w.air(R + 0.10)  # lifted with nothing pushing on it
    assert w.lift == 0.0
    assert bool(w.out.lifted[0, 0]) and bool(w.out.exempt[0, 0])


def test_a_riser_climbed_pays_once_and_rocking_on_it_pays_nothing():
    w = Wheels().riser(0.12)
    assert w.climb == pytest.approx(0.12)
    for _ in range(5):  # back down onto the lower tread and up again, no new ground
        w.step(R)
        w.step(R + 0.12)
    assert w.climb == pytest.approx(0.12)


def test_new_ground_then_the_next_riser_pays_again():
    w = Wheels().riser(0.12)
    w.step(R + 0.12, dq=0.16)  # half a tread of new ground: the anchor moves up to this tread
    assert float(w.c.anchor_z[0, 0]) == pytest.approx(R + 0.12)
    w.riser(0.12)
    assert w.climb == pytest.approx(0.24)
    assert w.lift == pytest.approx(2 * 0.16)


def test_backing_up_and_coming_back_is_not_new_ground():
    w = Wheels().riser(0.12)
    w.step(R + 0.12, dq=-0.10)
    w.step(R + 0.12, dq=+0.10)  # back where it was: progress has not passed its high-water mark
    w.step(R + 0.12, dq=+0.04)
    assert float(w.c.anchor_z[0, 0]) == pytest.approx(R)
    w.step(R + 0.12, dq=+0.11)  # now 0.15 m of new ground
    assert float(w.c.anchor_z[0, 0]) == pytest.approx(R + 0.12)


def test_descending_pays_descend_only_and_rolling_off_an_edge_is_not_lifted():
    w = Wheels()
    w.air(R - 0.05)  # off the nosing, falling below the tread it stood on
    assert not bool(w.out.lifted[0, 0])
    assert w.descend == 0.0  # not paid in the air: only where the wheel stands
    w.step(R - 0.15, dq=0.2)  # landed a riser lower, half a tread on: paid, then the anchor moves down
    w.step(R - 0.30, dq=0.2)  # the next riser
    assert w.climb == 0.0 and w.lift == 0.0
    assert w.descend == pytest.approx(0.30)


def test_a_riser_descended_pays_once_and_rocking_on_it_pays_nothing():
    w = Wheels()
    w.step(R - 0.12)
    for _ in range(5):  # back up onto the tread it came from and down again, no new ground
        w.step(R)
        w.step(R - 0.12)
    assert w.descend == pytest.approx(0.12)
    assert w.climb == 0.0  # back up to the anchor tread is not above it


def test_the_spawn_drop_is_not_descent_the_anchor_is_the_first_tread_stood_on():
    w = Wheels.__new__(Wheels)
    w.c, w.lift, w.climb, w.descend, w.out = C.Climb.zeros(1), 0.0, 0.0, 0.0, None
    w.air(R + 0.05, fresh=True)  # spawned 5 cm up, wheels in the air
    w.air(R + 0.02)
    w.step(R)  # lands
    assert w.descend == 0.0
    assert float(w.c.anchor_z[0, 0]) == pytest.approx(R)
    w.step(R - 0.12)  # then a real riser down pays
    assert w.descend == pytest.approx(0.12)


def test_descent_is_capped_and_needs_a_moving_command_on_the_stairs():
    assert Wheels().step(R - 0.50).descend == pytest.approx(CAP)
    assert Wheels().step(R - 0.12, active=False).descend == 0.0


def test_intended_heading_is_the_target_under_heading_control_and_the_integrated_rate_otherwise():
    heading, target = torch.tensor([0.3, 0.3]), torch.tensor([2.0, 2.0])
    use = torch.tensor([True, False])
    psi, want = C.intended_heading(torch.zeros(2), heading=heading, target=target, use_target=use,
                                   yaw_cmd=torch.tensor([1.0, 1.0]), reset=torch.tensor([True, True]), dt=0.02)
    assert want.tolist() == pytest.approx([2.0, 0.3])  # a resample starts the rate robot at its own heading
    for _ in range(50):  # 1 s at 1 rad/s, whatever the robot does
        psi, want = C.intended_heading(psi, heading=torch.tensor([-1.0, -1.0]), target=target, use_target=use,
                                       yaw_cmd=torch.tensor([1.0, 1.0]), reset=torch.tensor([False, False]),
                                       dt=0.02)
    assert want.tolist() == pytest.approx([2.0, 1.3])
    psi, _ = C.intended_heading(torch.tensor([3.1]), heading=torch.zeros(1), target=torch.zeros(1),
                                use_target=torch.tensor([False]), yaw_cmd=torch.tensor([10.0]),
                                reset=torch.tensor([False]), dt=0.02)
    assert float(psi[0]) == pytest.approx(3.3 - 2 * 3.141592653589793, abs=1e-5)  # wrapped


def test_nothing_pays_without_a_moving_command_or_off_the_stairs():
    w = Wheels()
    w.step(R, push=100.0, active=False)
    w.air(R + 0.2, active=False)
    w.step(R + 0.12, active=False)
    assert w.climb == 0.0 and w.lift == 0.0


def test_air_time_past_the_grace_is_charged_and_grows_until_contact():
    w = Wheels()
    w.step(R, push=100.0)
    excess = []
    for _ in range(int(0.8 / 0.02)):  # held up 0.8 s
        w.air(R + 0.2)
        excess.append(float(w.out.air_excess[0, 0]))
    assert excess[int(0.3 / 0.02) - 2] == 0.0  # inside the 0.3 s grace
    assert excess[-1] == pytest.approx(0.8 - C.AIR_GRACE_S, abs=0.021)
    assert all(b >= a for a, b in zip(excess, excess[1:]))
    w.step(R + 0.12)  # contact: the clock stops
    assert float(w.out.air_excess[0, 0]) == 0.0 and float(w.c.air_t[0, 0]) == 0.0


def test_air_time_is_capped():
    w = Wheels()
    for _ in range(200):  # 4 s
        w.air(R + 0.2)
    assert float(w.out.air_excess[0, 0]) == pytest.approx(C.AIR_CAP_S)


def test_reset_clears_the_state():
    w = Wheels().riser(0.12)
    w.step(R + 0.5, fresh=True)
    assert float(w.c.anchor_z[0, 0]) == pytest.approx(R + 0.5)
    assert float(w.c.q[0]) == 0.0 and not bool(w.c.blocked.any())


@pytest.mark.parametrize("lifted, count", [
    ((1, 0, 0, 0), 0), ((1, 0, 0, 1), 0), ((0, 1, 1, 0), 0),  # one wheel, or a diagonal
    ((1, 1, 0, 0), 1), ((0, 0, 1, 1), 1), ((1, 0, 1, 0), 1), ((0, 1, 0, 1), 1),  # same end or same side
    ((1, 1, 1, 0), 2), ((1, 1, 1, 1), 4),
])
def test_diagonal_rule(lifted, count):  # WHEELS = FL, FR, RL, RR
    assert float(C.diagonal_violations(torch.tensor([lifted], dtype=torch.bool))[0]) == count


def test_log_rates_split_by_type_and_ratios_are_per_metre():
    acc = torch.zeros(2, len(C.LOG_COLS))  # types: up, down
    group = torch.tensor([0, 0, 1, 1])
    # one step of 0.02 s: up robots climb 0.10 and 0.05 m, lift 0.08 m; one non-diagonal pair on a down robot
    vals = torch.tensor([[0.02, 0.10, 0.08, 0.0, 0.0], [0.02, 0.05, 0.0, 0.0, 0.0],
                         [0.02, 0.0, 0.0, 0.02, 0.12], [0.02, 0.0, 0.0, 0.0, 0.0]])  # a down robot descends 0.12
    acc = C.log_accumulate(acc, group, vals, decay=1.0)
    r = C.log_rates(acc, torch.tensor([12.0, 18.0]), torch.tensor([2.0, 2.0]), ("up", "down"))
    assert r["level_up"] == pytest.approx(6.0) and r["level_down"] == pytest.approx(9.0)
    assert r["climb_m_per_min_up"] == pytest.approx(0.15 / 0.04 * 60)
    assert r["climb_m_per_min_down"] == 0.0
    assert r["diag_s_per_min_up"] == 0.0 and r["diag_s_per_min_down"] == pytest.approx(0.02 / 0.04 * 60)
    assert r["diag_pairs_per_m"] == pytest.approx(0.02 / 0.15)
    assert r["lift_per_climb"] == pytest.approx(0.08 / 0.15)
    assert r["descend_m_per_min_up"] == 0.0 and r["descend_m_per_min_down"] == pytest.approx(0.12 / 0.04 * 60)


def test_log_ratios_are_capped_before_anything_is_climbed_and_sums_decay():
    acc = C.log_accumulate(torch.zeros(1, len(C.LOG_COLS)), torch.tensor([0]),
                           torch.tensor([[0.02, 0.0, 0.0, 0.02, 0.0]]))
    r = C.log_rates(acc, torch.tensor([0.0]), torch.tensor([1.0]), ("all",))
    assert r["diag_pairs_per_m"] == C.RATIO_CAP and r["lift_per_climb"] == 0.0
    acc = C.log_accumulate(acc, torch.tensor([0]), torch.zeros(1, len(C.LOG_COLS)))
    assert float(acc[0, 0]) == pytest.approx(0.02 * C.LOG_DECAY)


def test_caps_follow_the_rows_of_the_tall_stairs_grid():
    pytest.importorskip("isaaclab.terrains")
    from roboforge import terrains

    caps = C.riser_caps(terrains.training_generator("stairs_tall"))
    assert len(caps) == 10
    assert caps[0] == pytest.approx(0.16 + C.CLEARANCE_M)  # STAIR_RISER_M row 0 top
    assert caps[9] == pytest.approx(0.25 + C.CLEARANCE_M)


def test_climb_task_is_the_tall_task_plus_the_climb_terms():
    pytest.importorskip("robot_lab.assets.unitree")
    from roboforge.tasks.locomotion import stairs as S

    ours, tall = S.B2WStairsClimbEnvCfg(), S.B2WStairsTallEnvCfg()
    terms = lambda c: {n: (t.func, t.weight) for n, t in vars(c.rewards).items() if t is not None}  # noqa: E731
    a, b = terms(ours), terms(tall)
    assert set(a) - set(b) == set(C.WEIGHTS)
    assert {n: a[n][1] for n in C.WEIGHTS} == C.WEIGHTS
    assert a["joint_pos_penalty"] == (C.joint_pos_penalty_climb, b["joint_pos_penalty"][1])
    assert {n: v for n, v in a.items() if n in b and n != "joint_pos_penalty"} == {
        n: v for n, v in b.items() if n != "joint_pos_penalty"}
    assert ours.scene.terrain.terrain_generator == tall.scene.terrain.terrain_generator
    assert ours.scene.terrain.max_init_terrain_level == tall.scene.terrain.max_init_terrain_level == 5
    assert ours.scene.robot.init_state.joint_pos == tall.scene.robot.init_state.joint_pos
    assert ours.observations.policy.height_scan is None  # blind actor, as robot_lab
    assert ours.curriculum.climb.func is C.climb_log and getattr(tall.curriculum, "climb", None) is None
