"""Movement rewards (movement.py): hold still, stepping yaw, wheel-yaw penalties; the Move task and the
fine-tune plumbing. Pure torch except the task checks (robot_lab)."""

import math

import pytest
import torch

from roboforge.tasks.locomotion import movement as M

F, T = False, True
FR_XY = (0.33, -0.25)  # front-right wheel centre in the base frame, roughly [URDF]


def hold(xy, yaw=0.0, holding=True, fresh=False, h=None):
    h = h or M.Hold.zeros(1)
    d = M.hold_step(h, xy=torch.tensor([xy]), yaw=torch.tensor([yaw]), holding=torch.tensor([holding]),
                    fresh=torch.tensor([fresh]))
    return h, float(d[0])


def test_hold_is_anchored_where_the_command_stopped():
    h, d = hold((2.0, 1.0))
    assert d == 0.0
    h, d = hold((2.3, 1.4), h=h)  # rolled 0.5 m
    assert d == pytest.approx(0.5)
    h, d = hold((2.0, 1.0), yaw=0.5, h=h)  # back in place but turned 0.5 rad
    assert d == pytest.approx(M.HOLD_YAW_M * 0.5)


def test_hold_drift_is_capped_and_zero_while_commanded():
    h, _ = hold((0.0, 0.0))
    _, d = hold((5.0, 0.0), h=h)
    assert d == M.HOLD_CAP_M
    _, d = hold((5.0, 0.0), holding=False, h=h)
    assert d == 0.0


def test_a_new_stop_sets_a_new_anchor():
    h, _ = hold((0.0, 0.0))
    h, _ = hold((3.0, 0.0), holding=False, h=h)  # commanded: drove 3 m
    h, d = hold((3.0, 0.0), h=h)  # stopped here
    assert d == 0.0
    _, d = hold((3.2, 0.0), h=h)
    assert d == pytest.approx(0.2)


def test_hold_settle_lets_the_robot_brake_then_counts_creep():
    h = M.Hold.zeros(1)

    def go(x, holding=True):
        return float(M.hold_step(h, xy=torch.tensor([[x, 0.0]]), yaw=torch.zeros(1), holding=torch.tensor([holding]),
                                 fresh=torch.tensor([False]), settle_s=1.0, dt=0.02)[0])

    go(0.0, holding=False)
    for i in range(50):  # the command stops at x = 0; it brakes over 0.3 m within the first second
        assert go(0.3 * min(1.0, (i + 1) / 25)) == 0.0
    assert go(0.3) == 0.0  # anchored where it stopped
    assert go(0.5) == pytest.approx(0.2)  # creeping on counts
    h2 = M.Hold.zeros(1)  # settle 0 (the Move task): anchored at the stop, as before
    M.hold_step(h2, xy=torch.zeros(1, 2), yaw=torch.zeros(1), holding=torch.tensor([True]), fresh=torch.tensor([True]))
    d = M.hold_step(h2, xy=torch.tensor([[0.3, 0.0]]), yaw=torch.zeros(1), holding=torch.tensor([True]),
                    fresh=torch.tensor([False]))
    assert float(d[0]) == pytest.approx(0.3)


class Wheel:
    """One robot; wheel 1 (FR) steps, the others stand at fixed base-frame positions."""

    def __init__(self, yaw_cmd=1.0):
        self.s = M.Steps.zeros(1)
        self.yaw_cmd = yaw_cmd
        self.paid = 0.0
        self.tick(FR_XY, contact=T, fresh=True)

    def tick(self, xy, contact=T, lifted=F, fresh=False):
        r = torch.tensor([[[0.33, 0.25], list(xy), [-0.33, 0.25], [-0.33, -0.25]]])
        c = torch.tensor([[T, contact, T, T]])
        lf = torch.tensor([[F, lifted, F, F]])
        pay = M.step_track(self.s, r_body=r, contact=c, lifted=lf, yaw_cmd=torch.tensor([self.yaw_cmd]),
                           fresh=torch.tensor([fresh]))
        assert float(pay[0, [0, 2, 3]].abs().sum()) == 0.0
        self.paid += float(pay[0, 1])
        return self

    def step_to(self, xy, lifted=True):
        self.tick(self.cur if hasattr(self, "cur") else FR_XY, contact=F, lifted=lifted)
        self.tick(xy, contact=F, lifted=lifted)
        self.cur = xy
        return self.tick(xy, contact=T)


def _tangential_ccw(a, b):
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    t = (-mid[1], mid[0])
    n = math.hypot(*t)
    return ((b[0] - a[0]) * t[0] + (b[1] - a[1]) * t[1]) / n


def test_a_step_round_the_base_in_the_commanded_direction_pays():
    # yaw left (counter-clockwise): the front-right foot moves left and forward round the base
    to = (0.38, -0.17)
    w = Wheel(yaw_cmd=1.0).step_to(to)
    assert w.paid == pytest.approx(_tangential_ccw(FR_XY, to))
    assert w.paid > 0


def test_the_same_step_under_a_right_turn_costs_and_stepping_back_undoes_it():
    to = (0.38, -0.17)
    assert Wheel(yaw_cmd=-1.0).step_to(to).paid < 0
    w = Wheel(yaw_cmd=1.0).step_to(to).step_to(FR_XY)  # there and back: nothing net
    assert w.paid == pytest.approx(0.0, abs=1e-6)


def test_steps_pay_only_when_lifted_and_turning_and_are_capped():
    to = (0.38, -0.17)
    assert Wheel(yaw_cmd=1.0).step_to(to, lifted=False).paid == 0.0  # contact flicker, not a step
    assert Wheel(yaw_cmd=0.1).step_to(to).paid == 0.0  # under YAW_CMD_MIN: no turn commanded
    assert Wheel(yaw_cmd=1.0).step_to((0.33 + 0.4, -0.25 + 0.6)).paid == pytest.approx(M.STEP_CAP_M)


def test_outward_placement_is_free():
    # pure outward (radial) move of the front-right foot: no reward, no cost
    out = (0.33 * 1.3, -0.25 * 1.3)
    assert Wheel(yaw_cmd=1.0).step_to(out).paid == pytest.approx(0.0, abs=1e-6)


def test_wheel_spin_spread_is_zero_driving_straight_and_counts_skid_steer_and_one_wheel():
    assert float(M.wheel_spin_spread(torch.tensor([[8.8, 8.8, 8.8, 8.8]]))[0]) == 0.0
    assert float(M.wheel_spin_spread(torch.tensor([[-5.0, 5.0, -5.0, 5.0]]))[0]) == pytest.approx(20.0)
    # model_15300 turning in place at 1 rad/s [MEAS, turn_probe]: spread ~23 rad/s
    assert float(M.wheel_spin_spread(torch.tensor([[-1.20, 14.92, -3.22, 3.78]]))[0]) == pytest.approx(23.1, abs=0.1)


def test_scrub_counts_only_wheels_in_contact():
    v = torch.tensor([[0.3, -0.2, 0.1, 0.4]])
    c = torch.tensor([[T, T, F, F]])
    assert float(M.scrub(v, c)[0]) == pytest.approx(0.5)


def test_move_task_is_the_tall_task_on_flat_and_rough_with_the_movement_terms():
    pytest.importorskip("robot_lab.assets.unitree")
    from roboforge.tasks.locomotion import move_command
    from roboforge.tasks.locomotion import stairs as S

    ours, tall = S.B2WMoveEnvCfg(), S.B2WStairsTallEnvCfg()
    gen = ours.scene.terrain.terrain_generator
    assert {n: round(s.proportion, 2) for n, s in gen.sub_terrains.items()} == {"flat": 0.5, "rough": 0.5}
    terms = {n: t for n, t in vars(ours.rewards).items() if t is not None}
    assert {n: terms[n].weight for n in M.WEIGHTS} == M.WEIGHTS
    assert terms["joint_pos_penalty"].func is M.joint_pos_penalty_move
    assert terms["joint_pos_penalty"].weight == M.POSE_WEIGHT
    assert not any(n.startswith("stair_") for n in terms)  # no climb terms: no stairs
    c = ours.commands.base_velocity
    assert isinstance(c, move_command.TurnStandVelocityCommandCfg)
    assert (c.rel_turn_envs, c.rel_standing_envs) == (S.MOVE_TURN_ENVS, S.MOVE_STANDING_ENVS)
    assert c.ranges == tall.commands.base_velocity.ranges and c.heading_command
    # the stair climber's checkpoint loads whole: same observations, robot and actions
    for group in ("policy", "critic"):
        a, b = getattr(ours.observations, group), getattr(tall.observations, group)
        assert [n for n, v in vars(a).items() if v is not None] == [n for n, v in vars(b).items() if v is not None]
    assert ours.observations.policy.height_scan is None  # blind actor
    assert ours.scene.robot.init_state.joint_pos == tall.scene.robot.init_state.joint_pos
    assert vars(ours.actions).keys() == vars(tall.actions).keys()


def test_move_experiment_fine_tunes_the_stair_climber():
    from roboforge import runs

    exp = runs.load_experiment("b2w_move_physx")
    assert exp.task == "RoboForge-Velocity-Move-B2W-v0"
    assert exp.init_from == "b2w_stairs_climb_physx/20261205-155458:15300"


# --------------------------------------------------------------------------- side_step (All-terrain v1)

class SideWheel(Wheel):
    """Wheel, scored by side_step_track under a sideways command vy."""

    def __init__(self, vy=0.5):
        self.vy = vy
        super().__init__(yaw_cmd=0.0)

    def tick(self, xy, contact=T, lifted=F, fresh=False):
        r = torch.tensor([[[0.33, 0.25], list(xy), [-0.33, 0.25], [-0.33, -0.25]]])
        c = torch.tensor([[T, contact, T, T]])
        lf = torch.tensor([[F, lifted, F, F]])
        pay = M.side_step_track(self.s, r_body=r, contact=c, lifted=lf, vy_cmd=torch.tensor([self.vy]),
                                fresh=torch.tensor([fresh]))
        assert float(pay[0, [0, 2, 3]].abs().sum()) == 0.0
        self.paid += float(pay[0, 1])
        return self


def test_a_lifted_step_in_the_commanded_sideways_direction_pays_its_sideways_travel():
    to = (0.36, -0.25 + 0.08)  # front-right foot steps 8 cm left (and 3 cm forward, which is not paid)
    assert SideWheel(vy=0.5).step_to(to).paid == pytest.approx(0.08)
    assert SideWheel(vy=-0.5).step_to(to).paid == pytest.approx(-0.08)  # against the command: costs


def test_side_steps_pay_nothing_dragged_or_without_a_sideways_command_and_are_capped():
    to = (0.33, -0.25 + 0.08)
    assert SideWheel(vy=0.5).step_to(to, lifted=False).paid == 0.0  # slid or flickered, not lifted
    assert SideWheel(vy=0.05).step_to(to).paid == 0.0  # under CMD_MIN: no sideways command
    assert SideWheel(vy=0.2).step_to((0.33, -0.25 + 0.5)).paid == pytest.approx(M.STEP_CAP_M)
    w = SideWheel(vy=0.5).step_to(to).step_to(FR_XY)  # there and back: nothing net
    assert w.paid == pytest.approx(0.0, abs=1e-6)


def test_side_terms_are_not_in_the_move_set_and_weigh_like_the_yaw_pair():
    assert not {"side_drag", "side_step"} & set(M.TERMS)  # Move and All-terrain v0 unchanged
    assert {"side_drag": M.WEIGHTS["yaw_scrub"], "side_step": M.WEIGHTS["yaw_step"]} == M.SIDE_WEIGHTS
