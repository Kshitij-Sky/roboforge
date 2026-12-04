"""Front-reach stairs task (Sky 2026-12-04): the stance, and a mirror reward that keeps it.

Config and reward only, no simulator.
"""

import math
import re
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("robot_lab.assets.unitree")
from robot_lab.assets.unitree import UNITREE_B2W_CFG  # noqa: E402
from robot_lab.tasks.manager_based.locomotion.velocity.mdp import joint_mirror  # noqa: E402

from roboforge.tasks.locomotion import stairs as S  # noqa: E402

L1 = L2 = 0.35  # [URDF] B2-W thigh, calf
HIP_X = 0.3285  # [URDF] hip pitch axis
FRONT_FACE_X = 0.431  # [URDF] base_link visual mesh
JOINTS = [f"{leg}_{j}_joint" for leg in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "foot")]


def wheel(q1, q2):
    """Wheel centre relative to the hip pitch axis, sagittal plane (x forward, z up)."""
    return -L1 * math.sin(q1) - L2 * math.sin(q1 + q2), -L1 * math.cos(q1) - L2 * math.cos(q1 + q2)


def pose(d):
    out = []
    for n in JOINTS:
        hits = [k for k in d if re.fullmatch(k, n)]
        assert len(hits) == 1, (n, hits)  # Isaac Lab refuses a joint matched twice
        out.append(d[hits[0]])
    return torch.tensor([out])


def test_front_wheel_at_the_front_face_body_level():
    p = S.REACH_POSE
    x, z = wheel(p["F[LR]_thigh_joint"], p["F[LR]_calf_joint"])
    x0, z0 = wheel(0.8, -1.5)  # robot_lab
    assert HIP_X + x == pytest.approx(FRONT_FACE_X, abs=1e-3)
    assert HIP_X + x0 == pytest.approx(0.303, abs=1e-3)
    assert z == pytest.approx(z0, abs=1e-3)  # same hip height: the body stays level
    assert wheel(p["R[LR]_thigh_joint"], p["R[LR]_calf_joint"]) == pytest.approx((x0, z0))


def test_reach_task_changes_only_the_stance_and_the_mirror_reward():
    reach, old = S.B2WStairsReachEnvCfg(), S.B2WStairsEnvCfg()
    assert reach.scene.robot.init_state.joint_pos == S.REACH_POSE
    assert old.scene.robot.init_state.joint_pos == UNITREE_B2W_CFG.init_state.joint_pos  # old checkpoints replay
    assert UNITREE_B2W_CFG.init_state.joint_pos["F.*_thigh_joint"] == 0.8  # robot_lab's global untouched
    assert reach.rewards.joint_mirror.func is S.joint_mirror_about_default
    assert old.rewards.joint_mirror.func is joint_mirror
    assert reach.rewards.joint_mirror.weight == old.rewards.joint_mirror.weight == -0.05
    on = lambda c: sorted(n for n, t in vars(c.rewards).items() if t is not None)  # noqa: E731
    assert on(reach) == on(old)
    ground = reach.scene.terrain.physics_material
    assert (ground.static_friction, ground.friction_combine_mode) == (0.3, "max")  # benchmarks B4
    assert reach.scene.terrain.terrain_generator.step_width_range == (0.20, 0.40)


def _env(q, q0):
    class Arr:
        def __init__(self, t):
            self.torch = t

    def find_joints(expr):
        ids = [i for i, n in enumerate(JOINTS) if re.fullmatch(expr, n)]
        return ids, [JOINTS[i] for i in ids]

    data = SimpleNamespace(joint_pos=Arr(q), default_joint_pos=Arr(q0),
                           projected_gravity_b=Arr(torch.tensor([[0.0, 0.0, -1.0]] * len(q))))
    robot = SimpleNamespace(data=data, find_joints=find_joints)
    return SimpleNamespace(scene={"robot": robot}, num_envs=len(q), device="cpu")


def test_mirror_about_default_equals_robot_labs_for_a_symmetric_default():
    cfg = S.B2WStairsReachEnvCfg().rewards.joint_mirror
    q0 = pose(UNITREE_B2W_CFG.init_state.joint_pos).repeat(5, 1)
    q = q0 + 0.2 * torch.randn(q0.shape, generator=torch.Generator().manual_seed(0))
    ours = S.joint_mirror_about_default(_env(q, q0), cfg.params["asset_cfg"], cfg.params["mirror_joints"])
    theirs = joint_mirror(_env(q, q0), cfg.params["asset_cfg"], cfg.params["mirror_joints"])
    assert torch.allclose(ours, theirs) and (ours > 0).all()


def test_mirror_about_default_does_not_fight_the_reach_stance():
    cfg = S.B2WStairsReachEnvCfg().rewards.joint_mirror
    q0 = pose(S.REACH_POSE)
    ours = S.joint_mirror_about_default(_env(q0, q0), cfg.params["asset_cfg"], cfg.params["mirror_joints"])
    theirs = joint_mirror(_env(q0, q0), cfg.params["asset_cfg"], cfg.params["mirror_joints"])
    assert ours.item() == 0.0
    # robot_lab's raw-angle term would charge the stance itself: (0.268^2 + 0.040^2) per diagonal pair
    assert theirs.item() == pytest.approx(0.268**2 + 0.040**2, rel=1e-4)
