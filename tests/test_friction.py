"""Contact friction on any engine (benchmarks B4): robot_lab's randomised robot friction must be
the contact friction on Newton (max of the two shapes) as it is on PhysX (combine modes)."""

import dataclasses
from types import SimpleNamespace

import pytest

from roboforge import terrains

PHYSX_RANK = ("average", "min", "multiply", "max")  # PhysX uses the higher-ranked mode of a pair


@dataclasses.dataclass
class Material:  # the fields of Isaac Lab's RigidBodyMaterialCfg that matter here
    static_friction: float = 1.0
    dynamic_friction: float = 1.0
    restitution: float = 1.0
    friction_combine_mode: str = "multiply"
    restitution_combine_mode: str = "multiply"


def robot_lab_cfg():
    ground = Material()  # robot_lab: ground 1.0, multiply; the sim default is the same object
    ev = SimpleNamespace(params={"static_friction_range": (0.3, 1.0), "dynamic_friction_range": (0.3, 0.8)})
    return SimpleNamespace(events=SimpleNamespace(randomize_rigid_body_material=ev),
                           scene=SimpleNamespace(terrain=SimpleNamespace(physics_material=ground)),
                           sim=SimpleNamespace(physics_material=ground))


def physx(robot_mu, robot_mode, ground: Material, dynamic=False):
    g = ground.dynamic_friction if dynamic else ground.static_friction
    mode = max(robot_mode, ground.friction_combine_mode, key=PHYSX_RANK.index)
    return {"average": (robot_mu + g) / 2, "min": min(robot_mu, g), "multiply": robot_mu * g,
            "max": max(robot_mu, g)}[mode]


def newton(robot_mu, ground: Material):
    return max(robot_mu, ground.static_friction)  # contact_params: wp.max of the two shapes


def test_contact_friction_is_the_robots_on_both_engines():
    cfg = robot_lab_cfg()
    before = cfg.scene.terrain.physics_material
    assert newton(0.3, before) == 1.0  # the bug: Newton pinned every contact at 1.0
    assert terrains.robot_lab_friction(cfg)
    ground, default = cfg.scene.terrain.physics_material, cfg.sim.physics_material
    assert (ground.static_friction, ground.dynamic_friction, ground.friction_combine_mode) == (0.3, 0.3, "max")
    assert default is not ground and (default.static_friction, default.friction_combine_mode) == (1.0, "multiply")
    for r in (0.3, 0.45, 0.65, 0.8, 1.0):
        want = physx(r, "multiply", before)  # robot_lab on PhysX: robot x 1.0
        assert newton(r, ground) == pytest.approx(want)
        assert physx(r, "multiply", ground) == pytest.approx(want)  # robot bodies keep multiply
    for r in (0.3, 0.55, 0.8):  # dynamic range 0.3-0.8 on PhysX
        assert physx(r, "multiply", ground, dynamic=True) == pytest.approx(physx(r, "multiply", before, dynamic=True))
    # randomisation off (rf inspect): robot bodies use the sim default, contacts stay at robot_lab's 1.0
    assert newton(default.static_friction, ground) == 1.0
    assert physx(default.static_friction, default.friction_combine_mode, ground) == 1.0


def test_only_applies_where_the_equivalence_is_exact():
    cfg = robot_lab_cfg()
    cfg.scene.terrain.physics_material = Material(static_friction=0.8, dynamic_friction=0.8)
    assert not terrains.robot_lab_friction(cfg)  # robot x 0.8 on PhysX: not reproducible by max
    assert cfg.scene.terrain.physics_material.static_friction == 0.8
    cfg = robot_lab_cfg()
    cfg.events.randomize_rigid_body_material = None
    assert not terrains.robot_lab_friction(cfg)
    assert cfg.scene.terrain.physics_material.friction_combine_mode == "multiply"


def test_fixed_friction_for_playback():
    cfg = robot_lab_cfg()
    terrains.robot_lab_friction(cfg)
    terrains.fixed_friction(cfg, 0.5)
    p = cfg.events.randomize_rigid_body_material.params
    assert p["static_friction_range"] == p["dynamic_friction_range"] == (0.5, 0.5)
    g = cfg.scene.terrain.physics_material
    assert newton(0.5, g) == physx(0.5, "multiply", g) == 0.5
    cfg.events.randomize_rigid_body_material = None
    with pytest.raises(ValueError, match="randomisation"):
        terrains.fixed_friction(cfg, 0.5)
