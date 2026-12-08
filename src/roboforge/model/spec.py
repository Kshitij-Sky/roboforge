"""Robot spec loader: ``robots/<name>/robot.yaml`` -> typed, resolved ``RobotSpec``.

This is model source A (parametric). It has no Isaac Lab dependency: numpy, PyYAML and the
standard library only, so it runs in any environment.

Resolution contract: derived quantities (joint limits, armature, friction) are computed
here from the motor catalog, never written by hand into the YAML. A value that cannot be
resolved raises; nothing silently falls back to a default.

Ported from the earlier parametric MBD pipeline (rough work, 2026-07/11) and cleaned up:
contract joint names, linkage/variant machinery removed. Motors come from the shared
catalog robots/motors.yaml (``roboforge.model.motors``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from roboforge.model.motors import ACTUATOR_MODELS, Motor, load_catalog, motor_from_dict

REPO_ROOT = Path(__file__).resolve().parents[3]
ROBOTS_DIR = REPO_ROOT / "robots"

PROVENANCE_TAGS = ("[U]", "[DR]", "[3P]", "[URDF]", "[EST]", "[WB]", "[MEAS]", "[OBS]", "[CFG]")
FIDELITY_LEVELS = ("M0", "M1", "M2", "M3", "M4")
LEG_JOINTS = ("hip", "thigh", "calf", "wheel")


@dataclass(frozen=True)
class Geometry:
    l1: float
    l2: float
    abd: float
    hip_x: float
    body_w: float
    body_h: float
    crouch_nominal: float
    link_w: float
    link_h: float
    link_wall: float


@dataclass(frozen=True)
class JointActuator:
    """A resolved joint actuator. All fields are joint-level (after any transmission)."""

    joint: str
    motor: Motor
    transmission: float
    tau_peak: float
    tau_cont: float
    vel_max: float
    armature: float
    damping: float
    frictionloss: float
    model: str = "dc_motor"
    gains: dict | None = None


@dataclass
class RobotSpec:
    name: str
    fidelity: str
    geometry: Geometry
    mass: dict[str, float]
    actuators: dict[str, JointActuator]
    joint_range: dict[str, tuple[float, float]]
    wheel: dict[str, float]
    power: dict[str, float]
    reference_solver: dict
    contact: dict
    source_path: Path
    extra: dict = field(default_factory=dict)


def frictionloss_estimate(m: Motor, transmission: float = 1.0) -> float:
    """Coulomb output friction [EST], N.m — placeholder until bench data (fidelity M3).

    Katz-style tau_f = 0.09 + 0.04 * tau_rotor_peak, scaled by reduction and module size.
    """
    tau_rotor = m.tau_peak / (m.gear_ratio * m.eta_fwd)
    return (0.09 + 0.04 * tau_rotor) * (m.gear_ratio / 6.0) * (m.mass / 0.48) * transmission


_PARAMETRIC_NEEDS = ("tau_peak", "tau_cont", "vel_max", "mass")


def parametric_missing(m: Motor) -> list[str]:
    """What the parametric model still needs from a motor: ratings and mass, an armature (inertia_out, or
    gear_ratio and rotor_inertia) and a friction (friction_out, or gear_ratio and eta_fwd for the estimate)."""
    miss = m.missing(*_PARAMETRIC_NEEDS)
    if m.inertia_out is None and (miss_j := m.missing("gear_ratio", "rotor_inertia")):
        miss.append(f"inertia_out (or {' and '.join(miss_j)})")
    if m.friction_out is None and (miss_f := m.missing("gear_ratio", "eta_fwd")):
        miss.append(f"friction_out (or {' and '.join(miss_f)})")
    return miss


def resolve_actuator(joint: str, cfg: dict, motors: dict[str, Motor], damping: float) -> JointActuator:
    if "preset" in cfg:
        raise ValueError(
            f"joint '{joint}': presets carry no motor mass, so a parametric spec cannot use one "
            f"(preset '{cfg['preset']}'). Use a physical motor from robots/motors.yaml."
        )
    if cfg.get("motor") not in motors:
        raise ValueError(f"joint '{joint}': motor '{cfg.get('motor')}' not in the motor catalog {sorted(motors)}")
    m = motors[cfg["motor"]]
    if miss := parametric_missing(m):
        raise ValueError(f"joint '{joint}': motor '{m.name}' is missing {miss}, needed by the parametric model")
    model = cfg.get("model", "dc_motor")
    if model not in ACTUATOR_MODELS:
        raise ValueError(f"joint '{joint}': model must be one of {ACTUATOR_MODELS}, got {model!r}")
    n = float(cfg.get("transmission", 1.0))
    return JointActuator(
        joint=joint,
        motor=m,
        transmission=n,
        tau_peak=m.tau_peak * n,
        tau_cont=m.tau_cont * n,
        vel_max=m.vel_max / n,
        armature=m.armature(n),
        damping=damping,
        frictionloss=m.friction_out * n if m.friction_out is not None else frictionloss_estimate(m, n),
        model=model,
        gains=cfg.get("gains"),
    )


def motor_library(local: dict | None = None) -> dict[str, Motor]:
    """The shared catalog's physical motors plus any robot-local ``motors:`` (no name may be in both)."""
    motors = dict(load_catalog().motors)

    for k, v in (local or {}).items():
        if k in motors:
            raise ValueError(f"motor '{k}' is defined both in robots/motors.yaml and in the robot spec")
        motors[k] = motor_from_dict(k, v or {})
    return motors


def spec_path(name_or_path: str | Path) -> Path:
    p = Path(name_or_path)
    if p.suffix in (".yaml", ".yml"):
        return p if p.is_absolute() else (REPO_ROOT / p)
    return ROBOTS_DIR / str(name_or_path) / "robot.yaml"


def load(name_or_path: str | Path = "v1_wheeled_quad") -> RobotSpec:
    path = spec_path(name_or_path)
    with open(path, encoding="utf-8") as fh:
        d = yaml.safe_load(fh)

    fidelity = d["meta"]["fidelity"]
    if fidelity not in FIDELITY_LEVELS:
        raise ValueError(f"meta.fidelity must be one of {FIDELITY_LEVELS}, got {fidelity!r}")

    motors = motor_library(d.get("motors"))
    missing = [j for j in LEG_JOINTS if j not in d["actuators"]]
    if missing:
        raise ValueError(f"actuators missing for joints {missing}")
    actuators = {
        j: resolve_actuator(j, d["actuators"][j], motors, float(d["damping"][j])) for j in LEG_JOINTS
    }

    return RobotSpec(
        name=d["meta"]["name"],
        fidelity=fidelity,
        geometry=Geometry(**d["geometry"]),
        mass={k: float(v) for k, v in d["mass"].items()},
        actuators=actuators,
        joint_range={k: (float(v[0]), float(v[1])) for k, v in d["joint_range"].items()},
        wheel={k: float(v) for k, v in d["wheel"].items()},
        power=dict(d["power"]),
        reference_solver=dict(d["reference_solver"]),
        contact=dict(d["contact"]),
        source_path=path,
    )


# --- provenance check ------------------------------------------------------------------

_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE]-?\d+)?(?![\w])")


def untagged_numbers(path: str | Path) -> list[tuple[int, str]]:
    """Return (line_no, line) for every YAML line holding a numeric value without a provenance tag."""
    bad = []
    for i, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        body, _, comment = raw.partition("#")
        if ":" not in body:
            continue
        value = body.split(":", 1)[1]
        if _NUM.search(value) and not any(t in comment for t in PROVENANCE_TAGS):
            bad.append((i, raw.rstrip()))
    return bad
