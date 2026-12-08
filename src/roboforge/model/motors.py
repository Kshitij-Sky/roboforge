"""Motor catalog: ``robots/motors.yaml`` -> physical ``Motor`` entries and joint-actuator ``Preset``s.

No Isaac Lab dependency (PyYAML and the standard library only).

* ``Motor``: a physical motor with datasheet values at its own output shaft. Joint limits,
  armature and friction are derived from it (``spec.resolve_actuator``).
* ``Preset``: a ready-made joint actuator copied from a vendor / robot_lab config. Its fields
  are Isaac Lab actuator field names; it carries no motor mass.

A blank YAML value loads as ``None`` ("not known yet"). Nothing falls back to a default:
whoever needs the value raises or reports it as missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
CATALOG_PATH = REPO_ROOT / "robots" / "motors.yaml"

ACTUATOR_MODELS = ("dc_motor", "implicit")

# Isaac Lab ActuatorBaseCfg / DCMotorCfg fields a preset may set.
PRESET_FIELDS = (
    "joint_effort_limit", "joint_velocity_limit", "actuator_effort_limit", "actuator_velocity_limit",
    "saturation_effort", "stiffness", "damping", "armature", "friction", "dynamic_friction",
    "viscous_friction",
)


@dataclass(frozen=True)
class Motor:
    """One physical motor. Torques and speeds are at the motor's own output shaft."""

    name: str
    tau_peak: float | None = None
    tau_cont: float | None = None
    vel_max: float | None = None
    vel_max_at_v: float | None = None
    vel_peak: float | None = None
    gear_ratio: float | None = None
    rotor_inertia: float | None = None
    inertia_out: float | None = None
    friction_out: float | None = None
    mass: float | None = None
    eta_fwd: float | None = None
    km2: float | None = None
    v_max: float | None = None

    def missing(self, *names: str) -> list[str]:
        """The given fields that are blank."""
        return [n for n in names if getattr(self, n) is None]

    def armature(self, transmission: float = 1.0) -> float | None:
        """Reflected inertia at the joint: n^2 * inertia_out when the supplier publishes the total at its output,
        else (n*N)^2 * J_rotor; None when neither is known."""
        n = float(transmission)
        if self.inertia_out is not None:
            return n * n * self.inertia_out
        if self.gear_ratio is not None and self.rotor_inertia is not None:
            return (n * self.gear_ratio) ** 2 * self.rotor_inertia
        return None

    def copper_loss(self, tau_out: float) -> float:
        """Copper loss (W) to hold ``tau_out`` at the output: P = (tau_out / (N*eta))^2 / km2."""
        if miss := self.missing("gear_ratio", "eta_fwd", "km2"):
            raise ValueError(f"motor '{self.name}': copper loss needs {miss}")
        tau_rotor = tau_out / (self.gear_ratio * self.eta_fwd)
        return tau_rotor * tau_rotor / self.km2


@dataclass(frozen=True)
class Preset:
    """A ready-made joint actuator. ``params`` uses Isaac Lab field names; absent = from the USD joint."""

    name: str
    model: str
    params: dict[str, float] = field(default_factory=dict)
    gains: dict[str, float] | None = None


@dataclass(frozen=True)
class Catalog:
    motors: dict[str, Motor]
    presets: dict[str, Preset]
    path: Path


def motor_from_dict(name: str, d: dict) -> Motor:
    known = {f.name for f in fields(Motor)} - {"name"}
    if unknown := set(d) - known:
        raise ValueError(f"motor '{name}': unknown fields {sorted(unknown)} (have {sorted(known)})")
    return Motor(name=name, **{k: (None if v is None else float(v)) for k, v in d.items()})


def _preset(name: str, d: dict) -> Preset:
    d = dict(d)
    model = d.pop("model", None)
    if model not in ACTUATOR_MODELS:
        raise ValueError(f"preset '{name}': model must be one of {ACTUATOR_MODELS}, got {model!r}")
    gains = d.pop("gains", None)
    if unknown := set(d) - set(PRESET_FIELDS):
        raise ValueError(f"preset '{name}': unknown fields {sorted(unknown)} (Isaac Lab names: {PRESET_FIELDS})")
    if model == "dc_motor" and d.get("saturation_effort") is None:
        raise ValueError(f"preset '{name}': a dc_motor needs saturation_effort")
    return Preset(name=name, model=model, params={k: float(v) for k, v in d.items() if v is not None}, gains=gains)


def load_catalog(path: str | Path = CATALOG_PATH) -> Catalog:
    path = Path(path)
    d = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    motors = {k: motor_from_dict(k, v or {}) for k, v in (d.get("motors") or {}).items()}
    presets = {k: _preset(k, v or {}) for k, v in (d.get("presets") or {}).items()}
    if clash := set(motors) & set(presets):
        raise ValueError(f"{path.name}: names used for both a motor and a preset: {sorted(clash)}")
    return Catalog(motors=motors, presets=presets, path=path)


def field_tags(path: str | Path = CATALOG_PATH) -> dict[str, dict[str, str]]:
    """Provenance tag of every catalog value: {entry name: {field: '[EST]', ...}}.

    Reads the tags from the YAML comments (the catalog's provenance lives there, test-enforced).
    """
    import re

    tag_re = re.compile(r"\[(U|DR|3P|URDF|EST|WB|MEAS|OBS|CFG)\]")
    out: dict[str, dict[str, str]] = {}
    entry = None
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        body, _, comment = raw.partition("#")
        if re.match(r"^  [A-Za-z0-9_]+:\s*$", body):
            entry = body.strip()[:-1]
            out[entry] = {}
        elif entry and (m := re.match(r"^    ([a-z_0-9]+):", body)):
            if t := tag_re.search(comment):
                out[entry][m.group(1)] = t.group(0)
        elif re.match(r"^\S", body):
            entry = None
    return out
