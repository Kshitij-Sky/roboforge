"""Joint actuator -> Isaac Lab actuator-config fields. The one place this mapping lives.

No Isaac Lab import except inside ``to_isaac_cfg``, so the mapping is testable anywhere.

Physical motor (robots/motors.yaml), transmission n, robot settings  ->  Isaac Lab field

    model: dc_motor  (Isaac Lab DCMotor: linear four-quadrant torque-speed curve)
      tau_peak * n                          actuator_effort_limit  (the flat top of the curve)
      tau_peak * n                          saturation_effort  when vel_peak is blank, else
      tau_peak * n * vel_max / (vel_max - vel_peak)  so the sloped line passes through the datasheet
                                            corner (vel_peak, tau_peak) and reaches 0 at vel_max.
                                            DCMotor clips to min(sat * (1 - v/vel_max), effort_limit),
                                            i.e. flat to the corner, then linear to no-load.
      vel_max / n  (* v_bus / vel_max_at_v)  actuator_velocity_limit  (no-load speed: torque -> 0 there)
      solver clamp off                      joint_effort_limit = 1e9  (robot_lab convention; the
                                                                       DC model does the clipping)
    model: implicit  (PD inside the physics solver)
      tau_peak * n                          joint_effort_limit
      vel_max / n  (* v_bus / vel_max_at_v)  joint_velocity_limit
      (vel_peak unused: the implicit model has no torque-speed curve)
    both
      (n * N)^2 * J_rotor                   armature  (n^2 * inertia_out when the supplier publishes the
                                            total inertia at its output instead of N and J_rotor)
      Coulomb friction (spec estimate)      friction
      viscous joint damping (spec)          viscous_friction
      gains {stiffness, damping}            stiffness, damping  (PD kp, kd)
      gains {natural_freq_hz, damping_ratio} stiffness = J w^2, damping = 2 zeta J w, w = 2 pi f
                                            (robot_lab's G1 rule; J = armature)
    not mapped: tau_cont. Isaac Lab has no continuous-torque or thermal limit; the model check
      and the stand-hold test compare joint torque against it instead.

Voltage scaling: no-load speed is proportional to bus voltage (back-EMF; [EST] first-order,
ignores friction and winding resistance). Applied only when the motor states the voltage its
vel_max was quoted at and the caller gives a bus voltage; vel_peak scales with it. Peak torque
is current-limited and is not scaled.

A preset (robot_lab / vendor sim settings) is passed through field-for-field; an absent field
stays None, which Isaac Lab reads as "take it from the USD joint" (the URDF), as robot_lab does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from roboforge.model.motors import ACTUATOR_MODELS, Catalog, Motor, Preset

SOLVER_CLAMP_OFF = 1.0e9  # [CFG] robot_lab convention: explicit actuators clip effort, the solver does not


@dataclass(frozen=True)
class ActuatorSettings:
    """One joint group's actuator, as Isaac Lab fields."""

    model: str
    params: dict[str, float]
    source: str
    tau_cont: float | None = None
    missing: tuple[str, ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def complete(self) -> bool:
        return not self.missing


def pd_gains(gains: dict | None, armature: float | None) -> tuple[dict[str, float], list[str]]:
    """``gains`` -> {stiffness, damping}. Returns (fields, missing)."""
    if not gains:
        return {}, ["gains"]
    if "natural_freq_hz" in gains:
        if armature is None:
            return {}, ["gains (natural-frequency rule needs armature)"]
        w = 2.0 * math.pi * float(gains["natural_freq_hz"])
        zeta = float(gains.get("damping_ratio", 1.0))
        return {"stiffness": armature * w * w, "damping": 2.0 * zeta * armature * w}, []
    out, miss = {}, []
    for k in ("stiffness", "damping"):
        if gains.get(k) is None:
            miss.append(f"gains.{k}")
        else:
            out[k] = float(gains[k])
    return out, miss


def from_motor(
    motor: Motor,
    *,
    transmission: float = 1.0,
    model: str = "dc_motor",
    gains: dict | None = None,
    friction: float | None = None,
    viscous_friction: float | None = None,
    v_bus: float | None = None,
) -> ActuatorSettings:
    if model not in ACTUATOR_MODELS:
        raise ValueError(f"model must be one of {ACTUATOR_MODELS}, got {model!r}")
    n = float(transmission)
    p: dict[str, float] = {}
    miss: list[str] = []
    notes: list[str] = []

    tau = None if motor.tau_peak is None else motor.tau_peak * n
    vel = None if motor.vel_max is None else motor.vel_max / n
    corner = None if motor.vel_peak is None else motor.vel_peak / n
    if vel is not None and v_bus is not None:
        if motor.vel_max_at_v is not None:
            vel *= v_bus / motor.vel_max_at_v
            if corner is not None:
                corner *= v_bus / motor.vel_max_at_v
            notes.append(f"speed scaled to {v_bus:g} V from {motor.vel_max_at_v:g} V")
        else:
            notes.append("speed not voltage-scaled: vel_max_at_v blank")
    if tau is None:
        miss.append("tau_peak")
    if vel is None:
        miss.append("vel_max")

    if model == "dc_motor":
        p["joint_effort_limit"] = SOLVER_CLAMP_OFF
        if tau is not None:
            p["saturation_effort"] = p["actuator_effort_limit"] = tau
            if corner is not None and vel is not None:
                if not 0.0 <= corner < vel:
                    raise ValueError(f"motor '{motor.name}': vel_peak {corner:g} must be in [0, vel_max {vel:g})")
                p["saturation_effort"] = tau * vel / (vel - corner)
                notes.append(f"peak torque held to {corner:.4g} rad/s (datasheet curve corner)")
        if vel is not None:
            p["actuator_velocity_limit"] = vel
    else:
        if tau is not None:
            p["joint_effort_limit"] = tau
        if vel is not None:
            p["joint_velocity_limit"] = vel

    armature = motor.armature(n)
    if armature is not None:
        p["armature"] = armature
    else:
        miss.append("armature (inertia_out, or gear_ratio / rotor_inertia, blank)")

    g, gmiss = pd_gains(gains, armature)
    p.update(g)
    miss += gmiss
    if friction is not None:
        p["friction"] = float(friction)
    if viscous_friction is not None:
        p["viscous_friction"] = float(viscous_friction)

    return ActuatorSettings(
        model=model, params=p, source=f"motor {motor.name} x{n:g}",
        tau_cont=None if motor.tau_cont is None else motor.tau_cont * n,
        missing=tuple(miss), notes=tuple(notes),
    )


def from_preset(preset: Preset, *, gains: dict | None = None) -> ActuatorSettings:
    """A preset as-is; ``gains`` (if given) overrides the preset's own gains."""
    p = dict(preset.params)
    rule = gains or preset.gains
    miss: list[str] = []
    if rule:
        g, miss = pd_gains(rule, p.get("armature"))
        p.update(g)
    return ActuatorSettings(model=preset.model, params=p, source=f"preset {preset.name}", missing=tuple(miss))


def resolve(joint_cfg: dict, catalog: Catalog, *, v_bus: float | None = None,
            friction: float | None = None, viscous_friction: float | None = None) -> ActuatorSettings:
    """A robot.yaml joint entry ({motor: ...} or {preset: ...}) -> settings."""
    if "preset" in joint_cfg:
        name = joint_cfg["preset"]
        if name not in catalog.presets:
            raise ValueError(f"preset '{name}' not in {catalog.path.name} (have {sorted(catalog.presets)})")
        return from_preset(catalog.presets[name], gains=joint_cfg.get("gains"))
    name = joint_cfg.get("motor")
    if name not in catalog.motors:
        raise ValueError(f"motor '{name}' not in {catalog.path.name} (have {sorted(catalog.motors)})")
    return from_motor(
        catalog.motors[name], transmission=joint_cfg.get("transmission", 1.0),
        model=joint_cfg.get("model", "dc_motor"), gains=joint_cfg.get("gains"),
        friction=friction, viscous_friction=viscous_friction, v_bus=v_bus,
    )


def from_spec(spec, *, v_bus: float | None = None) -> dict[str, ActuatorSettings]:
    """Parametric spec -> settings per joint, using the same friction/damping as its MJCF."""
    v = spec.power.get("v_bus_nominal") if v_bus is None else v_bus
    return {
        j: from_motor(a.motor, transmission=a.transmission, model=a.model, gains=a.gains,
                      friction=a.frictionloss, viscous_friction=a.damping, v_bus=v)
        for j, a in spec.actuators.items()
    }


def to_isaac_cfg(settings: ActuatorSettings, joint_names_expr: list[str]):
    """Build the Isaac Lab actuator config. Imports Isaac Lab; refuses incomplete settings."""
    hard = [m for m in settings.missing if not m.startswith("armature")]
    if hard:
        raise ValueError(f"{settings.source}: cannot build an Isaac Lab actuator, missing {hard}")
    from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg

    cls = DCMotorCfg if settings.model == "dc_motor" else ImplicitActuatorCfg
    kw = {"stiffness": None, "damping": None, **settings.params}
    return cls(joint_names_expr=list(joint_names_expr), **kw)
