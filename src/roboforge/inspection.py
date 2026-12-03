"""What ``rf inspect`` shows, computed without Isaac Lab (so it is unit-tested and reused headless).

  * stand load: the torque each joint needs to hold the default pose, against the motor's
    continuous and peak torque. Standing is a continuous load, so continuous is the rating that
    matters; a blank continuous rating is reported as "not rated", never filled in.
  * body mass check: the masses Isaac Lab spawned against the built URDF. The converter merges
    links on fixed joints into their parent body, so their mass is added to that body.
  * motor picker: candidate motors per role, a what-if against the measured stand torque, and a
    temporary copy of the package with the chosen motors (``robots/<name>/build/whatif/``) that
    ``rf inspect`` respawns. The package's own ``robot.yaml`` is never written.

Parametric packages: only the wheel motor's mass follows the catalog (``wheel_body_mass``).
Hip, thigh and calf motor masses are typed into ``mass:`` by hand, so a picked motor changes
limits, armature and friction there but not mass. The what-if says so.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from roboforge.model import actuation, motors
from roboforge.model import urdf as U
from roboforge.model.build import build, built_urdf, role_regex
from roboforge.model.package import ROLES, Package, load_package
from roboforge.robot_cfg import actuator_settings

NEAR_CONT = 0.8           # [CFG] stand load above 80% of continuous is flagged as close
MASS_RTOL = 1e-4          # [CFG] spawned vs URDF body mass, relative
INERTIA_RTOL = 1e-3       # [CFG] spawned vs URDF principal moments, relative (float32 in the sim)
MASSLESS_KG = 1e-6        # [CFG] below this a link is a placeholder (exporters write ~4e-15 kg)
MASS_FOLLOWS_MOTOR = {"wheel"}  # parametric spec: roles whose motor mass comes from the catalog
WHATIF = "whatif"


# --------------------------------------------------------------------------- ratings and roles

@dataclass(frozen=True)
class Rating:
    peak: float | None   # joint-level torque the actuator model can give at zero speed, N*m
    cont: float | None   # joint-level continuous torque, N*m (blank for presets: robot_lab has none)
    source: str


def peak_torque(st: actuation.ActuatorSettings) -> float | None:
    p = st.params
    for k in ("actuator_effort_limit", "joint_effort_limit"):
        v = p.get(k)
        if v is not None and v < actuation.SOLVER_CLAMP_OFF:
            return float(v)
    return p.get("saturation_effort")


def ratings(pkg: Package) -> dict[str, Rating]:
    return {role: Rating(peak_torque(st), st.tau_cont, st.source) for role, st in actuator_settings(pkg).items()}


def role_of(joint: str, rx: dict[str, str]) -> str | None:
    return next((r for r, e in rx.items() if re.fullmatch(e, joint)), None)


# --------------------------------------------------------------------------- stand load

@dataclass(frozen=True)
class JointLoad:
    joint: str
    role: str | None
    tau: float           # mean applied torque over the window, N*m (signed)
    sag: float           # default pose minus actual, rad
    rating: Rating | None

    @property
    def of_cont(self) -> float | None:
        return None if not self.rating or not self.rating.cont else abs(self.tau) / self.rating.cont

    @property
    def of_peak(self) -> float | None:
        return None if not self.rating or not self.rating.peak else abs(self.tau) / self.rating.peak

    @property
    def verdict(self) -> str:
        if self.of_peak is not None and self.of_peak > 1.0:
            return "OVER PEAK"
        if self.of_cont is None:
            return "not rated (no continuous torque)"
        if self.of_cont > 1.0:
            return "OVER CONTINUOUS: overheats standing"
        return "close to continuous" if self.of_cont > NEAR_CONT else "ok"


def stand_loads(joints: list[str], tau: list[float], sag: list[float], pkg: Package) -> list[JointLoad]:
    rx, rt = role_regex(pkg), ratings(pkg)
    out = []
    for j, t, s in zip(joints, tau, sag):
        role = role_of(j, rx)
        out.append(JointLoad(j, role, float(t), float(s), rt.get(role)))
    return out


def worst_per_role(loads: list[JointLoad]) -> dict[str, JointLoad]:
    out: dict[str, JointLoad] = {}
    for ld in loads:
        if ld.role and (ld.role not in out or abs(ld.tau) > abs(out[ld.role].tau)):
            out[ld.role] = ld
    return out


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def _num(x: float | None, fmt: str = ".1f") -> str:
    return "-" if x is None else format(x, fmt)


def load_table(loads: list[JointLoad]) -> list[str]:
    rows = [f"{'joint':<16}{'role':<7}{'sag rad':>9}{'tau N*m':>9}{'cont':>7}{'peak':>7}"
            f"{'of cont':>9}{'of peak':>9}  verdict"]
    for ld in loads:
        r = ld.rating
        rows.append(f"{ld.joint:<16}{ld.role or '?':<7}{ld.sag:>+9.4f}{ld.tau:>+9.2f}{_num(r and r.cont):>7}"
                    f"{_num(r and r.peak):>7}{_pct(ld.of_cont):>9}{_pct(ld.of_peak):>9}  {ld.verdict}")
    return rows


# --------------------------------------------------------------------------- body masses

@dataclass(frozen=True)
class BodyMass:
    body: str
    expected: float
    got: float
    merged: tuple[str, ...]      # URDF links on fixed joints merged into this body
    inertia_ok: bool | None      # None: not compared (merged body, or no inertia given)

    @property
    def massless(self) -> bool:
        return self.expected <= MASSLESS_KG

    @property
    def ok(self) -> bool:
        if self.massless:
            return self.got <= MASSLESS_KG
        return math.isclose(self.got, self.expected, rel_tol=MASS_RTOL, abs_tol=1e-6) and self.inertia_ok is not False


def _principal(i: tuple[float, ...]) -> list[float]:
    import numpy as np

    ixx, ixy, ixz, iyy, iyz, izz = i
    return sorted(np.linalg.eigvalsh(np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])).tolist())


def body_mass_check(u: U.Urdf, bodies: list[str], masses: list[float],
                    inertias: list[list[float]] | None = None) -> list[BodyMass]:
    """Spawned bodies vs the URDF. ``inertias``: per body, 9 values (row-major 3x3) or 3 principal moments."""
    owner: dict[str, str] = {}
    for link in u.links:
        cur = link
        while cur not in bodies:
            j = u.parent_joint(cur)
            if j is None:
                break
            cur = j.parent
        owner[link] = cur
    out = []
    for k, b in enumerate(bodies):
        links = [lk for lk, o in owner.items() if o == b]
        exp = sum((u.links[lk].inertial.mass if u.links[lk].inertial else 0.0) for lk in links)
        merged = tuple(lk for lk in links if lk != b)
        ok_i = None
        lk = u.links.get(b)
        massive_merged = any(u.links[m].inertial and u.links[m].inertial.mass > MASSLESS_KG for m in merged)
        # a massless link has no inertia to keep; the engine gives it a placeholder (rf check reports it)
        if inertias is not None and lk is not None and lk.inertial is not None \
                and lk.inertial.mass > MASSLESS_KG and not massive_merged:
            v = list(inertias[k])
            got = sorted(v) if len(v) == 3 else _principal((v[0], v[1], v[2], v[4], v[5], v[8]))
            want = _principal(lk.inertial.inertia)
            ok_i = all(math.isclose(g, w, rel_tol=INERTIA_RTOL, abs_tol=1e-7) for g, w in zip(got, want))
        out.append(BodyMass(b, exp, float(masses[k]), merged, ok_i))
    return out


def mass_summary(checks: list[BodyMass]) -> str:
    exp = sum(c.expected for c in checks)
    got = sum(c.got for c in checks)
    bad = [c for c in checks if not c.ok]
    head = f"total {got:.3f} kg spawned vs {exp:.3f} kg in the URDF"
    return head + ("; every body matches" if not bad else f"; MISMATCH: {', '.join(c.body for c in bad)}")


def mass_table(checks: list[BodyMass]) -> list[str]:
    rows = [f"{'body':<20}{'URDF kg':>10}{'spawned':>10}  inertia   merged in"]
    for c in checks:
        inert = "massless" if c.massless else {None: "-", True: "ok", False: "MISMATCH"}[c.inertia_ok]
        rows.append(f"{c.body:<20}{c.expected:>10.4f}{c.got:>10.4f}  {inert:<9} {', '.join(c.merged) or ''}"
                    + ("" if c.ok else "   <- MISMATCH"))
    return rows


# --------------------------------------------------------------------------- motor picker

def actuator_cfgs(pkg: Package) -> dict[str, dict]:
    if pkg.kind == "parametric":
        return dict(yaml.safe_load(pkg.sidecar.read_text(encoding="utf-8")).get("actuators") or {})
    return dict(pkg.data.get("actuators") or {})


def current_choice(pkg: Package) -> dict[str, str]:
    return {role: cfg.get("motor") or cfg.get("preset") for role, cfg in actuator_cfgs(pkg).items()}


def motor_options(pkg: Package) -> list[tuple[str, str]]:
    """(name, why not usable or '') for every catalog entry this package can take."""
    from roboforge.model.spec import _PARAMETRIC_NEEDS

    cat = motors.load_catalog()
    out = []
    for name, m in cat.motors.items():
        miss = m.missing(*_PARAMETRIC_NEEDS) if pkg.kind == "parametric" else m.missing("tau_peak", "vel_max")
        out.append((name, f"missing {', '.join(miss)}" if miss else ""))
    if pkg.kind != "parametric":
        out += [(name, "") for name in cat.presets]
    return out


def candidate_entry(pkg: Package, role: str, choice: str) -> dict:
    """The robot.yaml actuator entry for ``role`` with ``choice`` swapped in (gains kept)."""
    cat = motors.load_catalog()
    cur = dict(actuator_cfgs(pkg)[role])
    if choice in cat.presets:
        return {"preset": choice, **({"gains": cur["gains"]} if "gains" in cur else {})}
    entry = {k: v for k, v in cur.items() if k != "preset"}
    entry["motor"] = choice
    if "gains" not in entry:  # a preset carried its gains; keep them for the motor
        p = actuator_settings(pkg)[role].params
        entry["gains"] = {"stiffness": float(p.get("stiffness", 0.0)), "damping": float(p.get("damping", 0.0))}
        entry.setdefault("model", "dc_motor")
    order = ("motor", "preset", "transmission", "model", "gains")
    return {k: entry[k] for k in sorted(entry, key=lambda k: order.index(k) if k in order else 99)}


def entry_line(role: str, entry: dict) -> str:
    body = yaml.safe_dump(entry, default_flow_style=True, sort_keys=False, width=1000).strip()
    return f"  {role}: {body}"


@dataclass(frozen=True)
class WhatIf:
    role: str
    choice: str
    rating: Rating
    stand_tau: float          # worst measured |tau| for the role, N*m
    mass_delta: float | None  # candidate motor mass - current, kg per motor
    mass_applied: bool        # does the model's mass follow the motor?
    yaml_line: str

    def lines(self) -> list[str]:
        r = self.rating
        of_c = None if not r.cont else self.stand_tau / r.cont
        of_p = None if not r.peak else self.stand_tau / r.peak
        out = [f"{self.role}: {self.choice}  peak {_num(r.peak)} / cont {_num(r.cont)} N*m"
               f" vs stand {self.stand_tau:.1f} N*m"
               f" = {_pct(of_c)} of continuous, {_pct(of_p)} of peak"]
        if self.mass_delta is not None and abs(self.mass_delta) > 1e-9:
            out.append(f"  motor mass {self.mass_delta:+.3f} kg each: "
                       + ("applied by the model on respawn" if self.mass_applied
                          else "NOT applied (this role's mass is typed in robot.yaml `mass:`; edit it by hand)"))
        out.append("  stand torque was measured with the current motors; a respawn re-measures it")
        return out


def what_if(pkg: Package, role: str, choice: str, stand_tau: float) -> WhatIf:
    cat = motors.load_catalog()
    entry = candidate_entry(pkg, role, choice)
    v_bus = (pkg.data.get("power") or {}).get("v_bus_nominal")
    if pkg.kind == "parametric":
        from roboforge.model import spec

        v_bus = spec.load(pkg.sidecar).power.get("v_bus_nominal")
    st = actuation.resolve(entry, cat, v_bus=v_bus)
    cur = current_choice(pkg).get(role)
    m_new = cat.motors[choice].mass if choice in cat.motors else None
    m_cur = cat.motors[cur].mass if cur in cat.motors else None
    delta = None if m_new is None or m_cur is None else m_new - m_cur
    applied = pkg.kind == "parametric" and role in MASS_FOLLOWS_MOTOR
    return WhatIf(role, choice, Rating(peak_torque(st), st.tau_cont, st.source), abs(stand_tau), delta, applied,
                  entry_line(role, entry))


def whatif_dir(pkg: Package) -> Path:
    return pkg.dir / "build" / WHATIF


def override_package(pkg: Package, choices: dict[str, str]) -> Package:
    """Write ``build/whatif/robot.yaml``: the sidecar with ``choices`` swapped in, then build it.

    Only the chosen roles' actuator lines change; every other line, comment and tag is kept.
    A relative ``source.urdf`` is made absolute so the copy still finds the model.
    """
    text = pkg.sidecar.read_text(encoding="utf-8")
    lines = text.splitlines()
    for role, choice in choices.items():
        if role not in ROLES:
            raise ValueError(f"unknown role '{role}' (have {', '.join(ROLES)})")
        if choice == current_choice(pkg).get(role):
            continue
        new = entry_line(role, candidate_entry(pkg, role, choice)) + "  # [CFG] rf inspect what-if"
        pat = re.compile(rf"^\s+{role}:\s*\{{")
        idx = [i for i, ln in enumerate(lines) if pat.match(ln)]
        start = next((i for i, ln in enumerate(lines) if re.match(r"^actuators:\s*$", ln)), None)
        idx = [i for i in idx if start is not None and i > start]
        if not idx:
            raise ValueError(f"{pkg.sidecar}: no one-line `{role}: {{...}}` entry under `actuators:` to swap")
        lines[idx[0]] = new
    src = (pkg.data.get("source") or {}).get("urdf")
    if src and not src.startswith("robot_lab:") and not Path(src).is_absolute():
        lines = [ln.replace(src, (pkg.dir / src).resolve().as_posix()) if ln.strip().startswith("urdf:") else ln
                 for ln in lines]
    d = whatif_dir(pkg)
    d.mkdir(parents=True, exist_ok=True)
    (d / "robot.yaml").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    out = load_package(d)
    build(out)
    return out


def parse_motor_args(items: list[str]) -> dict[str, str]:
    out = {}
    for it in items or []:
        role, sep, name = it.partition("=")
        if not sep or role not in ROLES:
            raise ValueError(f"--motor wants role=name with role in {', '.join(ROLES)}, got '{it}'")
        out[role] = name
    return out


def built_model(pkg: Package) -> U.Urdf:
    return U.load(built_urdf(pkg))
