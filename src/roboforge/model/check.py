"""``rf check <robot>``: is a robot package ready for Isaac Lab, and how much of it is real?

Every finding is one of three classes:
  BLOCKER   Isaac Lab cannot convert or spawn it (or the result would be meaningless): a broken
            URDF tree, a link with an unphysical inertia, a missing mesh, an actuated joint with
            no actuator, no start pose, no URDF at all.
  TRAINING  It can train, but the policy is not a hardware candidate until this is fixed:
            estimated rotor inertia, sim-tuned gains, no latency, polygon wheel collision, no
            sensors (blind only).
  FIDELITY  Where the model stands on M0-M4 (robots/TRACKER.md) and the next measurement that
            raises it.

No Isaac Lab import: runs on the sidecar, the URDF text and the motor catalog, so it is safe to
run while a training uses the GPU.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from roboforge.model import actuation, motors, urdf
from roboforge.model.package import ROLES, SOURCE_KINDS, Package, load_package

BLOCKER, TRAINING, FIDELITY = "BLOCKER", "TRAINING", "FIDELITY"
LEVELS = (BLOCKER, TRAINING, FIDELITY)
LEGS = ("FL", "FR", "RL", "RR")
MESH_FORMATS = (".stl", ".obj", ".dae")  # what Isaac Lab's URDF converter reads
_TAG = re.compile(r"\[(U|DR|3P|URDF|EST|WB|MEAS|OBS|CFG)\]")
_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE]-?\d+)?(?![\w])")


@dataclass(frozen=True)
class Finding:
    level: str
    code: str
    message: str
    fix: str = ""
    subject: str = ""   # e.g. the joint role; identical findings for several subjects print as one line


@dataclass
class Report:
    package: Package
    findings: list[Finding] = field(default_factory=list)
    fidelity: str = "?"
    facts: dict = field(default_factory=dict)

    def add(self, level: str, code: str, message: str, fix: str = "", subject: str = "") -> None:
        self.findings.append(Finding(level, code, message, fix, subject))

    def of(self, level: str) -> list[Finding]:
        return [f for f in self.findings if f.level == level]

    def codes(self, level: str | None = None) -> set[str]:
        return {f.code for f in self.findings if level is None or f.level == level}

    def count(self, level: str) -> int:
        """Distinct issues at a level (one finding shared by several joints counts once)."""
        return len({(f.code, f.message, f.fix) for f in self.of(level)})

    @property
    def ready(self) -> bool:
        return not self.of(BLOCKER)

    def render(self) -> str:
        p = self.package
        out = [f"{p.name}  ({p.source_kind}, {p.sidecar.relative_to(p.dir.parent.parent)})"]
        for k, v in self.facts.items():
            out.append(f"  {k}: {v}")
        for level in LEVELS:
            groups: dict[tuple, list[str]] = {}
            for f in self.of(level):
                groups.setdefault((f.code, f.message, f.fix), []).append(f.subject)
            for (code, msg, fix), subjects in groups.items():
                who = ", ".join(s for s in subjects if s)
                out.append(f"{level:<9} {code:<22} {who + ': ' if who else ''}{msg}")
                if fix:
                    out.append(f"{'':<32}-> {fix}")
        nb, nt = self.count(BLOCKER), self.count(TRAINING)
        verdict = (f"NOT READY: {nb} blocker{'s' * (nb != 1)}" if nb else "READY TO TRAIN") + \
                  f"; {nt} gap{'s' * (nt != 1)} before it is a hardware candidate; fidelity {self.fidelity}"
        out.append(verdict)
        return "\n".join(out)


def check(name_or_dir) -> Report:
    pkg = load_package(name_or_dir)
    rep = Report(pkg)
    if pkg.kind == "parametric":
        _check_parametric(pkg, rep)
    else:
        _check_urdf_package(pkg, rep)
    _common_sidecar(pkg, rep)
    return rep


# --------------------------------------------------------------------------- shared

def _tag_counts(path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        body, _, comment = raw.partition("#")
        if ":" in body and _NUM.search(body.split(":", 1)[1]):
            t = _TAG.search(comment)
            key = t.group(0) if t else "untagged"
            counts[key] = counts.get(key, 0) + 1
    return counts


def _common_sidecar(pkg: Package, rep: Report) -> None:
    counts = _tag_counts(pkg.sidecar)
    if counts.get("untagged"):
        rep.add(BLOCKER, "untagged_numbers", f"{counts['untagged']} number(s) in robot.yaml carry no provenance tag",
                "tag every number [U]/[DR]/[3P]/[URDF]/[EST]/[WB]/[MEAS]/[OBS]/[CFG]")
    if counts:
        total = sum(counts.values())
        rep.facts["robot.yaml numbers"] = ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + f" (of {total})"
    if pkg.data.get("latency_ms") in (None, ""):
        rep.add(TRAINING, "no_latency", "no actuator latency modelled (command -> torque is instant)",
                "measure command-out vs motion onset on the bench, set latency_ms")
    if not pkg.data.get("sensors"):
        rep.add(TRAINING, "no_sensors", "no sensors defined: blind policies only", "sensor block lands in P1.5")


def _actuator_findings(role: str, settings: actuation.ActuatorSettings, cfg: dict, rep: Report,
                       tags: dict[str, dict[str, str]]) -> None:
    hard = [m for m in settings.missing if not m.startswith("armature")]
    if hard:
        rep.add(BLOCKER, "actuator_incomplete", f"{settings.source} is missing {', '.join(hard)}",
                "fill the blanks in robots/motors.yaml or the joint's gains", role)
    if any(m.startswith("armature") for m in settings.missing):
        rep.add(TRAINING, "no_armature", "no armature (rotor inertia ignored)",
                "add the motor's rotor inertia", role)
    if "preset" in cfg:
        p = settings.params
        rep.add(TRAINING, "preset_actuator", "robot_lab preset: sim settings [CFG], not a datasheet", subject=role)
        if "armature" not in p:
            rep.add(TRAINING, "no_armature", "preset has no armature (reflected rotor inertia ignored)", subject=role)
        if not p.get("friction"):
            rep.add(TRAINING, "no_friction", "preset has no joint friction", subject=role)
    else:
        mt = tags.get(cfg.get("motor"), {})
        if mt.get("rotor_inertia") == "[EST]":
            rep.add(TRAINING, "armature_estimated", f"armature rests on an [EST] rotor inertia ({cfg['motor']})",
                    "measure it (or get it from the supplier); armature = (n*N)^2 * J_rotor", role)


# --------------------------------------------------------------------------- parametric

def _check_parametric(pkg: Package, rep: Report) -> None:
    from roboforge.model import contract, parametric_quad, spec

    try:
        s = spec.load(pkg.sidecar)
    except Exception as exc:  # noqa: BLE001 - every load failure is a blocker, reported verbatim
        rep.add(BLOCKER, "spec_invalid", f"robot.yaml does not load: {exc}")
        return
    rep.fidelity = s.fidelity
    try:
        c = contract.check_mjcf(parametric_quad.build_mjcf(s, actuator_mode="motor", scene=False))
        rep.facts["total mass"] = f"{c.info.get('total_mass', float('nan')):.3f} kg [WB]"
        for e in c.errors:
            rep.add(BLOCKER, "contract", e)
    except Exception as exc:  # noqa: BLE001
        rep.add(BLOCKER, "build_failed", f"MJCF build failed: {exc}")
    if not pkg.urdf_path.exists():
        rep.add(BLOCKER, "no_urdf", "Isaac Lab trains from a URDF and this package has none yet",
                "`rf build` (P1.3) writes build/robot.urdf from the spec")

    tags = motors.field_tags()
    lines = pkg.sidecar.read_text(encoding="utf-8").splitlines()
    for role, settings in actuation.from_spec(s).items():
        cfg = {"motor": s.actuators[role].motor.name}
        _actuator_findings(role, settings, cfg, rep, tags)
        line = next((ln for ln in lines if re.match(rf"^\s+{role}:\s*\{{", ln)), "")
        comment = line.partition("#")[2]
        gains_est = "[EST]" in comment and re.search(r"(gains|kd|kp)", comment)
        if gains_est:
            rep.add(TRAINING, "gains_estimated", "PD gains are [EST] (borrowed, not tuned for this robot)", subject=role)

    nxt = {"M0": "M1: SolidWorks mass properties (export N4 -> P1.6)",
           "M1": "M2: weigh every link", "M2": "M3: actuator bench fit", "M3": "M4: whole-robot sysid"}
    rep.add(FIDELITY, "level", f"{s.fidelity}: parametric spec, lumped/section inertias; next {nxt.get(s.fidelity, '-')}")


# --------------------------------------------------------------------------- urdf

def _check_urdf_package(pkg: Package, rep: Report) -> None:
    d = pkg.data
    kind = pkg.source_kind
    if kind not in SOURCE_KINDS:
        rep.add(BLOCKER, "source_kind", f"meta.source_kind must be one of {SOURCE_KINDS}, got {kind!r}")
    path = pkg.urdf_path
    if path is None:
        rep.add(BLOCKER, "no_urdf", "source.urdf is blank")
        return
    if not path.exists():
        rep.add(BLOCKER, "urdf_missing", f"source URDF not found: {path}")
        return
    try:
        u = urdf.load(path)
    except Exception as exc:  # noqa: BLE001
        rep.add(BLOCKER, "urdf_parse", f"URDF does not parse: {exc}")
        return
    rep.facts["urdf"] = str(path)
    _tree(u, rep)
    _links(u, pkg, rep)
    roles = _roles(u, pkg, rep)
    _actuators(u, pkg, rep, roles)
    _init_state(u, pkg, rep)

    total = sum(lk.inertial.mass for lk in u.links.values() if lk.inertial)
    rep.facts["total mass"] = f"{total:.3f} kg [URDF]"
    rep.facts["links / moving joints"] = f"{len(u.links)} / {len(u.moving_joints())}"
    if kind == "vendor":
        rep.fidelity = "vendor"
        rep.add(FIDELITY, "level", "vendor model: masses from the vendor URDF, actuators from robot_lab sim settings; "
                "a reference, not measurable by us")
    elif kind == "solidworks":
        rep.fidelity = "M1"
        rep.add(FIDELITY, "level", "M1: SolidWorks mass properties; next M2: weigh every link")


def _tree(u: urdf.Urdf, rep: Report) -> None:
    for dup in u.duplicates:
        rep.add(BLOCKER, "duplicate_name", f"{dup} is defined twice")
    for j in u.joints.values():
        for end in (j.parent, j.child):
            if end not in u.links:
                rep.add(BLOCKER, "dangling_joint", f"joint {j.name} refers to a missing link '{end}'")
    parents: dict[str, list[str]] = {}
    for j in u.joints.values():
        parents.setdefault(j.child, []).append(j.name)
    for child, js in parents.items():
        if len(js) > 1:
            rep.add(BLOCKER, "closed_loop", f"link {child} has {len(js)} parent joints ({', '.join(js)}): "
                    "URDF must be a tree", "model the loop in MJCF, or cut it and add the constraint in the task")
    roots = u.roots
    if len(roots) != 1:
        rep.add(BLOCKER, "roots", f"{len(roots)} root links ({', '.join(roots) or 'none'}): need exactly one (the base)")
    else:
        rep.facts["base link"] = roots[0]


def _links(u: urdf.Urdf, pkg: Package, rep: Report) -> None:
    massless_fixed = []
    for lk in u.links.values():
        pj = u.parent_joint(lk.name)
        moving_or_root = pj is None or pj.moving
        if lk.inertial is None:
            if moving_or_root:
                rep.add(BLOCKER, "no_inertial", f"link {lk.name} has no <inertial> but moves (or is the base)",
                        "export mass properties for it")
            else:
                massless_fixed.append(lk.name)
        elif prob := urdf.inertia_problem(lk.inertial):
            rep.add(BLOCKER, "bad_inertia", f"link {lk.name}: {prob}", "re-export its mass properties")
        for g in [*lk.visuals, *lk.collisions]:
            if g.kind != "mesh":
                continue
            if g.path is None or not g.path.exists():
                rep.add(BLOCKER, "mesh_missing", f"link {lk.name}: mesh {g.mesh} not found")
            elif g.path.suffix.lower() not in MESH_FORMATS:
                rep.add(BLOCKER, "mesh_format", f"link {lk.name}: {g.path.suffix} meshes are not read by the converter "
                        f"(use {', '.join(MESH_FORMATS)})")
    if massless_fixed:
        rep.add(TRAINING, "massless_fixed_links", f"{len(massless_fixed)} fixed link(s) without <inertial> "
                f"({', '.join(massless_fixed)}): their mass is not from the source",
                "give them an inertial, or merge fixed joints at conversion")


def _roles(u: urdf.Urdf, pkg: Package, rep: Report) -> dict[str, list[str]]:
    spec_roles = pkg.data.get("joints") or {}
    moving = [j.name for j in u.moving_joints()]
    roles: dict[str, list[str]] = {}
    for role in ROLES:
        rx = spec_roles.get(role)
        if rx is None:
            if role != "wheel":
                rep.add(BLOCKER, "role_unmapped", f"contract role '{role}' has no regex in `joints:`")
            continue
        hits = [n for n in moving if re.fullmatch(rx, n)]
        legs = sorted({n[:2] for n in hits if n[:2] in LEGS})
        if len(hits) != 4 or legs != sorted(LEGS):
            rep.add(BLOCKER, "role_match", f"role '{role}' regex {rx!r} matches {hits or 'nothing'}: "
                    "need one moving joint per leg FL/FR/RL/RR")
        roles[role] = hits
    for extra in sorted(set(spec_roles) - set(ROLES)):
        rep.add(BLOCKER, "role_unknown", f"`joints:` has unknown role '{extra}' (contract roles: {', '.join(ROLES)})")
    seen: dict[str, str] = {}
    for role, hits in roles.items():
        for n in hits:
            if n in seen:
                rep.add(BLOCKER, "role_overlap", f"joint {n} matches both '{seen[n]}' and '{role}'")
            seen[n] = role
    for n in moving:
        if n not in seen:
            rep.add(BLOCKER, "joint_no_actuator", f"moving joint {n} belongs to no contract role, so it has no actuator")
    for j in u.moving_joints():
        if j.type in ("revolute", "prismatic") and (j.lower is None or j.upper is None):
            rep.add(BLOCKER, "no_limits", f"joint {j.name} ({j.type}) has no position limits")
        elif j.lower is not None and j.upper is not None and j.lower >= j.upper:
            rep.add(BLOCKER, "bad_limits", f"joint {j.name}: lower {j.lower:g} >= upper {j.upper:g}")
        if not any(j.axis):
            rep.add(BLOCKER, "zero_axis", f"joint {j.name} has a zero axis")
    return roles


def _actuators(u: urdf.Urdf, pkg: Package, rep: Report, roles: dict[str, list[str]]) -> None:
    acts = pkg.data.get("actuators") or {}
    cat = motors.load_catalog()
    tags = motors.field_tags()
    v_bus = (pkg.data.get("power") or {}).get("v_bus_nominal")
    for role in roles:
        cfg = acts.get(role)
        if not cfg:
            rep.add(BLOCKER, "actuator_unassigned", f"role '{role}' has no actuator in `actuators:`")
            continue
        try:
            settings = actuation.resolve(cfg, cat, v_bus=v_bus)
        except ValueError as exc:
            rep.add(BLOCKER, "actuator_unknown", f"{role}: {exc}")
            continue
        _actuator_findings(role, settings, cfg, rep, tags)

    overrides = pkg.data.get("collision") or {}
    if "wheel" in roles and "wheel" not in overrides:
        meshy = [n for n in roles["wheel"] if any(g.kind == "mesh" for g in u.links[u.joints[n].child].collisions)]
        if meshy:
            rep.add(TRAINING, "wheel_convex_hull", f"{len(meshy)} wheel(s) collide as a mesh, which the converter turns "
                    "into a convex hull: a polygon, not a circle", "collision override wheel: {shape: cylinder, ...} (P1.3)")
    imu = pkg.data.get("imu_link")
    if not imu or imu not in u.links:
        rep.add(TRAINING, "no_imu_frame", f"imu_link {imu!r} is not a link in the URDF: the IMU would be the base state",
                "name the IMU link (or add one at the real IMU position)")


def _init_state(u: urdf.Urdf, pkg: Package, rep: Report) -> None:
    init = pkg.data.get("init_state") or {}
    pos = init.get("pos")
    if not pos or len(pos) != 3:
        rep.add(BLOCKER, "no_start_pose", "init_state.pos [x, y, z] is missing: the robot would spawn inside the ground")
    jp = init.get("joint_pos") or {}
    moving = {j.name: j for j in u.moving_joints()}
    covered = set()
    for rx, val in jp.items():
        hits = [n for n in moving if re.fullmatch(rx, n)]
        if not hits:
            rep.add(BLOCKER, "init_regex", f"init_state.joint_pos {rx!r} matches no joint (Isaac Lab refuses it)")
        for n in hits:
            covered.add(n)
            j = moving[n]
            if j.lower is not None and j.upper is not None and not (j.lower <= float(val) <= j.upper):
                rep.add(BLOCKER, "init_out_of_range", f"{n}: start angle {float(val):g} outside [{j.lower:g}, {j.upper:g}]")
    if missing := sorted(set(moving) - covered):
        rep.add(TRAINING, "init_default_zero", f"{len(missing)} joint(s) start at 0 rad by default: {', '.join(missing)}")
