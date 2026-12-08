"""Robot profile (pipeline plan S1, robots/TRACKER.md): the numbers a task needs to fit itself to a robot.

Read from the built URDF and the sidecar; ``rf build`` writes it to ``build/profile.json``. No Isaac Lab import.

  names       base link, joints per contract role and wheel links, in robot_lab's leg order
  legs        per leg: hip position in the base frame, abduction offset, thigh and calf lengths, and the wheel
              centre with every leg joint at 0 rad (legs straight down)
  body        wheelbase (front - rear hip x), track (wheel centre y, left - right), total mass
  wheel       radius and width: a cylinder collision if there is one, else the wheel mesh's bounds
  actuators   per role: peak and continuous joint torque, velocity limit (the motor catalog or preset)
  stand       the start pose the task spawns in (base height and joint angles)

Geometry adds the joint origins along each leg chain without applying their rpy; ``robot_profile`` refuses a leg
chain that has any. Lengths are distances between joint origins (``thigh`` = hip-pitch axis to knee, ``calf`` =
knee to wheel axle). Every number inherits the provenance of the description it is read from: `[URDF]` for a
vendor URDF, the spec's tags (mostly `[EST]` / `[WB]`) for the parametric v1.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from roboforge.model import urdf as U
from roboforge.model.build import LEG_ORDER, built_urdf, robot_names
from roboforge.model.package import Package, load_package

LEG_ROLES = ("hip", "thigh", "calf", "wheel")


def _norm(v) -> float:
    return math.sqrt(sum(float(x) ** 2 for x in v))


def _add(*vs) -> tuple[float, float, float]:
    return tuple(round(sum(float(v[i]) for v in vs), 6) for i in range(3))


def _to_base(u: U.Urdf, link: str, base: str) -> tuple[float, float, float]:
    """Origin of `link` in the base frame, summing joint origins up the tree (no rpy on the way, checked)."""
    xyz = (0.0, 0.0, 0.0)
    while link != base:
        j = u.parent_joint(link)
        if j is None:
            raise ValueError(f"{link} is not below {base}")
        if any(abs(r) > 1e-9 for r in j.rpy):
            raise ValueError(f"joint {j.name} has a rotated origin {j.rpy}; the profile does not apply rotations")
        xyz = _add(xyz, j.origin)
        link = j.parent
    return xyz


def wheel_size(u: U.Urdf, link: str, axis) -> dict:
    """Radius and width of a wheel link: its largest cylinder collision, else its collision (or visual) mesh."""
    lk = u.links[link]
    cyl = [g for g in lk.collisions if g.kind == "cylinder"]
    if cyl:
        g = max(cyl, key=lambda g: float(g.params.get("radius", 0)))
        return {"radius_m": float(g.params["radius"]), "width_m": float(g.params["length"]),
                "from": "cylinder collision"}
    for g in lk.collisions + lk.visuals:
        if g.kind != "mesh" or g.path is None or not g.path.exists():
            continue
        try:
            import trimesh

            ext = trimesh.load(str(g.path), force="mesh").extents * g.params.get("scale", (1.0, 1.0, 1.0))
        except Exception:  # noqa: BLE001 - a mesh trimesh cannot read leaves the size unknown, never guessed
            continue
        a = max(range(3), key=lambda i: abs(axis[i]))
        others = [float(ext[i]) for i in range(3) if i != a]
        return {"radius_m": round(sum(others) / 4, 4), "width_m": round(float(ext[a]), 4),
                "from": f"mesh bounds ({g.path.name})"}
    return {"radius_m": None, "width_m": None, "from": "not found"}


def robot_profile(name_or_pkg) -> dict:
    pkg = name_or_pkg if isinstance(name_or_pkg, Package) else load_package(name_or_pkg)
    from roboforge.inspection import peak_torque
    from roboforge.robot_cfg import actuator_settings, init_state

    u = U.load(built_urdf(pkg))
    n = robot_names(pkg)
    legs = {}
    for i, leg in enumerate(LEG_ORDER):
        hip, thigh, calf, wheel = (u.joints[n.joints[r][i]] for r in LEG_ROLES)
        for j in (thigh, calf, wheel):
            if any(abs(r) > 1e-9 for r in j.rpy):
                raise ValueError(f"joint {j.name} has a rotated origin {j.rpy}; the profile does not apply rotations")
        hip_xyz = _to_base(u, hip.child, n.base_link)
        legs[leg] = {
            "hip_xyz_m": hip_xyz,
            "abduction_offset_m": round(abs(float(thigh.origin[1])), 6),
            "thigh_m": round(_norm(calf.origin), 6),
            "calf_m": round(_norm(wheel.origin), 6),
            "wheel_xyz_zero_m": _add(hip_xyz, thigh.origin, calf.origin, wheel.origin),
        }
    front = [legs[lg]["hip_xyz_m"][0] for lg in ("FR", "FL")]
    rear = [legs[lg]["hip_xyz_m"][0] for lg in ("RR", "RL")]
    left = [legs[lg]["wheel_xyz_zero_m"][1] for lg in ("FL", "RL")]
    right = [legs[lg]["wheel_xyz_zero_m"][1] for lg in ("FR", "RR")]
    mass = sum(lk.inertial.mass for lk in u.links.values() if lk.inertial is not None)
    pos, joint_pos = init_state(pkg)
    acts = {}
    for role, st in actuator_settings(pkg).items():
        vel = st.params.get("actuator_velocity_limit", st.params.get("joint_velocity_limit"))
        acts[role] = {"peak_nm": peak_torque(st), "cont_nm": st.tau_cont, "velocity_limit_rad_s": vel,
                      "source": st.source}
    fl = legs["FL"]
    return {
        "robot": pkg.name,
        "kind": pkg.kind,
        "fidelity": (pkg.data.get("meta") or {}).get("fidelity", "vendor" if pkg.kind != "parametric" else None),
        "names": {"base_link": n.base_link, "joints": n.joints, "wheel_links": n.wheel_links},
        "mass_kg": round(mass, 4),
        "legs": legs,
        "thigh_m": fl["thigh_m"],
        "calf_m": fl["calf_m"],
        "reach_m": round(fl["thigh_m"] + fl["calf_m"], 6),
        "wheelbase_m": round(sum(front) / 2 - sum(rear) / 2, 6),
        "track_m": round(sum(left) / 2 - sum(right) / 2, 6),
        "wheel": wheel_size(u, n.wheel_links[0], u.joints[n.joints["wheel"][0]].axis),
        "actuators": acts,
        "stand": {"spawn_xyz_m": list(pos), "joint_pos_rad": joint_pos},
    }


def write_profile(pkg: Package) -> Path:
    out = pkg.dir / "build" / "profile.json"
    out.write_text(json.dumps(robot_profile(pkg), indent=2) + "\n", encoding="utf-8")
    return out


def load_profile(name_or_pkg) -> dict:
    pkg = name_or_pkg if isinstance(name_or_pkg, Package) else load_package(name_or_pkg)
    path = pkg.dir / "build" / "profile.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not built: run `uv run rf build {pkg.name}`")
    return json.loads(path.read_text(encoding="utf-8"))
