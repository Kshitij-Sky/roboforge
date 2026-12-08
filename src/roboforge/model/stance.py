"""Stair stance (Sky 2026-12-08): the front legs pitched forward, so the front wheels meet a riser, or anything
else ahead, before the body does. The default (holding) pose of the v1 stairs task. No Isaac Lab import.

Rule: B2-W's front-reach stance (Sky 2026-12-04, tasks/locomotion/stairs.REACH_POSE): each front wheel centre
sits under the body's front-most point, so the wheel's leading edge is one wheel radius ahead of everything
rigid with the base. The hip height and the body pitch stay the stand pose's: the front legs reach forward by
IK at the same hip height, and the rear legs keep the stand pose.

Body front-most point: the largest x, in the base frame, of the collision geometry of the base and of every
link on an abduction joint (axis x: turning about it moves nothing along x). Primitive shapes only (box,
cylinder, sphere); a mesh is refused, not guessed. The thigh-pitch motor housing rides on the thigh link and is not
counted: on v1 it is a 0.052 m radius cylinder centred 5 mm below the pitch axis, so at the stair stance its front
is 0.005 m behind the abduction housing's (tests/test_stairs_v1.py).

Every number derived here inherits the spec's provenance; the geometry is computed `[WB]`.
"""

from __future__ import annotations

import math

from roboforge.model import kinematics as K
from roboforge.model import urdf as U

AXIS_TOL = 0.999  # |axis . x| above this: an abduction joint


def rotation(rpy) -> list[list[float]]:
    """URDF fixed-axis roll, pitch, yaw: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = (float(v) for v in rpy)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def geometry_max_x(g: U.Geometry) -> float:
    """Largest x of one collision shape in its link frame."""
    row = rotation(g.rpy)[0]
    cx = float(g.xyz[0])
    if g.kind == "box":
        half = [float(v) / 2 for v in str(g.params["size"]).split()]
        return cx + sum(abs(row[j]) * half[j] for j in range(3))
    if g.kind == "cylinder":
        r, half_len, ax = float(g.params["radius"]), float(g.params["length"]) / 2, abs(row[2])
        return cx + ax * half_len + r * math.sqrt(max(0.0, 1.0 - ax * ax))
    if g.kind == "sphere":
        return cx + float(g.params["radius"])
    raise ValueError(f"front extent: {g.kind} collision shapes are not handled (primitive shapes only)")


def front_extent(u: U.Urdf, base: str) -> float:
    """Body front-most x in the base frame: the base's collisions and those of links on abduction joints."""
    xs = [geometry_max_x(g) for g in u.links[base].collisions]
    for j in u.joints.values():
        if j.parent != base or not j.moving or abs(j.axis[0]) < AXIS_TOL:
            continue
        if any(abs(v) > 1e-9 for v in j.rpy):
            raise ValueError(f"joint {j.name} has a rotated origin {j.rpy}; front_extent does not apply rotations")
        xs += [float(j.origin[0]) + geometry_max_x(g) for g in u.links[j.child].collisions]
    if not xs:
        raise ValueError(f"{base}: no collision geometry on the base or its abduction links")
    return max(xs)


def leg_angles(l1: float, l2: float, d: float, x_off: float) -> tuple[float, float]:
    """(thigh, calf) joint angles, contract convention (axis +y, 0 = leg straight down), that put the wheel
    centre x_off ahead of the hip-pitch axis and d below it."""
    p = K.leg_pose(l1, l2, d, x_off / d)
    return -p.q1, p.q1 - p.angS  # the stand pose's mapping (parametric_quad.stand_pose)


def wheel_xz(l1: float, l2: float, thigh: float, calf: float) -> tuple[float, float]:
    """Wheel centre relative to the hip-pitch axis (x forward, z up) for contract-convention angles."""
    a = thigh + calf
    return -l1 * math.sin(thigh) - l2 * math.sin(a), -l1 * math.cos(thigh) - l2 * math.cos(a)


def stair_stance(name_or_pkg) -> dict:
    """The stair stance of a parametric package (v1): joint_pos for the task's init_state and the geometry.

    joint_pos     init_state regexes: front legs pitched, rear legs and abduction at the stand pose
    front_m       body front-most x in the base frame
    x_off_m       front wheel centre ahead of its hip-pitch axis
    lead_stand_m  front wheel leading edge ahead of the body front in the stand pose (can be < a radius)
    lead_m        the same in the stair stance (one wheel radius by the rule)
    thigh_pitch_deg  front thigh pitched forward from the stand pose
    hip_height_m  hip-pitch axis above the wheel centres (the stand pose's, unchanged)
    """
    from roboforge.model import parametric_quad, spec
    from roboforge.model.build import built_urdf, robot_names
    from roboforge.model.package import Package, load_package

    pkg = name_or_pkg if isinstance(name_or_pkg, Package) else load_package(name_or_pkg)
    if pkg.kind != "parametric":
        raise ValueError(f"{pkg.name}: the stair stance is computed for parametric packages (v1) only")
    s = spec.load(pkg.sidecar)
    g, r = s.geometry, float(s.wheel["radius"])
    pose = parametric_quad.stand_pose(s)
    front = front_extent(U.load(built_urdf(pkg)), robot_names(pkg).base_link)
    x_off = front - g.hip_x
    thigh, calf = leg_angles(g.l1, g.l2, pose["d"], x_off)
    return {
        "joint_pos": {".*_hip_joint": 0.0,
                      "F[LR]_thigh_joint": thigh, "F[LR]_calf_joint": calf,
                      "R[LR]_thigh_joint": float(pose["thigh"]), "R[LR]_calf_joint": float(pose["calf"]),
                      ".*_wheel_joint": 0.0},
        "front_m": front,
        "x_off_m": x_off,
        "lead_stand_m": g.hip_x + r - front,
        "lead_m": g.hip_x + x_off + r - front,
        "thigh_pitch_deg": math.degrees(float(pose["thigh"]) - thigh),
        "hip_height_m": float(pose["d"]),
    }
