"""Minimal URDF reader for checks: links, inertials, geometry and joints. Standard library only.

Not a simulator importer: it reads what ``rf check`` needs to decide whether Isaac Lab's
URDF -> USD converter can work with a file and what the simulator will actually get
(mesh collisions become convex hulls; links without <inertial> get no mass from the source).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

MOVING_TYPES = ("revolute", "continuous", "prismatic")


@dataclass(frozen=True)
class Inertial:
    mass: float
    com: tuple[float, float, float]
    inertia: tuple[float, float, float, float, float, float]  # ixx ixy ixz iyy iyz izz


@dataclass(frozen=True)
class Geometry:
    kind: str                      # mesh | box | cylinder | sphere | capsule | ?
    mesh: str | None = None        # filename as written in the URDF
    path: Path | None = None       # resolved mesh path (None if unresolvable)
    params: dict = field(default_factory=dict)
    xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)  # origin in the link frame
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class Link:
    name: str
    inertial: Inertial | None = None
    visuals: list[Geometry] = field(default_factory=list)
    collisions: list[Geometry] = field(default_factory=list)


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    lower: float | None = None
    upper: float | None = None
    effort: float | None = None
    velocity: float | None = None
    damping: float | None = None
    friction: float | None = None
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)  # xyz in the parent link frame
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def moving(self) -> bool:
        return self.type in MOVING_TYPES


@dataclass
class Urdf:
    path: Path
    name: str
    links: dict[str, Link]
    joints: dict[str, Joint]
    duplicates: list[str] = field(default_factory=list)  # repeated link/joint names

    @property
    def roots(self) -> list[str]:
        children = {j.child for j in self.joints.values()}
        return [n for n in self.links if n not in children]

    def moving_joints(self) -> list[Joint]:
        return [j for j in self.joints.values() if j.moving]

    def parent_joint(self, link: str) -> Joint | None:
        return next((j for j in self.joints.values() if j.child == link), None)


def _floats(s: str | None, n: int, default: float = 0.0) -> tuple[float, ...]:
    if not s:
        return (default,) * n
    v = [float(x) for x in s.split()]
    return tuple(v + [default] * (n - len(v)))[:n]


def _opt(el: ET.Element | None, attr: str) -> float | None:
    if el is None or el.get(attr) is None:
        return None
    return float(el.get(attr))


def resolve_mesh(filename: str, urdf_path: Path) -> Path | None:
    """package://pkg/rel -> <dir named pkg above the URDF>/rel; file:// and relative paths too."""
    if filename.startswith("package://"):
        pkg, _, rel = filename[len("package://"):].partition("/")
        for d in [urdf_path.parent, *urdf_path.parents]:
            if d.name == pkg:
                return d / rel
            if (d / pkg).is_dir():
                return d / pkg / rel
        return None
    if filename.startswith("file://"):
        return Path(filename[len("file://"):])
    p = Path(filename)
    return p if p.is_absolute() else urdf_path.parent / p


def _geometry(el: ET.Element, urdf_path: Path) -> Geometry:
    g = el.find("geometry")
    if g is None or len(g) == 0:
        return Geometry(kind="?")
    shape = g[0]
    o = el.find("origin")
    pose = {"xyz": _floats(o.get("xyz") if o is not None else None, 3),
            "rpy": _floats(o.get("rpy") if o is not None else None, 3)}
    if shape.tag == "mesh":
        fn = shape.get("filename", "")
        return Geometry(kind="mesh", mesh=fn, path=resolve_mesh(fn, urdf_path),
                        params={"scale": _floats(shape.get("scale"), 3, 1.0)}, **pose)
    return Geometry(kind=shape.tag, params={k: v for k, v in shape.attrib.items()}, **pose)


def load(path: str | Path) -> Urdf:
    path = Path(path)
    root = ET.parse(path).getroot()
    links: dict[str, Link] = {}
    joints: dict[str, Joint] = {}
    dup: list[str] = []
    for el in root.findall("link"):
        name = el.get("name", "")
        if name in links:
            dup.append(f"link {name}")
        inertial = None
        ie = el.find("inertial")
        if ie is not None:
            m = ie.find("mass")
            i = ie.find("inertia")
            o = ie.find("origin")
            inertial = Inertial(
                mass=float(m.get("value")) if m is not None and m.get("value") is not None else 0.0,
                com=_floats(o.get("xyz") if o is not None else None, 3),
                inertia=tuple(float(i.get(k, 0.0)) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"))
                if i is not None else (0.0,) * 6,
            )
        links[name] = Link(
            name=name, inertial=inertial,
            visuals=[_geometry(v, path) for v in el.findall("visual")],
            collisions=[_geometry(c, path) for c in el.findall("collision")],
        )
    for el in root.findall("joint"):
        name = el.get("name", "")
        if name in joints:
            dup.append(f"joint {name}")
        lim, dyn = el.find("limit"), el.find("dynamics")
        p, c, a, o = el.find("parent"), el.find("child"), el.find("axis"), el.find("origin")
        joints[name] = Joint(
            name=name, type=el.get("type", ""),
            parent=p.get("link", "") if p is not None else "", child=c.get("link", "") if c is not None else "",
            axis=_floats(a.get("xyz") if a is not None else "1 0 0", 3),
            lower=_opt(lim, "lower"), upper=_opt(lim, "upper"), effort=_opt(lim, "effort"),
            velocity=_opt(lim, "velocity"), damping=_opt(dyn, "damping"), friction=_opt(dyn, "friction"),
            origin=_floats(o.get("xyz") if o is not None else None, 3),
            rpy=_floats(o.get("rpy") if o is not None else None, 3),
        )
    return Urdf(path=path, name=root.get("name", path.stem), links=links, joints=joints, duplicates=dup)


def inertia_problem(i: Inertial) -> str | None:
    """None if the inertia is physical: mass > 0, tensor positive definite, triangle inequality."""
    if i.mass <= 0:
        return f"mass {i.mass:g} <= 0"
    ixx, ixy, ixz, iyy, iyz, izz = i.inertia
    import numpy as np

    eig = np.linalg.eigvalsh(np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]))
    if eig.min() <= 0:
        return f"inertia not positive definite (principal moments {', '.join(f'{e:.3g}' for e in eig)})"
    a, b, c = sorted(eig)
    if a + b < c * (1 - 1e-6):
        return f"principal moments {a:.3g}, {b:.3g}, {c:.3g} violate the triangle inequality (no real body has them)"
    return None
