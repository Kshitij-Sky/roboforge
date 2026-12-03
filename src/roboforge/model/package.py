"""Robot packages: ``robots/<name>/robot.yaml`` (the sidecar) plus where the model comes from.

Two kinds (master D-014):
  * parametric: the sidecar itself holds geometry and masses (v1 at M0). ``rf build`` (P1.3)
    writes ``build/<name>.urdf`` for Isaac Lab and ``build/model.xml`` for MuJoCo tools.
  * urdf: ``source.urdf`` points at a URDF + meshes that we never edit (a SolidWorks export in
    ``robots/<name>/source/``, or a vendor model inside robot_lab, referenced, not copied).
    The sidecar adds what a URDF cannot hold: contract roles, actuators, start pose, collision
    overrides, latency, sensors.

Sidecar keys for a urdf package (blank = not known yet; ``rf check`` reports it):
  meta: {name, source_kind: vendor|solidworks}
  source: {urdf: <path relative to the package> | robot_lab:<path under robot_lab's assets/data>}
  joints: {hip|thigh|calf|wheel: <regex over URDF joint names>}     contract roles
  actuators: {<role>: {motor: ..., transmission, model, gains} | {preset: ...}}
  init_state: {pos: [x, y, z], joint_pos: {<regex>: rad}}
  soft_joint_pos_limit_factor, imu_link, collision, latency_ms, sensors
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from roboforge.model.spec import REPO_ROOT, ROBOTS_DIR

ROBOT_LAB_DATA = REPO_ROOT / "third_party" / "robot_lab" / "source" / "robot_lab" / "robot_lab" / "assets" / "data"
ROLES = ("hip", "thigh", "calf", "wheel")
SOURCE_KINDS = ("vendor", "solidworks", "parametric")


@dataclass
class Package:
    name: str
    dir: Path
    sidecar: Path
    kind: str            # parametric | urdf
    data: dict

    @property
    def source_kind(self) -> str:
        return "parametric" if self.kind == "parametric" else (self.data.get("meta") or {}).get("source_kind") or "?"

    @property
    def urdf_path(self) -> Path | None:
        """The URDF Isaac Lab would convert: the source (urdf kind) or build/<name>.urdf (parametric)."""
        if self.kind == "parametric":
            return self.dir / "build" / f"{self.name}.urdf"
        return resolve_source((self.data.get("source") or {}).get("urdf"), self.dir)


def resolve_source(ref: str | None, package_dir: Path) -> Path | None:
    if not ref:
        return None
    if ref.startswith("robot_lab:"):
        return ROBOT_LAB_DATA / ref[len("robot_lab:"):]
    p = Path(ref)
    return p if p.is_absolute() else package_dir / p


def list_packages() -> list[str]:
    return sorted(p.parent.name for p in ROBOTS_DIR.glob("*/robot.yaml"))


def load_package(name_or_dir: str | Path) -> Package:
    p = Path(name_or_dir)
    d = p if (p / "robot.yaml").exists() else ROBOTS_DIR / str(name_or_dir)
    sidecar = d / "robot.yaml"
    if not sidecar.exists():
        raise LookupError(f"no robot package '{name_or_dir}' (have: {', '.join(list_packages())})")
    data = yaml.safe_load(sidecar.read_text(encoding="utf-8")) or {}
    kind = "urdf" if "source" in data else "parametric"
    name = (data.get("meta") or {}).get("name") or d.name
    return Package(name=name, dir=d.resolve(), sidecar=sidecar.resolve(), kind=kind, data=data)
