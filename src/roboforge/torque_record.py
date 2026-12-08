"""Per-motor torque record while a policy runs (rf play; Sky 2026-12-08: "read the required torque values for
each motor while it is running and have peak and average recorded while playing").

Per joint, from the simulator's applied torque (after the actuator model's torque-speed and effort limits):
  now      |torque| this step                       mean   mean |torque| since the last reset
  rms      root mean square: the thermal load, against the continuous rating
  peak     largest |torque| applied                 asked  largest |torque| the policy's PD target asked for
  clip %   share of steps where asked - applied > CLIP_NM: the motor could not give what was asked
  peak %   peak / the sim's limit                   rms %  rms / continuous rating
With several robots on screen, mean and rms average over robots too and peak is the largest of any robot.

Limits: the sim's own, read from the actuator cfg (the smallest finite effort cap; a DC motor's torque-speed
saturation is above its effort cap on v1). Continuous: the robot package's rating (robots/motors.yaml, tagged
there) when the task's robot is a built package, else CONT_FRACTION x limit `[EST]` (CLAUDE.md rule 2: no vendor
publishes continuous torque). Implicit actuators (robot_lab's B2-W wheels) report the PD estimate, not the
solver's force: read their rows as approximate.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import torch

CLIP_NM = 0.5  # [CFG] asked - applied above this: clipped (scripts/torque_probe.py)
CONT_FRACTION = 0.55  # [EST] continuous / peak for an air-cooled motor, low end of 55-60 % (CLAUDE.md rule 2)
SOLVER_OFF = 1.0e8  # effort caps at or above this are "no cap" (robot_cfg sets 1e9 on DC-motor joints)
LIMIT_FIELDS = ("actuator_effort_limit", "joint_effort_limit", "effort_limit", "effort_limit_sim", "saturation_effort")


def cfg_limit(acfg) -> float | None:
    """The torque cap the sim applies for one actuator cfg: the smallest finite of its effort fields."""
    vals = [float(v) for f in LIMIT_FIELDS if isinstance(v := getattr(acfg, f, None), (int, float)) and v < SOLVER_OFF]
    return min(vals) if vals else None


def joint_limits(actuator_cfgs: dict, joint_names: list[str]) -> list[float | None]:
    """Per joint, the cap of the actuator cfg whose joint_names_expr matches it (None if none does)."""
    out = []
    for j in joint_names:
        out.append(next((cfg_limit(a) for a in actuator_cfgs.values()
                         if any(re.fullmatch(e, j) for e in a.joint_names_expr)), None))
    return out


def package_of(asset_path) -> str | None:
    """The robot package a task's asset comes from (robots/<name>/build/...), or None (e.g. robot_lab's)."""
    from roboforge.model.spec import ROBOTS_DIR

    try:
        rel = Path(asset_path).resolve().relative_to(ROBOTS_DIR.resolve())
    except (ValueError, TypeError):
        return None
    return rel.parts[0] if len(rel.parts) > 2 and rel.parts[1] == "build" else None


def package_continuous(name: str, joint_names: list[str]) -> list[tuple[float | None, str]]:
    """Per joint, (continuous rating, source) from the package profile, by contract role."""
    from roboforge.model.profile import load_profile

    p = load_profile(name)
    role = {j: r for r, js in p["names"]["joints"].items() for j in js}
    out = []
    for j in joint_names:
        a = p["actuators"].get(role.get(j, ""), {})
        out.append((a.get("cont_nm"), a.get("source", "")))
    return out


class TorqueRecord:
    """Running per-joint torque statistics on the GPU; one CPU sync per rows() call."""

    def __init__(self, joint_names: list[str], limits: list[float | None],
                 cont: list[tuple[float | None, str]] | None = None, device="cpu"):
        self.names = list(joint_names)
        self.limits = limits
        cont = cont or [(None, "")] * len(self.names)
        self.cont = [(c, src) if c else (CONT_FRACTION * lim if lim else None, f"[EST] {CONT_FRACTION:.0%} of limit")
                     for (c, src), lim in zip(cont, limits)]
        self.device = device
        self.reset()

    def reset(self) -> None:
        z = torch.zeros(len(self.names), device=self.device)
        self.n, self.seconds = 0, 0.0
        self.now, self.sum_abs, self.sum_sq, self.peak, self.asked, self.clip = (z.clone() for _ in range(6))

    def update(self, applied: torch.Tensor, computed: torch.Tensor, dt: float) -> None:
        """applied, computed: (robots, joints) torques for one step."""
        a = applied.abs().float()
        self.now = a.mean(0)
        self.sum_abs += self.now
        self.sum_sq += (a * a).mean(0)
        self.peak = torch.maximum(self.peak, a.amax(0))
        self.asked = torch.maximum(self.asked, computed.abs().float().amax(0))
        self.clip += ((computed - applied).abs() > CLIP_NM).float().mean(0)
        self.n += 1
        self.seconds += dt

    def rows(self) -> list[dict]:
        n = max(self.n, 1)
        cols = torch.stack([self.now, self.sum_abs / n, (self.sum_sq / n).sqrt(), self.peak, self.asked,
                            100.0 * self.clip / n]).T.tolist()
        out = []
        for name, row, lim, (cont, src) in zip(self.names, cols, self.limits, self.cont):
            now, mean, rms, peak, asked, clip = row
            out.append({"joint": name, "now_nm": now, "mean_nm": mean, "rms_nm": rms, "peak_nm": peak,
                        "asked_peak_nm": asked, "clip_pct": clip, "limit_nm": lim, "cont_nm": cont, "cont_source": src,
                        "peak_pct_of_limit": 100.0 * peak / lim if lim else None,
                        "rms_pct_of_cont": 100.0 * rms / cont if cont else None})
        return out

    def lines(self, rows: list[dict] | None = None) -> list[str]:
        """A fixed-width table for the viewer panel and the console."""
        rows = self.rows() if rows is None else rows
        pct = lambda v: "  -" if v is None or math.isnan(v) else f"{v:3.0f}"  # noqa: E731
        lim = lambda v: "   -" if v is None else f"{v:4.0f}"  # noqa: E731
        out = [f"{self.seconds:.0f} s recorded   N*m (applied)   rms% = rms / continuous",
               "joint          now  mean   rms  peak asked | limit cont | pk% rms% clip%"]
        for r in rows:
            out.append(f"{r['joint'].removesuffix('_joint'):<13}{r['now_nm']:5.0f}{r['mean_nm']:6.0f}"
                       f"{r['rms_nm']:6.0f}{r['peak_nm']:6.0f}{min(r['asked_peak_nm'], 9999):6.0f} |"
                       f"{lim(r['limit_nm'])} {lim(r['cont_nm'])} | {pct(r['peak_pct_of_limit'])}"
                       f" {pct(r['rms_pct_of_cont'])} {r['clip_pct']:5.1f}")  # clips are rare: one decimal
        return out

    def to_dict(self, **meta) -> dict:
        return {**meta, "seconds": self.seconds, "steps": self.n, "clip_nm": CLIP_NM, "joints": self.rows(),
                "note": "applied torque after the actuator model; mean/rms over robots and time, peak over both; "
                        "continuous from the package rating or [EST] CONT_FRACTION x limit (torque_record.py)"}
