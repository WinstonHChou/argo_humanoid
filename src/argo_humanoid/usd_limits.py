"""Parse USD revolute joint limits and map them to Argo Hiwonder servo degrees.

Argo's USD model (``assets/usd/robot.usda``) uses anatomical FLU coordinates
(``+X`` forward, ``+Y`` left, ``+Z`` up) with straight standing at ``0 deg``
for every joint, corresponding to ``120.0 deg`` in raw Hiwonder servo units.

Direct-drive joints (hips and knees) map 1:1 between USD joint angles and
Hiwonder servo degrees around ``home_deg = 120.0``:
- ``right_hip_roll`` (ID 14, USD ``+X``): ``+1`` (abduction ``-X`` decreases deg)
- ``left_hip_roll``  (ID 24, USD ``+X``): ``+1`` (abduction ``+X`` increases deg)
- ``right_knee_pitch`` (ID 13, USD ``+Y``): ``-1`` (flexion ``+Y`` decreases deg: 120 -> 55)
- ``left_knee_pitch``  (ID 23, USD ``+Y``): ``-1`` (flexion ``+Y`` decreases deg: 120 -> 55)
- ``right_hip_pitch`` (ID 15, USD ``+Y``): ``-1`` (forward flexion ``-Y`` increases deg: 120 -> 180)
- ``left_hip_pitch``  (ID 25, USD ``+Y``): ``+1`` (forward flexion ``-Y`` decreases deg: 120 -> 60)

The four ankle servos (IDs ``11, 12, 21, 22``) drive a coupled parallel 2-DOF
linkage where both motors contribute to pitch and roll simultaneously, so their
motor angle limits do not map 1:1 to serial ``ankle_pitch`` / ``ankle_roll``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .config import JointSpec, default_config_path

# Sign relating USD revolute joint angle (deg, FLU right-hand rule) to raw
# Hiwonder servo angle delta from home_deg (120.0 deg):
#   servo_deg = home_deg + DIRECT_DRIVE_USD_SIGN[urdf_joint] * usd_deg
DIRECT_DRIVE_USD_SIGN: dict[str, int] = {
    "right_knee_pitch": -1,
    "left_knee_pitch": -1,
    "right_hip_roll": 1,
    "left_hip_roll": 1,
    "right_hip_pitch": -1,
    "left_hip_pitch": 1,
}

# Parallel 2-DOF ankle actuators (coupled pitch + roll linkage).
COUPLED_ANKLE_JOINTS: frozenset[str] = frozenset(
    {
        "right_ankle_low",
        "right_ankle_high",
        "left_ankle_low",
        "left_ankle_high",
    }
)

_JOINT_BLOCK_RE = re.compile(
    r'def\s+PhysicsRevoluteJoint\s+"([^"]+)"\s*(?:\([^)]*\))?\s*\{(.*?)\n\s*\}',
    re.DOTALL,
)
_AXIS_RE = re.compile(r'physics:axis\s*=\s*"([XYZ])"')
_LOWER_RE = re.compile(r"physics:lowerLimit\s*=\s*([-+]?\d+(?:\.\d+)?)")
_UPPER_RE = re.compile(r"physics:upperLimit\s*=\s*([-+]?\d+(?:\.\d+)?)")


@dataclass(frozen=True)
class UsdJointLimit:
    """Revolute joint limit parsed from a ``.usda`` asset."""

    name: str
    axis: str
    lower_deg: float
    upper_deg: float


@dataclass(frozen=True)
class ServoUsdLimitPlan:
    """Computed hardware limit plan for one Argo servo relative to ``robot.usda``."""

    servo_id: int
    joint_name: str
    urdf_joint: str
    coupled: bool
    usd_limit: UsdJointLimit | None
    usd_sign: int | None
    usd_servo_deg: tuple[float, float] | None
    current_hw_deg: tuple[float, float] | None
    target_deg: tuple[float, float]
    clamped_by_hw: bool
    widens_hw: bool
    note: str


def resolve_usd_path(usd_asset: str | Path) -> Path:
    """Resolve ``usd_asset`` relative to CWD or the repository root."""
    p = Path(usd_asset)
    if p.is_absolute() or p.exists():
        return p
    repo_root = default_config_path().parent.parent
    candidate = repo_root / p
    if candidate.exists():
        return candidate
    return p


def load_usd_joint_limits(usd_path: str | Path) -> dict[str, UsdJointLimit]:
    """Parse all ``PhysicsRevoluteJoint`` limits from an ASCII ``.usda`` file."""
    path = resolve_usd_path(usd_path)
    text = path.read_text(encoding="utf-8")
    limits: dict[str, UsdJointLimit] = {}
    for match in _JOINT_BLOCK_RE.finditer(text):
        name = match.group(1)
        body = match.group(2)
        axis_m = _AXIS_RE.search(body)
        lo_m = _LOWER_RE.search(body)
        hi_m = _UPPER_RE.search(body)
        if lo_m is None or hi_m is None:
            continue
        limits[name] = UsdJointLimit(
            name=name,
            axis=axis_m.group(1) if axis_m else "?",
            lower_deg=float(lo_m.group(1)),
            upper_deg=float(hi_m.group(1)),
        )
    if not limits:
        raise ValueError(f"No PhysicsRevoluteJoint limits found in {path}")
    return limits


def usd_limits_to_servo_deg(
    joint: JointSpec,
    usd_limit: UsdJointLimit,
    *,
    home_deg: float | None = None,
) -> tuple[float, float] | None:
    """Map a USD revolute limit to raw servo degrees around ``home_deg`` (default 120.0).

    Returns ``None`` for coupled parallel ankle actuators that do not map 1:1 to
    serial USD ankle axes.
    """
    if joint.name in COUPLED_ANKLE_JOINTS or joint.urdf_joint not in DIRECT_DRIVE_USD_SIGN:
        return None
    center = joint.home_deg if home_deg is None else float(home_deg)
    sign = DIRECT_DRIVE_USD_SIGN[joint.urdf_joint]
    a = center + sign * usd_limit.lower_deg
    b = center + sign * usd_limit.upper_deg
    lo = max(0.0, min(240.0, min(a, b)))
    hi = max(0.0, min(240.0, max(a, b)))
    return (round(lo, 1), round(hi, 1))


def plan_usd_servo_limits(
    joints: Sequence[JointSpec],
    usd_path: str | Path,
    *,
    current_hw_limits: Mapping[int, tuple[float, float]] | None = None,
    exact_usd: bool = False,
) -> list[ServoUsdLimitPlan]:
    """Compute per-servo hardware angle limits matched to ``robot.usda`` around ``120.0 deg``.

    By default (``exact_usd=False``), direct-drive USD limits are intersected
    with each servo's current hardware EEPROM limits (or config limits if offline)
    so mechanical hard stops (such as hip-pitch rear stops) are never widened.
    Pass ``exact_usd=True`` to use exact USD bounds even where wider than current
    hardware limits. Coupled parallel ankle servos keep their current mechanical
    limits because both ankle motors jointly drive pitch and roll.
    """
    usd_limits = load_usd_joint_limits(usd_path)
    plans: list[ServoUsdLimitPlan] = []

    for j in joints:
        usd_lim = usd_limits.get(j.urdf_joint)
        hw = current_hw_limits.get(j.servo_id) if current_hw_limits is not None else None
        hw_valid = (
            hw is not None
            and math.isfinite(hw[0])
            and math.isfinite(hw[1])
            and 0.0 <= hw[0] <= hw[1] <= 240.0
        )
        ref_hw = (round(hw[0], 1), round(hw[1], 1)) if hw_valid and hw is not None else None
        fallback = ref_hw if ref_hw is not None else (j.min_deg, j.max_deg)

        if j.name in COUPLED_ANKLE_JOINTS or j.urdf_joint not in DIRECT_DRIVE_USD_SIGN:
            plans.append(
                ServoUsdLimitPlan(
                    servo_id=j.servo_id,
                    joint_name=j.name,
                    urdf_joint=j.urdf_joint,
                    coupled=True,
                    usd_limit=usd_lim,
                    usd_sign=None,
                    usd_servo_deg=None,
                    current_hw_deg=ref_hw,
                    target_deg=fallback,
                    clamped_by_hw=False,
                    widens_hw=False,
                    note="parallel 2-DOF ankle linkage (keeping mechanical limits)",
                )
            )
            continue

        if usd_lim is None:
            plans.append(
                ServoUsdLimitPlan(
                    servo_id=j.servo_id,
                    joint_name=j.name,
                    urdf_joint=j.urdf_joint,
                    coupled=False,
                    usd_limit=None,
                    usd_sign=DIRECT_DRIVE_USD_SIGN[j.urdf_joint],
                    usd_servo_deg=None,
                    current_hw_deg=ref_hw,
                    target_deg=fallback,
                    clamped_by_hw=False,
                    widens_hw=False,
                    note=f"USD joint {j.urdf_joint!r} not found (keeping current)",
                )
            )
            continue

        usd_servo = usd_limits_to_servo_deg(j, usd_lim)
        assert usd_servo is not None
        u_lo, u_hi = usd_servo
        clamped_by_hw = False
        widens_hw = False

        if exact_usd or ref_hw is None:
            t_lo, t_hi = u_lo, u_hi
            if ref_hw is not None and (t_lo < ref_hw[0] - 0.15 or t_hi > ref_hw[1] + 0.15):
                widens_hw = True
                note = "EXACT USD (WARNING: wider than current HW stops!)"
            else:
                note = "exact USD @ 120°"
        else:
            h_lo, h_hi = ref_hw
            t_lo = round(max(u_lo, h_lo), 1)
            t_hi = round(min(u_hi, h_hi), 1)
            if t_lo > t_hi:
                # Disjoint ranges should never happen when home is valid; keep HW safe.
                t_lo, t_hi = h_lo, h_hi
                clamped_by_hw = True
                note = "disjoint from HW stops (keeping HW limits)"
            else:
                clamped_lo = h_lo > u_lo + 0.15
                clamped_hi = h_hi < u_hi - 0.15
                clamped_by_hw = clamped_lo or clamped_hi
                if clamped_by_hw:
                    note = "USD ∩ HW (clamped to mechanical stop)"
                else:
                    note = "exact USD @ 120° (inside HW stops)"

        plans.append(
            ServoUsdLimitPlan(
                servo_id=j.servo_id,
                joint_name=j.name,
                urdf_joint=j.urdf_joint,
                coupled=False,
                usd_limit=usd_lim,
                usd_sign=DIRECT_DRIVE_USD_SIGN[j.urdf_joint],
                usd_servo_deg=usd_servo,
                current_hw_deg=ref_hw,
                target_deg=(t_lo, t_hi),
                clamped_by_hw=clamped_by_hw,
                widens_hw=widens_hw,
                note=note,
            )
        )

    return plans
