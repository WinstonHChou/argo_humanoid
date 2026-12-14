"""Bridge between physical IMU/servo readings and Isaac Lab (argo_humanoid_rl) observations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..imu.types import ImuSnapshot
from ..math_utils import QuatWxyz, Vec3, projected_gravity

# Canonical 10-DOF USD revolute joint order matching assets/usd/robot.usda.
USD_JOINT_ORDER: tuple[str, ...] = (
    "right_hip_pitch",
    "right_hip_roll",
    "right_knee_pitch",
    "right_ankle_pitch",
    "right_ankle_roll",
    "left_hip_pitch",
    "left_hip_roll",
    "left_knee_pitch",
    "left_ankle_pitch",
    "left_ankle_roll",
)


@dataclass(frozen=True)
class PhysicalObservation:
    """Canonical physical robot state matching Isaac Lab locomotion conventions.

    - ``base_quat_wxyz``: Torso orientation ``(w, x, y, z)`` in Z-up world frame.
    - ``base_ang_vel``: Body-frame angular velocity ``(wx, wy, wz)`` in rad/s.
    - ``projected_gravity``: Unit gravity vector in body frame ``(0, 0, -1)`` when upright.
    - ``base_lin_acc``: Calibrated body-frame acceleration in m/s^2.
    - ``joint_pos_rad``: USD joint positions relative to straight-standing home (radians).
    - ``joint_vel_rad_s``: Estimated USD joint velocities (rad/s).
    - ``joint_names``: Joint names corresponding 1:1 with ``joint_pos_rad`` and ``joint_vel_rad_s``.
    - ``raw_servo_deg``: Underlying 10 raw Hiwonder servo angles in config bus order (degrees).
    - ``servo_fresh``: Per-servo freshness flags in config bus order (``False`` on dropped read).
    - ``joint_fresh``: Per-joint freshness flags in ``joint_names`` order (for coupled ankles,
      both low and high servos must be fresh).
    - ``imu_age_ms``: Age of the IMU orientation sample relative to observation completion (ms).
    """

    timestamp_ns: int
    base_quat_wxyz: QuatWxyz
    base_ang_vel: Vec3
    projected_gravity: Vec3
    base_lin_acc: Vec3
    joint_pos_rad: tuple[float, ...] = ()
    joint_vel_rad_s: tuple[float, ...] = ()
    joint_names: tuple[str, ...] = ()
    raw_servo_deg: tuple[float, ...] = ()
    servo_fresh: tuple[bool, ...] = ()
    joint_fresh: tuple[bool, ...] = ()
    imu_age_ms: float | None = None

    @property
    def tilt_deg(self) -> float:
        """Body tilt angle from upright ``projected_gravity = (0, 0, -1)`` in degrees."""
        gz = max(-1.0, min(1.0, -float(self.projected_gravity[2])))
        return math.degrees(math.acos(gz))

    def joint_pos_dict(self) -> dict[str, float]:
        """Map each USD joint name to its current position in radians."""
        return dict(zip(self.joint_names, self.joint_pos_rad, strict=True))

    def joint_vel_dict(self) -> dict[str, float]:
        """Map each USD joint name to its current estimated velocity in rad/s."""
        return dict(zip(self.joint_names, self.joint_vel_rad_s, strict=True))

    def to_policy_vector(self, *, include_lin_acc: bool = False) -> tuple[float, ...]:
        """Flatten proprioception into a tuple suitable for an RL policy network.

        Default order (26-D for 10 joints):
        ``base_ang_vel (3) + projected_gravity (3) + joint_pos_rad (10) + joint_vel_rad_s (10)``.
        """
        parts: list[float] = [
            *self.base_ang_vel,
            *self.projected_gravity,
        ]
        if include_lin_acc:
            parts.extend(self.base_lin_acc)
        parts.extend(self.joint_pos_rad)
        parts.extend(self.joint_vel_rad_s)
        return tuple(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_ns": self.timestamp_ns,
            "imu_age_ms": self.imu_age_ms,
            "base_quat_wxyz": list(self.base_quat_wxyz),
            "base_ang_vel": list(self.base_ang_vel),
            "projected_gravity": list(self.projected_gravity),
            "base_lin_acc": list(self.base_lin_acc),
            "tilt_deg": self.tilt_deg,
            "joint_names": list(self.joint_names),
            "joint_pos_rad": list(self.joint_pos_rad),
            "joint_vel_rad_s": list(self.joint_vel_rad_s),
            "raw_servo_deg": list(self.raw_servo_deg),
            "servo_fresh": list(self.servo_fresh),
            "joint_fresh": list(self.joint_fresh),
        }

    @classmethod
    def from_imu_snapshot(
        cls,
        snap: ImuSnapshot,
        *,
        joint_pos_rad: tuple[float, ...] = (),
        joint_vel_rad_s: tuple[float, ...] = (),
        joint_names: tuple[str, ...] = (),
        raw_servo_deg: tuple[float, ...] = (),
        servo_fresh: tuple[bool, ...] = (),
        joint_fresh: tuple[bool, ...] = (),
        imu_age_ms: float | None = None,
    ) -> PhysicalObservation:
        if snap.orientation is None:
            raise ValueError("ImuSnapshot has no orientation sample yet.")
        q = snap.orientation.quaternion
        ang_vel = snap.gyroscope.value if snap.gyroscope is not None else (0.0, 0.0, 0.0)
        lin_acc = snap.accelerometer.value if snap.accelerometer is not None else (0.0, 0.0, 0.0)
        return cls(
            timestamp_ns=snap.orientation.host_timestamp_ns,
            base_quat_wxyz=q,
            base_ang_vel=ang_vel,
            projected_gravity=projected_gravity(q),
            base_lin_acc=lin_acc,
            joint_pos_rad=joint_pos_rad,
            joint_vel_rad_s=joint_vel_rad_s,
            joint_names=joint_names,
            raw_servo_deg=raw_servo_deg,
            servo_fresh=servo_fresh,
            joint_fresh=joint_fresh,
            imu_age_ms=imu_age_ms,
        )
