"""Bridge between physical IMU/servo readings and Isaac Lab (argo_humanoid_rl) observations."""

from __future__ import annotations

from dataclasses import dataclass

from ..imu.types import ImuSnapshot
from ..math_utils import QuatWxyz, Vec3, projected_gravity


@dataclass(frozen=True)
class PhysicalObservation:
    """Canonical physical robot state matching Isaac Lab locomotion conventions.

    - ``base_quat_wxyz``: Torso orientation ``(w, x, y, z)`` in Z-up world frame.
    - ``base_ang_vel``: Body-frame angular velocity ``(wx, wy, wz)`` in rad/s.
    - ``projected_gravity``: Unit gravity vector in body frame ``(0, 0, -1)`` when upright.
    - ``base_lin_acc``: Calibrated body-frame acceleration in m/s^2.
    - ``joint_pos_rad``: Joint positions relative to home pose (radians).
    - ``joint_vel_rad_s``: Estimated joint velocities (rad/s).
    """

    timestamp_ns: int
    base_quat_wxyz: QuatWxyz
    base_ang_vel: Vec3
    projected_gravity: Vec3
    base_lin_acc: Vec3
    joint_pos_rad: tuple[float, ...] = ()
    joint_vel_rad_s: tuple[float, ...] = ()

    @classmethod
    def from_imu_snapshot(
        cls,
        snap: ImuSnapshot,
        *,
        joint_pos_rad: tuple[float, ...] = (),
        joint_vel_rad_s: tuple[float, ...] = (),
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
        )
