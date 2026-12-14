"""Exact closed-form kinematics and analytical Jacobian for Argo's parallel 2-DOF ankle.

Coordinate convention
---------------------
- Frame: **FLU** (``+X`` forward, ``+Y`` left, ``+Z`` up), origin at the ankle
  universal-joint center ``O = (0, 0, 0)``.
- U-joint order (matching ``assets/usd/robot.usda``):
  ``ankle_pitch`` about ``+Y`` followed by ``ankle_roll`` about ``+X``:
  ``R_foot(pitch, roll) = R_y(pitch) @ R_x(roll)``.
- Both left (IDs ``21, 22``) and right (IDs ``11, 12``) shanks and feet use the
  identical non-mirrored mechanical design facing the same direction:
  - **Low servo** (ID ``11`` right / ``21`` left): shaft at ``y = -29.75 mm``,
    axis ``(0, -1, 0)``, horn radius ``24 mm``, pushrod ``130 mm``.
  - **High servo** (ID ``12`` right / ``22`` left): shaft at ``y = +29.75 mm``,
    axis ``(0, +1, 0)``, horn radius ``24 mm``, pushrod ``160 mm``.
- At straight-standing home ``(pitch=0°, roll=0°)``, both servos sit at ``120.0°``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Vec3 = tuple[float, float, float]
Mat2x2 = tuple[tuple[float, float], tuple[float, float]]


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(a: Vec3) -> float:
    return math.sqrt(_dot(a, a))


def _normalize(a: Vec3) -> Vec3:
    n = _norm(a)
    if n < 1e-12:
        raise ValueError(f"Cannot normalize near-zero vector: {a}")
    return (a[0] / n, a[1] / n, a[2] / n)


def _wrap_pi(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def _rot_yx(v: Vec3, pitch_rad: float, roll_rad: float) -> Vec3:
    """Apply ``R_y(pitch) @ R_x(roll) @ v`` matching USD pitch->roll U-joint order."""
    cx, sx = math.cos(roll_rad), math.sin(roll_rad)
    x1 = v[0]
    y1 = cx * v[1] - sx * v[2]
    z1 = sx * v[1] + cx * v[2]

    cy, sy = math.cos(pitch_rad), math.sin(pitch_rad)
    return (
        cy * x1 + sy * z1,
        y1,
        -sy * x1 + cy * z1,
    )


@dataclass(frozen=True)
class AnkleActuatorGeometry:
    """CAD geometry for one pushrod actuator in ankle U-joint FLU coordinates (mm)."""

    shaft_center_mm: Vec3
    shaft_axis: Vec3
    horn_home_mm: Vec3
    foot_home_mm: Vec3
    home_deg: float = 120.0
    motor_sign: int = 1

    def __post_init__(self) -> None:
        if self.motor_sign not in (-1, 1):
            raise ValueError(f"motor_sign must be -1 or 1, got {self.motor_sign}")
        if self.horn_radius_mm <= 0.0:
            raise ValueError("horn_radius_mm must be positive")
        if self.pushrod_length_mm <= 0.0:
            raise ValueError("pushrod_length_mm must be positive")

    @property
    def unit_axis(self) -> Vec3:
        u = _normalize(self.shaft_axis)
        return _scale(u, float(self.motor_sign))

    @property
    def horn_vector_home_mm(self) -> Vec3:
        return _sub(self.horn_home_mm, self.shaft_center_mm)

    @property
    def horn_radius_mm(self) -> float:
        return _norm(self.horn_vector_home_mm)

    @property
    def pushrod_length_mm(self) -> float:
        return _norm(_sub(self.foot_home_mm, self.horn_home_mm))


@dataclass(frozen=True)
class AnkleMechanismGeometry:
    """Full 2-DOF parallel ankle mechanism CAD geometry (mm, FLU U-joint frame)."""

    low: AnkleActuatorGeometry
    high: AnkleActuatorGeometry


# Verified Argo CAD parameters (FLU frame, origin at ankle U-joint center, mm).
# Both right (IDs 11, 12) and left (IDs 21, 22) legs share this identical geometry.
ARGO_ANKLE_GEOMETRY = AnkleMechanismGeometry(
    low=AnkleActuatorGeometry(
        shaft_center_mm=(-10.06147, -29.75000, 124.95048),
        shaft_axis=(0.0, -1.0, 0.0),
        horn_home_mm=(-33.57291, -29.75000, 120.13254),
        foot_home_mm=(-33.58026, -29.85000, -9.86742),
        home_deg=120.0,
        motor_sign=1,
    ),
    high=AnkleActuatorGeometry(
        shaft_center_mm=(-10.06147, 29.75000, 151.68952),
        shaft_axis=(0.0, 1.0, 0.0),
        horn_home_mm=(-34.01088, 29.75000, 150.13197),
        foot_home_mm=(-33.58026, 29.85000, -9.86742),
        home_deg=120.0,
        motor_sign=1,
    ),
)


@dataclass(frozen=True)
class AnkleWorkspaceSummary:
    """Safe pure-pitch and pure-roll limits inside hardware/config servo bounds."""

    pitch_min_deg: float
    pitch_max_deg: float
    roll_min_deg: float
    roll_max_deg: float
    jacobian_home: Mat2x2
    jacobian_home_inv: Mat2x2
    det_home: float


class AnkleKinematics:
    """Closed-form IK, analytical Jacobian, and Newton FK for Argo's differential ankle."""

    def __init__(self, geometry: AnkleMechanismGeometry = ARGO_ANKLE_GEOMETRY) -> None:
        self._geom = geometry
        self._low_e1 = geometry.low.horn_vector_home_mm
        self._low_u = geometry.low.unit_axis
        self._low_e2 = _cross(self._low_u, self._low_e1)
        self._low_r2 = _dot(self._low_e1, self._low_e1)
        self._low_l2 = geometry.low.pushrod_length_mm ** 2
        self._low_branch = self._determine_home_branch(
            geometry.low, self._low_e1, self._low_e2, self._low_r2, self._low_l2
        )

        self._high_e1 = geometry.high.horn_vector_home_mm
        self._high_u = geometry.high.unit_axis
        self._high_e2 = _cross(self._high_u, self._high_e1)
        self._high_r2 = _dot(self._high_e1, self._high_e1)
        self._high_l2 = geometry.high.pushrod_length_mm ** 2
        self._high_branch = self._determine_home_branch(
            geometry.high, self._high_e1, self._high_e2, self._high_r2, self._high_l2
        )

    @property
    def geometry(self) -> AnkleMechanismGeometry:
        return self._geom

    @staticmethod
    def _determine_home_branch(
        act: AnkleActuatorGeometry,
        e1: Vec3,
        e2: Vec3,
        r2: float,
        l2: float,
    ) -> float:
        d = _sub(act.foot_home_mm, act.shaft_center_mm)
        a = _dot(d, e1)
        b = _dot(d, e2)
        rhs = (_dot(d, d) + r2 - l2) * 0.5
        amp = math.hypot(a, b)
        ratio = max(-1.0, min(1.0, rhs / amp))
        phi = math.atan2(b, a)
        delta = math.acos(ratio)
        s_plus = abs(_wrap_pi(phi + delta))
        s_minus = abs(_wrap_pi(phi - delta))
        return 1.0 if s_plus < s_minus else -1.0

    @staticmethod
    def _solve_actuator(
        act: AnkleActuatorGeometry,
        e1: Vec3,
        e2: Vec3,
        r2: float,
        l2: float,
        branch: float,
        pitch_rad: float,
        roll_rad: float,
    ) -> tuple[float, Vec3, Vec3] | None:
        foot_pt = _rot_yx(act.foot_home_mm, pitch_rad, roll_rad)
        d = _sub(foot_pt, act.shaft_center_mm)
        a = _dot(d, e1)
        b = _dot(d, e2)
        rhs = (_dot(d, d) + r2 - l2) * 0.5
        amp = math.hypot(a, b)
        if amp < 1e-12 or abs(rhs) > amp + 1e-9:
            return None
        ratio = max(-1.0, min(1.0, rhs / amp))
        theta_rad = _wrap_pi(math.atan2(b, a) + branch * math.acos(ratio))
        horn_pt = _add(
            act.shaft_center_mm,
            _add(_scale(e1, math.cos(theta_rad)), _scale(e2, math.sin(theta_rad))),
        )
        return theta_rad, horn_pt, foot_pt

    def try_inverse_kinematics_rad(
        self, pitch_rad: float, roll_rad: float
    ) -> tuple[float, float] | None:
        """Return motor delta angles ``(dtheta_low_rad, dtheta_high_rad)`` from home, or ``None``."""
        sol_low = self._solve_actuator(
            self._geom.low,
            self._low_e1,
            self._low_e2,
            self._low_r2,
            self._low_l2,
            self._low_branch,
            pitch_rad,
            roll_rad,
        )
        if sol_low is None:
            return None
        sol_high = self._solve_actuator(
            self._geom.high,
            self._high_e1,
            self._high_e2,
            self._high_r2,
            self._high_l2,
            self._high_branch,
            pitch_rad,
            roll_rad,
        )
        if sol_high is None:
            return None
        return (sol_low[0], sol_high[0])

    def inverse_kinematics_rad(self, pitch_rad: float, roll_rad: float) -> tuple[float, float]:
        """Exact closed-form IK returning ``(dtheta_low_rad, dtheta_high_rad)`` from home."""
        res = self.try_inverse_kinematics_rad(pitch_rad, roll_rad)
        if res is None:
            raise ValueError(
                f"Ankle pose (pitch={math.degrees(pitch_rad):.2f}°, "
                f"roll={math.degrees(roll_rad):.2f}°) is outside linkage reachability."
            )
        return res

    def try_inverse_kinematics_deg(
        self, pitch_deg: float, roll_deg: float
    ) -> tuple[float, float] | None:
        """Return raw Hiwonder servo angles ``(low_deg, high_deg)`` around 120°, or ``None``."""
        res = self.try_inverse_kinematics_rad(math.radians(pitch_deg), math.radians(roll_deg))
        if res is None:
            return None
        return (
            self._geom.low.home_deg + math.degrees(res[0]),
            self._geom.high.home_deg + math.degrees(res[1]),
        )

    def inverse_kinematics_deg(self, pitch_deg: float, roll_deg: float) -> tuple[float, float]:
        """Exact closed-form IK returning raw Hiwonder servo angles ``(low_deg, high_deg)``."""
        res = self.try_inverse_kinematics_deg(pitch_deg, roll_deg)
        if res is None:
            raise ValueError(
                f"Ankle pose (pitch={pitch_deg:.2f}°, roll={roll_deg:.2f}°) is outside linkage reachability."
            )
        return res

    def jacobian(self, pitch_rad: float, roll_rad: float) -> Mat2x2:
        """Exact analytical Jacobian ``J = d(theta_low, theta_high) / d(pitch, roll)``.

        Because both motor angles and ankle angles are in identical angular units
        (rad/rad == deg/deg), ``J`` applies identically to radians and degrees:
        ``d_theta = J @ d_ankle`` and ``tau_ankle = J^T @ tau_motor``.
        """
        sol_low = self._solve_actuator(
            self._geom.low,
            self._low_e1,
            self._low_e2,
            self._low_r2,
            self._low_l2,
            self._low_branch,
            pitch_rad,
            roll_rad,
        )
        sol_high = self._solve_actuator(
            self._geom.high,
            self._high_e1,
            self._high_e2,
            self._high_r2,
            self._high_l2,
            self._high_branch,
            pitch_rad,
            roll_rad,
        )
        if sol_low is None or sol_high is None:
            raise ValueError(
                f"Cannot evaluate Jacobian at unreachable pose "
                f"(pitch={math.degrees(pitch_rad):.2f}°, roll={math.degrees(roll_rad):.2f}°)."
            )

        ey: Vec3 = (0.0, 1.0, 0.0)
        # Roll axis in shank frame is R_y(pitch) @ [1, 0, 0]
        roll_axis: Vec3 = (math.cos(pitch_rad), 0.0, -math.sin(pitch_rad))

        rows: list[tuple[float, float]] = []
        for act, u, sol in (
            (self._geom.low, self._low_u, sol_low),
            (self._geom.high, self._high_u, sol_high),
        ):
            _, horn_pt, foot_pt = sol
            rod = _sub(foot_pt, horn_pt)
            db_dtheta = _cross(u, _sub(horn_pt, act.shaft_center_mm))
            denom = _dot(rod, db_dtheta)
            if abs(denom) < 1e-9:
                raise ValueError("Ankle mechanism is at a kinematic toggle singularity.")
            dc_dpitch = _cross(ey, foot_pt)
            dc_droll = _cross(roll_axis, foot_pt)
            rows.append((_dot(rod, dc_dpitch) / denom, _dot(rod, dc_droll) / denom))
        return (rows[0], rows[1])

    def jacobian_deg(self, pitch_deg: float, roll_deg: float) -> Mat2x2:
        """Evaluate analytical Jacobian at ``(pitch_deg, roll_deg)``."""
        return self.jacobian(math.radians(pitch_deg), math.radians(roll_deg))

    @staticmethod
    def invert_2x2(m: Mat2x2) -> Mat2x2:
        det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
        if abs(det) < 1e-12:
            raise ValueError("2x2 Jacobian is singular.")
        inv_det = 1.0 / det
        return (
            (m[1][1] * inv_det, -m[0][1] * inv_det),
            (-m[1][0] * inv_det, m[0][0] * inv_det),
        )

    def jacobian_inverse(self, pitch_rad: float, roll_rad: float) -> Mat2x2:
        """Inverse Jacobian ``J^-1 = d(pitch, roll) / d(theta_low, theta_high)``."""
        return self.invert_2x2(self.jacobian(pitch_rad, roll_rad))

    def motor_velocities(
        self,
        pitch_rad: float,
        roll_rad: float,
        pitch_vel: float,
        roll_vel: float,
    ) -> tuple[float, float]:
        """Map ankle velocities ``(pitch_dot, roll_dot)`` -> motor velocities ``(low_dot, high_dot)``."""
        j = self.jacobian(pitch_rad, roll_rad)
        return (
            j[0][0] * pitch_vel + j[0][1] * roll_vel,
            j[1][0] * pitch_vel + j[1][1] * roll_vel,
        )

    def ankle_velocities(
        self,
        pitch_rad: float,
        roll_rad: float,
        low_vel: float,
        high_vel: float,
    ) -> tuple[float, float]:
        """Map motor velocities ``(low_dot, high_dot)`` -> ankle velocities ``(pitch_dot, roll_dot)``."""
        j_inv = self.jacobian_inverse(pitch_rad, roll_rad)
        return (
            j_inv[0][0] * low_vel + j_inv[0][1] * high_vel,
            j_inv[1][0] * low_vel + j_inv[1][1] * high_vel,
        )

    def ankle_torques_from_motor(
        self,
        pitch_rad: float,
        roll_rad: float,
        tau_low: float,
        tau_high: float,
    ) -> tuple[float, float]:
        """Static torque mapping ``tau_ankle = J^T @ tau_motor``."""
        j = self.jacobian(pitch_rad, roll_rad)
        return (
            j[0][0] * tau_low + j[1][0] * tau_high,
            j[0][1] * tau_low + j[1][1] * tau_high,
        )

    def motor_torques_from_ankle(
        self,
        pitch_rad: float,
        roll_rad: float,
        tau_pitch: float,
        tau_roll: float,
    ) -> tuple[float, float]:
        """Static torque mapping ``tau_motor = J^-T @ tau_ankle``."""
        j_inv = self.jacobian_inverse(pitch_rad, roll_rad)
        return (
            j_inv[0][0] * tau_pitch + j_inv[1][0] * tau_roll,
            j_inv[0][1] * tau_pitch + j_inv[1][1] * tau_roll,
        )

    def transmission_angles_deg(self, pitch_rad: float, roll_rad: float) -> tuple[float, float]:
        """Angle between each pushrod and horn arm (90° = optimal leverage; 0°/180° = toggle)."""
        sol_low = self._solve_actuator(
            self._geom.low,
            self._low_e1,
            self._low_e2,
            self._low_r2,
            self._low_l2,
            self._low_branch,
            pitch_rad,
            roll_rad,
        )
        sol_high = self._solve_actuator(
            self._geom.high,
            self._high_e1,
            self._high_e2,
            self._high_r2,
            self._high_l2,
            self._high_branch,
            pitch_rad,
            roll_rad,
        )
        if sol_low is None or sol_high is None:
            raise ValueError("Pose outside linkage reachability.")
        out: list[float] = []
        for act, sol in ((self._geom.low, sol_low), (self._geom.high, sol_high)):
            _, horn_pt, foot_pt = sol
            rod = _normalize(_sub(foot_pt, horn_pt))
            horn = _normalize(_sub(horn_pt, act.shaft_center_mm))
            cos_a = max(-1.0, min(1.0, _dot(rod, horn)))
            out.append(math.degrees(math.acos(cos_a)))
        return (out[0], out[1])

    def forward_kinematics_rad(
        self,
        dtheta_low_rad: float,
        dtheta_high_rad: float,
        *,
        initial_guess_rad: tuple[float, float] | None = None,
        tol_rad: float = 1e-10,
        max_iter: int = 30,
    ) -> tuple[float, float]:
        """Iterative damped Newton-Raphson FK: motor deltas (rad) -> ``(pitch_rad, roll_rad)``."""
        if initial_guess_rad is None:
            # Linearized J(0,0)^-1 initial guess gives 1-2 iterations near home
            j0_inv = self.jacobian_inverse(0.0, 0.0)
            pitch = j0_inv[0][0] * dtheta_low_rad + j0_inv[0][1] * dtheta_high_rad
            roll = j0_inv[1][0] * dtheta_low_rad + j0_inv[1][1] * dtheta_high_rad
            # Clamp guess conservatively to avoid jumping outside reachability on extreme inputs
            pitch = max(-0.55, min(0.65, pitch))
            roll = max(-0.50, min(0.50, roll))
        else:
            pitch, roll = initial_guess_rad

        if self.try_inverse_kinematics_rad(pitch, roll) is None:
            pitch, roll = 0.0, 0.0

        for _ in range(max_iter):
            cur = self.try_inverse_kinematics_rad(pitch, roll)
            if cur is None:
                raise ValueError(
                    f"Forward kinematics diverged for motor deltas "
                    f"({math.degrees(dtheta_low_rad):.2f}°, {math.degrees(dtheta_high_rad):.2f}°)."
                )
            err_low = _wrap_pi(dtheta_low_rad - cur[0])
            err_high = _wrap_pi(dtheta_high_rad - cur[1])
            err_norm = math.hypot(err_low, err_high)
            if err_norm <= tol_rad:
                return (pitch, roll)

            j_inv = self.jacobian_inverse(pitch, roll)
            dp = j_inv[0][0] * err_low + j_inv[0][1] * err_high
            dr = j_inv[1][0] * err_low + j_inv[1][1] * err_high

            # Backtracking line search to guarantee staying inside reachable workspace
            alpha = 1.0
            accepted = False
            while alpha >= 1.0 / 64.0:
                np_ = pitch + alpha * dp
                nr_ = roll + alpha * dr
                cand = self.try_inverse_kinematics_rad(np_, nr_)
                if cand is not None:
                    new_err = math.hypot(
                        _wrap_pi(dtheta_low_rad - cand[0]),
                        _wrap_pi(dtheta_high_rad - cand[1]),
                    )
                    if new_err < err_norm or alpha <= 1.0 / 32.0:
                        pitch, roll = np_, nr_
                        accepted = True
                        break
                alpha *= 0.5
            if not accepted:
                break

        final = self.try_inverse_kinematics_rad(pitch, roll)
        if final is None:
            raise ValueError("Forward kinematics failed to find a reachable solution.")
        rem = math.hypot(
            _wrap_pi(dtheta_low_rad - final[0]),
            _wrap_pi(dtheta_high_rad - final[1]),
        )
        if rem > 1e-4:
            raise ValueError(
                f"Forward kinematics did not converge (residual={math.degrees(rem):.3f}°) for "
                f"motor deltas ({math.degrees(dtheta_low_rad):.2f}°, {math.degrees(dtheta_high_rad):.2f}°)."
            )
        return (pitch, roll)

    def forward_kinematics_deg(
        self,
        theta_low_deg: float,
        theta_high_deg: float,
        *,
        initial_guess_deg: tuple[float, float] | None = None,
    ) -> tuple[float, float]:
        """Newton-Raphson FK: raw servo angles ``(low_deg, high_deg)`` -> ``(pitch_deg, roll_deg)``."""
        guess_rad = (
            (math.radians(initial_guess_deg[0]), math.radians(initial_guess_deg[1]))
            if initial_guess_deg is not None
            else None
        )
        p_rad, r_rad = self.forward_kinematics_rad(
            math.radians(theta_low_deg - self._geom.low.home_deg),
            math.radians(theta_high_deg - self._geom.high.home_deg),
            initial_guess_rad=guess_rad,
        )
        return (math.degrees(p_rad), math.degrees(r_rad))

    def workspace_limits_deg(
        self,
        low_limits_deg: tuple[float, float],
        high_limits_deg: tuple[float, float],
        *,
        usd_pitch_limits_deg: tuple[float, float] = (-25.0, 35.0),
        usd_roll_limits_deg: tuple[float, float] = (-20.0, 20.0),
        step_deg: float = 0.25,
    ) -> AnkleWorkspaceSummary:
        """Compute reachable pure-pitch and pure-roll spans within ``USD ∩ HW`` limits."""
        lo_min, lo_max = low_limits_deg
        hi_min, hi_max = high_limits_deg

        def _within_hw(p_deg: float, r_deg: float) -> bool:
            res = self.try_inverse_kinematics_deg(p_deg, r_deg)
            if res is None:
                return False
            return (lo_min <= res[0] <= lo_max) and (hi_min <= res[1] <= hi_max)

        def _scan_axis(is_pitch: bool, bound_min: float, bound_max: float) -> tuple[float, float]:
            neg = 0.0
            val = 0.0
            while val - step_deg >= bound_min - 1e-9:
                cand = max(bound_min, round(val - step_deg, 4))
                ok = _within_hw(cand, 0.0) if is_pitch else _within_hw(0.0, cand)
                if not ok:
                    break
                neg = cand
                if cand <= bound_min + 1e-9:
                    break
                val = cand

            pos = 0.0
            val = 0.0
            while val + step_deg <= bound_max + 1e-9:
                cand = min(bound_max, round(val + step_deg, 4))
                ok = _within_hw(cand, 0.0) if is_pitch else _within_hw(0.0, cand)
                if not ok:
                    break
                pos = cand
                if cand >= bound_max - 1e-9:
                    break
                val = cand
            return (round(neg, 1), round(pos, 1))

        p_min, p_max = _scan_axis(True, usd_pitch_limits_deg[0], usd_pitch_limits_deg[1])
        r_min, r_max = _scan_axis(False, usd_roll_limits_deg[0], usd_roll_limits_deg[1])
        j0 = self.jacobian(0.0, 0.0)
        det = j0[0][0] * j0[1][1] - j0[0][1] * j0[1][0]
        return AnkleWorkspaceSummary(
            pitch_min_deg=p_min,
            pitch_max_deg=p_max,
            roll_min_deg=r_min,
            roll_max_deg=r_max,
            jacobian_home=j0,
            jacobian_home_inv=self.invert_2x2(j0),
            det_home=det,
        )


DEFAULT_ANKLE_KINEMATICS = AnkleKinematics(ARGO_ANKLE_GEOMETRY)
