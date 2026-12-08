"""Pure-Python 3D orientation and IMU math helpers matching BNO08x & Isaac Lab conventions.

Conventions:
- Quaternions are unit quaternions ordered ``(w, x, y, z)``.
- Robot body frame is standard ROS / Isaac Lab **FLU** (matching ``assets/usd/robot.usda``):
  ``+X`` Forward, ``+Y`` Left, ``+Z`` Up.
- Euler angles follow aerospace intrinsic ZYX (roll +X, pitch +Y, yaw +Z) in degrees,
  matching ``bno08x_sdk.quaternion_to_euler`` and ``bno08x_sdk.euler_to_quaternion``.
- ``projected_gravity(q)`` rotates the world unit gravity vector ``(0, 0, -1)`` into the
  body frame using ``q^{-1}`` (matching Isaac Lab's ``mdp.projected_gravity``).
- CEVA SH-2 FRS ``0x2D3E`` (System Orientation) uses the hub's internal X/Y-swapped,
  Z-negated axis convention relative to reported ENU/body axes:
  ``q_frs = (w, -y, -x, +z)`` from standard Hamilton ``q_body_from_sensor = (w, x, y, z)``
  (verified against all 22 rows of BNO08x Datasheet Section 4, p. 42).
"""

from __future__ import annotations

import math

Vec3 = tuple[float, float, float]
QuatWxyz = tuple[float, float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]

# Cardinal directions expressed in Argo's FLU robot body frame (+X forward, +Y left, +Z up).
BODY_DIRECTION_VECTORS: dict[str, Vec3] = {
    "forward": (1.0, 0.0, 0.0),
    "+x": (1.0, 0.0, 0.0),
    "backward": (-1.0, 0.0, 0.0),
    "back": (-1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "left": (0.0, 1.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "right": (0.0, -1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "up": (0.0, 0.0, 1.0),
    "upward": (0.0, 0.0, 1.0),
    "+z": (0.0, 0.0, 1.0),
    "down": (0.0, 0.0, -1.0),
    "downward": (0.0, 0.0, -1.0),
    "-z": (0.0, 0.0, -1.0),
}


def vec3_norm(v: Vec3) -> float:
    """Return the Euclidean norm of a 3D vector."""
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def vec3_dot(a: Vec3, b: Vec3) -> float:
    """Return the dot product of two 3D vectors."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vec3_cross(a: Vec3, b: Vec3) -> Vec3:
    """Return the cross product ``a x b`` of two 3D vectors."""
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def quat_norm(q: QuatWxyz) -> float:
    """Return the Euclidean norm of a ``(w, x, y, z)`` quaternion."""
    return math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])


def quat_normalize(q: QuatWxyz) -> QuatWxyz:
    """Return a unit quaternion with non-negative scalar component ``w``."""
    n = quat_norm(q)
    if not math.isfinite(n) or n < 1e-12:
        raise ValueError(f"Cannot normalize degenerate quaternion: {q!r}")
    w, x, y, z = q[0] / n, q[1] / n, q[2] / n, q[3] / n
    if w < 0.0:
        return (-w, -x, -y, -z)
    return (w, x, y, z)


def quats_equivalent(a: QuatWxyz, b: QuatWxyz, tol: float = 1e-3) -> bool:
    """Return True if unit quaternions ``a`` and ``b`` represent the same 3D rotation (``q == +-q``)."""
    na = quat_normalize(a)
    nb = quat_normalize(b)
    dot = abs(na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2] + na[3] * nb[3])
    return (1.0 - min(1.0, dot)) <= tol


def quat_conjugate(q: QuatWxyz) -> QuatWxyz:
    """Return the conjugate ``(w, -x, -y, -z)`` of a quaternion."""
    return (q[0], -q[1], -q[2], -q[3])


def quat_multiply(a: QuatWxyz, b: QuatWxyz) -> QuatWxyz:
    """Hamilton product ``a * b`` for ``(w, x, y, z)`` quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_rotate_vector(q: QuatWxyz, v: Vec3) -> Vec3:
    """Rotate vector ``v`` from body frame to world frame by unit quaternion ``q``."""
    w, x, y, z = quat_normalize(q)
    vx, vy, vz = v
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def quat_inverse_rotate_vector(q: QuatWxyz, v: Vec3) -> Vec3:
    """Rotate vector ``v`` from world frame into body frame via ``q^{-1}``."""
    return quat_rotate_vector(quat_conjugate(quat_normalize(q)), v)


def projected_gravity(q_wxyz: QuatWxyz) -> Vec3:
    """Compute body-frame projected unit gravity ``R(q)^T * [0, 0, -1]``.

    Standing upright with identity quaternion yields ``(0.0, 0.0, -1.0)``.
    """
    return quat_inverse_rotate_vector(q_wxyz, (0.0, 0.0, -1.0))


def rot_matrix_to_quat(rot: Mat3) -> QuatWxyz:
    """Convert a proper 3x3 rotation matrix ``R`` to a Hamilton unit quaternion ``(w, x, y, z)``."""
    r00, r01, r02 = rot[0]
    r10, r11, r12 = rot[1]
    r20, r21, r22 = rot[2]

    tr = r00 + r11 + r22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (r21 - r12) / s
        y = (r02 - r20) / s
        z = (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
        w = (r21 - r12) / s
        x = 0.25 * s
        y = (r01 + r10) / s
        z = (r02 + r20) / s
    elif r11 > r22:
        s = math.sqrt(1.0 + r11 - r00 - r22) * 2.0
        w = (r02 - r20) / s
        x = (r01 + r10) / s
        y = 0.25 * s
        z = (r12 + r21) / s
    else:
        s = math.sqrt(1.0 + r22 - r00 - r11) * 2.0
        w = (r10 - r01) / s
        x = (r02 + r20) / s
        y = (r12 + r21) / s
        z = 0.25 * s
    return quat_normalize((w, x, y, z))


def _resolve_direction(label: str) -> Vec3:
    key = label.strip().lower()
    if key not in BODY_DIRECTION_VECTORS:
        valid = "forward, backward, left, right, up, down (or +x/-x/+y/-y/+z/-z)"
        raise ValueError(f"Unknown body direction {label!r}; expected one of: {valid}")
    return BODY_DIRECTION_VECTORS[key]


def sensor_axes_to_body_quat(x_axis: str, y_axis: str, z_axis: str) -> QuatWxyz:
    """Compute ``q_body_from_sensor`` given where physical sensor ``(+X, +Y, +Z)`` point in body FLU.

    For Argo's Adafruit BNO085 mounting (``+X`` left, ``+Y`` up, ``+Z`` forward):
    ``sensor_axes_to_body_quat("left", "up", "forward")`` returns ``(0.5, 0.5, 0.5, 0.5)``,
    mapping ``v_body = (v_sz, v_sx, v_sy)``.
    """
    cx = _resolve_direction(x_axis)
    cy = _resolve_direction(y_axis)
    cz = _resolve_direction(z_axis)

    if abs(vec3_dot(cx, cy)) > 1e-6 or abs(vec3_dot(cy, cz)) > 1e-6 or abs(vec3_dot(cx, cz)) > 1e-6:
        raise ValueError(
            f"Sensor axes ({x_axis!r}, {y_axis!r}, {z_axis!r}) are not mutually orthogonal."
        )
    cross_xy = vec3_cross(cx, cy)
    if vec3_dot(cross_xy, cz) < 0.999:
        raise ValueError(
            f"Sensor axes ({x_axis!r}, {y_axis!r}, {z_axis!r}) do not form a right-handed frame "
            "(+X cross +Y must equal +Z)."
        )

    rot: Mat3 = (
        (cx[0], cy[0], cz[0]),
        (cx[1], cy[1], cz[1]),
        (cx[2], cy[2], cz[2]),
    )
    return rot_matrix_to_quat(rot)


def body_from_sensor_to_frs_orientation(q_body_from_sensor: QuatWxyz) -> QuatWxyz:
    """Convert standard Hamilton ``q_body_from_sensor`` to CEVA SH-2 FRS ``0x2D3E`` ``(w, x, y, z)``.

    CEVA SH-2 interprets FRS ``0x2D3E`` in its internal hub frame (X/Y swapped, Z negated)
    on the sensor side, giving ``(Qw, Qx, Qy, Qz)_0x2D3E = (w, -y, -x, +z)``.
    Matches all 22 entries of the BNO08x Datasheet Section 4 (p. 42) orientation table.
    """
    w, x, y, z = quat_normalize(q_body_from_sensor)
    return quat_normalize((w, -y, -x, z))


def frs_orientation_to_body_from_sensor(q_frs: QuatWxyz) -> QuatWxyz:
    """Inverse of :func:`body_from_sensor_to_frs_orientation` (the mapping is an involution)."""
    w, x, y, z = quat_normalize(q_frs)
    return quat_normalize((w, -y, -x, z))


def euler_deg_to_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> QuatWxyz:
    """Convert aerospace intrinsic ZYX Euler angles (degrees) to ``(w, x, y, z)``."""
    hr = math.radians(roll_deg) * 0.5
    hp = math.radians(pitch_deg) * 0.5
    hy = math.radians(yaw_deg) * 0.5

    cr, sr = math.cos(hr), math.sin(hr)
    cp, sp = math.cos(hp), math.sin(hp)
    cy, sy = math.cos(hy), math.sin(hy)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return quat_normalize((w, x, y, z))


def quat_to_euler_deg(q_wxyz: QuatWxyz) -> tuple[float, float, float]:
    """Convert ``(w, x, y, z)`` quaternion to intrinsic ZYX ``(roll, pitch, yaw)`` in degrees."""
    w, x, y, z = quat_normalize(q_wxyz)

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return (math.degrees(roll), math.degrees(pitch), math.degrees(yaw))


ARGO_IMU_AXES: tuple[str, str, str] = ("left", "up", "forward")
ARGO_MOUNTING_QUAT_WXYZ: QuatWxyz = sensor_axes_to_body_quat(*ARGO_IMU_AXES)
ARGO_FRS_ORIENTATION_WXYZ: QuatWxyz = body_from_sensor_to_frs_orientation(ARGO_MOUNTING_QUAT_WXYZ)

MOUNTING_PRESETS: dict[str, QuatWxyz] = {
    "argo": ARGO_MOUNTING_QUAT_WXYZ,
    "identity": (1.0, 0.0, 0.0, 0.0),
    "z90": euler_deg_to_quat(0.0, 0.0, 90.0),
    "z180": euler_deg_to_quat(0.0, 0.0, 180.0),
    "z270": euler_deg_to_quat(0.0, 0.0, -90.0),
    "x90": euler_deg_to_quat(90.0, 0.0, 0.0),
    "x180": euler_deg_to_quat(180.0, 0.0, 0.0),
    "x270": euler_deg_to_quat(-90.0, 0.0, 0.0),
    "y90": euler_deg_to_quat(0.0, 90.0, 0.0),
    "y180": euler_deg_to_quat(0.0, 180.0, 0.0),
    "y270": euler_deg_to_quat(0.0, -90.0, 0.0),
}


def resolve_mounting_preset(name: str) -> QuatWxyz:
    """Resolve a named mounting rotation preset into a unit ``q_body_from_sensor`` ``(w, x, y, z)``."""
    key = name.strip().lower()
    if key not in MOUNTING_PRESETS:
        valid = ", ".join(sorted(MOUNTING_PRESETS))
        raise ValueError(f"Unknown mounting preset {name!r}. Valid presets: {valid}")
    return MOUNTING_PRESETS[key]
