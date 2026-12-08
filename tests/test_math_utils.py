"""Unit tests for quaternion, Euler, projected gravity, and BNO08x FRS 0x2D3E mounting utilities."""

from __future__ import annotations

import math
import unittest

from argo_humanoid.math_utils import (
    ARGO_FRS_ORIENTATION_WXYZ,
    ARGO_MOUNTING_QUAT_WXYZ,
    body_from_sensor_to_frs_orientation,
    euler_deg_to_quat,
    frs_orientation_to_body_from_sensor,
    projected_gravity,
    quat_multiply,
    quat_normalize,
    quat_rotate_vector,
    quat_to_euler_deg,
    quats_equivalent,
    resolve_mounting_preset,
    rot_matrix_to_quat,
    sensor_axes_to_body_quat,
)


class TestMathUtils(unittest.TestCase):
    def test_upright_projected_gravity(self) -> None:
        pg = projected_gravity((1.0, 0.0, 0.0, 0.0))
        self.assertAlmostEqual(pg[0], 0.0, places=6)
        self.assertAlmostEqual(pg[1], 0.0, places=6)
        self.assertAlmostEqual(pg[2], -1.0, places=6)

    def test_pitch_90_projected_gravity(self) -> None:
        # Pitching nose down (+90 deg about +Y): body +X points down (-Z_world),
        # so world gravity (0, 0, -1) expressed in body frame points along +X.
        q = euler_deg_to_quat(0.0, 90.0, 0.0)
        pg = projected_gravity(q)
        self.assertAlmostEqual(pg[0], 1.0, places=5)
        self.assertAlmostEqual(pg[1], 0.0, places=5)
        self.assertAlmostEqual(pg[2], 0.0, places=5)

    def test_euler_roundtrip(self) -> None:
        for rpy in [(0.0, 0.0, 0.0), (15.0, -25.0, 60.0), (-45.0, 30.0, -120.0)]:
            q = euler_deg_to_quat(*rpy)
            r2, p2, y2 = quat_to_euler_deg(q)
            self.assertAlmostEqual(r2, rpy[0], places=4)
            self.assertAlmostEqual(p2, rpy[1], places=4)
            self.assertAlmostEqual(y2, rpy[2], places=4)

    def test_argo_mounting_axes_to_flu(self) -> None:
        # Argo BNO085 physical mounting: +X left, +Y up, +Z forward
        q = sensor_axes_to_body_quat("left", "up", "forward")
        self.assertTrue(quats_equivalent(q, (0.5, 0.5, 0.5, 0.5)))
        self.assertTrue(quats_equivalent(q, ARGO_MOUNTING_QUAT_WXYZ))
        self.assertTrue(quats_equivalent(resolve_mounting_preset("argo"), q))

        # Sensor +X (left) -> Body +Y, Sensor +Y (up) -> Body +Z, Sensor +Z (forward) -> Body +X
        for sensor_v, expected_body_v in [
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
            # Standing upright raw accel (0, +9.81, 0) -> body (0, 0, +9.81)
            ((0.0, 9.81, 0.0), (0.0, 0.0, 9.81)),
        ]:
            got = quat_rotate_vector(q, sensor_v)
            for a, b in zip(got, expected_body_v, strict=True):
                self.assertAlmostEqual(a, b, places=5)

        # CEVA SH-2 FRS 0x2D3E orientation for Argo must be (+0.5, -0.5, -0.5, +0.5)
        q_frs = body_from_sensor_to_frs_orientation(q)
        self.assertTrue(quats_equivalent(q_frs, (0.5, -0.5, -0.5, 0.5)))
        self.assertTrue(quats_equivalent(q_frs, ARGO_FRS_ORIENTATION_WXYZ))
        # Involution roundtrip
        self.assertTrue(quats_equivalent(frs_orientation_to_body_from_sensor(q_frs), q))

    def test_sensor_axes_rejects_left_handed_or_non_orthogonal(self) -> None:
        with self.assertRaises(ValueError):
            sensor_axes_to_body_quat("right", "up", "forward")  # left-handed
        with self.assertRaises(ValueError):
            sensor_axes_to_body_quat("left", "left", "forward")  # non-orthogonal

    def test_frs_0x2d3e_matches_all_22_bno08x_datasheet_entries(self) -> None:
        # BNO08x Datasheet Section 4 (p. 42) orientation table in target ENU frame
        dirs = {
            "East": (1.0, 0.0, 0.0),
            "West": (-1.0, 0.0, 0.0),
            "North": (0.0, 1.0, 0.0),
            "South": (0.0, -1.0, 0.0),
            "Up": (0.0, 0.0, 1.0),
            "Down": (0.0, 0.0, -1.0),
        }
        s2 = math.sqrt(2.0) / 2.0
        table = [
            (("East", "North", "Up"), (1.0, 0.0, 0.0, 0.0)),
            (("North", "West", "Up"), (s2, 0.0, 0.0, s2)),
            (("West", "South", "Up"), (0.0, 0.0, 0.0, 1.0)),
            (("South", "East", "Up"), (s2, 0.0, 0.0, -s2)),
            (("East", "South", "Down"), (0.0, 0.0, -1.0, 0.0)),
            (("North", "East", "Down"), (0.0, -s2, -s2, 0.0)),
            (("West", "North", "Down"), (0.0, -1.0, 0.0, 0.0)),
            (("South", "West", "Down"), (0.0, -s2, s2, 0.0)),
            (("Up", "South", "East"), (0.0, 0.0, -s2, s2)),
            (("North", "Up", "East"), (0.5, -0.5, -0.5, 0.5)),
            (("Down", "North", "East"), (s2, -s2, 0.0, 0.0)),
            (("South", "Down", "East"), (0.5, -0.5, 0.5, -0.5)),
            (("Up", "North", "West"), (-s2, -s2, 0.0, 0.0)),
            (("North", "Down", "West"), (-0.5, -0.5, -0.5, -0.5)),
            (("Down", "South", "West"), (0.0, 0.0, -s2, -s2)),
            (("South", "Up", "West"), (0.5, 0.5, -0.5, -0.5)),
            (("Up", "East", "North"), (-0.5, -0.5, -0.5, 0.5)),
            (("West", "Up", "North"), (0.0, -s2, 0.0, s2)),
            (("Down", "West", "North"), (0.5, -0.5, 0.5, 0.5)),
            (("East", "Down", "North"), (-s2, 0.0, -s2, 0.0)),
            (("Up", "West", "South"), (0.5, 0.5, -0.5, 0.5)),
            (("West", "Down", "South"), (0.0, -s2, 0.0, -s2)),
        ]
        for (xs, ys, zs), expected_frs in table:
            cx, cy, cz = dirs[xs], dirs[ys], dirs[zs]
            rot = (
                (cx[0], cy[0], cz[0]),
                (cx[1], cy[1], cz[1]),
                (cx[2], cy[2], cz[2]),
            )
            q_body = rot_matrix_to_quat(rot)
            q_frs = body_from_sensor_to_frs_orientation(q_body)
            self.assertTrue(
                quats_equivalent(q_frs, expected_frs, tol=1e-6),
                f"Mismatch for {(xs, ys, zs)}: got {q_frs}, expected {expected_frs}",
            )

    def test_mounting_presets(self) -> None:
        q = resolve_mounting_preset("z90")
        v = quat_rotate_vector(q, (1.0, 0.0, 0.0))
        self.assertAlmostEqual(v[0], 0.0, places=5)
        self.assertAlmostEqual(v[1], 1.0, places=5)
        self.assertAlmostEqual(v[2], 0.0, places=5)

        with self.assertRaises(ValueError):
            resolve_mounting_preset("invalid_preset")

    def test_quat_normalize_and_multiply(self) -> None:
        q90 = resolve_mounting_preset("z90")
        q180 = quat_normalize(quat_multiply(q90, q90))
        expected = resolve_mounting_preset("z180")
        for a, b in zip(q180, expected, strict=True):
            self.assertAlmostEqual(a, b, places=5)

        with self.assertRaises(ValueError):
            quat_normalize((0.0, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
