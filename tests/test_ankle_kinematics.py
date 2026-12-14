"""Unit tests for Argo parallel 2-DOF ankle kinematics, Jacobian, and sweep workflow."""

from __future__ import annotations

import io
import math
import unittest

from argo_humanoid.ankle_kinematics import (
    ARGO_ANKLE_GEOMETRY,
    DEFAULT_ANKLE_KINEMATICS,
    AnkleKinematics,
)
from argo_humanoid.calibration.servos import sweep_ankle_kinematics
from argo_humanoid.servos import MockServoBus


class TestAnkleKinematics(unittest.TestCase):
    def test_cad_geometry_lengths_and_home_pose(self) -> None:
        g = ARGO_ANKLE_GEOMETRY
        self.assertAlmostEqual(g.low.horn_radius_mm, 24.0, places=4)
        self.assertAlmostEqual(g.high.horn_radius_mm, 24.0, places=4)
        self.assertAlmostEqual(g.low.pushrod_length_mm, 130.0, places=4)
        self.assertAlmostEqual(g.high.pushrod_length_mm, 160.0, places=4)

        kin = AnkleKinematics(g)
        low_deg, high_deg = kin.inverse_kinematics_deg(0.0, 0.0)
        self.assertAlmostEqual(low_deg, 120.0, places=5)
        self.assertAlmostEqual(high_deg, 120.0, places=5)

    def test_ik_fk_roundtrip_across_workspace(self) -> None:
        kin = DEFAULT_ANKLE_KINEMATICS
        poses = [
            (0.0, 0.0),
            (-20.0, 0.0),
            (25.0, 0.0),
            (0.0, -20.0),
            (0.0, 20.0),
            (-15.0, 10.0),
            (-10.0, -12.0),
            (18.0, 8.0),
            (15.0, -10.0),
        ]
        for pitch_deg, roll_deg in poses:
            low_deg, high_deg = kin.inverse_kinematics_deg(pitch_deg, roll_deg)
            p_fk, r_fk = kin.forward_kinematics_deg(low_deg, high_deg)
            self.assertAlmostEqual(p_fk, pitch_deg, places=5)
            self.assertAlmostEqual(r_fk, roll_deg, places=5)

    def test_analytic_jacobian_matches_finite_differences_and_virtual_work(self) -> None:
        kin = DEFAULT_ANKLE_KINEMATICS
        eps = 1e-6
        for pitch_deg, roll_deg in [(0.0, 0.0), (-15.0, 10.0), (20.0, -10.0), (-18.0, -5.0)]:
            p = math.radians(pitch_deg)
            r = math.radians(roll_deg)
            ja = kin.jacobian(p, r)

            tl_pp, th_pp = kin.inverse_kinematics_rad(p + eps, r)
            tl_pm, th_pm = kin.inverse_kinematics_rad(p - eps, r)
            tl_rp, th_rp = kin.inverse_kinematics_rad(p, r + eps)
            tl_rm, th_rm = kin.inverse_kinematics_rad(p, r - eps)
            jn = (
                ((tl_pp - tl_pm) / (2 * eps), (tl_rp - tl_rm) / (2 * eps)),
                ((th_pp - th_pm) / (2 * eps), (th_rp - th_rm) / (2 * eps)),
            )
            for i in range(2):
                for j in range(2):
                    self.assertAlmostEqual(ja[i][j], jn[i][j], places=7)

            # Check J @ J^-1 == I
            ji = kin.jacobian_inverse(p, r)
            for i in range(2):
                for j in range(2):
                    prod = ja[i][0] * ji[0][j] + ja[i][1] * ji[1][j]
                    self.assertAlmostEqual(prod, 1.0 if i == j else 0.0, places=9)

            # Virtual work conservation: tau_ankle . q_dot == tau_motor . theta_dot
            q_dot = (0.7, -0.4)
            theta_dot = kin.motor_velocities(p, r, q_dot[0], q_dot[1])
            q_dot_back = kin.ankle_velocities(p, r, theta_dot[0], theta_dot[1])
            self.assertAlmostEqual(q_dot_back[0], q_dot[0], places=9)
            self.assertAlmostEqual(q_dot_back[1], q_dot[1], places=9)

            tau_motor = (1.5, -0.9)
            tau_ankle = kin.ankle_torques_from_motor(p, r, tau_motor[0], tau_motor[1])
            p_ankle = tau_ankle[0] * q_dot[0] + tau_ankle[1] * q_dot[1]
            p_motor = tau_motor[0] * theta_dot[0] + tau_motor[1] * theta_dot[1]
            self.assertAlmostEqual(p_ankle, p_motor, places=9)

            tau_motor_back = kin.motor_torques_from_ankle(p, r, tau_ankle[0], tau_ankle[1])
            self.assertAlmostEqual(tau_motor_back[0], tau_motor[0], places=9)
            self.assertAlmostEqual(tau_motor_back[1], tau_motor[1], places=9)

    def test_workspace_limits_and_unreachable_corner(self) -> None:
        kin = DEFAULT_ANKLE_KINEMATICS
        # Unreachable extreme corner of the pitch x roll rectangle returns None
        self.assertIsNone(kin.try_inverse_kinematics_deg(-25.0, 20.0))

        # Safe workspace inside right ankle probed HW limits [72.5, 157.9] and [86.9, 167.5]
        ws = kin.workspace_limits_deg((72.5, 157.9), (86.9, 167.5))
        self.assertLessEqual(ws.pitch_min_deg, -23.5)
        self.assertGreaterEqual(ws.pitch_max_deg, 30.0)
        self.assertEqual(ws.roll_min_deg, -20.0)
        self.assertEqual(ws.roll_max_deg, 20.0)

    def test_ankle_sweep_workflow_dry_run_execute_and_abort(self) -> None:
        # 1. Dry-run does not enable torque and produces 4 waypoints per leg
        buf = io.StringIO()
        with MockServoBus(torque_enabled=False) as bus:
            res = sweep_ankle_kinematics(bus, leg="right", margin_deg=2.0, execute=False, out=buf)
            self.assertFalse(res.executed)
            self.assertEqual(len(res.entries), 4)
            self.assertTrue(all(not bus.state_for(j.servo_id).torque_enabled for j in bus.config.joints))

        # 2. Interactive custom pose moves both ankle servos together, checks FK, and disables torque
        buf2 = io.StringIO()
        responses = iter(["", "", "", ""])  # start, move to target, return home, release torque
        observed_pair: list[tuple[float, float]] = []
        with MockServoBus(torque_enabled=False) as bus:
            def _prompt(msg: str) -> str:
                if "return RIGHT ankle to HOME" in msg:
                    observed_pair.append((bus.state_for(11).angle_deg, bus.state_for(12).angle_deg))
                return next(responses)

            res2 = sweep_ankle_kinematics(
                bus,
                leg="right",
                pitch_deg=-15.0,
                roll_deg=5.0,
                time_ms=0,
                hold_ms=0,
                execute=True,
                prompt_fn=_prompt,
                out=buf2,
            )
            self.assertTrue(res2.executed)
            self.assertFalse(res2.aborted)
            self.assertTrue(res2.torque_disabled_on_exit)
            self.assertEqual(len(observed_pair), 1)
            exp_low, exp_high = DEFAULT_ANKLE_KINEMATICS.inverse_kinematics_deg(-15.0, 5.0)
            self.assertAlmostEqual(observed_pair[0][0], exp_low, places=1)
            self.assertAlmostEqual(observed_pair[0][1], exp_high, places=1)
            self.assertAlmostEqual(res2.entries[0].measured_pitch_deg or 0.0, -15.0, places=1)
            self.assertAlmostEqual(res2.entries[0].measured_roll_deg or 0.0, 5.0, places=1)
            # Returned to home and torque OFF on exit
            self.assertAlmostEqual(bus.state_for(11).angle_deg, 120.0, places=1)
            self.assertAlmostEqual(bus.state_for(12).angle_deg, 120.0, places=1)
            self.assertTrue(all(not bus.state_for(j.servo_id).torque_enabled for j in bus.config.joints))

        # 3. Abort ('q') sends broadcast STOP and turns torque OFF
        buf3 = io.StringIO()
        responses3 = iter(["", "", "q"])
        with MockServoBus(torque_enabled=False) as bus3:
            res3 = sweep_ankle_kinematics(
                bus3,
                leg="left",
                pitch_deg=-10.0,
                roll_deg=0.0,
                time_ms=0,
                hold_ms=0,
                execute=True,
                prompt_fn=lambda _m: next(responses3),
                out=buf3,
            )
            self.assertTrue(res3.aborted)
            self.assertTrue(res3.torque_disabled_on_exit)
            self.assertGreaterEqual(bus3.stop_calls, 1)
            self.assertTrue(all(not bus3.state_for(j.servo_id).torque_enabled for j in bus3.config.joints))


if __name__ == "__main__":
    unittest.main()
