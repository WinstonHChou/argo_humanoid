"""Unit tests for actuator system identification (step/sine analysis & workflow)."""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from argo_humanoid.calibration.sysid import (
    SysIdConfig,
    analyze_sine_response,
    analyze_step_response,
    build_sysid_plan,
    run_actuator_sysid,
)
from argo_humanoid.config import RobotConfig
from argo_humanoid.imu import MockImu
from argo_humanoid.rl import ArgoRobotInterface, SafetyConfig
from argo_humanoid.servos import MockServoBus


class TestActuatorSysId(unittest.TestCase):
    def test_analyze_step_response_recovers_dead_time_tau_and_slew(self) -> None:
        # Synthetic first-order plant with dead_time = 40 ms, tau = 80 ms, +20° step
        dead_s = 0.040
        tau_s = 0.080
        start_rad = math.radians(10.0)
        target_rad = math.radians(30.0)
        delta = target_rad - start_rad

        times = [i * 0.005 for i in range(160)]  # 0..0.795 s at 200 Hz
        meas = []
        for t in times:
            if t <= dead_s:
                meas.append(start_rad)
            else:
                meas.append(start_rad + delta * (1.0 - math.exp(-(t - dead_s) / tau_s)))

        m = analyze_step_response(times, meas, start_rad, target_rad, include_trace=True)
        self.assertEqual(m.direction, "pos")
        self.assertIsNotNone(m.dead_time_ms)
        self.assertIsNotNone(m.tau_63_ms)
        self.assertIsNotNone(m.rise_time_10_90_ms)
        self.assertIsNotNone(m.slew_vel_rad_s)
        # 5% crossing of 1 - exp(-(t-d)/tau) is at d + 0.0513*tau ≈ 44.1 ms
        self.assertAlmostEqual(m.dead_time_ms, 44.1, delta=3.0)
        # tau_63 = (d + tau) - t_dead ≈ 76 ms
        self.assertAlmostEqual(m.tau_63_ms, 76.0, delta=5.0)
        # 10-90% rise time for 1st-order is ln(9) * tau ≈ 175.8 ms
        self.assertAlmostEqual(m.rise_time_10_90_ms, 175.8, delta=4.0)
        self.assertAlmostEqual(m.overshoot_pct, 0.0, delta=0.5)
        self.assertAlmostEqual(abs(m.steady_state_err_deg), 0.0, delta=0.2)
        self.assertIsNotNone(m.trace)

        # Negative step symmetry check
        m_neg = analyze_step_response(
            times,
            [target_rad - (y - start_rad) for y in meas],
            target_rad,
            start_rad,
        )
        self.assertEqual(m_neg.direction, "neg")
        self.assertAlmostEqual(m_neg.rise_time_10_90_ms, m.rise_time_10_90_ms, delta=1.0)

    def test_analyze_sine_response_recovers_gain_and_phase_with_jitter(self) -> None:
        freq_hz = 2.0
        omega = 2.0 * math.pi * freq_hz
        true_gain = 0.78
        true_delay_s = 0.042  # 42 ms -> 30.24 deg phase lag at 2 Hz
        amp = math.radians(10.0)
        center = math.radians(-5.0)

        # Jittered ~35 Hz timestamps over 2.0 s
        times = []
        t = 0.0
        idx = 0
        while t <= 2.0:
            times.append(t)
            t += 0.028 + 0.004 * math.sin(idx * 1.7)
            idx += 1

        targets = [center + amp * math.sin(omega * ti) for ti in times]
        measured = [center + true_gain * amp * math.sin(omega * (ti - true_delay_s)) for ti in times]

        res = analyze_sine_response(times, targets, measured, freq_hz)
        self.assertAlmostEqual(res.gain, true_gain, places=3)
        self.assertAlmostEqual(res.gain_db, 20.0 * math.log10(true_gain), places=2)
        self.assertAlmostEqual(res.phase_lag_deg, math.degrees(omega * true_delay_s), places=1)
        self.assertAlmostEqual(res.equiv_delay_ms, true_delay_s * 1000.0, places=1)
        self.assertGreater(res.rms_err_deg, 0.0)

    def test_build_sysid_plan_shifts_asymmetric_joints_inside_safe_limits(self) -> None:
        cfg = RobotConfig()
        with ArgoRobotInterface(cfg, mock=True, safety=SafetyConfig(disable_torque_on_exit=False)) as robot:
            plans = build_sysid_plan(robot, SysIdConfig(step_deg=15.0, ankle_step_deg=10.0))
            by_name = {p.joint_name: p for p in plans}

            # right_knee_pitch USD limit is [-15°, +65°] -> safe_lo=-12°, so ±15° shifts center to +3°
            knee = by_name["right_knee_pitch"]
            self.assertGreaterEqual(knee.center_deg - knee.step_amp_deg, knee.min_safe_deg - 0.1)
            self.assertLessEqual(knee.center_deg + knee.step_amp_deg, knee.max_safe_deg + 0.1)
            self.assertGreater(knee.center_deg, 0.0)

            # right_hip_roll USD limit is [-50°, +15°] -> center must shift negative for ±15°
            rhr = by_name["right_hip_roll"]
            self.assertLess(rhr.center_deg, 0.0)
            self.assertLessEqual(rhr.center_deg + rhr.step_amp_deg, rhr.max_safe_deg + 0.1)

            # Every planned +-step and +-sine target must be valid without clamping
            for p in plans:
                for offset in (-p.step_amp_deg, 0.0, +p.step_amp_deg, -p.sine_amp_deg, +p.sine_amp_deg):
                    robot.usd_rad_to_servo_deg(
                        {p.joint_name: math.radians(p.center_deg + offset)},
                        clamp=False,
                    )

    def test_run_actuator_sysid_dry_run_and_execute_saves_json_and_releases_torque(self) -> None:
        cfg = RobotConfig()
        imu = MockImu(cfg.imu, step_sleep=False)
        servos = MockServoBus(cfg.servos, torque_enabled=False)

        sysid_cfg = SysIdConfig(
            joints=("right_hip_pitch", "right_ankle_pitch"),
            step_deg=12.0,
            ankle_step_deg=8.0,
            sine_deg=10.0,
            ankle_sine_deg=6.0,
            sine_freqs_hz=(1.0, 2.0),
            control_hz=50.0,
            step_hold_s=0.04,
            sine_cycles=1.5,
            min_sine_duration_s=0.08,
            bus_probe_duration_s=0.04,
            settle_time_ms=0,
            include_traces=False,
        )

        with ArgoRobotInterface(cfg, imu=imu, servos=servos) as robot:
            buf_dry = io.StringIO()
            dry_report = run_actuator_sysid(robot, sysid_cfg, execute=False, out=buf_dry)
            self.assertFalse(dry_report.executed)
            self.assertEqual(len(dry_report.plans), 2)
            self.assertIn("DRY RUN", buf_dry.getvalue())
            self.assertTrue(all(not servos.state_for(sid).torque_enabled for sid in cfg.servos.servo_ids))

            with tempfile.TemporaryDirectory() as td:
                report_file = Path(td) / "actuator_sysid.json"
                buf_exec = io.StringIO()
                report = run_actuator_sysid(
                    robot,
                    sysid_cfg,
                    execute=True,
                    save_report=report_file,
                    out=buf_exec,
                )
                self.assertTrue(report.executed)
                self.assertFalse(report.aborted)
                self.assertIsNotNone(report.closed_loop_timing)
                self.assertEqual(len(report.joint_results), 2)
                self.assertIsNotNone(report.isaac_lab_summary)
                self.assertIsNotNone(report.isaac_lab_summary.direct_drive)
                self.assertIsNotNone(report.isaac_lab_summary.ankles)
                self.assertTrue(report_file.exists())

                payload = json.loads(report_file.read_text(encoding="utf-8"))
                self.assertEqual(len(payload["joint_results"]), 2)
                self.assertIn("isaac_lab_summary", payload)
                self.assertTrue(all(not servos.state_for(sid).torque_enabled for sid in cfg.servos.servo_ids))


if __name__ == "__main__":
    unittest.main()
