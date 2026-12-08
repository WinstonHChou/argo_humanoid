"""Tests for BNO085 IMU calibration, verification, tare, mounting, and DCD reset."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from argo_humanoid.calibration.imu import (
    apply_imu_tare,
    configure_imu_mounting,
    probe_imu,
    reset_imu_dcd,
    run_imu_calibration,
    verify_imu_calibration,
)
from argo_humanoid.config import ImuConfig
from argo_humanoid.imu import AccuracyLevel, MockImu
from argo_humanoid.math_utils import resolve_mounting_preset
from argo_humanoid.rl import PhysicalObservation


class TestImuCalibrationWorkflow(unittest.TestCase):
    def test_probe_reports_identity(self) -> None:
        buf = io.StringIO()
        with MockImu(step_sleep=False) as imu:
            info = probe_imu(imu, out=buf)
        self.assertIn("mock-bno085", info.backend)
        self.assertIn("BNO085 IMU Probe", buf.getvalue())

    def test_calibrate_6dof_reaches_high_and_saves_dcd_once(self) -> None:
        cfg = ImuConfig(transport="mock", mode="6dof", calibration_hz=20.0)
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            report_path = Path(td) / "imu_cal.json"
            with MockImu(
                cfg,
                initial_accuracy=AccuracyLevel.UNRELIABLE,
                ramp_cycles=5,
                step_sleep=False,
            ) as imu:
                report = run_imu_calibration(
                    imu,
                    cfg,
                    mode="6dof",
                    min_accuracy=AccuracyLevel.HIGH,
                    hold_ready_s=0.0,
                    auto_finish=True,
                    auto_save=True,
                    output_path=report_path,
                    print_interval_s=0.0,
                    out=buf,
                )
                self.assertEqual(imu.dcd_saves, 1)

            self.assertTrue(report.reached_target)
            self.assertTrue(report.dcd_saved_to_flash)
            self.assertEqual(report.achieved_accel_accuracy, "HIGH")
            self.assertEqual(report.achieved_gyro_accuracy, "HIGH")
            self.assertIsNone(report.achieved_mag_accuracy)
            self.assertTrue(report_path.exists())
            saved = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["mode"], "6dof")
            self.assertTrue(saved["dcd_saved_to_flash"])

    def test_calibrate_9dof_lock_mag_and_decline_save(self) -> None:
        cfg = ImuConfig(transport="mock", mode="9dof", calibration_hz=20.0)
        buf = io.StringIO()

        # Case 1: user confirms save with lock_mag_after_save=True
        with MockImu(
            cfg,
            initial_accuracy=AccuracyLevel.UNRELIABLE,
            ramp_cycles=6,
            step_sleep=False,
        ) as imu:
            report = run_imu_calibration(
                imu,
                cfg,
                mode="9dof",
                min_mag_accuracy=AccuracyLevel.HIGH,
                hold_ready_s=0.0,
                auto_finish=True,
                auto_save=False,
                lock_mag_after_save=True,
                confirm_fn=lambda _prompt: True,
                print_interval_s=0.0,
                out=buf,
            )
            self.assertEqual(imu.dcd_saves, 1)
            dyn = imu.get_dynamic_calibration()
            self.assertTrue(dyn.accel)
            self.assertTrue(dyn.gyro)
            self.assertFalse(dyn.mag)
        self.assertTrue(report.dcd_saved_to_flash)
        self.assertTrue(report.mag_locked_after_save)
        self.assertEqual(report.achieved_mag_accuracy, "HIGH")

        # Case 2: user declines saving DCD
        with MockImu(cfg, initial_accuracy=AccuracyLevel.HIGH, step_sleep=False) as imu:
            report_no = run_imu_calibration(
                imu,
                cfg,
                mode="9dof",
                hold_ready_s=0.0,
                auto_finish=True,
                auto_save=False,
                confirm_fn=lambda _prompt: False,
                print_interval_s=0.0,
                out=buf,
            )
            self.assertEqual(imu.dcd_saves, 0)
        self.assertFalse(report_no.dcd_saved_to_flash)

    def test_verify_passes_on_healthy_calibrated_imu(self) -> None:
        cfg = ImuConfig(transport="mock", mode="6dof", stream_hz=20.0)
        buf = io.StringIO()
        with MockImu(cfg, initial_accuracy=AccuracyLevel.HIGH, step_sleep=False) as imu:
            # Start in BNO085 factory boot default (gyro=False, mag=True)
            imu.set_dynamic_calibration(accel=True, gyro=False, mag=True)
            result = verify_imu_calibration(
                imu,
                cfg,
                duration_s=0.02,
                min_accuracy=AccuracyLevel.MEDIUM,
                out=buf,
            )
            dyn = imu.get_dynamic_calibration()
            obs = PhysicalObservation.from_imu_snapshot(imu.snapshot("6dof"))
        self.assertTrue(result.passed)
        self.assertTrue(dyn.accel)
        self.assertTrue(dyn.gyro)
        self.assertFalse(dyn.mag)
        check_names = {c.name for c in result.checks}
        self.assertIn("orientation_accuracy", check_names)
        self.assertGreater(result.fresh_samples, 0)
        self.assertAlmostEqual(obs.projected_gravity[2], -1.0, places=2)

    def test_verify_fails_on_low_accuracy_or_bus_errors(self) -> None:
        cfg = ImuConfig(transport="mock", mode="6dof")
        buf = io.StringIO()
        with MockImu(
            cfg,
            initial_accuracy=AccuracyLevel.LOW,
            simulated_read_errors=3,
            step_sleep=False,
        ) as imu:
            result = verify_imu_calibration(
                imu,
                cfg,
                duration_s=0.02,
                min_accuracy=AccuracyLevel.MEDIUM,
                max_bus_errors=0,
                out=buf,
            )
        self.assertFalse(result.passed)
        failed_names = {c.name for c in result.checks if not c.passed}
        self.assertIn("accel_accuracy", failed_names)
        self.assertIn("bus_health", failed_names)

    def test_tare_mounting_and_reset_dcd(self) -> None:
        buf = io.StringIO()
        with MockImu(step_sleep=False) as imu:
            apply_imu_tare(imu, x=True, y=True, z=True, basis="game_rotation_vector", persist=True, out=buf)
            self.assertEqual(imu.tare_count, 1)
            self.assertTrue(imu.tare_persisted)

            apply_imu_tare(imu, clear=True, out=buf)
            self.assertFalse(imu.tare_persisted)

            q = resolve_mounting_preset("argo")
            written = configure_imu_mounting(imu, q, out=buf)
            self.assertEqual(written, (0.5, 0.5, 0.5, 0.5))
            # Hub FRS 0x2D3E must receive the CEVA internal-axis remapped quaternion
            self.assertEqual(imu.get_sensor_orientation(), (0.5, -0.5, -0.5, 0.5))
            readback = configure_imu_mounting(imu, None, out=buf)
            assert readback is not None
            for a, b in zip(q, readback, strict=True):
                self.assertAlmostEqual(a, b, places=5)

            # Probe should report OK against default Argo config, and MISMATCH against identity
            ok_buf = io.StringIO()
            probe_imu(imu, config=ImuConfig(transport="mock"), out=ok_buf)
            self.assertIn("Mounting Match: OK", ok_buf.getvalue())

            bad_buf = io.StringIO()
            probe_imu(
                imu,
                config=ImuConfig(
                    transport="mock",
                    sensor_axes_in_body=None,
                    mounting_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                ),
                out=bad_buf,
            )
            self.assertIn("Mounting Match: MISMATCH", bad_buf.getvalue())

            self.assertFalse(reset_imu_dcd(imu, force=False, confirm_fn=lambda _: False, out=buf))
            self.assertEqual(imu.dcd_clears, 0)
            self.assertTrue(reset_imu_dcd(imu, force=False, confirm_fn=lambda _: True, out=buf))
            self.assertEqual(imu.dcd_clears, 1)


if __name__ == "__main__":
    unittest.main()
