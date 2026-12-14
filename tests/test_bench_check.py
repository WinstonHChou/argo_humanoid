"""Unit tests for bench SysID check (IMU noise/skew, loaded holding sag, stiffness k_p, Vin droop)."""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from argo_humanoid.calibration import (
    BenchCheckConfig,
    compute_stiffness_estimate,
    run_bench_check,
)
from argo_humanoid.config import RobotConfig
from argo_humanoid.imu import MockImu
from argo_humanoid.rl import ArgoRobotInterface, SafetyConfig
from argo_humanoid.servos import MockServoBus
from argo_humanoid.servos.types import ServoTelemetrySample


class _SagAndDroopMockServoBus(MockServoBus):
    """Mock servo bus that injects a deterministic angle sag and Vin droop under load."""

    def __init__(self, *args, droop_mv: int = 350, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.droop_mv = droop_mv
        self.sag_by_servo_id_deg: dict[int, float] = {}

    def read_angles_deg(self, *, poll_hardware: bool = True) -> list[float]:
        angles = super().read_angles_deg(poll_hardware=poll_hardware)
        out: list[float] = []
        for j, ang in zip(self.config.joints, angles, strict=True):
            st = self.state_for(j.servo_id)
            sag = self.sag_by_servo_id_deg.get(j.servo_id, 0.0) if st.torque_enabled else 0.0
            out.append(ang + sag)
        return out

    def read_telemetry(self) -> list[ServoTelemetrySample]:
        samples = super().read_telemetry()
        out: list[ServoTelemetrySample] = []
        for s in samples:
            st = self.state_for(s.servo_id)
            vin = s.vin_mv - (self.droop_mv if st.torque_enabled else 0)
            out.append(
                ServoTelemetrySample(
                    servo_id=s.servo_id,
                    joint_name=s.joint_name,
                    angle_deg=s.angle_deg,
                    vin_mv=vin,
                    temp_c=s.temp_c,
                    valid=s.valid,
                )
            )
        return out


class TestBenchCheck(unittest.TestCase):
    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            BenchCheckConfig(duration_s=0.0)
        with self.assertRaises(ValueError):
            BenchCheckConfig(stiffness_joint="right_knee_pitch", load_kg=0.5)
        with self.assertRaises(ValueError):
            BenchCheckConfig(stiffness_joint="not_a_joint", load_kg=0.5, lever_m=0.15)
        with self.assertRaises(ValueError):
            BenchCheckConfig(joint_overrides_rad={"bad_joint": 0.1})

    def test_compute_stiffness_estimate_differential_and_quantization_floor(self) -> None:
        # 0.5 kg at 0.20 m -> tau = 0.980665 N*m
        # Unloaded deadband = -0.5 deg, loaded = -2.5 deg -> net deflection = +2.0 deg
        est = compute_stiffness_estimate(
            joint_name="right_knee_pitch",
            load_kg=0.5,
            lever_m=0.20,
            commanded_deg=0.0,
            unloaded_deg=-0.5,
            loaded_deg=-2.5,
        )
        self.assertEqual(est.method, "differential_unloaded_vs_loaded")
        self.assertFalse(est.is_lower_bound)
        self.assertAlmostEqual(est.applied_torque_nm, 0.5 * 9.80665 * 0.20, places=6)
        self.assertAlmostEqual(est.net_deflection_deg or 0.0, 2.0, places=6)
        self.assertAlmostEqual(est.kp_nm_per_rad, est.applied_torque_nm / math.radians(2.0), places=4)

        # Direct cmd - meas without unloaded baseline
        est_dir = compute_stiffness_estimate(
            joint_name="right_knee_pitch",
            load_kg=0.5,
            lever_m=0.20,
            commanded_deg=0.0,
            loaded_deg=-2.5,
        )
        self.assertEqual(est_dir.method, "direct_cmd_minus_meas")
        self.assertAlmostEqual(
            est_dir.kp_nm_per_rad, est_dir.applied_torque_nm / math.radians(2.5), places=4
        )

        # Sub-tick deflection (< 0.24 deg) -> lower bound
        est_lb = compute_stiffness_estimate(
            joint_name="right_knee_pitch",
            load_kg=0.2,
            lever_m=0.10,
            commanded_deg=0.0,
            unloaded_deg=0.0,
            loaded_deg=-0.05,
        )
        self.assertTrue(est_lb.is_lower_bound)
        self.assertAlmostEqual(
            est_lb.kp_nm_per_rad,
            est_lb.applied_torque_nm / math.radians(0.24),
            places=4,
        )

    def test_read_only_bench_check_and_json_export(self) -> None:
        cfg = RobotConfig()
        imu = MockImu(cfg.imu, step_sleep=False)
        servos = MockServoBus(cfg.servos, torque_enabled=False)
        buf = io.StringIO()

        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "bench_check.json"
            with ArgoRobotInterface(
                cfg,
                imu=imu,
                servos=servos,
                use_imu_thread=False,
                safety=SafetyConfig(disable_torque_on_exit=False),
            ) as robot:
                report = run_bench_check(
                    robot,
                    BenchCheckConfig(duration_s=0.08, sample_hz=50.0),
                    execute=False,
                    save_report=out_path,
                    out=buf,
                )

            self.assertEqual(report.mode, "read_only")
            self.assertFalse(report.executed)
            self.assertFalse(report.aborted)
            self.assertIsNotNone(report.imu)
            assert report.imu is not None
            self.assertGreaterEqual(report.imu.samples, 3)
            self.assertAlmostEqual(report.imu.projected_gravity.mean[2], -1.0, places=2)
            self.assertIsNotNone(report.joint_vel_noise)
            self.assertIsNotNone(report.power_unloaded)
            assert report.power_unloaded is not None
            self.assertEqual(report.power_unloaded.valid_servos, 10)
            self.assertIsNone(report.power_loaded)
            self.assertEqual(len(report.joints), 10)
            self.assertTrue(out_path.exists())
            parsed = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["mode"], "read_only")
            self.assertIn("imu", parsed)

    def test_pose_without_execute_runs_dry_run_preview(self) -> None:
        cfg = RobotConfig()
        imu = MockImu(cfg.imu, step_sleep=False)
        servos = MockServoBus(cfg.servos, torque_enabled=False)
        buf = io.StringIO()

        with ArgoRobotInterface(
            cfg,
            imu=imu,
            servos=servos,
            use_imu_thread=False,
            safety=SafetyConfig(disable_torque_on_exit=False),
        ) as robot:
            report = run_bench_check(
                robot,
                BenchCheckConfig(pose="crouch", duration_s=0.05, sample_hz=50.0),
                execute=False,
                out=buf,
            )

        self.assertEqual(report.mode, "dry_run")
        self.assertFalse(report.executed)
        self.assertTrue(all(not servos.state_for(sid).torque_enabled for sid in cfg.servos.servo_ids))

    def test_active_hold_measures_sag_voltage_droop_and_two_stage_stiffness(self) -> None:
        cfg = RobotConfig()
        imu = MockImu(cfg.imu, step_sleep=False)
        servos = _SagAndDroopMockServoBus(cfg.servos, torque_enabled=False, droop_mv=350)
        # Servo 13 is right_knee_pitch (DIRECT_DRIVE_USD_SIGN = -1):
        # +0.5 deg raw servo offset = -0.5 deg USD deadband before load
        servos.sag_by_servo_id_deg[13] = 0.5
        buf = io.StringIO()

        def apply_weight(_prompt: str) -> str:
            # Adding external weight deflects right_knee_pitch by an additional -2.0 deg USD
            # (+2.0 deg raw on servo 13 since USD sign is -1)
            servos.sag_by_servo_id_deg[13] = 2.5
            return ""

        with ArgoRobotInterface(
            cfg,
            imu=imu,
            servos=servos,
            use_imu_thread=False,
            safety=SafetyConfig(disable_torque_on_exit=True),
        ) as robot:
            report = run_bench_check(
                robot,
                BenchCheckConfig(
                    pose="crouch",
                    duration_s=0.06,
                    sample_hz=50.0,
                    move_time_ms=0,
                    settle_s=0.0,
                    baseline_duration_s=0.04,
                    stiffness_joint="right_knee_pitch",
                    load_kg=0.5,
                    lever_m=0.20,
                    two_stage_load=True,
                ),
                execute=True,
                yes=False,
                out=buf,
                input_fn=apply_weight,
            )

        self.assertEqual(report.mode, "active_hold")
        self.assertTrue(report.executed)
        self.assertAlmostEqual(report.voltage_droop_mv or 0.0, 350.0, places=1)
        self.assertIsNotNone(report.stiffness)
        assert report.stiffness is not None
        self.assertEqual(report.stiffness.method, "differential_unloaded_vs_loaded")
        self.assertAlmostEqual(report.stiffness.net_deflection_deg or 0.0, 2.0, places=2)
        expected_kp = (0.5 * 9.80665 * 0.20) / math.radians(2.0)
        self.assertAlmostEqual(report.stiffness.kp_nm_per_rad, expected_kp, places=1)

        knee_entry = next(j for j in report.joints if j.joint_name == "right_knee_pitch")
        self.assertAlmostEqual(knee_entry.commanded_deg or 0.0, 55.0, places=2)
        self.assertAlmostEqual(knee_entry.sag_deg or 0.0, 2.5, places=2)
        # Torque must be disabled on exit by default
        self.assertTrue(all(not servos.state_for(sid).torque_enabled for sid in cfg.servos.servo_ids))


if __name__ == "__main__":
    unittest.main()
