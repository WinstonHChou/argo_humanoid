"""Unit tests for ArgoRobotInterface (unified IMU + 10-DOF USD/RL joint-space bridge)."""

from __future__ import annotations

import math
import time
import unittest

from argo_humanoid.ankle_kinematics import DEFAULT_ANKLE_KINEMATICS
from argo_humanoid.config import RobotConfig
from argo_humanoid.imu import MockImu
from argo_humanoid.math_utils import euler_deg_to_quat
from argo_humanoid.rl import (
    USD_JOINT_ORDER,
    ArgoRobotInterface,
    SafetyConfig,
    SafetyViolation,
)
from argo_humanoid.servos import MockServoBus


class TestArgoRobotInterface(unittest.TestCase):
    def test_observation_home_and_policy_vector_shape(self) -> None:
        cfg = RobotConfig()
        with ArgoRobotInterface(cfg, mock=True) as robot:
            obs = robot.read_observation(check_safety=True)
            self.assertEqual(obs.joint_names, USD_JOINT_ORDER)
            self.assertEqual(len(obs.joint_pos_rad), 10)
            self.assertEqual(len(obs.joint_vel_rad_s), 10)
            self.assertEqual(len(obs.raw_servo_deg), 10)
            self.assertLess(obs.tilt_deg, 1.0)
            for val in obs.joint_pos_rad:
                self.assertAlmostEqual(val, 0.0, places=5)
            # Standard Isaac Lab proprioception vector: 3 + 3 + 10 + 10 = 26
            vec = obs.to_policy_vector()
            self.assertEqual(len(vec), 26)
            self.assertEqual(len(obs.to_policy_vector(include_lin_acc=True)), 29)

    def test_custom_joint_order_and_usd_roundtrip_including_ankles(self) -> None:
        # Use a breadth-first Isaac Lab style joint order (interleaved left/right)
        custom_order = (
            "left_hip_pitch",
            "right_hip_pitch",
            "left_hip_roll",
            "right_hip_roll",
            "left_knee_pitch",
            "right_knee_pitch",
            "left_ankle_pitch",
            "right_ankle_pitch",
            "left_ankle_roll",
            "right_ankle_roll",
        )
        cfg = RobotConfig()
        imu = MockImu(cfg.imu)
        servos = MockServoBus(cfg.servos, torque_enabled=True)

        with ArgoRobotInterface(
            cfg,
            imu=imu,
            servos=servos,
            joint_names=custom_order,
            safety=SafetyConfig(max_step_rad=None, disable_torque_on_exit=True),
        ) as robot:
            targets_deg = {
                "left_hip_pitch": -30.0,
                "right_hip_pitch": -30.0,
                "left_hip_roll": 10.0,
                "right_hip_roll": -10.0,
                "left_knee_pitch": 45.0,
                "right_knee_pitch": 45.0,
                "left_ankle_pitch": -15.0,
                "right_ankle_pitch": -15.0,
                "left_ankle_roll": 8.0,
                "right_ankle_roll": -8.0,
            }
            targets_rad = [math.radians(targets_deg[name]) for name in custom_order]
            summary = robot.send_joint_targets_rad(targets_rad, time_ms=0, apply_slew_limit=False)
            self.assertEqual(summary.clamped_joints, ())
            self.assertEqual(summary.slew_limited_joints, ())

            # Verify direct-drive sign mapping on raw servos:
            # right_hip_pitch -30° -> 120 + (-1)*(-30) = 150°; left_hip_pitch -30° -> 120 + (+1)*(-30) = 90°
            self.assertAlmostEqual(servos.state_for(15).angle_deg, 150.0, places=3)
            self.assertAlmostEqual(servos.state_for(25).angle_deg, 90.0, places=3)
            # knees +45° -> 120 + (-1)*(+45) = 75°
            self.assertAlmostEqual(servos.state_for(13).angle_deg, 75.0, places=3)
            self.assertAlmostEqual(servos.state_for(23).angle_deg, 75.0, places=3)
            # coupled right ankle (-15°, -8°) matches exact closed-form IK
            exp_r_lo, exp_r_hi = DEFAULT_ANKLE_KINEMATICS.inverse_kinematics_deg(-15.0, -8.0)
            self.assertAlmostEqual(servos.state_for(11).angle_deg, exp_r_lo, places=3)
            self.assertAlmostEqual(servos.state_for(12).angle_deg, exp_r_hi, places=3)

            # Read back observation and verify 10-DOF USD roundtrip matches exact targets
            obs = robot.read_observation()
            self.assertEqual(obs.joint_names, custom_order)
            for name, pos_rad in obs.joint_pos_dict().items():
                self.assertAlmostEqual(math.degrees(pos_rad), targets_deg[name], places=3)

        # disable_torque_on_exit=True must leave all servos limp after exiting context manager
        self.assertTrue(all(not servos.state_for(sid).torque_enabled for sid in cfg.servos.servo_ids))

    def test_velocity_estimation_and_slew_limit_and_ankle_radial_projection(self) -> None:
        cfg = RobotConfig()
        imu = MockImu(cfg.imu)
        servos = MockServoBus(cfg.servos, torque_enabled=True)

        with ArgoRobotInterface(
            cfg,
            imu=imu,
            servos=servos,
            vel_filter_alpha=1.0,
            safety=SafetyConfig(max_step_rad=math.radians(10.0), clamp_to_limits=True),
        ) as robot:
            obs0 = robot.read_observation()
            self.assertEqual(obs0.joint_vel_rad_s, (0.0,) * 10)

            # Request a +40° knee jump -> slew-limited to +10°
            time.sleep(0.01)
            cmd = robot.send_joint_targets_rad({"right_knee_pitch": math.radians(40.0)}, time_ms=0)
            self.assertIn("right_knee_pitch", cmd.slew_limited_joints)
            idx_kp = robot.joint_names.index("right_knee_pitch")
            self.assertAlmostEqual(math.degrees(cmd.applied_rad[idx_kp]), 10.0, places=3)

            obs1 = robot.read_observation()
            vel_kp = obs1.joint_vel_dict()["right_knee_pitch"]
            self.assertGreater(vel_kp, 0.0)

            # Request unreachable extreme ankle corner (-25°, +20°) -> radially projected safely inside limits
            servo_deg, applied_rad, clamped = robot.usd_rad_to_servo_deg(
                {"right_ankle_pitch": math.radians(-25.0), "right_ankle_roll": math.radians(20.0)},
                clamp=True,
            )
            self.assertIn("right_ankle_pitch", clamped)
            self.assertIn("right_ankle_roll", clamped)
            # Resulting motor targets must sit strictly inside servo 11 & 12 limits
            j11 = cfg.servos.joint_by_id(11)
            j12 = cfg.servos.joint_by_id(12)
            self.assertTrue(j11.min_deg <= servo_deg[0] <= j11.max_deg)
            self.assertTrue(j12.min_deg <= servo_deg[1] <= j12.max_deg)
            self.assertLess(applied_rad["right_ankle_pitch"], 0.0)
            self.assertGreater(applied_rad["right_ankle_roll"], 0.0)

    def test_tilt_safety_trips_emergency_stop(self) -> None:
        cfg = RobotConfig()
        # Tilt body 60° in pitch (> 45° safety cutoff)
        tilted_q = euler_deg_to_quat(0.0, 60.0, 0.0)
        imu = MockImu(cfg.imu, true_quat_wxyz=tilted_q)
        servos = MockServoBus(cfg.servos, torque_enabled=True)

        with ArgoRobotInterface(
            cfg,
            imu=imu,
            servos=servos,
            safety=SafetyConfig(max_tilt_deg=45.0),
        ) as robot:
            with self.assertRaises(SafetyViolation):
                robot.read_observation(check_safety=True)
            self.assertGreaterEqual(servos.stop_calls, 1)
            self.assertTrue(all(not servos.state_for(sid).torque_enabled for sid in cfg.servos.servo_ids))

            # Subsequent commands must remain blocked until fault cleared via set_torque(True)
            with self.assertRaises(SafetyViolation):
                robot.send_joint_targets_rad([0.0] * 10, time_ms=0, check_safety=False)

    def test_loop_benchmark_reports_timing_and_zero_errors(self) -> None:
        cfg = RobotConfig()
        with ArgoRobotInterface(cfg, mock=True, safety=SafetyConfig(disable_torque_on_exit=False)) as robot:
            res = robot.benchmark_loop(duration_s=0.05, target_hz=50.0)
            self.assertGreater(res.samples, 5)
            self.assertGreater(res.achieved_hz, 50.0)
            self.assertEqual(res.warnings, [])
            self.assertGreaterEqual(res.p95_total_ms, res.p50_total_ms)

    def test_open_inspects_servos_before_imu_and_retries_transient_i2c_error(self) -> None:
        cfg = RobotConfig()
        events: list[str] = []

        class TrackingServos(MockServoBus):
            def open(self) -> None:
                events.append("servo_open")
                super().open()

            def inspect_all(self):
                events.append("servo_inspect")
                return super().inspect_all()

        class FlakyFirstOpenImu(MockImu):
            def __init__(self, imu_cfg) -> None:
                super().__init__(imu_cfg, step_sleep=False)
                self.open_attempts = 0

            def open(self) -> None:
                self.open_attempts += 1
                events.append(f"imu_open_{self.open_attempts}")
                if self.open_attempts == 1:
                    raise OSError(121, "I2C SHTP header read: Remote I/O error")
                super().open()

        imu = FlakyFirstOpenImu(cfg.imu)
        servos = TrackingServos(cfg.servos)
        with ArgoRobotInterface(cfg, imu=imu, servos=servos) as robot:
            obs = robot.read_observation()
            self.assertEqual(len(obs.joint_pos_rad), 10)

        self.assertEqual(imu.open_attempts, 2)
        self.assertLess(events.index("servo_inspect"), events.index("imu_open_1"))

    def test_background_imu_thread_drains_continuously_and_surfaces_errors(self) -> None:
        cfg = RobotConfig()

        class FaultableImu(MockImu):
            def __init__(self, imu_cfg) -> None:
                super().__init__(imu_cfg, step_sleep=True)
                self.fail_now = False

            def service(self, timeout_ms: int = 5) -> None:
                if self.fail_now:
                    raise OSError(110, "HINTN continuation-read deadline")
                super().service(timeout_ms=timeout_ms)

        imu = FaultableImu(cfg.imu)
        servos = MockServoBus(cfg.servos, torque_enabled=True)
        with ArgoRobotInterface(cfg, imu=imu, servos=servos, use_imu_thread=True) as robot:
            cycles_before = imu.health().service_cycles
            time.sleep(0.06)
            cycles_after = imu.health().service_cycles
            self.assertGreater(cycles_after, cycles_before + 2)

            imu.fail_now = True
            time.sleep(0.03)
            with self.assertRaises(RuntimeError):
                robot.read_observation(check_safety=True)
            self.assertGreaterEqual(servos.stop_calls, 1)

    def test_transient_servo_nan_holds_last_valid_and_sustained_drops_estop(self) -> None:
        cfg = RobotConfig()

        class GlitchyServos(MockServoBus):
            def __init__(self, scfg) -> None:
                super().__init__(scfg, torque_enabled=True)
                self.drop_id11 = False

            def read_angles_deg(self, *, poll_hardware: bool = True) -> list[float]:
                vals = super().read_angles_deg(poll_hardware=poll_hardware)
                if self.drop_id11:
                    vals[0] = math.nan
                return vals

        servos = GlitchyServos(cfg.servos)
        with ArgoRobotInterface(
            cfg,
            imu=MockImu(cfg.imu, step_sleep=False),
            servos=servos,
            safety=SafetyConfig(max_consecutive_servo_drops=2),
        ) as robot:
            # Move right ankle to -10° pitch first
            robot.send_joint_targets_rad(
                {"right_ankle_pitch": math.radians(-10.0)},
                time_ms=0,
                apply_slew_limit=False,
                check_safety=False,
            )
            obs_ok = robot.read_observation(check_safety=True)
            self.assertAlmostEqual(
                obs_ok.joint_pos_dict()["right_ankle_pitch"],
                math.radians(-10.0),
                places=3,
            )
            self.assertEqual(obs_ok.servo_fresh, (True,) * 10)
            self.assertEqual(obs_ok.joint_fresh, (True,) * 10)
            self.assertIsNotNone(obs_ok.imu_age_ms)
            assert obs_ok.imu_age_ms is not None
            self.assertGreaterEqual(obs_ok.imu_age_ms, 0.0)

            # Transient single-packet drop on ID 11 -> obs stays finite & holds -10°
            servos.drop_id11 = True
            obs_drop1 = robot.read_observation(check_safety=True)
            self.assertTrue(all(math.isfinite(x) for x in obs_drop1.joint_pos_rad))
            self.assertAlmostEqual(
                obs_drop1.joint_pos_dict()["right_ankle_pitch"],
                math.radians(-10.0),
                places=3,
            )
            self.assertTrue(math.isnan(obs_drop1.raw_servo_deg[0]))
            self.assertFalse(obs_drop1.servo_fresh[0])
            self.assertTrue(all(obs_drop1.servo_fresh[1:]))
            jf_map = dict(zip(obs_drop1.joint_names, obs_drop1.joint_fresh, strict=True))
            self.assertFalse(jf_map["right_ankle_pitch"])
            self.assertFalse(jf_map["right_ankle_roll"])
            self.assertTrue(jf_map["left_ankle_pitch"])
            self.assertEqual(robot.servo_read_drops, 1)

            # Second consecutive drop is still within limit (<= 2)
            robot.read_observation(check_safety=True)
            # Third consecutive drop (> 2) must trip emergency stop
            with self.assertRaises(SafetyViolation):
                robot.read_observation(check_safety=True)
            self.assertGreaterEqual(servos.stop_calls, 1)

    def test_single_servo_drop_does_not_spike_raw_dq_dt(self) -> None:
        cfg = RobotConfig()

        class DropOnceKneeServos(MockServoBus):
            def __init__(self, scfg) -> None:
                super().__init__(scfg, torque_enabled=True)
                self.drop_knee = False

            def read_angles_deg(self, *, poll_hardware: bool = True) -> list[float]:
                vals = super().read_angles_deg(poll_hardware=poll_hardware)
                if self.drop_knee:
                    # Bus index 2 is ID 13 (right_knee_pitch)
                    vals[2] = math.nan
                return vals

        servos = DropOnceKneeServos(cfg.servos)
        with ArgoRobotInterface(
            cfg,
            imu=MockImu(cfg.imu, step_sleep=False),
            servos=servos,
            vel_filter_alpha=1.0,
            use_imu_thread=False,
            safety=SafetyConfig(max_step_rad=None, max_consecutive_servo_drops=3),
        ) as robot:
            # Constant ramp of +0.5 rad/s: 0.0 -> 0.015 (dropped) -> 0.030 (fresh)
            robot.send_joint_targets_rad({"right_knee_pitch": 0.0}, time_ms=0, apply_slew_limit=False)
            robot.read_observation()

            time.sleep(0.03)
            robot.send_joint_targets_rad({"right_knee_pitch": 0.015}, time_ms=0, apply_slew_limit=False)
            servos.drop_knee = True
            obs_dropped = robot.read_observation()
            # Held velocity during drop (0.0 from initial tick), no NaN
            self.assertAlmostEqual(obs_dropped.joint_vel_dict()["right_knee_pitch"], 0.0, places=5)

            time.sleep(0.03)
            robot.send_joint_targets_rad({"right_knee_pitch": 0.030}, time_ms=0, apply_slew_limit=False)
            servos.drop_knee = False
            obs_recovered = robot.read_observation()
            vel_rec = obs_recovered.joint_vel_dict()["right_knee_pitch"]
            # True average velocity over ~0.06s is ~0.5 rad/s (not ~1.0 rad/s 2x spike!)
            self.assertGreater(vel_rec, 0.30)
            self.assertLess(vel_rec, 0.65)


if __name__ == "__main__":
    unittest.main()
