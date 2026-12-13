"""Unit tests for RobotConfig, ImuConfig, and ServoBusConfig."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from argo_humanoid.config import (
    ImuConfig,
    JointSpec,
    RobotConfig,
    ServoBusConfig,
    default_argo_joints,
    default_config_path,
    load_robot_config,
)
from argo_humanoid.servos import joint_rad_to_servo_deg, servo_deg_to_joint_rad


class TestConfig(unittest.TestCase):
    def test_jetson_imu_defaults(self) -> None:
        cfg = ImuConfig()
        self.assertEqual(cfg.transport, "i2c")
        self.assertEqual(cfg.device_path, "/dev/i2c-7")
        self.assertEqual(cfg.address, 0x4A)
        self.assertEqual(cfg.gpio_chip_path, "/dev/gpiochip0")
        self.assertEqual(cfg.hintn_line_offset, 105)
        self.assertEqual(cfg.nrst_line_offset, 106)
        self.assertFalse(cfg.reset_open_drain)
        self.assertTrue(cfg.hardware_reset_on_open)
        self.assertEqual(cfg.calibration_interval_us, 50_000)
        self.assertEqual(cfg.mounting_position_m, (0.01682, 0.0, 0.0))
        self.assertEqual(cfg.sensor_axes_in_body, ("left", "up", "forward"))
        self.assertEqual(cfg.mounting_quat_wxyz, (0.5, 0.5, 0.5, 0.5))
        self.assertEqual(cfg.frs_orientation_wxyz, (0.5, -0.5, -0.5, 0.5))

    def test_external_reset_disables_hardware_reset(self) -> None:
        cfg = ImuConfig(nrst_line_offset=-1)
        self.assertFalse(cfg.hardware_reset_on_open)

    def test_default_joints_match_argo_topology(self) -> None:
        joints = default_argo_joints()
        self.assertEqual(len(joints), 10)
        self.assertEqual(
            [j.servo_id for j in joints],
            [11, 12, 13, 14, 15, 21, 22, 23, 24, 25],
        )
        self.assertTrue(all(j.name.startswith("right_") and j.urdf_joint.startswith("right_") for j in joints[:5]))
        self.assertTrue(all(j.name.startswith("left_") and j.urdf_joint.startswith("left_") for j in joints[5:]))
        self.assertTrue(all(j.home_deg == 120.0 for j in joints))
        self.assertEqual(
            [j.sign for j in joints if j.servo_id in (13, 14, 15, 23, 24, 25)],
            [1, 1, 1, 1, 1, -1],
        )

    def test_repo_robot_json_loads(self) -> None:
        path = default_config_path()
        self.assertTrue(path.exists(), f"Expected config at {path}")
        cfg = load_robot_config(path)
        self.assertEqual(cfg.name, "argo_humanoid")
        self.assertEqual(cfg.rl_task, "ArgoHumanoidRl-Locomotion-Argo")
        self.assertEqual(cfg.imu.address, 0x4A)
        self.assertEqual(cfg.imu.mounting_position_m, (0.01682, 0.0, 0.0))
        self.assertEqual(cfg.imu.sensor_axes_in_body, ("left", "up", "forward"))
        self.assertEqual(cfg.imu.mounting_quat_wxyz, (0.5, 0.5, 0.5, 0.5))
        self.assertEqual(cfg.imu.frs_orientation_wxyz, (0.5, -0.5, -0.5, 0.5))
        self.assertEqual(len(cfg.servos.joints), 10)
        self.assertEqual(cfg.servos.joint_by_id(15).name, "right_hip_pitch")
        self.assertEqual(cfg.servos.joint_by_id(15).sign, 1)
        self.assertEqual(cfg.servos.joint_by_id(25).name, "left_hip_pitch")
        self.assertEqual(cfg.servos.joint_by_id(25).sign, -1)

    def test_roundtrip_save_and_load(self) -> None:
        cfg = RobotConfig(
            imu=ImuConfig(mode="9dof", calibration_hz=15.0, mounting_quat_wxyz=(0.0, 0.0, 0.0, 1.0)),
            servos=ServoBusConfig(device="/dev/ttyUSB0"),
        )
        with tempfile.TemporaryDirectory() as td:
            out = cfg.save(Path(td) / "robot.json")
            reloaded = RobotConfig.load(out)
        self.assertEqual(reloaded.imu.mode, "9dof")
        self.assertEqual(reloaded.imu.calibration_hz, 15.0)
        self.assertEqual(reloaded.servos.device, "/dev/ttyUSB0")
        self.assertEqual(len(reloaded.servos.joints), 10)

    def test_joint_rad_deg_roundtrip_and_limits(self) -> None:
        joint = JointSpec(
            name="left_knee_pitch",
            urdf_joint="left_knee_pitch",
            servo_id=23,
            home_deg=120.0,
            sign=-1,
            offset_deg=2.5,
            min_deg=30.0,
            max_deg=210.0,
        )
        deg = joint_rad_to_servo_deg(joint, 0.5)
        recovered = servo_deg_to_joint_rad(joint, deg)
        self.assertAlmostEqual(recovered, 0.5, places=6)
        with self.assertRaises(ValueError):
            joint_rad_to_servo_deg(joint, 3.0)


if __name__ == "__main__":
    unittest.main()
