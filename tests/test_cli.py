"""End-to-end CLI tests using the software MockImu backend."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from argo_humanoid.cli import main


class TestCli(unittest.TestCase):
    def test_config_show(self) -> None:
        self.assertEqual(main(["config", "show"]), 0)

    def test_imu_probe_mock(self) -> None:
        self.assertEqual(main(["imu", "probe", "--mock"]), 0)

    def test_imu_calibrate_and_verify_mock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "imu_cal.json"
            rc = main(
                [
                    "imu",
                    "calibrate",
                    "--mock",
                    "--mode",
                    "6dof",
                    "--hold-ready-s",
                    "0.0",
                    "--auto-finish",
                    "--yes",
                    "--output",
                    str(out_file),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_file.exists())
            data = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertTrue(data["dcd_saved_to_flash"])

        rc_verify = main(
            ["imu", "verify", "--mock", "--mode", "6dof", "--duration", "0.05"]
        )
        self.assertEqual(rc_verify, 0)

    def test_imu_mounting_save_config_mock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_copy = Path(td) / "robot.json"
            from argo_humanoid.config import RobotConfig

            RobotConfig().save(cfg_copy)
            rc = main(
                [
                    "--config",
                    str(cfg_copy),
                    "imu",
                    "mounting",
                    "--mock",
                    "--preset",
                    "z90",
                    "--save-config",
                ]
            )
            self.assertEqual(rc, 0)
            updated = RobotConfig.load(cfg_copy)
            self.assertAlmostEqual(updated.imu.mounting_quat_wxyz[0], 0.70710678, places=4)
            self.assertAlmostEqual(updated.imu.mounting_quat_wxyz[3], 0.70710678, places=4)

            rc_axes = main(
                [
                    "--config",
                    str(cfg_copy),
                    "imu",
                    "mounting",
                    "--mock",
                    "--axes",
                    "left",
                    "up",
                    "forward",
                    "--save-config",
                ]
            )
            self.assertEqual(rc_axes, 0)
            updated2 = RobotConfig.load(cfg_copy)
            self.assertEqual(updated2.imu.sensor_axes_in_body, ("left", "up", "forward"))
            self.assertEqual(updated2.imu.mounting_quat_wxyz, (0.5, 0.5, 0.5, 0.5))
            self.assertEqual(updated2.imu.frs_orientation_wxyz, (0.5, -0.5, -0.5, 0.5))

            rc_apply = main(["--config", str(cfg_copy), "imu", "mounting", "--mock", "--apply-config"])
            self.assertEqual(rc_apply, 0)

    def test_imu_tare_and_reset_dcd_mock(self) -> None:
        self.assertEqual(main(["imu", "tare", "--mock", "--axes", "xyz", "--persist"]), 0)
        self.assertEqual(main(["imu", "reset-dcd", "--mock", "--yes"]), 0)

    def test_servo_cli_mock(self) -> None:
        self.assertEqual(main(["servo", "scan", "--mock"]), 0)
        self.assertEqual(main(["servo", "probe", "--mock"]), 0)
        self.assertEqual(main(["servo", "verify", "--mock", "--benchmark-samples", "2"]), 0)
        self.assertEqual(main(["servo", "monitor", "--mock", "--duration", "0.01", "--hz", "100"]), 0)
        self.assertEqual(main(["servo", "torque", "--mock", "--on"]), 0)
        self.assertEqual(main(["servo", "torque", "--mock", "--off", "--ids", "15", "25"]), 0)
        self.assertEqual(main(["servo", "stop", "--mock"]), 0)
        self.assertEqual(main(["servo", "pose", "--mock", "--crouch"]), 0)
        self.assertEqual(main(["servo", "pose", "--mock", "--home", "--execute"]), 0)
        self.assertEqual(main(["servo", "jog", "--mock", "--id", "15", "--delta", "5"]), 0)
        self.assertEqual(main(["servo", "jog", "--mock", "--id", "15", "--delta", "5", "--execute"]), 0)
        self.assertEqual(main(["servo", "capture", "--mock", "--target", "home"]), 0)
        self.assertEqual(
            main(["servo", "limits", "--mock", "--vin-min", "9000", "--vin-max", "12000", "--temp-max", "75"]),
            0,
        )
        self.assertEqual(main(["servo", "limits", "--mock", "--from-usd"]), 0)
        self.assertEqual(main(["servo", "limits", "--mock", "--from-usd", "--execute"]), 0)
        self.assertEqual(
            main([
                "servo", "calibrate-home", "--mock", "--yes", "--permanent",
                "--move-time-ms", "0", "--sync-usd-limits",
            ]),
            0,
        )
        self.assertEqual(
            main([
                "servo", "calibrate-home", "--mock", "--mode", "step",
                "--yes", "--move-time-ms", "0", "--ids", "13", "14", "15",
            ]),
            0,
        )
        self.assertEqual(
            main(["servo", "calibrate-home", "--mock", "--reset", "--yes", "--move-time-ms", "0"]),
            0,
        )
        self.assertEqual(main(["servo", "test-limits", "--mock"]), 0)
        self.assertEqual(
            main([
                "servo", "test-limits", "--mock", "--ids", "13", "15",
                "--margin-deg", "2.0", "--time-ms", "0", "--hold-ms", "0",
                "--execute", "--yes",
            ]),
            0,
        )
        self.assertEqual(main(["servo", "test-ankles", "--mock"]), 0)
        self.assertEqual(
            main([
                "servo", "test-ankles", "--mock", "--leg", "right",
                "--pitch-deg", "-15", "--roll-deg", "0",
                "--time-ms", "0", "--hold-ms", "0", "--execute", "--yes",
            ]),
            0,
        )

    def test_robot_cli_mock(self) -> None:
        self.assertEqual(main(["robot", "state", "--mock", "--once"]), 0)
        self.assertEqual(main(["robot", "state", "--mock", "--once", "--radians"]), 0)
        self.assertEqual(
            main(["robot", "benchmark", "--mock", "--duration", "0.03", "--target-hz", "50"]),
            0,
        )
        self.assertEqual(main(["robot", "command", "--mock", "--crouch"]), 0)
        self.assertEqual(
            main([
                "robot", "command", "--mock", "--home",
                "--set", "right_knee_pitch=25", "right_ankle_pitch=-12",
                "--time-ms", "0", "--execute", "--enable-torque", "--torque-off-on-exit",
            ]),
            0,
        )
        self.assertEqual(main(["robot", "sysid", "--mock", "--leg", "right"]), 0)
        with tempfile.TemporaryDirectory() as td:
            rep = Path(td) / "sysid.json"
            self.assertEqual(
                main([
                    "robot", "sysid", "--mock",
                    "--joints", "right_hip_pitch", "right_ankle_pitch",
                    "--freqs", "2.0",
                    "--step-hold-s", "0.03",
                    "--min-sine-duration-s", "0.06",
                    "--sine-cycles", "1.0",
                    "--bus-probe-s", "0.03",
                    "--settle-time-ms", "0",
                    "--no-traces",
                    "--save-report", str(rep),
                    "--execute",
                ]),
                0,
            )
            self.assertTrue(rep.exists())

            bchk_ro = Path(td) / "bench_ro.json"
            self.assertEqual(
                main([
                    "robot", "bench-check", "--mock",
                    "--duration", "0.04", "--hz", "50",
                    "--save-report", str(bchk_ro),
                ]),
                0,
            )
            self.assertTrue(bchk_ro.exists())
            self.assertEqual(main(["robot", "bench-check", "--mock", "--pose", "crouch"]), 0)
            bchk_act = Path(td) / "bench_act.json"
            self.assertEqual(
                main([
                    "robot", "bench-check", "--mock",
                    "--pose", "crouch",
                    "--duration", "0.04", "--hz", "50",
                    "--move-time-ms", "0", "--settle-s", "0", "--baseline-s", "0.03",
                    "--stiffness-joint", "right_knee_pitch",
                    "--load-kg", "0.5", "--lever-m", "0.15",
                    "--execute", "--yes",
                    "--save-report", str(bchk_act),
                ]),
                0,
            )
            self.assertTrue(bchk_act.exists())

            self.assertEqual(main(["robot", "run-policy", "--mock", "--zero-policy"]), 0)
            ep_log = Path(td) / "ep.jsonl"
            self.assertEqual(
                main([
                    "robot", "run-policy", "--mock", "--zero-policy",
                    "--vx", "0.15", "--duration", "0.08",
                    "--standup-ms", "0", "--settle-s", "0",
                    "--stand-hold-s", "0", "--cmd-ramp-s", "0.02",
                    "--log-jsonl", str(ep_log),
                    "--execute", "--yes",
                ]),
                0,
            )
            self.assertTrue(ep_log.exists())


if __name__ == "__main__":
    unittest.main()
