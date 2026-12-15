"""Unit and offline integration tests for the dedicated Argo V3.4G 43-D policy runner."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

from argo_humanoid.cli import main as cli_main
from argo_humanoid.config import load_robot_config
from argo_humanoid.imu import MockImu
from argo_humanoid.rl import (
    CANONICAL_V34G_JOINT_ORDER,
    USD_JOINT_ORDER,
    ArgoRobotInterface,
    GaitClockV34G,
    OnnxPolicyV34G,
    PolicyContractV32,
    PolicyContractV34G,
    PolicyRunnerV34GConfig,
    SafetyConfig,
    build_observation_43,
    run_policy_v34g,
    v34g_command_for_step,
    v34g_walk_profile_vx,
    verify_offline_runner_v34g,
)
from argo_humanoid.servos import MockServoBus

_V34G_TRANSFER_JSON = Path("policies/v34g_transfer/argo_sim2real_v34g_30hz.json")
_V33B_TRANSFER_JSON = Path("policies/v33b_transfer/argo_sim2real_v33b_30hz.json")
_V32_TRANSFER_JSON = Path("policies/v32_transfer/argo_sim2real_v32_30hz.json")


class _MockV34GPolicy:
    """In-memory 43-D policy backend for deterministic offline runner tests."""

    def __init__(self, step_action: Sequence[float]) -> None:
        self._step_action = tuple(float(x) for x in step_action)
        self.seen_obs: list[tuple[float, ...]] = []

    @property
    def name(self) -> str:
        return "mock-v34g-policy"

    def predict(self, obs: Sequence[float]) -> tuple[float, ...]:
        obs_t = tuple(float(x) for x in obs)
        if len(obs_t) != 43:
            raise ValueError(f"Expected 43-D obs, got {len(obs_t)}")
        self.seen_obs.append(obs_t)
        return self._step_action

    def close(self) -> None:
        return


class TestPolicyV34G(unittest.TestCase):
    def test_gait_clock_exact_contract_and_transitions(self) -> None:
        clk = GaitClockV34G(period_steps=30, preparation_steps=6, progress_steps=36)
        self.assertEqual(clk.age, -1)

        # Rest (vx <= 0): age = -1, all 4 channels 0
        s_rest = clk.step(0.0)
        self.assertEqual(s_rest.age, -1)
        self.assertIsNone(s_rest.phase_tick)
        self.assertFalse(s_rest.phase_active)
        self.assertFalse(s_rest.in_preparation)
        self.assertEqual(s_rest.channels, (0.0, 0.0, 0.0, 0.0))

        # Preparation: ages 0..5 (exactly 6 decisions = 200 ms)
        for expected_age in range(6):
            sp = clk.step(0.006 * (expected_age + 1))
            self.assertEqual(sp.age, expected_age)
            self.assertIsNone(sp.phase_tick)
            self.assertFalse(sp.phase_active)
            self.assertTrue(sp.in_preparation)
            self.assertEqual(sp.phase_sin, 0.0)
            self.assertEqual(sp.phase_cos, 0.0)
            self.assertAlmostEqual(sp.initiation_progress, (expected_age + 1) / 36.0, places=12)
            self.assertEqual(sp.preparation, 1.0)

        # Transition to active gait phase at age 6: theta=0 -> (sin=0, cos=1), prep=0
        s6 = clk.step(0.042)
        self.assertEqual(s6.age, 6)
        self.assertEqual(s6.phase_tick, 0)
        self.assertTrue(s6.phase_active)
        self.assertFalse(s6.in_preparation)
        self.assertAlmostEqual(s6.phase_sin, 0.0, places=12)
        self.assertAlmostEqual(s6.phase_cos, 1.0, places=12)
        self.assertAlmostEqual(s6.initiation_progress, 7.0 / 36.0, places=12)
        self.assertEqual(s6.preparation, 0.0)

        # Advance to age 21 (phase_tick 15 -> sin=0, cos=-1)
        for _ in range(14):
            clk.step(0.18)
        s21 = clk.step(0.18)
        self.assertEqual(s21.age, 21)
        self.assertEqual(s21.phase_tick, 15)
        self.assertAlmostEqual(s21.phase_sin, 0.0, places=12)
        self.assertAlmostEqual(s21.phase_cos, -1.0, places=12)
        self.assertAlmostEqual(s21.initiation_progress, 22.0 / 36.0, places=12)

        # Advance to age 35 -> progress saturates at 1.0; age 36 wraps phase_tick back to 0
        for _ in range(13):
            clk.step(0.18)
        s35 = clk.step(0.18)
        self.assertEqual(s35.age, 35)
        self.assertEqual(s35.phase_tick, 29)
        self.assertAlmostEqual(s35.initiation_progress, 1.0, places=12)

        # Positive ramp-down continues advancing age & wraps phase_tick to 0
        s36 = clk.step(0.006)
        self.assertEqual(s36.age, 36)
        self.assertEqual(s36.phase_tick, 0)
        self.assertAlmostEqual(s36.phase_sin, 0.0, places=12)
        self.assertAlmostEqual(s36.phase_cos, 1.0, places=12)
        self.assertAlmostEqual(s36.initiation_progress, 1.0, places=12)
        self.assertEqual(s36.preparation, 0.0)

        # Normal stop (vx = 0): resets age to -1 and emits all zeros
        s_stop = clk.step(0.0)
        self.assertEqual(s_stop.age, -1)
        self.assertEqual(s_stop.channels, (0.0, 0.0, 0.0, 0.0))

    def test_clock_cancellation_and_restart(self) -> None:
        clk = GaitClockV34G()
        # Enter preparation for 3 frames then cancel mid-preparation
        for k in range(3):
            s = clk.step(0.006 * (k + 1))
            self.assertEqual(s.age, k)
            self.assertEqual(s.preparation, 1.0)
        sc = clk.step(0.0)
        self.assertEqual(sc.age, -1)
        self.assertEqual(sc.channels, (0.0, 0.0, 0.0, 0.0))

        # Restart must begin cleanly at age 0 for 6 full prep frames before active phase
        for k in range(6):
            sr = clk.step(0.006 * (k + 1))
            self.assertEqual(sr.age, k)
            self.assertTrue(sr.in_preparation)
            self.assertEqual(sr.preparation, 1.0)
            self.assertAlmostEqual(sr.initiation_progress, (k + 1) / 36.0, places=12)
        s_active = clk.step(0.042)
        self.assertEqual(s_active.age, 6)
        self.assertEqual(s_active.phase_tick, 0)
        self.assertTrue(s_active.phase_active)
        self.assertAlmostEqual(s_active.phase_cos, 1.0, places=12)

    def test_walk_profile_command_schedules(self) -> None:
        # Short 0.18 walk: hold=180, ramp=30, plateau=30 -> stop=270
        for i in range(180):
            self.assertEqual(v34g_walk_profile_vx(i), 0.0)
        self.assertAlmostEqual(v34g_walk_profile_vx(180), 0.006, places=9)
        self.assertAlmostEqual(v34g_walk_profile_vx(185), 0.036, places=9)
        self.assertAlmostEqual(v34g_walk_profile_vx(186), 0.042, places=9)
        self.assertAlmostEqual(v34g_walk_profile_vx(209), 0.18, places=9)
        self.assertAlmostEqual(v34g_walk_profile_vx(240), 0.18, places=9)
        self.assertAlmostEqual(v34g_walk_profile_vx(241), 0.18 * 29 / 30.0, places=9)
        self.assertAlmostEqual(v34g_walk_profile_vx(269), 0.006, places=9)
        self.assertEqual(v34g_walk_profile_vx(270), 0.0)

        # Extended 0.18 walk: plateau=240 -> stop=480
        self.assertAlmostEqual(v34g_walk_profile_vx(450, plateau_steps=240), 0.18, places=9)
        self.assertAlmostEqual(v34g_walk_profile_vx(479, plateau_steps=240), 0.006, places=9)
        self.assertEqual(v34g_walk_profile_vx(480, plateau_steps=240), 0.0)

        # Preparation cancellation at frame 186
        self.assertAlmostEqual(v34g_walk_profile_vx(185, cancel_step=186), 0.036, places=9)
        self.assertEqual(v34g_walk_profile_vx(186, cancel_step=186), 0.0)
        self.assertEqual(
            v34g_command_for_step(186, mode="walk-profile", target_vx=0.18, cancel_step=186),
            (0.0, 0.0, 0.0),
        )

    def test_runner_config_refuses_020_and_enforces_contract(self) -> None:
        with self.assertRaises(ValueError):
            PolicyRunnerV34GConfig(mode="walk-profile", target_vx=0.20)
        with self.assertRaises(ValueError):
            PolicyRunnerV34GConfig(mode="stand", target_vx=0.18)
        with self.assertRaises(ValueError):
            PolicyRunnerV34GConfig(mode="walk-profile", target_vx=0.18, command_time_ms=10)
        with self.assertRaises(ValueError):
            PolicyRunnerV34GConfig(mode="walk-profile", target_vx=0.18, action_clip=3.0)

        # Qualified 0.18 walk config is accepted
        ok = PolicyRunnerV34GConfig(mode="walk-profile", target_vx=0.18, total_steps=720)
        self.assertEqual(ok.target_vx, 0.18)
        self.assertEqual(ok.walk_hold_steps, 180)
        self.assertEqual(ok.walk_ramp_steps, 30)

    def test_contract_isolation_between_v34g_and_v32_v33b(self) -> None:
        # V3.4G contract loader rejects 41-D V3.2 / V3.3B metadata
        if _V33B_TRANSFER_JSON.exists():
            with self.assertRaises(ValueError):
                PolicyContractV34G.load(_V33B_TRANSFER_JSON)
        if _V32_TRANSFER_JSON.exists():
            with self.assertRaises(ValueError):
                PolicyContractV34G.load(_V32_TRANSFER_JSON)
        # V3.2 contract loader rejects 43-D V3.4G metadata
        if _V34G_TRANSFER_JSON.exists():
            with self.assertRaises(ValueError):
                PolicyContractV32.load(_V34G_TRANSFER_JSON)

    def test_canonical_left_then_right_mapping_vs_bus_order(self) -> None:
        self.assertEqual(CANONICAL_V34G_JOINT_ORDER[:5], USD_JOINT_ORDER[5:])
        self.assertEqual(CANONICAL_V34G_JOINT_ORDER[5:], USD_JOINT_ORDER[:5])

        cfg = load_robot_config()
        contract = PolicyContractV34G.load(_V34G_TRANSFER_JSON)
        with ArgoRobotInterface(
            cfg,
            imu=MockImu(cfg.imu, step_sleep=False),
            servos=MockServoBus(cfg.servos, torque_enabled=False),
            joint_names=contract.joint_names,
            safety=SafetyConfig(max_tilt_deg=35.0, max_step_rad=0.35, disable_torque_on_exit=False),
            vel_filter_alpha=1.0,
            use_imu_thread=False,
        ) as robot:
            base_deg, _, _ = robot.usd_rad_to_servo_deg(contract.default_joint_pos)

            # Perturb ONLY canonical index 1 (left_hip_roll -> servo ID 24, bus index 8)
            q_left = list(contract.default_joint_pos)
            q_left[1] += 0.15
            left_deg, _, clamped_l = robot.usd_rad_to_servo_deg(q_left)
            self.assertEqual(clamped_l, [])
            moved_l = [
                j.servo_id
                for j, a, b in zip(cfg.servos.joints, base_deg, left_deg, strict=True)
                if abs(a - b) > 1e-6
            ]
            self.assertEqual(moved_l, [24])

            # Verify observation reflects perturbation at canonical index 10 (9 + 1) ONLY
            robot.move_to_usd_pose(q_left, time_ms=0, enable_torque=True, wait=False)
            robot.reset_velocity_estimator()
            obs_l = robot.read_observation(check_safety=True)
            vec_l = build_observation_43(
                obs_l,
                contract=contract,
                cmd=(0.0, 0.0, 0.0),
                last_action=(0.0,) * 10,
                clock_channels=(0.0, 0.0, 0.0, 0.0),
            )
            self.assertAlmostEqual(vec_l[10], 0.15, places=3)
            self.assertAlmostEqual(vec_l[15], 0.0, places=3)  # right_hip_roll unchanged

            # Perturb ONLY canonical index 6 (right_hip_roll -> servo ID 14, bus index 3)
            q_right = list(contract.default_joint_pos)
            q_right[6] -= 0.15
            right_deg, _, clamped_r = robot.usd_rad_to_servo_deg(q_right)
            self.assertEqual(clamped_r, [])
            moved_r = [
                j.servo_id
                for j, a, b in zip(cfg.servos.joints, base_deg, right_deg, strict=True)
                if abs(a - b) > 1e-6
            ]
            self.assertEqual(moved_r, [14])

            robot.move_to_usd_pose(q_right, time_ms=0, enable_torque=True, wait=False)
            robot.reset_velocity_estimator()
            obs_r = robot.read_observation(check_safety=True)
            vec_r = build_observation_43(
                obs_r,
                contract=contract,
                cmd=(0.0, 0.0, 0.0),
                last_action=(0.0,) * 10,
                clock_channels=(0.0, 0.0, 0.0, 0.0),
            )
            self.assertAlmostEqual(vec_r[15], -0.15, places=3)
            self.assertAlmostEqual(vec_r[10], 0.0, places=3)  # left_hip_roll unchanged

    def test_runner_history_persistence_across_stop_and_clipping_before_slew(self) -> None:
        cfg = load_robot_config()
        contract = PolicyContractV34G.load(_V34G_TRANSFER_JSON)
        # Emit an action exceeding ±4 on joint 0 so we verify clipping BEFORE slew/projection
        # and verify last_action is NOT reset when vx returns to 0.
        raw_cmd_action = (5.5, -4.8, 0.5, -0.3, 0.2, 0.1, -0.2, 0.3, -0.1, 0.4)
        expected_clipped = (4.0, -4.0, 0.5, -0.3, 0.2, 0.1, -0.2, 0.3, -0.1, 0.4)
        mock_pol = _MockV34GPolicy(raw_cmd_action)

        # Tiny mock walk: hold=2, ramp=2, plateau=2 -> stop=8, total=11 steps
        # Positive vx at steps 2..7 (6 prep frames), stop (vx=0) at steps 8..10
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "v34g_mock.jsonl"
            rcfg = PolicyRunnerV34GConfig(
                mode="walk-profile",
                target_vx=0.18,
                total_steps=11,
                walk_hold_steps=2,
                walk_ramp_steps=2,
                walk_plateau_steps=2,
                standup_ms=0,
                settle_s=0.0,
                verify_parity=False,
                log_jsonl=log_path,
            )
            with ArgoRobotInterface(
                cfg,
                imu=MockImu(cfg.imu, step_sleep=False),
                servos=MockServoBus(cfg.servos, torque_enabled=False),
                joint_names=contract.joint_names,
                safety=SafetyConfig(
                    max_tilt_deg=35.0, max_step_rad=0.35, disable_torque_on_exit=True
                ),
                vel_filter_alpha=1.0,
                use_imu_thread=False,
            ) as robot:
                summary = run_policy_v34g(
                    robot,
                    contract,
                    mock_pol,
                    rcfg,
                    execute=True,
                    yes=True,
                    out=io.StringIO(),
                )

            self.assertTrue(summary.executed)
            self.assertFalse(summary.aborted)
            self.assertEqual(summary.steps, 11)
            self.assertEqual(summary.action_clipped_steps, 11)
            self.assertGreater(summary.slew_limited_steps, 0)

            # Step 0 has zero last_action; step 1+ has exact clipped action (NOT post-slew)
            self.assertEqual(mock_pol.seen_obs[0][29:39], (0.0,) * 10)
            self.assertEqual(mock_pol.seen_obs[1][29:39], expected_clipped)

            # Steps 8..10 are back at vx=0 (normal stop): clock resets, last_action NOT reset!
            for stop_i in (8, 9, 10):
                self.assertEqual(mock_pol.seen_obs[stop_i][6], 0.0)
                self.assertEqual(mock_pol.seen_obs[stop_i][39:43], (0.0, 0.0, 0.0, 0.0))
                self.assertEqual(mock_pol.seen_obs[stop_i][29:39], expected_clipped)

            # Verify JSONL telemetry structure and summary footer
            lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), 12)  # 11 steps + 1 summary
            self.assertEqual(lines[0]["policy_version"], "v3.4g")
            self.assertEqual(len(lines[0]["obs"]), 43)
            self.assertEqual(lines[2]["clock_age"], 0)
            self.assertTrue(lines[2]["in_preparation"])
            self.assertEqual(lines[8]["clock_age"], -1)
            self.assertFalse(lines[8]["gait_phase_active"])
            self.assertEqual(lines[-1]["record_type"], "summary")
            self.assertEqual(lines[-1]["policy_version"], "v3.4g")

    def test_v34g_transfer_package_full_offline_verification(self) -> None:
        if not _V34G_TRANSFER_JSON.exists():
            self.skipTest(f"V3.4G transfer package not present at {_V34G_TRANSFER_JSON}")

        cfg = load_robot_config()
        contract = PolicyContractV34G.load(_V34G_TRANSFER_JSON)
        self.assertEqual(contract.iteration, 5920)
        self.assertEqual(contract.obs_dim, 43)
        self.assertEqual(contract.action_dim, 10)
        self.assertEqual(contract.joint_names, CANONICAL_V34G_JOINT_ORDER)
        self.assertIsNotNone(contract.onnx_path)
        assert contract.onnx_path is not None

        policy = OnnxPolicyV34G(contract.onnx_path)
        buf = io.StringIO()
        try:
            report = verify_offline_runner_v34g(cfg, contract, policy, out=buf)
        finally:
            policy.close()

        self.assertTrue(report.sha256_checked)
        self.assertEqual(report.sha256_files, 7)
        self.assertIn("CPUExecutionProvider", report.providers)
        self.assertEqual(report.input_name, "obs")
        self.assertEqual(report.output_name, "actions")
        self.assertEqual(report.input_shape[1], 43)
        self.assertEqual(report.output_shape[1], 10)
        self.assertEqual(report.parity_samples, 2880)
        self.assertLessEqual(report.clock_max_abs_err, 1e-6)
        self.assertLessEqual(report.walk_cmd_max_abs_err, 1e-7)
        self.assertLessEqual(report.direct_action_max_abs_err, 1e-5)
        self.assertLessEqual(report.runner_replay_action_max_abs_err, 1e-5)
        self.assertLessEqual(report.last_action_max_abs_err, 1e-5)
        self.assertGreater(report.p50_infer_ms, 0.0)
        self.assertGreaterEqual(report.p99_infer_ms, report.p50_infer_ms)

    def test_cli_verify_and_mock_dry_run_v34g(self) -> None:
        if not _V34G_TRANSFER_JSON.exists():
            self.skipTest(f"V3.4G transfer package not present at {_V34G_TRANSFER_JSON}")

        rc_ver = cli_main(["robot", "verify-policy-v34g"])
        self.assertEqual(rc_ver, 0)

        rc_dry = cli_main(
            ["robot", "run-policy-v34g", "--mock", "--mode", "walk-profile"]
        )
        self.assertEqual(rc_dry, 0)

        # CLI must refuse 0.20 m/s
        rc_bad = cli_main(
            ["robot", "run-policy-v34g", "--mock", "--mode", "walk-profile", "--vx", "0.20"]
        )
        self.assertEqual(rc_bad, 2)


if __name__ == "__main__":
    unittest.main()
