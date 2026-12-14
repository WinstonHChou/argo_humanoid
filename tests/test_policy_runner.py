"""Unit tests for the standalone 30 Hz RL policy runner (argo_humanoid.rl.policy)."""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

from argo_humanoid.config import RobotConfig
from argo_humanoid.imu import MockImu
from argo_humanoid.math_utils import euler_deg_to_quat
from argo_humanoid.rl import (
    ArgoRobotInterface,
    PolicyContract,
    PolicyRunnerConfig,
    SafetyConfig,
    ZeroActionPolicy,
    build_observation_39,
    compute_ramped_command,
    run_policy,
    verify_policy_zero_obs,
)
from argo_humanoid.servos import MockServoBus

_SAMPLE_CONTRACT_DICT = {
    "task": "ArgoHumanoidRl-Locomotion-Argo-Sim2Real",
    "iteration": 799,
    "onnx_file": "argo_sim2real_30hz.onnx",
    "control_hz": 30.0,
    "dt": 1.0 / 30.0,
    "obs_dim": 39,
    "action_dim": 10,
    "obs_normalized_in_graph": True,
    "action_scale": 0.25,
    "joint_names": [
        "left_hip_pitch",
        "left_hip_roll",
        "left_knee_pitch",
        "left_ankle_pitch",
        "left_ankle_roll",
        "right_hip_pitch",
        "right_hip_roll",
        "right_knee_pitch",
        "right_ankle_pitch",
        "right_ankle_roll",
    ],
    "default_joint_pos": {
        "left_hip_pitch": -0.2,
        "left_hip_roll": 0.0,
        "left_knee_pitch": 0.4,
        "left_ankle_pitch": -0.2,
        "left_ankle_roll": 0.0,
        "right_hip_pitch": -0.2,
        "right_hip_roll": 0.0,
        "right_knee_pitch": 0.4,
        "right_ankle_pitch": -0.2,
        "right_ankle_roll": 0.0,
    },
    "default_joint_pos_list": [-0.2, 0.0, 0.4, -0.2, 0.0, -0.2, 0.0, 0.4, -0.2, 0.0],
    "hardware_limits": {
        "command_ranges": {
            "lin_vel_x": [-0.2, 0.3],
            "lin_vel_y": [-0.15, 0.15],
            "ang_vel_z": [-0.35, 0.35],
        }
    },
    "verification": {
        "test_zero_obs_action": [
            -1.880072,
            0.78413,
            0.735238,
            -1.564263,
            -1.356894,
            0.379159,
            -0.399528,
            0.096843,
            0.100789,
            0.42407,
        ]
    },
}


class _RecordingPolicy:
    """In-memory PolicyBackend that matches test_zero_obs_action on zeros and records inputs."""

    def __init__(self, zero_action: Sequence[float], step_action: Sequence[float]) -> None:
        self._zero_action = tuple(float(x) for x in zero_action)
        self._step_action = tuple(float(x) for x in step_action)
        self.seen_obs: list[tuple[float, ...]] = []

    @property
    def name(self) -> str:
        return "recording-mock-policy"

    def predict(self, obs: Sequence[float]) -> tuple[float, ...]:
        obs_t = tuple(float(x) for x in obs)
        if all(x == 0.0 for x in obs_t):
            return self._zero_action
        self.seen_obs.append(obs_t)
        return self._step_action

    def close(self) -> None:
        return


class TestPolicyRunner(unittest.TestCase):
    def test_contract_load_from_json_and_sibling_onnx(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            meta = Path(td) / "argo_sim2real_30hz.json"
            onnx = Path(td) / "argo_sim2real_30hz.onnx"
            meta.write_text(json.dumps(_SAMPLE_CONTRACT_DICT), encoding="utf-8")
            onnx.write_bytes(b"placeholder")

            c1 = PolicyContract.load(meta)
            c2 = PolicyContract.load(onnx)
            self.assertEqual(c1.joint_names, tuple(_SAMPLE_CONTRACT_DICT["joint_names"]))
            self.assertEqual(c1.default_joint_pos, tuple(_SAMPLE_CONTRACT_DICT["default_joint_pos_list"]))
            self.assertEqual(c1.onnx_path, onnx)
            self.assertEqual(c2.metadata_path, meta)
            self.assertEqual(c1.control_hz, 30.0)
            self.assertEqual(c1.action_scale, 0.25)

    def test_zero_obs_verification_pass_and_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            meta = Path(td) / "policy.json"
            meta.write_text(json.dumps(_SAMPLE_CONTRACT_DICT), encoding="utf-8")
            contract = PolicyContract.load(meta)

        good = _RecordingPolicy(contract.test_zero_obs_action or (), (0.0,) * 10)
        err = verify_policy_zero_obs(good, contract, atol=1e-4)
        self.assertIsNotNone(err)
        assert err is not None
        self.assertLess(err, 1e-9)

        bad = _RecordingPolicy((0.0,) * 10, (0.0,) * 10)
        with self.assertRaises(RuntimeError):
            verify_policy_zero_obs(bad, contract, atol=1e-4)

    def test_build_observation_39_and_command_ramp(self) -> None:
        contract = PolicyContract.default_sim2real_30hz()
        cfg = RobotConfig()
        with ArgoRobotInterface(
            cfg,
            imu=MockImu(cfg.imu, step_sleep=False),
            servos=MockServoBus(cfg.servos, torque_enabled=True),
            joint_names=contract.joint_names,
            vel_filter_alpha=1.0,
            use_imu_thread=False,
        ) as robot:
            robot.move_to_usd_pose(contract.default_joint_pos, time_ms=0, wait=False)
            obs = robot.read_observation()
            last_act = tuple(0.1 * i for i in range(10))
            vec = build_observation_39(
                obs,
                contract=contract,
                cmd=(0.2, -0.05, 0.1),
                last_action=last_act,
            )
            self.assertEqual(len(vec), 39)
            # projected_gravity upright ≈ (0, 0, -1)
            self.assertAlmostEqual(vec[5], -1.0, places=2)
            # velocity command slice [6:9]
            self.assertEqual(vec[6:9], (0.2, -0.05, 0.1))
            # joint_pos_rel [9:19] should be ~0 at default_joint_pos
            for v in vec[9:19]:
                self.assertAlmostEqual(v, 0.0, places=4)
            # last_action slice [29:39]
            self.assertEqual(vec[29:39], last_act)

        self.assertEqual(
            compute_ramped_command(0.5, target_cmd=(0.2, 0.1, -0.2), stand_hold_s=1.0, cmd_ramp_s=1.0),
            (0.0, 0.0, 0.0),
        )
        mid = compute_ramped_command(1.5, target_cmd=(0.2, 0.1, -0.2), stand_hold_s=1.0, cmd_ramp_s=1.0)
        self.assertAlmostEqual(mid[0], 0.1, places=6)
        self.assertAlmostEqual(mid[1], 0.05, places=6)
        self.assertAlmostEqual(mid[2], -0.1, places=6)
        self.assertEqual(
            compute_ramped_command(3.0, target_cmd=(0.2, 0.1, -0.2), stand_hold_s=1.0, cmd_ramp_s=1.0),
            (0.2, 0.1, -0.2),
        )

    def test_run_policy_dry_run_and_execute_with_jsonl_log(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            meta = Path(td) / "policy.json"
            meta.write_text(json.dumps(_SAMPLE_CONTRACT_DICT), encoding="utf-8")
            contract = PolicyContract.load(meta)
            log_path = Path(td) / "episode.jsonl"

            cfg = RobotConfig()
            step_act = (0.2, 0.0, -0.2, 0.1, 0.0, 0.2, 0.0, -0.2, 0.1, 0.0)
            policy = _RecordingPolicy(contract.test_zero_obs_action or (), step_act)
            servos = MockServoBus(cfg.servos, torque_enabled=False)
            buf = io.StringIO()

            # 1. Dry run: verifies zero-obs, does NOT enable torque
            with ArgoRobotInterface(
                cfg,
                imu=MockImu(cfg.imu, step_sleep=False),
                servos=servos,
                joint_names=contract.joint_names,
                vel_filter_alpha=1.0,
                use_imu_thread=False,
                safety=SafetyConfig(disable_torque_on_exit=False),
            ) as robot:
                dry = run_policy(
                    robot,
                    contract,
                    policy,
                    PolicyRunnerConfig(target_cmd=(0.5, 0.0, 0.0)),  # clamps vx 0.5 -> 0.3
                    execute=False,
                    out=buf,
                )
            self.assertFalse(dry.executed)
            self.assertEqual(dry.target_cmd, (0.3, 0.0, 0.0))
            self.assertIsNotNone(dry.zero_obs_max_err)
            self.assertTrue(all(not servos.state_for(sid).torque_enabled for sid in cfg.servos.servo_ids))

            # 2. Active execution: stands up, feeds last_action=0 on step 0 then step_act, logs JSONL, turns torque OFF
            policy.seen_obs.clear()
            poll_calls = 0

            def _fake_intervention() -> str | None:
                nonlocal poll_calls
                idx = poll_calls
                poll_calls += 1
                return "catch" if idx == 1 else None

            with ArgoRobotInterface(
                cfg,
                imu=MockImu(cfg.imu, step_sleep=False),
                servos=servos,
                joint_names=contract.joint_names,
                vel_filter_alpha=1.0,
                use_imu_thread=False,
                safety=SafetyConfig(max_tilt_deg=35.0, disable_torque_on_exit=True),
            ) as robot:
                summary = run_policy(
                    robot,
                    contract,
                    policy,
                    PolicyRunnerConfig(
                        target_cmd=(0.2, 0.0, 0.0),
                        duration_s=0.10,
                        standup_ms=0,
                        settle_s=0.0,
                        stand_hold_s=0.0,
                        cmd_ramp_s=0.0,
                        log_jsonl=log_path,
                    ),
                    execute=True,
                    yes=True,
                    out=buf,
                    intervention_poller=_fake_intervention,
                )

            self.assertTrue(summary.executed)
            self.assertFalse(summary.aborted)
            self.assertFalse(summary.safety_tripped)
            self.assertGreaterEqual(summary.steps, 2)
            # Step 0 must see last_action = 0; step 1 must see last_action = step_act
            self.assertEqual(policy.seen_obs[0][29:39], (0.0,) * 10)
            self.assertEqual(policy.seen_obs[1][29:39], step_act)
            # Torque must be disabled on exit
            self.assertTrue(all(not servos.state_for(sid).torque_enabled for sid in cfg.servos.servo_ids))
            # Intervention marker recorded on step 1
            self.assertEqual(len(summary.interventions), 1)
            self.assertEqual(summary.interventions[0][0], 1)
            self.assertEqual(summary.interventions[0][2], "catch")
            # JSONL log exists and has valid records including freshness, IMU age, and interventions
            lines = log_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), summary.steps)
            rec0 = json.loads(lines[0])
            rec1 = json.loads(lines[1])
            self.assertEqual(rec0["step"], 0)
            self.assertEqual(len(rec0["q_target_rad"]), 10)
            self.assertEqual(rec0["servo_fresh"], [True] * 10)
            self.assertEqual(rec0["joint_fresh"], [True] * 10)
            self.assertIsNotNone(rec0["imu_age_ms"])
            self.assertGreaterEqual(rec0["imu_age_ms"], 0.0)
            self.assertGreater(rec0["imu_ts_ns"], 0)
            self.assertFalse(rec0["intervention"])
            self.assertIsNone(rec0["intervention_t_s"])
            self.assertIsNone(rec0["intervention_label"])
            self.assertTrue(rec1["intervention"])
            self.assertIsNotNone(rec1["intervention_t_s"])
            self.assertEqual(rec1["intervention_label"], "catch")
            expected_lhp = contract.default_joint_pos[0] + contract.action_scale * step_act[0]
            self.assertAlmostEqual(rec0["q_target_rad"][0], expected_lhp, places=4)

    def test_run_policy_trips_estop_on_tilt_and_nan_action(self) -> None:
        contract = PolicyContract.default_sim2real_30hz()
        cfg = RobotConfig()
        buf = io.StringIO()

        # 1. Tilted torso (> 35 deg) trips SafetyViolation E-stop immediately
        servos = MockServoBus(cfg.servos, torque_enabled=False)
        with ArgoRobotInterface(
            cfg,
            imu=MockImu(cfg.imu, step_sleep=False, true_quat_wxyz=euler_deg_to_quat(0.0, 50.0, 0.0)),
            servos=servos,
            joint_names=contract.joint_names,
            vel_filter_alpha=1.0,
            use_imu_thread=False,
            safety=SafetyConfig(max_tilt_deg=35.0, disable_torque_on_exit=True),
        ) as robot:
            summary = run_policy(
                robot,
                contract,
                ZeroActionPolicy(),
                PolicyRunnerConfig(duration_s=0.1, standup_ms=0, settle_s=0.0),
                execute=True,
                yes=True,
                out=buf,
            )
        self.assertTrue(summary.safety_tripped)
        self.assertGreaterEqual(servos.stop_calls, 1)
        self.assertTrue(all(not servos.state_for(sid).torque_enabled for sid in cfg.servos.servo_ids))

        # 2. NaN policy output trips SafetyViolation E-stop immediately
        class _NanPolicy:
            @property
            def name(self) -> str:
                return "nan-policy"

            def predict(self, obs: Sequence[float]) -> tuple[float, ...]:
                return (math.nan,) + (0.0,) * 9

            def close(self) -> None:
                return

        servos2 = MockServoBus(cfg.servos, torque_enabled=False)
        with ArgoRobotInterface(
            cfg,
            imu=MockImu(cfg.imu, step_sleep=False),
            servos=servos2,
            joint_names=contract.joint_names,
            vel_filter_alpha=1.0,
            use_imu_thread=False,
            safety=SafetyConfig(max_tilt_deg=35.0, disable_torque_on_exit=True),
        ) as robot:
            summary2 = run_policy(
                robot,
                contract,
                _NanPolicy(),
                PolicyRunnerConfig(
                    duration_s=0.1, standup_ms=0, settle_s=0.0, verify_zero_obs=False
                ),
                execute=True,
                yes=True,
                out=buf,
            )
        self.assertTrue(summary2.safety_tripped)
        self.assertGreaterEqual(servos2.stop_calls, 1)


if __name__ == "__main__":
    unittest.main()
