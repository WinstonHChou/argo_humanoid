"""Unit and integration tests for the dedicated Argo V3.2 41-D policy runner."""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

from argo_humanoid.calibration import diagnose_servo_bus
from argo_humanoid.cli import main as cli_main
from argo_humanoid.config import RobotConfig, load_robot_config
from argo_humanoid.imu import MockImu
from argo_humanoid.math_utils import euler_deg_to_quat
from argo_humanoid.rl import (
    ArgoRobotInterface,
    GaitClockV32,
    OnnxPolicyV32,
    PolicyContract,
    PolicyContractV32,
    PolicyRunnerV32Config,
    SafetyConfig,
    build_observation_41,
    run_policy_v32,
    v32_command_for_step,
    v32_walk_profile_vx,
    verify_offline_runner_v32,
)
from argo_humanoid.servos import MockServoBus

_V32_TRANSFER_JSON = Path("policies/v32_transfer/argo_sim2real_v32_30hz.json")
_V33B_TRANSFER_JSON = Path("policies/v33b_transfer/argo_sim2real_v33b_30hz.json")
_V2_STAND_JSON = Path("policies/argo_sim2real_v2_stand_30hz.json")


class _MockV32Policy:
    """In-memory 41-D policy backend for deterministic runner tests."""

    def __init__(self, step_action: Sequence[float]) -> None:
        self._step_action = tuple(float(x) for x in step_action)
        self.seen_obs: list[tuple[float, ...]] = []

    @property
    def name(self) -> str:
        return "mock-v32-policy"

    def predict(self, obs: Sequence[float]) -> tuple[float, ...]:
        obs_t = tuple(float(x) for x in obs)
        if len(obs_t) != 41:
            raise ValueError(f"Expected 41-D obs, got {len(obs_t)}")
        self.seen_obs.append(obs_t)
        return self._step_action

    def close(self) -> None:
        return


class TestPolicyV32(unittest.TestCase):
    def test_gait_clock_exact_contract(self) -> None:
        clk = GaitClockV32(period_steps=30, start_tick=0)

        # Zero / negative vx resets k=0 and emits (0, 0)
        s0 = clk.step(0.0)
        self.assertFalse(s0.active)
        self.assertEqual(s0.tick_used, 0)
        self.assertEqual(s0.next_tick, 0)
        self.assertEqual(s0.phase, (0.0, 0.0))

        # First positive command frame must emit (0, 1) with tick_used=0
        p0 = clk.step(0.006667)
        self.assertTrue(p0.active)
        self.assertEqual(p0.tick_used, 0)
        self.assertEqual(p0.next_tick, 1)
        self.assertAlmostEqual(p0.phase[0], 0.0, places=9)
        self.assertAlmostEqual(p0.phase[1], 1.0, places=9)

        # Advance ticks 1..14, then tick 15 must emit (0, -1)
        for expected_tick in range(1, 15):
            st = clk.step(0.1)
            self.assertEqual(st.tick_used, expected_tick)
        p15 = clk.step(0.05)  # still positive (e.g. ramp-down)
        self.assertTrue(p15.active)
        self.assertEqual(p15.tick_used, 15)
        self.assertAlmostEqual(p15.phase[0], 0.0, places=9)
        self.assertAlmostEqual(p15.phase[1], -1.0, places=9)

        # Wrap around at tick 29 -> next_tick 0
        for expected_tick in range(16, 30):
            st = clk.step(0.01)
            self.assertEqual(st.tick_used, expected_tick)
        self.assertEqual(clk.next_tick, 0)

        # Positive ramp-down continues advancing from 0
        p_wrap = clk.step(0.001)
        self.assertEqual(p_wrap.tick_used, 0)
        self.assertEqual(p_wrap.next_tick, 1)

        # Return to vx <= 0 resets k=0 and emits (0, 0)
        s_end = clk.step(0.0)
        self.assertFalse(s_end.active)
        self.assertEqual(s_end.phase, (0.0, 0.0))
        self.assertEqual(clk.next_tick, 0)

        # Next positive command starts cleanly at (0, 1) again
        p_restart = clk.step(0.2)
        self.assertEqual(p_restart.tick_used, 0)
        self.assertAlmostEqual(p_restart.phase[0], 0.0, places=9)
        self.assertAlmostEqual(p_restart.phase[1], 1.0, places=9)

    def test_walk_profile_command_formula(self) -> None:
        for i in range(60):
            self.assertEqual(v32_walk_profile_vx(i, target_vx=0.20), 0.0)
        self.assertAlmostEqual(v32_walk_profile_vx(60, target_vx=0.20), 0.20 / 30.0, places=9)
        self.assertAlmostEqual(v32_walk_profile_vx(88, target_vx=0.20), 0.20 * 29 / 30.0, places=9)
        for i in range(89, 121):
            self.assertAlmostEqual(v32_walk_profile_vx(i, target_vx=0.20), 0.20, places=9)
        self.assertAlmostEqual(v32_walk_profile_vx(121, target_vx=0.20), 0.20 * 29 / 30.0, places=9)
        self.assertAlmostEqual(v32_walk_profile_vx(149, target_vx=0.20), 0.20 / 30.0, places=9)
        for i in range(150, 600):
            self.assertEqual(v32_walk_profile_vx(i, target_vx=0.20), 0.0)
        self.assertEqual(v32_command_for_step(100, mode="stand", target_vx=0.0), (0.0, 0.0, 0.0))

    def test_v2_and_v32_contracts_stay_strictly_isolated(self) -> None:
        if not _V32_TRANSFER_JSON.exists():
            self.skipTest("V3.2 transfer package not extracted")
        c32 = PolicyContractV32.load(_V32_TRANSFER_JSON)
        self.assertEqual(c32.obs_dim, 41)
        self.assertEqual(c32.action_dim, 10)
        self.assertEqual(c32.action_clip, 4.0)
        self.assertEqual(c32.gait_clock.period_steps, 30)

        # V2 loader must reject 41-D V3.2 metadata
        with self.assertRaises(ValueError):
            PolicyContract.load(_V32_TRANSFER_JSON)

        # V3.2 loader must reject 39-D V2 metadata
        if _V2_STAND_JSON.exists():
            with self.assertRaises(ValueError):
                PolicyContractV32.load(_V2_STAND_JSON)

    def test_v32_guardrails_against_025_and_log_overwrite(self) -> None:
        with self.assertRaises(ValueError):
            PolicyRunnerV32Config(mode="walk-profile", target_vx=0.25)
        cfg_ok = PolicyRunnerV32Config(
            mode="walk-profile", target_vx=0.25, allow_above_020=True
        )
        self.assertEqual(cfg_ok.target_vx, 0.25)

    def test_real_v32_630_sample_onnx_parity_and_offline_gate(self) -> None:
        if not _V32_TRANSFER_JSON.exists():
            self.skipTest("V3.2 transfer package not extracted")
        contract = PolicyContractV32.load(_V32_TRANSFER_JSON)
        assert contract.onnx_path is not None
        policy = OnnxPolicyV32(
            contract.onnx_path,
            expected_obs_dim=contract.obs_dim,
            expected_action_dim=contract.action_dim,
        )
        try:
            buf = io.StringIO()
            report = verify_offline_runner_v32(
                load_robot_config(),
                contract,
                policy,
                out=buf,
            )
            self.assertTrue(report.sha256_checked)
            self.assertEqual(report.sha256_files, 6)
            self.assertIn("CPUExecutionProvider", report.providers)
            self.assertEqual(report.parity_samples, 630)
            self.assertLess(report.parity_max_abs_err, 1e-4)
            self.assertLess(report.phase_max_abs_err, 1e-5)
            self.assertLess(report.walk_cmd_max_abs_err, 1e-5)
            self.assertLess(report.last_action_max_abs_err, 1e-5)
            self.assertIsNotNone(report.zero_obs_max_abs_err)
            assert report.zero_obs_max_abs_err is not None
            self.assertLess(report.zero_obs_max_abs_err, 1e-4)
        finally:
            policy.close()

    def test_build_observation_41_and_walk_profile_runner_execution(self) -> None:
        if not _V32_TRANSFER_JSON.exists():
            self.skipTest("V3.2 transfer package not extracted")
        contract = PolicyContractV32.load(_V32_TRANSFER_JSON)
        cfg = RobotConfig()
        # Use raw action with one component > 4.0 to verify clipping and last_action storage
        raw_act = (5.5, 0.0, -0.2, 0.1, 0.0, 0.2, 0.0, -0.2, 0.1, -6.0)
        expected_clip = (4.0, 0.0, -0.2, 0.1, 0.0, 0.2, 0.0, -0.2, 0.1, -4.0)
        policy = _MockV32Policy(raw_act)

        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "walk_v32.jsonl"
            servos = MockServoBus(cfg.servos, torque_enabled=False)
            buf = io.StringIO()

            # Dry run leaves torque disabled
            with ArgoRobotInterface(
                cfg,
                imu=MockImu(cfg.imu, step_sleep=False),
                servos=servos,
                joint_names=contract.joint_names,
                vel_filter_alpha=1.0,
                use_imu_thread=False,
                safety=SafetyConfig(
                    max_tilt_deg=35.0,
                    max_step_rad=contract.max_step_rad,
                    disable_torque_on_exit=False,
                ),
            ) as robot:
                dry = run_policy_v32(
                    robot,
                    contract,
                    policy,
                    PolicyRunnerV32Config(
                        mode="walk-profile",
                        target_vx=0.20,
                        total_steps=160,
                        verify_parity=False,
                    ),
                    execute=False,
                    out=buf,
                )
            self.assertFalse(dry.executed)
            self.assertTrue(
                all(not servos.state_for(sid).torque_enabled for sid in cfg.servos.servo_ids)
            )

            # Active execution across 155 frames (rest -> ramp up -> plateau -> ramp down -> rest)
            # Speed up test by using fast control_hz=2000 on a cloned contract
            fast_contract = PolicyContractV32(
                task=contract.task,
                control_hz=2000.0,
                obs_dim=contract.obs_dim,
                action_dim=contract.action_dim,
                obs_normalized_in_graph=contract.obs_normalized_in_graph,
                action_scale=contract.action_scale,
                action_clip=contract.action_clip,
                max_step_rad=contract.max_step_rad,
                command_time_ms=contract.command_time_ms,
                joint_names=contract.joint_names,
                default_joint_pos=contract.default_joint_pos,
                command_ranges=contract.command_ranges,
                gait_clock=contract.gait_clock,
            )
            policy.seen_obs.clear()
            with ArgoRobotInterface(
                cfg,
                imu=MockImu(cfg.imu, step_sleep=False),
                servos=servos,
                joint_names=fast_contract.joint_names,
                vel_filter_alpha=1.0,
                use_imu_thread=False,
                safety=SafetyConfig(
                    max_tilt_deg=35.0,
                    max_step_rad=fast_contract.max_step_rad,
                    disable_torque_on_exit=True,
                ),
            ) as robot:
                summary = run_policy_v32(
                    robot,
                    fast_contract,
                    policy,
                    PolicyRunnerV32Config(
                        mode="walk-profile",
                        target_vx=0.20,
                        total_steps=155,
                        standup_ms=0,
                        settle_s=0.0,
                        verify_parity=False,
                        log_jsonl=log_path,
                    ),
                    execute=True,
                    yes=True,
                    out=buf,
                )

            self.assertTrue(summary.executed)
            self.assertFalse(summary.aborted)
            self.assertEqual(summary.stop_reason, "completed")
            self.assertEqual(summary.steps, 155)
            self.assertEqual(summary.action_clipped_steps, 155)
            self.assertTrue(
                all(not servos.state_for(sid).torque_enabled for sid in cfg.servos.servo_ids)
            )

            # Verify JSONL schema & exact values
            rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            step_rows = [r for r in rows if r["record_type"] == "step"]
            summary_rows = [r for r in rows if r["record_type"] == "summary"]
            self.assertEqual(len(step_rows), 155)
            self.assertEqual(len(summary_rows), 1)
            self.assertEqual(summary_rows[0]["stop_reason"], "completed")

            # Step 0: zero initial velocity, zero initial last_action, inactive gait phase
            r0 = step_rows[0]
            self.assertEqual(len(r0["obs"]), 41)
            self.assertEqual(r0["joint_vel_rad_s"], [0.0] * 10)
            self.assertEqual(r0["obs"][19:29], [0.0] * 10)
            self.assertEqual(r0["obs"][29:39], [0.0] * 10)
            self.assertEqual(r0["obs"][39:41], [0.0, 0.0])
            self.assertFalse(r0["gait_phase_active"])
            self.assertEqual(r0["raw_action"], list(raw_act))
            self.assertEqual(r0["clipped_action"], list(expected_clip))
            self.assertTrue(r0["action_clipped"])

            # Step 1: last_action must be clipped_action (before slew/projection)
            self.assertEqual(step_rows[1]["obs"][29:39], list(expected_clip))

            # Step 60: first positive vx -> phase (0, 1), tick 0
            r60 = step_rows[60]
            self.assertTrue(r60["gait_phase_active"])
            self.assertEqual(r60["gait_phase_tick"], 0)
            self.assertAlmostEqual(r60["gait_phase"][0], 0.0, places=9)
            self.assertAlmostEqual(r60["gait_phase"][1], 1.0, places=9)
            self.assertEqual(r60["obs"][39:41], r60["gait_phase"])

            # Step 75: tick 15 -> phase (0, -1)
            r75 = step_rows[75]
            self.assertEqual(r75["gait_phase_tick"], 15)
            self.assertAlmostEqual(r75["gait_phase"][0], 0.0, places=9)
            self.assertAlmostEqual(r75["gait_phase"][1], -1.0, places=9)

            # Step 149: last positive ramp-down frame -> tick 29, still active
            r149 = step_rows[149]
            self.assertTrue(r149["gait_phase_active"])
            self.assertEqual(r149["gait_phase_tick"], 29)
            self.assertGreater(r149["cmd"][0], 0.0)

            # Step 150: returns to vx=0 -> phase (0, 0), inactive, AND last_action NOT reset!
            r150 = step_rows[150]
            self.assertEqual(r150["cmd"][0], 0.0)
            self.assertFalse(r150["gait_phase_active"])
            self.assertEqual(r150["gait_phase"], [0.0, 0.0])
            self.assertEqual(r150["obs"][29:39], list(expected_clip))

            # Refuses to overwrite existing log_path unless overwrite_log=True
            with (
                ArgoRobotInterface(
                    cfg,
                    imu=MockImu(cfg.imu, step_sleep=False),
                    servos=servos,
                    joint_names=fast_contract.joint_names,
                    vel_filter_alpha=1.0,
                    use_imu_thread=False,
                    safety=SafetyConfig(max_tilt_deg=35.0, max_step_rad=fast_contract.max_step_rad),
                ) as robot,
                self.assertRaises(FileExistsError),
            ):
                obs_chk = robot.read_observation()
                vec_chk = build_observation_41(
                    obs_chk,
                    contract=fast_contract,
                    cmd=(0.2, 0.0, 0.0),
                    last_action=expected_clip,
                    gait_phase=(0.0, 1.0),
                )
                self.assertEqual(len(vec_chk), 41)
                self.assertEqual(vec_chk[6:9], (0.2, 0.0, 0.0))
                self.assertEqual(vec_chk[29:39], expected_clip)
                self.assertEqual(vec_chk[39:41], (0.0, 1.0))
                run_policy_v32(
                    robot,
                    fast_contract,
                    policy,
                    PolicyRunnerV32Config(
                        mode="stand",
                        total_steps=5,
                        standup_ms=0,
                        settle_s=0.0,
                        verify_parity=False,
                        log_jsonl=log_path,
                        overwrite_log=False,
                    ),
                    execute=True,
                    yes=True,
                    out=buf,
                )

    def test_v32_estop_logs_termination_reason(self) -> None:
        if not _V32_TRANSFER_JSON.exists():
            self.skipTest("V3.2 transfer package not extracted")
        contract = PolicyContractV32.load(_V32_TRANSFER_JSON)
        cfg = RobotConfig()
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "estop.jsonl"
            servos = MockServoBus(cfg.servos, torque_enabled=False)
            with ArgoRobotInterface(
                cfg,
                imu=MockImu(cfg.imu, step_sleep=False, true_quat_wxyz=euler_deg_to_quat(0.0, 50.0, 0.0)),
                servos=servos,
                joint_names=contract.joint_names,
                vel_filter_alpha=1.0,
                use_imu_thread=False,
                safety=SafetyConfig(
                    max_tilt_deg=35.0,
                    max_step_rad=contract.max_step_rad,
                    disable_torque_on_exit=True,
                ),
            ) as robot:
                summary = run_policy_v32(
                    robot,
                    contract,
                    _MockV32Policy((0.0,) * 10),
                    PolicyRunnerV32Config(
                        mode="stand",
                        total_steps=10,
                        standup_ms=0,
                        settle_s=0.0,
                        verify_parity=False,
                        log_jsonl=log_path,
                    ),
                    execute=True,
                    yes=True,
                    out=buf,
                )
            self.assertTrue(summary.safety_tripped)
            self.assertIn("safety_violation", summary.stop_reason)
            self.assertGreaterEqual(servos.stop_calls, 1)
            rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows[-1]["record_type"], "summary")
            self.assertTrue(rows[-1]["safety_tripped"])
            self.assertIn("safety_violation", rows[-1]["stop_reason"])

    def test_v32_native_gyro_logging_and_per_id_servo_drop_attribution(self) -> None:
        if not _V32_TRANSFER_JSON.exists():
            self.skipTest("V3.2 transfer package not extracted")
        contract = PolicyContractV32.load(_V32_TRANSFER_JSON)
        cfg = RobotConfig()
        buf = io.StringIO()

        class _SingleDropServoBus(MockServoBus):
            def __init__(self, *args: object, **kwargs: object) -> None:
                super().__init__(*args, **kwargs)  # type: ignore[arg-type]
                self._poll_count = 0

            def read_angles_deg(self, *, poll_hardware: bool = True) -> list[float]:
                vals = super().read_angles_deg(poll_hardware=poll_hardware)
                if poll_hardware:
                    self._poll_count += 1
                    # Drop ID 11 (bus index 0) once during the active loop
                    if self._poll_count == 3:
                        vals[0] = float("nan")
                return vals

        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "gyro_drops.jsonl"
            servos = _SingleDropServoBus(cfg.servos, torque_enabled=False)
            # Threaded IMU at 100 Hz while policy runs at 30 Hz -> multiple native gyro samples/step
            with ArgoRobotInterface(
                cfg,
                imu=MockImu(cfg.imu, step_sleep=True),
                servos=servos,
                joint_names=contract.joint_names,
                vel_filter_alpha=1.0,
                imu_hz=100.0,
                use_imu_thread=True,
                safety=SafetyConfig(
                    max_tilt_deg=35.0,
                    max_step_rad=contract.max_step_rad,
                    disable_torque_on_exit=True,
                ),
            ) as robot:
                summary = run_policy_v32(
                    robot,
                    contract,
                    _MockV32Policy((0.0,) * 10),
                    PolicyRunnerV32Config(
                        mode="stand",
                        total_steps=6,
                        standup_ms=0,
                        settle_s=0.0,
                        verify_parity=False,
                        log_jsonl=log_path,
                    ),
                    execute=True,
                    yes=True,
                    out=buf,
                )

            self.assertTrue(summary.executed)
            self.assertFalse(summary.aborted)
            self.assertEqual(summary.steps, 6)
            self.assertEqual(summary.servo_read_drops, 1)
            self.assertEqual(summary.servo_read_drops_by_id["11"], 1)
            self.assertEqual(
                sum(v for k, v in summary.servo_read_drops_by_id.items() if k != "11"),
                0,
            )
            # At 100 Hz over ~0.2 s we should see > 6 native-rate gyro samples
            self.assertGreater(summary.imu_gyro_sample_count, 6)

            rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            step_rows = [r for r in rows if r["record_type"] == "step"]
            footer = [r for r in rows if r["record_type"] == "summary"][0]
            all_keys: list[tuple[int, int]] = []
            for r in step_rows:
                self.assertIn("imu_gyro_samples", r)
                for s in r["imu_gyro_samples"]:
                    self.assertEqual(len(s), 5)
                    all_keys.append((int(s[0]), int(s[1])))
            # No duplicate (ts_ns, seq) entries across drained batches
            self.assertEqual(len(all_keys), len(set(all_keys)))
            self.assertEqual(len(all_keys), footer["imu_gyro_sample_count"])
            self.assertEqual(footer["imu_hz"], 100.0)
            self.assertEqual(footer["servo_read_drops_by_id"]["11"], 1)

    def test_v32_max_launch_tilt_gate_blocks_tilted_start(self) -> None:
        if not _V32_TRANSFER_JSON.exists():
            self.skipTest("V3.2 transfer package not extracted")
        contract = PolicyContractV32.load(_V32_TRANSFER_JSON)
        cfg = RobotConfig()
        buf = io.StringIO()

        # 1. --yes mode: 4.0° tilt exceeds 2.0° launch gate -> immediate SafetyViolation / E-stop
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "tilted_yes.jsonl"
            servos = MockServoBus(cfg.servos, torque_enabled=False)
            with ArgoRobotInterface(
                cfg,
                imu=MockImu(
                    cfg.imu,
                    step_sleep=False,
                    true_quat_wxyz=euler_deg_to_quat(0.0, 4.0, 0.0),
                ),
                servos=servos,
                joint_names=contract.joint_names,
                vel_filter_alpha=1.0,
                use_imu_thread=False,
                safety=SafetyConfig(
                    max_tilt_deg=35.0,
                    max_step_rad=contract.max_step_rad,
                    disable_torque_on_exit=True,
                ),
            ) as robot:
                summary = run_policy_v32(
                    robot,
                    contract,
                    _MockV32Policy((0.0,) * 10),
                    PolicyRunnerV32Config(
                        mode="stand",
                        total_steps=5,
                        standup_ms=0,
                        settle_s=0.0,
                        max_launch_tilt_deg=2.0,
                        verify_parity=False,
                        log_jsonl=log_path,
                    ),
                    execute=True,
                    yes=True,
                    out=buf,
                )
            self.assertTrue(summary.safety_tripped)
            self.assertEqual(summary.steps, 0)
            self.assertIn("max_launch_tilt_deg", summary.stop_reason)

        # 2. Interactive mode: first Enter is tilted (4.0°), operator levels to 0.5°, second Enter launches
        mock_imu = MockImu(
            cfg.imu,
            step_sleep=False,
            true_quat_wxyz=euler_deg_to_quat(0.0, 4.0, 0.0),
        )
        prompts_seen = 0

        def _fake_input(_prompt: str) -> str:
            nonlocal prompts_seen
            prompts_seen += 1
            if prompts_seen == 2:
                mock_imu._true_quat_wxyz = euler_deg_to_quat(0.0, 0.5, 0.0)
            if prompts_seen > 5:
                raise AssertionError("Interactive launch gate looped unexpectedly")
            return ""

        servos2 = MockServoBus(cfg.servos, torque_enabled=False)
        fast_contract = PolicyContractV32(
            task=contract.task,
            control_hz=2000.0,
            obs_dim=contract.obs_dim,
            action_dim=contract.action_dim,
            obs_normalized_in_graph=contract.obs_normalized_in_graph,
            action_scale=contract.action_scale,
            action_clip=contract.action_clip,
            max_step_rad=contract.max_step_rad,
            command_time_ms=contract.command_time_ms,
            joint_names=contract.joint_names,
            default_joint_pos=contract.default_joint_pos,
            command_ranges=contract.command_ranges,
            gait_clock=contract.gait_clock,
        )
        with ArgoRobotInterface(
            cfg,
            imu=mock_imu,
            servos=servos2,
            joint_names=fast_contract.joint_names,
            vel_filter_alpha=1.0,
            use_imu_thread=False,
            safety=SafetyConfig(
                max_tilt_deg=35.0,
                max_step_rad=fast_contract.max_step_rad,
                disable_torque_on_exit=True,
            ),
        ) as robot:
            summary2 = run_policy_v32(
                robot,
                fast_contract,
                _MockV32Policy((0.0,) * 10),
                PolicyRunnerV32Config(
                    mode="stand",
                    total_steps=4,
                    standup_ms=0,
                    settle_s=0.0,
                    max_launch_tilt_deg=2.0,
                    verify_parity=False,
                ),
                execute=True,
                yes=False,
                input_fn=_fake_input,
                out=buf,
            )
        self.assertEqual(prompts_seen, 2)
        self.assertFalse(summary2.aborted)
        self.assertEqual(summary2.steps, 4)

    def test_cli_verify_and_run_v32_mock(self) -> None:
        if not _V32_TRANSFER_JSON.exists():
            self.skipTest("V3.2 transfer package not extracted")
        rc_ver = cli_main(
            ["robot", "verify-policy-v32", "--policy", str(_V32_TRANSFER_JSON)]
        )
        self.assertEqual(rc_ver, 0)

        rc_dry = cli_main(
            [
                "robot",
                "run-policy-v32",
                "--mock",
                "--policy",
                str(_V32_TRANSFER_JSON),
                "--mode",
                "stand",
                "--max-launch-tilt-deg",
                "2.0",
            ]
        )
        self.assertEqual(rc_dry, 0)

        rc_walk_dry = cli_main(
            [
                "robot",
                "run-policy-v32",
                "--mock",
                "--policy",
                str(_V32_TRANSFER_JSON),
                "--mode",
                "walk-profile",
                "--vx",
                "0.20",
                "--walk-hold-steps",
                "180",
                "--steps",
                "720",
                "--read-timeout-ms",
                "5",
                "--max-retries",
                "1",
            ]
        )
        self.assertEqual(rc_walk_dry, 0)

        rc_diag = cli_main(
            [
                "servo",
                "diagnose",
                "--mock",
                "--duration",
                "0.08",
                "--hz",
                "30",
                "--read-timeout-ms",
                "5",
                "--max-retries",
                "1",
            ]
        )
        self.assertEqual(rc_diag, 0)

    def test_v32_walk_profile_6s_hold_720_frames_and_gait_clock(self) -> None:
        clock = GaitClockV32(period_steps=30, start_tick=0)
        active_steps = 0
        for i in range(720):
            vx = v32_walk_profile_vx(i, target_vx=0.20, hold_steps=180)
            expected = 0.20 * max(0, min(i - 179, 270 - i, 30)) / 30.0
            self.assertAlmostEqual(vx, expected, places=12)
            cmd = v32_command_for_step(i, mode="walk-profile", target_vx=0.20, hold_steps=180)
            self.assertAlmostEqual(cmd[0], expected, places=12)
            self.assertEqual(cmd[1], 0.0)
            self.assertEqual(cmd[2], 0.0)

            gs = clock.step(cmd[0])
            if i < 180 or i >= 270:
                self.assertFalse(gs.active)
                self.assertEqual(gs.phase, (0.0, 0.0))
            else:
                self.assertTrue(gs.active)
                self.assertEqual(gs.tick_used, (i - 180) % 30)
                active_steps += 1
            if i == 180:
                self.assertEqual(gs.tick_used, 0)
                self.assertAlmostEqual(gs.phase[0], 0.0, places=12)
                self.assertAlmostEqual(gs.phase[1], 1.0, places=12)
            if i == 269:
                self.assertEqual(gs.tick_used, 29)
                self.assertEqual(gs.next_tick, 0)

        # Boundary spot checks: 90 active frames = 3 exact 30-frame gait cycles
        self.assertEqual(active_steps, 90)
        self.assertEqual(v32_walk_profile_vx(179, target_vx=0.20, hold_steps=180), 0.0)
        self.assertAlmostEqual(v32_walk_profile_vx(180, target_vx=0.20, hold_steps=180), 0.20 / 30.0)
        self.assertAlmostEqual(v32_walk_profile_vx(209, target_vx=0.20, hold_steps=180), 0.20)
        self.assertAlmostEqual(v32_walk_profile_vx(240, target_vx=0.20, hold_steps=180), 0.20)
        self.assertAlmostEqual(v32_walk_profile_vx(269, target_vx=0.20, hold_steps=180), 0.20 / 30.0)
        self.assertEqual(v32_walk_profile_vx(270, target_vx=0.20, hold_steps=180), 0.0)

    def test_v32_correlated_drop_screening_and_servo_diagnose(self) -> None:
        if not _V32_TRANSFER_JSON.exists():
            self.skipTest("V3.2 transfer package not extracted")
        contract = PolicyContractV32.load(_V32_TRANSFER_JSON)
        fast_contract = PolicyContractV32(
            task=contract.task,
            control_hz=2000.0,
            obs_dim=contract.obs_dim,
            action_dim=contract.action_dim,
            obs_normalized_in_graph=contract.obs_normalized_in_graph,
            action_scale=contract.action_scale,
            action_clip=contract.action_clip,
            max_step_rad=contract.max_step_rad,
            command_time_ms=contract.command_time_ms,
            joint_names=contract.joint_names,
            default_joint_pos=contract.default_joint_pos,
            command_ranges=contract.command_ranges,
            gait_clock=contract.gait_clock,
        )
        cfg = RobotConfig()
        buf = io.StringIO()

        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "corr_drop.jsonl"
            servos = MockServoBus(cfg.servos, torque_enabled=False)
            orig_read = servos.read_angles_deg
            read_calls = 0

            def _flaky_burst_read(*, poll_hardware: bool = True) -> list[float]:
                nonlocal read_calls
                vals = orig_read(poll_hardware=poll_hardware)
                if poll_hardware:
                    read_calls += 1
                    # Drop 4 servos across both legs on an active step
                    if read_calls == 3:
                        for idx in (0, 2, 5, 8):
                            vals[idx] = math.nan
                return vals

            servos.read_angles_deg = _flaky_burst_read  # type: ignore[method-assign]

            with ArgoRobotInterface(
                cfg,
                imu=MockImu(cfg.imu, step_sleep=False),
                servos=servos,
                joint_names=fast_contract.joint_names,
                vel_filter_alpha=1.0,
                use_imu_thread=False,
                safety=SafetyConfig(
                    max_tilt_deg=35.0,
                    max_step_rad=fast_contract.max_step_rad,
                    disable_torque_on_exit=True,
                ),
            ) as robot:
                summary = run_policy_v32(
                    robot,
                    fast_contract,
                    _MockV32Policy((0.0,) * 10),
                    PolicyRunnerV32Config(
                        mode="stand",
                        total_steps=5,
                        standup_ms=0,
                        settle_s=0.0,
                        verify_parity=False,
                        log_jsonl=log_path,
                    ),
                    execute=True,
                    yes=True,
                    out=buf,
                )

            self.assertEqual(summary.servo_read_drops, 4)
            self.assertEqual(summary.max_drops_in_step, 4)
            self.assertEqual(summary.correlated_drop_steps_ge3, 1)
            self.assertIn("Comms screen  : FAIL", buf.getvalue())

            rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            footer = [r for r in rows if r["record_type"] == "summary"][0]
            self.assertEqual(footer["max_drops_in_step"], 4)
            self.assertEqual(footer["correlated_drop_steps_ge3"], 1)
            self.assertIn("servo_timeouts", footer)
            self.assertIn("servo_checksum_errors", footer)

        # Also test diagnose_servo_bus burst detection directly
        diag_bus = MockServoBus(cfg.servos, torque_enabled=False)
        diag_bus.open()
        orig_diag_read = diag_bus.read_angles_deg
        diag_calls = 0

        def _burst_once(*, poll_hardware: bool = True) -> list[float]:
            nonlocal diag_calls
            vals = orig_diag_read(poll_hardware=poll_hardware)
            if poll_hardware:
                diag_calls += 1
                if diag_calls == 2:
                    vals[0] = math.nan
                    vals[5] = math.nan
                    vals[9] = math.nan
            return vals

        diag_bus.read_angles_deg = _burst_once  # type: ignore[method-assign]
        diag_buf = io.StringIO()
        report = diagnose_servo_bus(
            diag_bus, duration_s=0.08, hz=60.0, jitter_samples=2, out=diag_buf
        )
        diag_bus.close()
        self.assertFalse(report.passed)
        self.assertEqual(report.max_drops_in_poll, 3)
        self.assertEqual(report.correlated_polls_ge3, 1)
        self.assertEqual(len(report.burst_events), 1)
        self.assertEqual(report.burst_events[0]["failed_ids"], [11, 21, 25])
        self.assertIn("Comms soak gate:  FAIL", diag_buf.getvalue())

    def test_v33b_extended_walk_profile_plateau_60(self) -> None:
        clock = GaitClockV32(period_steps=30, start_tick=0)
        active_steps = 0
        for i in range(720):
            vx = v32_walk_profile_vx(i, target_vx=0.20, hold_steps=180, plateau_steps=60)
            expected = 0.20 * max(0, min(i - 179, 300 - i, 30)) / 30.0
            self.assertAlmostEqual(vx, expected, places=12)
            cmd = v32_command_for_step(
                i, mode="walk-profile", target_vx=0.20, hold_steps=180, plateau_steps=60
            )
            self.assertAlmostEqual(cmd[0], expected, places=12)
            gs = clock.step(cmd[0])
            if i < 180 or i >= 300:
                self.assertFalse(gs.active)
                self.assertEqual(gs.phase, (0.0, 0.0))
            else:
                self.assertTrue(gs.active)
                self.assertEqual(gs.tick_used, (i - 180) % 30)
                active_steps += 1
        # 120 active frames = 4 exact 30-frame gait cycles (30 ramp-up + 60 plateau + 30 ramp-down)
        self.assertEqual(active_steps, 120)
        self.assertEqual(v32_walk_profile_vx(179, target_vx=0.20, hold_steps=180, plateau_steps=60), 0.0)
        self.assertAlmostEqual(
            v32_walk_profile_vx(209, target_vx=0.20, hold_steps=180, plateau_steps=60), 0.20
        )
        self.assertAlmostEqual(
            v32_walk_profile_vx(270, target_vx=0.20, hold_steps=180, plateau_steps=60), 0.20
        )
        self.assertAlmostEqual(
            v32_walk_profile_vx(299, target_vx=0.20, hold_steps=180, plateau_steps=60), 0.20 / 30.0
        )
        self.assertEqual(v32_walk_profile_vx(300, target_vx=0.20, hold_steps=180, plateau_steps=60), 0.0)

    def test_real_v33b_2160_sample_onnx_parity_offline_gate_and_cli(self) -> None:
        if not _V33B_TRANSFER_JSON.exists():
            self.skipTest("V3.3B transfer package not extracted")
        contract = PolicyContractV32.load(_V33B_TRANSFER_JSON)
        self.assertEqual(contract.task, "ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.3B")
        self.assertEqual(contract.iteration, 3895)
        self.assertEqual(contract.policy_version, "v3.3b")
        self.assertEqual(contract.obs_dim, 41)
        self.assertEqual(contract.action_dim, 10)
        self.assertEqual(contract.command_ranges.lin_vel_x, (0.0, 0.22))
        assert contract.onnx_path is not None

        # V2 loader must reject 41-D V3.3B metadata
        with self.assertRaises(ValueError):
            PolicyContract.load(_V33B_TRANSFER_JSON)

        policy = OnnxPolicyV32(
            contract.onnx_path,
            expected_obs_dim=contract.obs_dim,
            expected_action_dim=contract.action_dim,
        )
        try:
            buf = io.StringIO()
            report = verify_offline_runner_v32(
                load_robot_config(),
                contract,
                policy,
                out=buf,
            )
            self.assertTrue(report.sha256_checked)
            self.assertEqual(report.sha256_files, 6)
            self.assertIn("CPUExecutionProvider", report.providers)
            self.assertEqual(report.parity_samples, 2160)
            self.assertLess(report.parity_max_abs_err, 1e-4)
            self.assertLess(report.phase_max_abs_err, 1e-5)
            self.assertLess(report.walk_cmd_max_abs_err, 1e-5)
            self.assertLess(report.last_action_max_abs_err, 1e-5)
            self.assertIsNotNone(report.zero_obs_max_abs_err)
            assert report.zero_obs_max_abs_err is not None
            self.assertLess(report.zero_obs_max_abs_err, 1e-4)
            self.assertIn("Argo V3.3B Offline Verification Gate: PASS", buf.getvalue())
            self.assertIn("2160-sample NPZ parity: PASS", buf.getvalue())

            # Verify JSONL records tag policy_version='v3.3b' and walk_plateau_steps
            cfg = RobotConfig()
            fast_contract = PolicyContractV32(
                task=contract.task,
                control_hz=2000.0,
                obs_dim=contract.obs_dim,
                action_dim=contract.action_dim,
                obs_normalized_in_graph=contract.obs_normalized_in_graph,
                action_scale=contract.action_scale,
                action_clip=contract.action_clip,
                max_step_rad=contract.max_step_rad,
                command_time_ms=contract.command_time_ms,
                joint_names=contract.joint_names,
                default_joint_pos=contract.default_joint_pos,
                command_ranges=contract.command_ranges,
                gait_clock=contract.gait_clock,
                iteration=contract.iteration,
            )
            with tempfile.TemporaryDirectory() as td:
                log_path = Path(td) / "v33b_stand.jsonl"
                run_buf = io.StringIO()
                with ArgoRobotInterface(
                    cfg,
                    imu=MockImu(cfg.imu, step_sleep=False),
                    servos=MockServoBus(cfg.servos, torque_enabled=False),
                    joint_names=fast_contract.joint_names,
                    vel_filter_alpha=1.0,
                    use_imu_thread=False,
                    safety=SafetyConfig(
                        max_tilt_deg=35.0,
                        max_step_rad=fast_contract.max_step_rad,
                        disable_torque_on_exit=True,
                    ),
                ) as robot:
                    summary = run_policy_v32(
                        robot,
                        fast_contract,
                        policy,
                        PolicyRunnerV32Config(
                            mode="stand",
                            total_steps=5,
                            standup_ms=0,
                            settle_s=0.0,
                            verify_parity=False,
                            log_jsonl=log_path,
                        ),
                        execute=True,
                        yes=True,
                        out=run_buf,
                    )
                self.assertTrue(summary.executed)
                self.assertEqual(summary.steps, 5)
                self.assertIn("Argo V3.3B RL Policy Runner (EXECUTE)", run_buf.getvalue())
                self.assertIn("Argo V3.3B Policy Run Summary", run_buf.getvalue())
                rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(rows[0]["policy_version"], "v3.3b")
                self.assertEqual(rows[-1]["record_type"], "summary")
                self.assertEqual(rows[-1]["policy_version"], "v3.3b")
                self.assertEqual(rows[-1]["iteration"], 3895)
                self.assertEqual(rows[-1]["walk_plateau_steps"], 30)
        finally:
            policy.close()

        # CLI offline gate and mock dry-runs for V3.3B
        rc_ver = cli_main(
            ["robot", "verify-policy-v32", "--policy", str(_V33B_TRANSFER_JSON)]
        )
        self.assertEqual(rc_ver, 0)

        rc_stand_dry = cli_main(
            [
                "robot",
                "run-policy-v32",
                "--mock",
                "--policy",
                str(_V33B_TRANSFER_JSON),
                "--mode",
                "stand",
                "--max-launch-tilt-deg",
                "2.0",
            ]
        )
        self.assertEqual(rc_stand_dry, 0)

        rc_walk_dry = cli_main(
            [
                "robot",
                "run-policy-v32",
                "--mock",
                "--policy",
                str(_V33B_TRANSFER_JSON),
                "--mode",
                "walk-profile",
                "--vx",
                "0.20",
                "--walk-hold-steps",
                "180",
                "--walk-plateau-steps",
                "60",
                "--steps",
                "720",
            ]
        )
        self.assertEqual(rc_walk_dry, 0)


if __name__ == "__main__":
    unittest.main()
