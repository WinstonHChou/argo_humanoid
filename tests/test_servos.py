"""Unit and contract tests for Phase 2 Hiwonder servo workflows and wrapper."""

from __future__ import annotations

import io
import math
import types
import unittest
from unittest import mock

from argo_humanoid.calibration.servos import (
    apply_servo_limits,
    calibrate_servo_homing,
    capture_servo_pose,
    command_servo_pose,
    jog_servo,
    monitor_servos,
    probe_servos,
    sweep_servo_limits,
    sync_usd_servo_limits,
    verify_servos,
)
from argo_humanoid.config import ServoBusConfig
from argo_humanoid.servos import HiwonderServoBus, MockServoBus
from argo_humanoid.usd_limits import load_usd_joint_limits, plan_usd_servo_limits


class TestServoWorkflows(unittest.TestCase):
    def test_probe_reports_all_ten_servos(self) -> None:
        buf = io.StringIO()
        with MockServoBus() as bus:
            report = probe_servos(bus, out=buf)
        self.assertTrue(report.all_online)
        self.assertEqual(len(report.servos), 10)
        self.assertEqual(report.warnings, [])
        text = buf.getvalue()
        self.assertIn("11  right_ankle_low", text)
        self.assertIn("25  left_hip_pitch", text)
        self.assertIn("120.0°", text)

    def test_verify_passes_on_healthy_bus(self) -> None:
        buf = io.StringIO()
        with MockServoBus() as bus:
            result = verify_servos(bus, benchmark_samples=2, out=buf)
        self.assertTrue(result.passed)
        self.assertEqual(result.online_count, 10)
        self.assertIsNotNone(result.read_angles_ms)
        self.assertIsNotNone(result.read_telemetry_ms)
        self.assertIn("Verification result: PASS", buf.getvalue())

    def test_verify_fails_on_offline_servo_or_low_vin(self) -> None:
        buf = io.StringIO()
        with MockServoBus(offline_ids={25}, vin_mv=8_500, simulated_timeouts=2) as bus:
            result = verify_servos(bus, benchmark_samples=0, out=buf)
        self.assertFalse(result.passed)
        failed = {c.name for c in result.checks if not c.passed}
        self.assertIn("all_servos_online", failed)
        self.assertIn("supply_voltage", failed)
        self.assertIn("bus_health", failed)

    def test_pose_dry_run_and_torque_guard_and_execute(self) -> None:
        buf = io.StringIO()
        with MockServoBus(torque_enabled=False) as bus:
            # Dry run never moves
            dry = command_servo_pose(bus, pose="crouch", execute=False, out=buf)
            self.assertFalse(dry.executed)
            self.assertEqual(bus.state_for(15).angle_deg, 120.0)

            # Execute refuses while torque is OFF unless --enable-torque is set
            with self.assertRaises(RuntimeError):
                command_servo_pose(bus, pose="crouch", execute=True, enable_torque=False, out=buf)

            # Execute with enable_torque moves synchronously
            done = command_servo_pose(
                bus, pose="crouch", time_ms=1000, execute=True, enable_torque=True, out=buf
            )
            self.assertTrue(done.executed)
            self.assertEqual(bus.state_for(15).angle_deg, 180.0)
            self.assertEqual(bus.state_for(25).angle_deg, 60.0)
            self.assertEqual(bus.state_for(13).angle_deg, 90.0)

            # Return home
            home = command_servo_pose(bus, pose="home", time_ms=800, execute=True, out=buf)
            self.assertTrue(home.executed)
            self.assertEqual(bus.state_for(15).angle_deg, 120.0)
            self.assertEqual(bus.state_for(25).angle_deg, 120.0)

    def test_jog_servo_dry_run_execute_and_bounds(self) -> None:
        buf = io.StringIO()
        with MockServoBus(torque_enabled=True) as bus:
            dry = jog_servo(bus, 15, delta_deg=10.0, execute=False, out=buf)
            self.assertFalse(dry.executed)
            self.assertAlmostEqual(dry.target_deg, 130.0)
            self.assertAlmostEqual(bus.state_for(15).angle_deg, 120.0)

            moved = jog_servo(bus, 15, delta_deg=10.0, execute=True, out=buf)
            self.assertTrue(moved.executed)
            self.assertAlmostEqual(bus.state_for(15).angle_deg, 130.0)

            with self.assertRaises(ValueError):
                jog_servo(bus, 15, target_deg=260.0, execute=True, out=buf)

    def test_capture_and_monitor_and_limits(self) -> None:
        buf = io.StringIO()
        with MockServoBus(initial_angles_deg={15: 179.5, 25: 60.5}) as bus:
            captured = capture_servo_pose(bus, target="crouch", out=buf)
            self.assertAlmostEqual(captured[15], 179.5)
            self.assertAlmostEqual(captured[25], 60.5)

            summary = monitor_servos(bus, duration_s=0.01, hz=100.0, show_delta=True, out=buf)
            self.assertGreaterEqual(summary.samples, 1)

            # Dry run limits leaves defaults unchanged
            apply_servo_limits(
                bus,
                apply_angle_limits=True,
                vin_limits_mv=(9_000, 13_500),
                max_temp_c=75,
                execute=False,
                out=buf,
            )
            self.assertEqual(bus.state_for(11).temp_limit_c, 85)

            # Execute writes protection limits
            apply_servo_limits(
                bus,
                apply_angle_limits=True,
                vin_limits_mv=(9_000, 13_500),
                max_temp_c=75,
                execute=True,
                out=buf,
            )
            self.assertEqual(bus.state_for(11).vin_limits_mv, (9_000, 13_500))
            self.assertEqual(bus.state_for(11).temp_limit_c, 75)


def _make_fake_hiwonder_bus():
    """In-memory stub matching externals/hiwonder-servo-classic-sdk/python/hiwonder_bus/__init__.pyi."""
    created: dict[str, object] = {}

    class FakeBus:
        def __init__(self, device="", baudrate=115200, read_timeout_ms=50, write_timeout_ms=100, low_latency=True):
            self.device = device
            self.baudrate = baudrate
            self.read_timeout_ms = read_timeout_ms
            self.write_timeout_ms = write_timeout_ms
            self.low_latency = low_latency
            self.closed = False
            self.calls: list[tuple] = []
            created["bus"] = self

        def close(self) -> None:
            self.closed = True

        def scan_ids(self, first: int = 1, last: int = 30, timeout_ms: int = 15) -> list[int]:
            self.calls.append(("scan_ids", first, last, timeout_ms))
            return [11, 12, 13, 14, 15, 21, 22, 23, 24, 25]

        def broadcast_move_stop(self) -> bool:
            self.calls.append(("broadcast_move_stop",))
            return True

        def last_hint(self) -> str:
            return "stub-adapter"

        def stats(self):
            return types.SimpleNamespace(
                tx_bytes=100,
                rx_bytes=80,
                writes=2,
                transactions=10,
                timeouts=0,
                checksum_errors=0,
                io_errors=0,
                echo_drops=0,
            )

    class FakeServo:
        def __init__(self, bus, servo_id: int) -> None:
            self.bus = bus
            self.id = servo_id
            self.refreshed = 0
            self.initialized = 0
            self.angle = 120.0
            self.limits = (0.0, 240.0)
            self.vin_limits = (4500, 14000)
            self.temp_limit = 85
            self.torque = True
            self.online = True

        def initialize(self, disable_torque: bool = True) -> None:
            self.initialized += 1
            if disable_torque:
                self.torque = False

        def refresh(self) -> bool:
            self.refreshed += 1
            return True

        def read_telemetry(self):
            return types.SimpleNamespace(
                id=self.id, angle_deg=self.angle, vin_mv=11500, temp_c=30, valid=True
            )

        def get_last_instant_move(self):
            return (self.angle, 0)

        def get_angle_offset(self, poll_hardware: bool = False) -> float:
            del poll_hardware
            return 0.0

        def get_angle_limits(self, poll_hardware: bool = False) -> tuple[float, float]:
            del poll_hardware
            return self.limits

        def get_vin_limits(self, poll_hardware: bool = False) -> tuple[int, int]:
            del poll_hardware
            return self.vin_limits

        def get_temp_limit(self, poll_hardware: bool = False) -> int:
            del poll_hardware
            return self.temp_limit

        def is_torque_enabled(self, poll_hardware: bool = False) -> bool:
            if poll_hardware and not self.online:
                raise TimeoutError(f"Servo {self.id} timed out")
            return self.torque

        def try_set_torque(self, enable: bool) -> tuple[bool, int]:
            self.bus.calls.append(("try_set_torque", self.id, enable))
            if self.online:
                self.torque = enable
            return (self.online, 0)

        def is_motor_mode(self, poll_hardware: bool = False) -> bool:
            del poll_hardware
            return False

        def is_led_power_on(self, poll_hardware: bool = False) -> bool:
            del poll_hardware
            return False

        def get_led_error_triggers(self, poll_hardware: bool = False) -> tuple[bool, bool, bool]:
            del poll_hardware
            return (True, True, True)

        def move(self, angle: float, time: int = 0, relative: bool = False, wait: bool = False) -> None:
            self.bus.calls.append(("move", self.id, angle, time, relative, wait))
            self.angle = angle

        def set_angle_limits(self, lo: float, hi: float) -> None:
            self.limits = (lo, hi)

        def set_vin_limits(self, lo: int, hi: int) -> None:
            self.vin_limits = (lo, hi)

        def set_temp_limit(self, max_c: int) -> None:
            self.temp_limit = max_c

    def read_angles(_bus, servos, poll_hardware: bool = True):
        del poll_hardware
        return [s.angle for s in servos]

    def read_telemetry(_bus, servos):
        return [s.read_telemetry() for s in servos]

    def set_torque(bus, servos, enable: bool) -> int:
        bus.calls.append(("set_torque", [s.id for s in servos], enable))
        for s in servos:
            if s.online:
                s.torque = enable
        return len(servos) * 7

    def move_sync(bus, servos, angles, time_ms: int = 0, start: bool = True) -> int:
        bus.calls.append(("move_sync", [s.id for s in servos], list(angles), time_ms, start))
        for s, a in zip(servos, angles, strict=True):
            s.angle = a
        return len(servos) * 10 + (6 if start else 0)

    mod = types.SimpleNamespace(
        SerialBus=FakeBus,
        Servo=FakeServo,
        read_angles=read_angles,
        read_telemetry=read_telemetry,
        set_torque=set_torque,
        move_sync=move_sync,
        make_simulated_bus=lambda _ids: FakeBus(device="simulator"),
    )
    return mod, created


class TestHiwonderWrapperContract(unittest.TestCase):
    def test_wrapper_uses_refresh_never_initialize_and_forwards_batch_calls(self) -> None:
        fake_mod, created = _make_fake_hiwonder_bus()
        cfg = ServoBusConfig()
        with (
            mock.patch("argo_humanoid.servos.bus._import_hiwonder_bus", return_value=fake_mod),
            mock.patch("argo_humanoid.servos.bus.time.sleep") as mock_sleep,
            HiwonderServoBus(cfg) as bus,
        ):
            snaps = bus.inspect_all()
            self.assertEqual(len(snaps), 10)
            self.assertTrue(all(s.online and math.isfinite(s.angle_deg) for s in snaps))
            # Verify initialize() (which disables torque) was never called
            for srv in bus._servos:
                self.assertEqual(srv.initialized, 0)
                self.assertGreaterEqual(srv.refreshed, 1)

            bus.move_sync_deg(cfg.crouch_angles_deg, time_ms=600, start=True)
            self.assertAlmostEqual(bus.read_angles_deg()[4], 180.0)
            self.assertAlmostEqual(bus.read_angles_deg()[9], 60.0)

            bus.move_single_deg(15, 135.0, time_ms=300)
            self.assertAlmostEqual(bus.read_angles_deg()[4], 135.0)

            bus.set_torque(False, [15, 25])
            self.assertTrue(bus.broadcast_stop())

        fake_bus = created["bus"]
        self.assertTrue(fake_bus.closed)
        self.assertIn(("set_torque", [15, 25], False), fake_bus.calls)
        self.assertIn(("broadcast_move_stop",), fake_bus.calls)
        # TX drain guard must sleep before close() so PosixTransport::close()
        # does not discard in-flight frames via tcflush(TCIOFLUSH).
        self.assertGreaterEqual(mock_sleep.call_count, 1)

    def test_set_torque_retries_dropped_batch_tail_and_reports_offline(self) -> None:
        fake_mod, created = _make_fake_hiwonder_bus()

        # Simulate a truncated batch write: only the first 4 servos flip torque;
        # the remaining 6 stay ON until retried individually.
        def truncated_batch_torque(bus, servos, enable: bool) -> int:
            bus.calls.append(("set_torque", [s.id for s in servos], enable))
            for s in servos[:4]:
                if s.online:
                    s.torque = enable
            return len(servos) * 7

        fake_mod.set_torque = truncated_batch_torque
        cfg = ServoBusConfig()
        with (
            mock.patch("argo_humanoid.servos.bus._import_hiwonder_bus", return_value=fake_mod),
            mock.patch("argo_humanoid.servos.bus.time.sleep"),
            HiwonderServoBus(cfg) as bus,
        ):
            bus.set_torque(False)
            self.assertTrue(all(not s.torque for s in bus._servos))

            # Now mark servo 11 offline while turning torque back ON, then OFF:
            # all 9 online servos must still turn OFF and RuntimeError must name 11.
            for s in bus._servos:
                s.torque = True
            bus._servo_for(11).online = False
            with self.assertRaises(RuntimeError) as ctx:
                bus.set_torque(False)
            self.assertIn("11 (no response)", str(ctx.exception))
            self.assertTrue(all(not s.torque for s in bus._servos if s.id != 11))

        fake_bus = created["bus"]
        retried_ids = [c[1] for c in fake_bus.calls if c[0] == "try_set_torque"]
        for expected_id in (15, 21, 22, 23, 24, 25):
            self.assertIn(expected_id, retried_ids)


class TestHomingAndUsdLimits(unittest.TestCase):
    def test_usd_limit_parsing_and_safe_vs_exact_sync(self) -> None:
        usd_limits = load_usd_joint_limits("assets/usd/robot.usda")
        self.assertEqual(len(usd_limits), 10)
        self.assertEqual((usd_limits["right_knee_pitch"].lower_deg, usd_limits["right_knee_pitch"].upper_deg), (-15.0, 65.0))
        self.assertEqual((usd_limits["right_hip_roll"].lower_deg, usd_limits["right_hip_roll"].upper_deg), (-50.0, 15.0))
        self.assertEqual((usd_limits["left_hip_roll"].lower_deg, usd_limits["left_hip_roll"].upper_deg), (-15.0, 50.0))

        cfg = ServoBusConfig()
        hw = {j.servo_id: (j.min_deg, j.max_deg) for j in cfg.joints}
        safe_plans = {p.servo_id: p for p in plan_usd_servo_limits(cfg.joints, "assets/usd/robot.usda", current_hw_limits=hw)}
        # Knees tighten cleanly to [55.0, 135.0] inside mechanical stops
        self.assertEqual(safe_plans[13].target_deg, (55.0, 135.0))
        self.assertEqual(safe_plans[23].target_deg, (55.0, 135.0))
        # Hip pitches clamp rear stop to HW while tightening front stop to USD (210 / 30)
        self.assertEqual(safe_plans[15].target_deg, (84.5, 210.0))
        self.assertEqual(safe_plans[25].target_deg, (30.0, 160.3))
        # Hip rolls keep tighter HW stops
        self.assertEqual(safe_plans[14].target_deg, (75.6, 130.6))
        self.assertEqual(safe_plans[24].target_deg, (106.3, 166.8))
        # Parallel ankles remain coupled and unchanged
        for sid in (11, 12, 21, 22):
            self.assertTrue(safe_plans[sid].coupled)
            self.assertEqual(safe_plans[sid].target_deg, hw[sid])

        # Execute safe sync against MockServoBus
        buf = io.StringIO()
        with MockServoBus(cfg) as bus:
            sync_usd_servo_limits(bus, "assets/usd/robot.usda", execute=True, out=buf)
            self.assertEqual(bus.state_for(13).angle_limits_deg, (55.0, 135.0))
            self.assertEqual(bus.state_for(15).angle_limits_deg, (84.5, 210.0))
            self.assertEqual(bus.state_for(25).angle_limits_deg, (30.0, 160.3))
            # Exact USD widens hip pitch past current HW stops and prints warning
            buf2 = io.StringIO()
            plans_exact = sync_usd_servo_limits(bus, "assets/usd/robot.usda", exact_usd=True, execute=False, out=buf2)
            self.assertTrue(any(p.widens_hw for p in plans_exact))
            self.assertIn("WARNING: --exact-usd widens", buf2.getvalue())

    def test_manual_homing_disables_torque_and_commits_eeprom(self) -> None:
        buf = io.StringIO()
        # Simulate manually placed servos slightly off 120.0 with pre-existing offset on ID 11.
        # Prompts: refresh ('r'), capture (''), confirm move (''), save EEPROM ('y'), release torque ('').
        answers = iter(["r", "", "", "y", ""])
        torque_during_eeprom_prompt: list[bool] = []
        with MockServoBus(
            torque_enabled=True,
            initial_angles_deg={11: 124.8, 15: 115.2, 23: 105.0},
            initial_offsets_deg={11: 2.4},
        ) as bus:
            def _prompt(msg: str) -> str:
                if "Save offsets permanently" in msg:
                    # During final confirmation, all online servos must be holding 120.0 with torque ON.
                    torque_during_eeprom_prompt.extend(
                        bus.state_for(j.servo_id).torque_enabled for j in bus.config.joints
                    )
                return next(answers)

            res = calibrate_servo_homing(
                bus,
                servo_ids=[11, 15],
                move_time_ms=0,
                prompt_fn=_prompt,
                out=buf,
            )
            self.assertFalse(res.aborted)
            self.assertTrue(res.saved_eeprom)
            self.assertTrue(res.torque_disabled_on_exit)
            # Confirmation phase held all 10 servos at 120.0° with torque ON
            self.assertEqual(len(torque_during_eeprom_prompt), 10)
            self.assertTrue(all(torque_during_eeprom_prompt))
            self.assertEqual(len(res.confirmed_angles_deg), 10)
            for sid in bus.config.servo_ids:
                self.assertAlmostEqual(res.confirmed_angles_deg[sid], 120.0, places=1)
            # On exit, ALL servos must have torque disabled
            self.assertTrue(all(not bus.state_for(j.servo_id).torque_enabled for j in bus.config.joints))
            # Physical angles remain at 120.0° and EEPROM offsets were persisted
            self.assertAlmostEqual(bus.state_for(11).angle_deg, 120.0, places=1)
            self.assertAlmostEqual(bus.state_for(15).angle_deg, 120.0, places=1)
            self.assertAlmostEqual(bus.permanent_offset_for(11), 7.2, places=1)
            self.assertAlmostEqual(bus.permanent_offset_for(15), -4.8, places=1)

    def test_manual_homing_step_mode_holds_others_at_ram_home_and_turns_off_on_exit(self) -> None:
        buf = io.StringIO()
        # Step through 3 servos: skip 12, capture 13 (inverted firmware sign), capture 15 (needs >30 deg).
        # Start with non-target servos AWAY from 120.0° to verify step mode automatically moves them
        # to their 120.0° RAM homing position and locks each finished servo back at 120.0°.
        # Prompts: start (''), skip 12 ('s'), capture 13 (''), capture 15 (''), decline EEPROM ('n'), exit torque-off ('').
        responses = iter(["", "s", "", "", "n", ""])
        observed_limp_sets: list[set[int]] = []
        observed_other_angles: list[dict[int, float]] = []

        with MockServoBus(
            torque_enabled=False,
            offset_sign=-1,
            initial_angles_deg={12: 112.0, 13: 105.0, 14: 108.0, 15: 135.0, 23: 92.0},
            initial_offsets_deg={13: 0.0, 15: 0.0},
        ) as bus:
            def _prompt(msg: str) -> str:
                if "capture & hold" in msg:
                    limp = {
                        j.servo_id
                        for j in bus.config.joints
                        if not bus.state_for(j.servo_id).torque_enabled
                    }
                    observed_limp_sets.append(limp)
                    observed_other_angles.append(
                        {
                            j.servo_id: bus.state_for(j.servo_id).angle_deg
                            for j in bus.config.joints
                            if j.servo_id not in limp
                        }
                    )
                    # Simulate the operator manually rotating the currently limp joint by hand
                    # to its desired physical homing position before pressing Enter.
                    if limp == {13}:
                        bus.state_for(13).angle_deg = 126.0
                    elif limp == {15}:
                        bus.state_for(15).angle_deg = 162.0
                return next(responses)

            res = calibrate_servo_homing(
                bus,
                servo_ids=[12, 13, 15],
                mode="step",
                move_time_ms=0,
                prompt_fn=_prompt,
                out=buf,
            )
            self.assertEqual(observed_limp_sets, [{12}, {13}, {15}])
            # At every step, every OTHER torque-ON servo must sit at its 120.0° RAM homing position.
            for others_map in observed_other_angles:
                self.assertEqual(len(others_map), 9)
                for sid, ang in others_map.items():
                    self.assertAlmostEqual(ang, 120.0, places=1, msg=f"other servo {sid} not at 120°")

            # Final confirmation table must cover all 10 online servos at 120.0°.
            self.assertEqual(len(res.confirmed_angles_deg), 10)
            for sid, ang in res.confirmed_angles_deg.items():
                self.assertAlmostEqual(ang, 120.0, places=1, msg=f"confirmed servo {sid} not at 120°")

            # At end of program, torque MUST be OFF on all servos.
            self.assertTrue(res.torque_disabled_on_exit)
            self.assertTrue(all(not bus.state_for(j.servo_id).torque_enabled for j in bus.config.joints))

            by_id = {e.servo_id: e for e in res.entries}
            self.assertTrue(by_id[12].skipped)
            # Auto-detected inverted sign so readback lands on 120.0
            self.assertAlmostEqual(by_id[13].new_offset_deg, -6.0, places=1)
            self.assertAlmostEqual(bus.state_for(13).angle_deg, 120.0, places=1)
            self.assertIn("inverted", by_id[13].note)
            # Servo 15 requires +42 deg (> 30 deg) -> flagged out_of_range
            self.assertTrue(by_id[15].out_of_range)
            self.assertFalse(res.saved_eeprom)

    def test_manual_homing_step_mode_abort_restores_ram_offsets_and_disables_torque(self) -> None:
        buf = io.StringIO()
        # Prompts: start (''), capture 13 (''), abort on 14 ('q')
        responses = iter(["", "", "q"])
        with MockServoBus(
            torque_enabled=False,
            initial_angles_deg={13: 124.8, 14: 118.0},
            initial_offsets_deg={13: 1.2, 14: 0.0},
        ) as bus:
            res = calibrate_servo_homing(
                bus,
                servo_ids=[13, 14],
                mode="step",
                move_time_ms=0,
                prompt_fn=lambda _p: next(responses),
                out=buf,
            )
            self.assertTrue(res.aborted)
            self.assertTrue(res.torque_disabled_on_exit)
            # Servo 13's RAM offset written in step 1 must be rolled back on abort.
            self.assertAlmostEqual(bus.state_for(13).angle_offset_deg, 1.2, places=2)
            # All servos must have torque disabled on abort.
            self.assertTrue(all(not bus.state_for(j.servo_id).torque_enabled for j in bus.config.joints))

    def test_manual_homing_disables_torque_on_keyboard_interrupt(self) -> None:
        buf = io.StringIO()
        calls = 0

        def _interrupt_prompt(_msg: str) -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                return ""  # start step mode (moves other servos to 120° with torque ON)
            raise KeyboardInterrupt

        with MockServoBus(torque_enabled=False) as bus:
            with self.assertRaises(KeyboardInterrupt):
                calibrate_servo_homing(
                    bus,
                    servo_ids=[13, 14],
                    mode="step",
                    move_time_ms=0,
                    prompt_fn=_interrupt_prompt,
                    out=buf,
                )
            # finally-guard must turn OFF torque on all servos even on Ctrl+C.
            self.assertTrue(all(not bus.state_for(j.servo_id).torque_enabled for j in bus.config.joints))

    def test_manual_homing_reset_zeros_offsets(self) -> None:
        buf = io.StringIO()
        with MockServoBus(
            torque_enabled=True,
            initial_offsets_deg={11: 3.6, 21: 13.68},
        ) as bus:
            res = calibrate_servo_homing(
                bus,
                servo_ids=[11, 21],
                move_time_ms=0,
                reset=True,
                permanent=True,
                auto_confirm=True,
                out=buf,
            )
            self.assertTrue(res.saved_eeprom)
            self.assertTrue(res.torque_disabled_on_exit)
            self.assertAlmostEqual(bus.permanent_offset_for(11), 0.0, places=2)
            self.assertAlmostEqual(bus.permanent_offset_for(21), 0.0, places=2)
            self.assertTrue(all(not bus.state_for(j.servo_id).torque_enabled for j in bus.config.joints))

    def test_limit_sweep_dry_run_defaults_to_direct_drive_and_respects_hw_intersection(self) -> None:
        buf = io.StringIO()
        with MockServoBus(torque_enabled=False) as bus:
            # Tighten HW EEPROM on ID 13 to USD [55.0, 135.0] while config still has [49.9, 143.5]
            bus.set_angle_limits(13, 55.0, 135.0)
            res = sweep_servo_limits(bus, margin_deg=2.0, execute=False, out=buf)
            self.assertFalse(res.executed)
            self.assertFalse(res.aborted)
            # Defaults to the 6 direct-drive joints (skipping coupled ankles 11, 12, 21, 22)
            self.assertEqual([e.servo_id for e in res.entries], [13, 14, 15, 23, 24, 25])
            by_id = {e.servo_id: e for e in res.entries}
            self.assertEqual(by_id[13].test_min_deg, 57.0)
            self.assertEqual(by_id[13].test_max_deg, 133.0)
            # Torque must remain untouched during dry-run
            self.assertTrue(all(not bus.state_for(j.servo_id).torque_enabled for j in bus.config.joints))

            # --include-ankles covers all 10 servos and emits coupled warning
            buf2 = io.StringIO()
            res_all = sweep_servo_limits(bus, include_ankles=True, margin_deg=0.0, execute=False, out=buf2)
            self.assertEqual(len(res_all.entries), 10)
            self.assertIn("WARNING: Coupled parallel ankle", buf2.getvalue())

    def test_limit_sweep_interactive_holds_others_at_home_and_disables_torque_on_exit(self) -> None:
        buf = io.StringIO()
        # Test IDs [13, 14]:
        # Prompts: start (''), ID 13 move MIN (''), return HOME (''), move MAX (''), return HOME (''),
        #          ID 14 skip ('s'), exit torque-off ('').
        responses = iter(["", "", "", "", "", "s", ""])
        observed_angles_at_limits: list[tuple[str, float, dict[int, float]]] = []

        with MockServoBus(
            torque_enabled=False,
            initial_angles_deg={13: 110.0, 14: 105.0, 23: 95.0},
        ) as bus:
            bus.set_angle_limits(13, 55.0, 135.0)

            def _prompt(msg: str) -> str:
                if "return ID 13 to HOME" in msg:
                    others = {
                        j.servo_id: bus.state_for(j.servo_id).angle_deg
                        for j in bus.config.joints
                        if j.servo_id != 13
                    }
                    observed_angles_at_limits.append((msg, bus.state_for(13).angle_deg, others))
                return next(responses)

            res = sweep_servo_limits(
                bus,
                servo_ids=[13, 14],
                margin_deg=2.0,
                time_ms=0,
                hold_ms=0,
                execute=True,
                prompt_fn=_prompt,
                out=buf,
            )
            self.assertTrue(res.executed)
            self.assertFalse(res.aborted)
            self.assertTrue(res.torque_disabled_on_exit)
            # Observed ID 13 at MIN (57.0°) then MAX (133.0°), while all other 9 servos held 120.0°
            self.assertEqual(len(observed_angles_at_limits), 2)
            self.assertAlmostEqual(observed_angles_at_limits[0][1], 57.0, places=1)
            self.assertAlmostEqual(observed_angles_at_limits[1][1], 133.0, places=1)
            for _msg, _ang, others in observed_angles_at_limits:
                for sid, oang in others.items():
                    self.assertAlmostEqual(oang, 120.0, places=1, msg=f"other servo {sid} drifted")

            by_id = {e.servo_id: e for e in res.entries}
            self.assertAlmostEqual(by_id[13].measured_min_deg or 0.0, 57.0, places=1)
            self.assertAlmostEqual(by_id[13].measured_max_deg or 0.0, 133.0, places=1)
            self.assertTrue(by_id[14].skipped)
            # Returned to home and torque OFF on all servos at exit
            self.assertAlmostEqual(bus.state_for(13).angle_deg, 120.0, places=1)
            self.assertTrue(all(not bus.state_for(j.servo_id).torque_enabled for j in bus.config.joints))

    def test_limit_sweep_abort_and_keyboard_interrupt_stop_and_release_torque(self) -> None:
        buf = io.StringIO()
        # Abort mid-limit ('q' while at MIN) -> must broadcast stop and turn torque OFF
        responses = iter(["", "", "q"])
        with MockServoBus(torque_enabled=False) as bus:
            res = sweep_servo_limits(
                bus,
                servo_ids=[13],
                margin_deg=2.0,
                time_ms=0,
                hold_ms=0,
                execute=True,
                prompt_fn=lambda _m: next(responses),
                out=buf,
            )
            self.assertTrue(res.aborted)
            self.assertTrue(res.torque_disabled_on_exit)
            self.assertGreaterEqual(bus.stop_calls, 1)
            self.assertTrue(all(not bus.state_for(j.servo_id).torque_enabled for j in bus.config.joints))

        # Ctrl+C -> must broadcast stop and turn torque OFF before re-raising
        buf2 = io.StringIO()
        calls = 0

        def _ctrl_c(_msg: str) -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                return ""
            raise KeyboardInterrupt

        with MockServoBus(torque_enabled=False) as bus2:
            with self.assertRaises(KeyboardInterrupt):
                sweep_servo_limits(
                    bus2,
                    servo_ids=[13],
                    time_ms=0,
                    hold_ms=0,
                    execute=True,
                    prompt_fn=_ctrl_c,
                    out=buf2,
                )
            self.assertGreaterEqual(bus2.stop_calls, 1)
            self.assertTrue(all(not bus2.state_for(j.servo_id).torque_enabled for j in bus2.config.joints))


if __name__ == "__main__":
    unittest.main()
