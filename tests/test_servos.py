"""Unit and contract tests for Phase 2 Hiwonder servo workflows and wrapper."""

from __future__ import annotations

import io
import math
import types
import unittest
from unittest import mock

from argo_humanoid.calibration.servos import (
    apply_servo_limits,
    capture_servo_pose,
    command_servo_pose,
    jog_servo,
    monitor_servos,
    probe_servos,
    verify_servos,
)
from argo_humanoid.config import ServoBusConfig
from argo_humanoid.servos import HiwonderServoBus, MockServoBus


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


if __name__ == "__main__":
    unittest.main()
