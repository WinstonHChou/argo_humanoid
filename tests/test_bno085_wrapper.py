"""Contract tests for Bno085I2cImu against the bno08x_sdk pybind11 API surface."""

from __future__ import annotations

import types
import unittest
from enum import IntEnum
from unittest import mock

from argo_humanoid.config import ImuConfig
from argo_humanoid.imu.bno085 import Bno085I2cImu
from argo_humanoid.imu.types import AccuracyLevel


def _make_fake_bno08x_sdk():
    """Build an in-memory stub matching externals/bno08x-linux-sdk/python/bno08x_sdk.pyi."""
    mod = types.SimpleNamespace(__version__="1.0.0-stub")

    class SensorId(IntEnum):
        ACCELEROMETER = 0x01
        GYROSCOPE = 0x02
        MAGNETOMETER = 0x03
        ROTATION_VECTOR = 0x05
        GAME_ROTATION_VECTOR = 0x08

    class AsyncEventKind(IntEnum):
        RESET = 0
        SHTP_TX_DISCARD = 1
        GET_FEATURE_RESPONSE = 9

    class TareBasis(IntEnum):
        ROTATION_VECTOR = 0
        GAMING_ROTATION_VECTOR = 1
        GEOMAGNETIC_ROTATION_VECTOR = 2

    class AxesMask:
        def __init__(self, x: bool, y: bool, z: bool) -> None:
            self.x, self.y, self.z = x, y, z

        @staticmethod
        def axes(x: bool, y: bool, z: bool) -> AxesMask:
            return AxesMask(x, y, z)

    class Quaternion:
        def __init__(self, w: float = 1.0, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
            self.w, self.x, self.y, self.z = w, x, y, z

    class LinuxI2cHalConfig:
        device_path = ""
        address = 0
        gpio_chip_path = ""
        hintn_line_offset = -1
        nrst_line_offset = -1
        reset_open_drain = False

    class Bno085Config:
        hardware_reset_on_open = False
        reset_recovery_on_open = True
        read_product_ids_on_open = True
        enable_default_stream_set = True
        use_internal_service_thread = True
        auto_start_service_thread = True
        advert_timeout_ms = 0

    created = {}

    class FakeDevice:
        def __init__(self, i2c, cfg) -> None:
            self.i2c = i2c
            self.cfg = cfg
            self._open = False
            self.enabled: list[tuple[int, int]] = []
            self.calls: list[tuple] = []
            self.reset_cb = None
            self.pending_async: list[types.SimpleNamespace] = []
            self.drop_first_enable: set[int] = set()

        def open(self) -> None:
            self._open = True

        def close(self) -> None:
            self._open = False

        def is_open(self) -> bool:
            return self._open

        def set_on_reset(self, cb):
            self.reset_cb = cb
            return 42

        def clear_callback(self, cb_id: int) -> bool:
            self.calls.append(("clear_callback", cb_id))
            return True

        def get_product_ids(self):
            return types.SimpleNamespace(summary=lambda: "SH-2 part=0x0098a6b4 fw=3.2.13")

        def oscillator_type(self):
            return types.SimpleNamespace(name="EXTERNAL_CRYSTAL")

        def get_sensor_orientation(self):
            return Quaternion(1.0, 0.0, 0.0, 0.0)

        def set_sensor_orientation(self, q):
            self.calls.append(("set_sensor_orientation", (q.w, q.x, q.y, q.z)))

        def dynamic_calibration(self):
            return types.SimpleNamespace(
                accel=True, gyro=True, mag=False, planar=False, on_table=False
            )

        def set_dynamic_calibration(self, *, accel: bool, gyro: bool, mag: bool):
            self.calls.append(("set_dynamic_calibration", accel, gyro, mag))

        def enable_sensor(self, sid, interval_us: int):
            self.enabled.append((int(sid), interval_us))
            if int(sid) in self.drop_first_enable:
                self.drop_first_enable.remove(int(sid))
                return
            self.pending_async.append(
                types.SimpleNamespace(kind=AsyncEventKind.GET_FEATURE_RESPONSE, sensor_id=sid)
            )

        def service(self, *, timeout_ms: int = 5):
            self.calls.append(("service", timeout_ms))
            if self.reset_cb is not None and self.pending_async:
                events = list(self.pending_async)
                self.pending_async.clear()
                for ev in events:
                    self.reset_cb(ev)
            return (1, True, 0)

        def get_game_rotation_vector(self):
            return types.SimpleNamespace(
                quaternion=Quaternion(1.0, 0.0, 0.0, 0.0),
                accuracy=3,
                host_timestamp_ns=123456,
                accuracy_estimate_rad=0.02,
                sequence=7,
            )

        def get_rotation_vector(self):
            return self.get_game_rotation_vector()

        def get_accelerometer(self):
            return types.SimpleNamespace(
                value=types.SimpleNamespace(x=0.0, y=0.0, z=9.81),
                accuracy=3,
                host_timestamp_ns=123456,
                sequence=7,
            )

        def get_gyroscope(self):
            return types.SimpleNamespace(
                value=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                bias=types.SimpleNamespace(x=0.001, y=0.0, z=0.0),
                has_bias=True,
                accuracy=3,
                host_timestamp_ns=123456,
                sequence=7,
            )

        def get_magnetometer(self):
            return None

        def statistics(self):
            return types.SimpleNamespace(
                sensor_events=12,
                read_errors=0,
                write_errors=0,
                malformed_headers=0,
                payload_too_large=0,
                service_cycles=4,
            )

        def save_dcd_now(self):
            self.calls.append(("save_dcd_now",))

        def set_dcd_auto_save(self, enabled: bool):
            self.calls.append(("set_dcd_auto_save", enabled))

        def clear_dcd_and_reset(self):
            self.calls.append(("clear_dcd_and_reset",))

        def set_tare_now(self, axes, basis):
            self.calls.append(("set_tare_now", (axes.x, axes.y, axes.z), int(basis)))

        def persist_tare(self):
            self.calls.append(("persist_tare",))

        def clear_tare(self):
            self.calls.append(("clear_tare",))

    def create_i2c_device(i2c, cfg):
        dev = FakeDevice(i2c, cfg)
        created["dev"] = dev
        return dev

    mod.SensorId = SensorId
    mod.AsyncEventKind = AsyncEventKind
    mod.TareBasis = TareBasis
    mod.AxesMask = AxesMask
    mod.Quaternion = Quaternion
    mod.LinuxI2cHalConfig = LinuxI2cHalConfig
    mod.Bno085Config = Bno085Config
    mod.create_i2c_device = create_i2c_device
    return mod, created


class TestBno085I2cWrapper(unittest.TestCase):
    def test_jetson_i2c_config_and_calibration_calls(self) -> None:
        fake_sdk, created = _make_fake_bno08x_sdk()
        cfg = ImuConfig()  # Default Jetson Orin Nano /dev/i2c-7, 0x4A, 105, 106

        with mock.patch("argo_humanoid.imu.bno085._import_bno08x_sdk", return_value=fake_sdk):
            with Bno085I2cImu(cfg) as imu:
                dev = created["dev"]
                # Verify validated Jetson Orin Nano I2C settings
                self.assertEqual(dev.i2c.device_path, "/dev/i2c-7")
                self.assertEqual(dev.i2c.address, 0x4A)
                self.assertEqual(dev.i2c.gpio_chip_path, "/dev/gpiochip0")
                self.assertEqual(dev.i2c.hintn_line_offset, 105)
                self.assertEqual(dev.i2c.nrst_line_offset, 106)
                self.assertFalse(dev.i2c.reset_open_drain)
                self.assertTrue(dev.cfg.hardware_reset_on_open)
                self.assertFalse(dev.cfg.reset_recovery_on_open)
                self.assertFalse(dev.cfg.read_product_ids_on_open)
                self.assertFalse(dev.cfg.enable_default_stream_set)
                self.assertFalse(dev.cfg.use_internal_service_thread)
                self.assertFalse(dev.cfg.auto_start_service_thread)

                info = imu.get_info()
                self.assertIn("3.2.13", info.product_summary)

                imu.set_dynamic_calibration(True, True, False)
                imu.enable_calibration_streams("6dof", 50_000)
                # GET_FEATURE_RESPONSE events from enabling streams must NOT count as hub resets
                self.assertEqual(imu.health().hub_resets, 0)

                imu.service(5)
                snap = imu.snapshot("6dof")
                self.assertIsNotNone(snap.orientation)
                assert snap.orientation is not None
                self.assertEqual(snap.orientation.accuracy, AccuracyLevel.HIGH)

                # Simulate an actual AsyncEventKind.RESET hub reset callback
                dev.reset_cb(types.SimpleNamespace(kind=fake_sdk.AsyncEventKind.RESET))
                self.assertEqual(imu.health().hub_resets, 1)

                imu.save_dcd_now()
                imu.set_tare_now(x=True, y=True, z=False, basis="game_rotation_vector")
                imu.persist_tare()
                imu.set_sensor_orientation((1.0, 0.0, 0.0, 0.0))

            self.assertFalse(dev.is_open())
            self.assertIn(("save_dcd_now",), dev.calls)
            self.assertIn(
                ("set_tare_now", (True, True, False), int(fake_sdk.TareBasis.GAMING_ROTATION_VECTOR)),
                dev.calls,
            )
            self.assertIn(("persist_tare",), dev.calls)
            self.assertIn(("clear_callback", 42), dev.calls)

    def test_enable_sensor_retries_if_feature_response_dropped(self) -> None:
        fake_sdk, created = _make_fake_bno08x_sdk()
        cfg = ImuConfig()

        with (
            mock.patch("argo_humanoid.imu.bno085._import_bno08x_sdk", return_value=fake_sdk),
            Bno085I2cImu(cfg) as imu,
        ):
            dev = created["dev"]
            # Drop the first GAME_ROTATION_VECTOR enable command (simulating I2C drop)
            dev.drop_first_enable.add(int(fake_sdk.SensorId.GAME_ROTATION_VECTOR))
            imu._enable_sensor_confirmed(
                fake_sdk.SensorId.GAME_ROTATION_VECTOR,
                50_000,
                ack_timeout_s=0.02,
                max_attempts=3,
            )
            grv_calls = [
                s for s, _ in dev.enabled if s == int(fake_sdk.SensorId.GAME_ROTATION_VECTOR)
            ]
            self.assertEqual(len(grv_calls), 2)
            self.assertEqual(imu.health().hub_resets, 0)


if __name__ == "__main__":
    unittest.main()
