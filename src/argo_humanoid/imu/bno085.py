"""Jetson Orin Nano I2C-SHTP BNO085 backend wrapping ``bno08x_sdk``."""

from __future__ import annotations

import contextlib
import time
from typing import Any, Literal

from ..config import ImuConfig
from ..math_utils import QuatWxyz, quat_normalize
from .types import (
    AccuracyLevel,
    BusHealth,
    DynamicCalState,
    ImuInfo,
    ImuSnapshot,
    QuaternionReading,
    TareMode,
    VectorReading,
)


def _import_bno08x_sdk() -> Any:
    try:
        import bno08x_sdk  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "The native 'bno08x_sdk' module is not installed in this Python environment.\n"
            "Build and install it from the submodule on your Jetson with uv:\n"
            "  sudo apt-get install -y python3-dev libgpiod-dev cmake ninja-build g++\n"
            "  uv sync --extra imu\n"
            "Or pass --mock to run without hardware."
        ) from exc
    return bno08x_sdk


class Bno085I2cImu:
    """Safe lifecycle wrapper around ``bno08x_sdk.create_i2c_device``.

    Applies the Jetson Orin Nano I2C configuration validated in
    ``externals/bno08x-linux-sdk/docs/I2C_SHTP.md``:
    - Raw I2C on ``/dev/i2c-7`` (pins 3 & 5) + ``HINTN`` on ``gpiochip0:105`` (pin 29).
    - Push-pull ``NRST`` on ``gpiochip0:106`` (pin 31) when ``nrst_line_offset >= 0``.
    - Always releases GPIO lines cleanly in ``close()`` / ``__exit__()``.
    """

    def __init__(self, config: ImuConfig) -> None:
        self._config = config
        self._bx: Any = None
        self._imu: Any = None
        self._reset_events: int = 0
        self._feature_responses: set[int] = set()
        self._reset_cb_id: int | None = None

    @property
    def config(self) -> ImuConfig:
        return self._config

    def _require_open(self) -> Any:
        if self._imu is None or not self._imu.is_open():
            raise RuntimeError("BNO085 device is not open. Use 'with Bno085I2cImu(cfg) as imu:'.")
        return self._imu

    def open(self) -> None:
        if self._imu is not None and self._imu.is_open():
            return
        bx = _import_bno08x_sdk()
        self._bx = bx
        self._reset_events = 0
        self._feature_responses.clear()

        i2c = bx.LinuxI2cHalConfig()
        i2c.device_path = self._config.device_path
        i2c.address = self._config.address
        i2c.gpio_chip_path = self._config.gpio_chip_path
        i2c.hintn_line_offset = self._config.hintn_line_offset
        i2c.nrst_line_offset = self._config.nrst_line_offset
        i2c.reset_open_drain = self._config.reset_open_drain

        cfg = bx.Bno085Config()
        cfg.hardware_reset_on_open = self._config.hardware_reset_on_open
        cfg.reset_recovery_on_open = False
        cfg.read_product_ids_on_open = False
        cfg.enable_default_stream_set = False
        cfg.use_internal_service_thread = False
        cfg.auto_start_service_thread = False
        # Give extra time for manual reset when NRST is not wired to the Jetson.
        cfg.advert_timeout_ms = (
            self._config.advert_timeout_ms
            if self._config.hardware_reset_on_open
            else max(self._config.advert_timeout_ms, 30_000)
        )

        imu = bx.create_i2c_device(i2c, cfg)
        try:
            imu.open()
            self._reset_cb_id = imu.set_on_reset(self._on_async_event)
        except Exception:
            with contextlib.suppress(Exception):
                imu.close()
            raise
        self._imu = imu

    def _on_async_event(self, event: Any) -> None:
        """Handle SH-2 AsyncEvents delivered via ``set_on_reset``.

        Note: ``bno08x_sdk`` invokes this callback for ALL ``AsyncEvent`` kinds
        (including ``GET_FEATURE_RESPONSE``), not only hub resets.
        """
        async_enum = getattr(self._bx, "AsyncEventKind", None)
        kind = getattr(event, "kind", None)
        if async_enum is None:
            self._reset_events += 1
            return
        if kind == async_enum.RESET:
            self._reset_events += 1
        elif kind == async_enum.GET_FEATURE_RESPONSE:
            sid = getattr(event, "sensor_id", None)
            if sid is not None:
                self._feature_responses.add(int(sid))

    def close(self) -> None:
        if self._imu is not None:
            if self._reset_cb_id is not None:
                with contextlib.suppress(Exception):
                    self._imu.clear_callback(self._reset_cb_id)
            try:
                self._imu.close()
            finally:
                self._imu = None
                self._reset_cb_id = None

    def __enter__(self) -> Bno085I2cImu:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.close()
        return False

    def get_info(self) -> ImuInfo:
        imu = self._require_open()
        prod = imu.get_product_ids().summary()

        osc_name = "unknown"
        with contextlib.suppress(Exception):
            osc_name = imu.oscillator_type().name.lower()

        orient = self.get_sensor_orientation()
        dyn_cal: DynamicCalState | None = None
        with contextlib.suppress(Exception):
            dyn_cal = self.get_dynamic_calibration()

        return ImuInfo(
            backend=f"bno08x_sdk {getattr(self._bx, '__version__', 'unknown')}",
            transport=(
                f"i2c:{self._config.device_path}@0x{self._config.address:02x} "
                f"(chip={self._config.gpio_chip_path}, "
                f"hintn={self._config.hintn_line_offset}, "
                f"nrst={self._config.nrst_line_offset})"
            ),
            product_summary=prod,
            oscillator_type=osc_name,
            sensor_orientation_wxyz=orient,
            dynamic_calibration=dyn_cal,
        )

    def _enable_sensor_confirmed(
        self,
        sensor_id: Any,
        interval_us: int,
        *,
        ack_timeout_s: float = 0.25,
        max_attempts: int = 3,
    ) -> None:
        """Enable one sensor and pump ``service()`` until ``GET_FEATURE_RESPONSE`` arrives.

        CEVA's ``sh2_setSensorConfig`` is fire-and-forget; sending multiple
        ``enable_sensor`` commands back-to-back over I2C without draining
        ``HINTN`` can cause the BNO085 hub to drop subsequent commands.
        """
        imu = self._require_open()
        target_id = int(sensor_id)
        for _ in range(max_attempts):
            self._feature_responses.discard(target_id)
            imu.enable_sensor(sensor_id, interval_us)
            deadline = time.monotonic() + ack_timeout_s
            while time.monotonic() < deadline:
                imu.service(timeout_ms=10)
                if target_id in self._feature_responses:
                    return

    def enable_calibration_streams(
        self, mode: Literal["6dof", "9dof"], interval_us: int
    ) -> None:
        imu = self._require_open()
        imu.service(timeout_ms=5)
        sid = self._bx.SensorId
        rv_id = sid.GAME_ROTATION_VECTOR if mode == "6dof" else sid.ROTATION_VECTOR
        sensors = [rv_id, sid.ACCELEROMETER, sid.GYROSCOPE]
        if mode == "9dof":
            sensors.append(sid.MAGNETOMETER)
        for sensor_id in sensors:
            self._enable_sensor_confirmed(sensor_id, interval_us)

    def enable_runtime_streams(
        self, mode: Literal["6dof", "9dof"], interval_us: int
    ) -> None:
        imu = self._require_open()
        # Leave BNO085 factory boot default (gyro=False, mag=True) so gyro ZRO locks
        # when stationary and mag dynamic cal stays disabled in 6-DOF servo environments.
        self.set_dynamic_calibration(accel=True, gyro=True, mag=(mode == "9dof"))
        imu.service(timeout_ms=5)
        sid = self._bx.SensorId
        rv_id = sid.GAME_ROTATION_VECTOR if mode == "6dof" else sid.ROTATION_VECTOR
        for sensor_id in (rv_id, sid.GYROSCOPE, sid.ACCELEROMETER):
            self._enable_sensor_confirmed(sensor_id, interval_us)

    def service(self, timeout_ms: int = 5) -> None:
        imu = self._require_open()
        imu.service(timeout_ms=timeout_ms)

    def snapshot(self, mode: Literal["6dof", "9dof"] = "6dof") -> ImuSnapshot:
        imu = self._require_open()
        rv = (
            imu.get_game_rotation_vector()
            if mode == "6dof"
            else imu.get_rotation_vector()
        )
        acc = imu.get_accelerometer()
        gyr = imu.get_gyroscope()
        mag = imu.get_magnetometer()

        orient_reading = None
        if rv is not None:
            q = rv.quaternion
            orient_reading = QuaternionReading(
                quaternion=(float(q.w), float(q.x), float(q.y), float(q.z)),
                accuracy=AccuracyLevel.from_int(int(rv.accuracy)),
                host_timestamp_ns=int(rv.host_timestamp_ns),
                accuracy_estimate_rad=float(rv.accuracy_estimate_rad),
                sequence=int(rv.sequence),
            )

        acc_reading = None
        if acc is not None:
            v = acc.value
            acc_reading = VectorReading(
                value=(float(v.x), float(v.y), float(v.z)),
                accuracy=AccuracyLevel.from_int(int(acc.accuracy)),
                host_timestamp_ns=int(acc.host_timestamp_ns),
                sequence=int(acc.sequence),
            )

        gyr_reading = None
        if gyr is not None:
            v = gyr.value
            bias = (
                (float(gyr.bias.x), float(gyr.bias.y), float(gyr.bias.z))
                if getattr(gyr, "has_bias", False)
                else None
            )
            gyr_reading = VectorReading(
                value=(float(v.x), float(v.y), float(v.z)),
                accuracy=AccuracyLevel.from_int(int(gyr.accuracy)),
                host_timestamp_ns=int(gyr.host_timestamp_ns),
                sequence=int(gyr.sequence),
                bias=bias,
            )

        mag_reading = None
        if mag is not None:
            v = mag.value
            mag_reading = VectorReading(
                value=(float(v.x), float(v.y), float(v.z)),
                accuracy=AccuracyLevel.from_int(int(mag.accuracy)),
                host_timestamp_ns=int(mag.host_timestamp_ns),
                sequence=int(mag.sequence),
            )

        return ImuSnapshot(
            orientation=orient_reading,
            accelerometer=acc_reading,
            gyroscope=gyr_reading,
            magnetometer=mag_reading,
        )

    def health(self) -> BusHealth:
        imu = self._require_open()
        st = imu.statistics()
        return BusHealth(
            sensor_events=int(st.sensor_events),
            read_errors=int(st.read_errors),
            write_errors=int(st.write_errors),
            malformed_headers=int(st.malformed_headers),
            payload_too_large=int(st.payload_too_large),
            service_cycles=int(st.service_cycles),
            hub_resets=self._reset_events,
        )

    def set_dynamic_calibration(self, accel: bool, gyro: bool, mag: bool) -> None:
        imu = self._require_open()
        imu.set_dynamic_calibration(accel=accel, gyro=gyro, mag=mag)

    def get_dynamic_calibration(self) -> DynamicCalState:
        imu = self._require_open()
        dc = imu.dynamic_calibration()
        return DynamicCalState(
            accel=bool(dc.accel),
            gyro=bool(dc.gyro),
            mag=bool(dc.mag),
            planar=bool(dc.planar),
            on_table=bool(dc.on_table),
        )

    def save_dcd_now(self) -> None:
        imu = self._require_open()
        imu.save_dcd_now()

    def set_dcd_auto_save(self, enabled: bool) -> None:
        imu = self._require_open()
        imu.set_dcd_auto_save(enabled)

    def clear_dcd_and_reset(self) -> None:
        imu = self._require_open()
        # Per SH-2 Reference Manual §6.4.10, delete flash DCD (FRS 0x1F1F) before
        # issuing Clear DCD & Reset (0x0B) so corrupt flash DCD is not reloaded on boot.
        if hasattr(imu, "delete_frs"):
            with contextlib.suppress(Exception):
                imu.delete_frs(0x1F1F)
        imu.clear_dcd_and_reset()

    def set_tare_now(
        self,
        *,
        x: bool = True,
        y: bool = True,
        z: bool = True,
        basis: TareMode = "rotation_vector",
    ) -> None:
        imu = self._require_open()
        axes = self._bx.AxesMask.axes(x, y, z)
        basis_map = {
            "rotation_vector": self._bx.TareBasis.ROTATION_VECTOR,
            "game_rotation_vector": self._bx.TareBasis.GAMING_ROTATION_VECTOR,
            "geomagnetic_rotation_vector": self._bx.TareBasis.GEOMAGNETIC_ROTATION_VECTOR,
        }
        imu.set_tare_now(axes, basis_map[basis])

    def persist_tare(self) -> None:
        imu = self._require_open()
        imu.persist_tare()

    def clear_tare(self) -> None:
        imu = self._require_open()
        imu.clear_tare()

    def set_sensor_orientation(self, q_wxyz: QuatWxyz) -> None:
        imu = self._require_open()
        w, x, y, z = quat_normalize(q_wxyz)
        imu.set_sensor_orientation(self._bx.Quaternion(w, x, y, z))

    def get_sensor_orientation(self) -> QuatWxyz | None:
        imu = self._require_open()
        q = imu.get_sensor_orientation()
        if q is None:
            return None
        return (float(q.w), float(q.x), float(q.y), float(q.z))
