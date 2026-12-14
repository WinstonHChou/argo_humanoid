"""Hardware-free mock BNO085 IMU backend for offline testing and dry runs."""

from __future__ import annotations

import math
import time
from typing import Literal

from ..config import ImuConfig
from ..math_utils import QuatWxyz, quat_multiply, quat_normalize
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


class MockImu:
    """In-memory BNO085 simulator supporting the full calibration & verification API.

    During calibration, accuracy ramps monotonically from ``UNRELIABLE`` to ``HIGH``
    as ``service()`` cycles execute (configurable via ``ramp_cycles``) so both
    interactive dry-runs and automated unit tests can exercise every code path.
    """

    def __init__(
        self,
        config: ImuConfig | None = None,
        *,
        initial_accuracy: AccuracyLevel = AccuracyLevel.HIGH,
        ramp_cycles: int = 0,
        simulated_read_errors: int = 0,
        step_sleep: bool = True,
        true_quat_wxyz: QuatWxyz | None = None,
    ) -> None:
        self._config = config or ImuConfig(transport="mock")
        self._open = False
        self._step_sleep = step_sleep
        self._initial_accuracy = initial_accuracy
        self._ramp_cycles = max(0, ramp_cycles)
        self._simulated_read_errors = simulated_read_errors
        self._true_quat_wxyz: QuatWxyz | None = (
            quat_normalize(true_quat_wxyz) if true_quat_wxyz is not None else None
        )

        self._cycle = 0
        self._sequence = 0
        self._sensor_events = 0
        self._mode: Literal["6dof", "9dof"] = self._config.mode
        self._streams_enabled = False
        self._dyn_cal = DynamicCalState(accel=True, gyro=True, mag=(self._mode == "9dof"))
        self._dcd_saves = 0
        self._dcd_auto_save = False
        self._dcd_clears = 0
        self._tare_count = 0
        self._tare_persisted = False
        self._last_tare_axes: tuple[bool, bool, bool] | None = None
        self._last_tare_basis: TareMode | None = None
        self._mounting_quat: QuatWxyz | None = self._config.frs_orientation_wxyz
        self._snapshot = ImuSnapshot()

    @property
    def dcd_saves(self) -> int:
        return self._dcd_saves

    @property
    def dcd_clears(self) -> int:
        return self._dcd_clears

    @property
    def tare_count(self) -> int:
        return self._tare_count

    @property
    def tare_persisted(self) -> bool:
        return self._tare_persisted

    def open(self) -> None:
        self._open = True

    def close(self) -> None:
        self._open = False

    def __enter__(self) -> MockImu:
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.close()
        return False

    def _require_open(self) -> None:
        if not self._open:
            raise RuntimeError("MockImu is not open.")

    def get_info(self) -> ImuInfo:
        self._require_open()
        return ImuInfo(
            backend="mock-bno085 (software simulator)",
            transport="mock://in-process",
            product_summary="SH-2 part=0x0098a6b4 fw=3.2.13 build=6 (mock)",
            oscillator_type="external_crystal",
            sensor_orientation_wxyz=self._mounting_quat,
            dynamic_calibration=self._dyn_cal,
        )

    def enable_calibration_streams(
        self, mode: Literal["6dof", "9dof"], interval_us: int
    ) -> None:
        self._require_open()
        self._mode = mode
        self._streams_enabled = True

    def enable_runtime_streams(
        self, mode: Literal["6dof", "9dof"], interval_us: int
    ) -> None:
        self._require_open()
        self.set_dynamic_calibration(accel=True, gyro=True, mag=(mode == "9dof"))
        self._mode = mode
        self._streams_enabled = True

    def _current_accuracy(self, extra_delay: int = 0) -> AccuracyLevel:
        if self._ramp_cycles <= 0:
            return self._initial_accuracy
        progress = max(0, self._cycle - extra_delay)
        if progress >= self._ramp_cycles:
            return AccuracyLevel.HIGH
        ratio = progress / float(self._ramp_cycles)
        if ratio >= 0.66:
            return AccuracyLevel.MEDIUM
        if ratio >= 0.33:
            return AccuracyLevel.LOW
        return AccuracyLevel.UNRELIABLE

    def service(self, timeout_ms: int = 5) -> None:
        self._require_open()
        if self._step_sleep and timeout_ms > 0:
            time.sleep(min(timeout_ms, 10) / 1000.0)
        self._cycle += 1
        if not self._streams_enabled:
            return

        self._sequence += 1
        now_ns = time.monotonic_ns()
        acc_lvl = self._current_accuracy(extra_delay=0)
        gyr_lvl = self._current_accuracy(extra_delay=1)
        mag_lvl = self._current_accuracy(extra_delay=2)

        # Tiny deterministic ripple representing a stationary upright sensor on a bench.
        wobble = 0.002 * math.sin(self._cycle * 0.3)
        q_wobble = quat_normalize((1.0, wobble * 0.2, -wobble * 0.2, 0.0))
        q_orient = (
            quat_normalize(quat_multiply(self._true_quat_wxyz, q_wobble))
            if self._true_quat_wxyz is not None
            else q_wobble
        )
        acc_val = (0.02 * math.sin(self._cycle), -0.02 * math.cos(self._cycle), 9.80665)
        gyr_val = (0.001 * math.sin(self._cycle), 0.001 * math.cos(self._cycle), -0.0005)
        mag_val = (22.0, -5.0, -42.0)

        orient_acc = min(acc_lvl, gyr_lvl) if self._mode == "6dof" else min(acc_lvl, gyr_lvl, mag_lvl)
        self._snapshot = ImuSnapshot(
            orientation=QuaternionReading(
                quaternion=q_orient,
                accuracy=orient_acc,
                host_timestamp_ns=now_ns,
                accuracy_estimate_rad=math.radians(1.5 if orient_acc >= AccuracyLevel.MEDIUM else 12.0),
                sequence=self._sequence,
            ),
            accelerometer=VectorReading(
                value=acc_val,
                accuracy=acc_lvl,
                host_timestamp_ns=now_ns,
                sequence=self._sequence,
            ),
            gyroscope=VectorReading(
                value=gyr_val,
                accuracy=gyr_lvl,
                host_timestamp_ns=now_ns,
                sequence=self._sequence,
                bias=(0.0002, -0.0001, 0.0001),
            ),
            magnetometer=(
                VectorReading(
                    value=mag_val,
                    accuracy=mag_lvl,
                    host_timestamp_ns=now_ns,
                    sequence=self._sequence,
                )
                if self._mode == "9dof"
                else None
            ),
        )
        self._sensor_events += 4 if self._mode == "9dof" else 3

    def snapshot(self, mode: Literal["6dof", "9dof"] = "6dof") -> ImuSnapshot:
        self._require_open()
        return self._snapshot

    def health(self) -> BusHealth:
        self._require_open()
        return BusHealth(
            sensor_events=self._sensor_events,
            read_errors=self._simulated_read_errors,
            write_errors=0,
            malformed_headers=0,
            payload_too_large=0,
            service_cycles=self._cycle,
            hub_resets=0,
        )

    def set_dynamic_calibration(self, accel: bool, gyro: bool, mag: bool) -> None:
        self._require_open()
        self._dyn_cal = DynamicCalState(accel=accel, gyro=gyro, mag=mag)

    def get_dynamic_calibration(self) -> DynamicCalState:
        self._require_open()
        return self._dyn_cal

    def save_dcd_now(self) -> None:
        self._require_open()
        self._dcd_saves += 1

    def set_dcd_auto_save(self, enabled: bool) -> None:
        self._require_open()
        self._dcd_auto_save = enabled

    def clear_dcd_and_reset(self) -> None:
        self._require_open()
        self._dcd_clears += 1
        self._initial_accuracy = AccuracyLevel.UNRELIABLE

    def set_tare_now(
        self,
        *,
        x: bool = True,
        y: bool = True,
        z: bool = True,
        basis: TareMode = "rotation_vector",
    ) -> None:
        self._require_open()
        self._tare_count += 1
        self._last_tare_axes = (x, y, z)
        self._last_tare_basis = basis

    def persist_tare(self) -> None:
        self._require_open()
        self._tare_persisted = True

    def clear_tare(self) -> None:
        self._require_open()
        self._tare_persisted = False

    def set_sensor_orientation(self, q_wxyz: QuatWxyz) -> None:
        self._require_open()
        self._mounting_quat = quat_normalize(q_wxyz)

    def get_sensor_orientation(self) -> QuatWxyz | None:
        self._require_open()
        return self._mounting_quat
