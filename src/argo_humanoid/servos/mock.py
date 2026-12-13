"""Pure-Python mock Hiwonder servo bus for offline testing without native SDK or hardware."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ..config import ServoBusConfig
from .types import ServoBusStats, ServoRegisterSnapshot, ServoTelemetrySample


@dataclass
class _MockServoState:
    servo_id: int
    online: bool = True
    angle_deg: float = 120.0
    commanded_deg: float = 120.0
    angle_offset_deg: float = 0.0
    angle_limits_deg: tuple[float, float] = (0.0, 240.0)
    vin_mv: int = 11_400
    vin_limits_mv: tuple[int, int] = (4_500, 14_000)
    temp_c: int = 28
    temp_limit_c: int = 85
    torque_enabled: bool = True
    motor_mode: bool = False
    led_on: bool = False
    led_triggers: tuple[bool, bool, bool] = (True, True, True)


class MockServoBus:
    """Deterministic in-memory mock implementing ``ServoBusBackend``."""

    def __init__(
        self,
        config: ServoBusConfig | None = None,
        *,
        initial_angles_deg: dict[int, float] | None = None,
        initial_offsets_deg: dict[int, float] | None = None,
        offline_ids: set[int] | None = None,
        torque_enabled: bool = True,
        vin_mv: int = 11_400,
        temp_c: int = 28,
        simulated_timeouts: int = 0,
        offset_sign: int = 1,
    ) -> None:
        if offset_sign not in (-1, 1):
            raise ValueError(f"offset_sign must be -1 or 1, got {offset_sign}")
        self._config = config or ServoBusConfig()
        self._open = False
        self._offline = set(offline_ids or ())
        self._offset_sign = offset_sign
        self._permanent_offsets: dict[int, float] = {}
        self._states: dict[int, _MockServoState] = {}
        for j in self._config.joints:
            ang = (
                float(initial_angles_deg[j.servo_id])
                if initial_angles_deg and j.servo_id in initial_angles_deg
                else j.home_deg
            )
            off = (
                float(initial_offsets_deg[j.servo_id])
                if initial_offsets_deg and j.servo_id in initial_offsets_deg
                else 0.0
            )
            self._permanent_offsets[j.servo_id] = off
            self._states[j.servo_id] = _MockServoState(
                servo_id=j.servo_id,
                online=j.servo_id not in self._offline,
                angle_deg=ang,
                commanded_deg=ang,
                angle_offset_deg=off,
                angle_limits_deg=(j.min_deg, j.max_deg),
                vin_mv=vin_mv,
                temp_c=temp_c,
                torque_enabled=torque_enabled,
            )
        self._writes = 0
        self._transactions = 0
        self._timeouts = simulated_timeouts
        self._stop_calls = 0

    @property
    def config(self) -> ServoBusConfig:
        return self._config

    @property
    def stop_calls(self) -> int:
        return self._stop_calls

    def state_for(self, servo_id: int) -> _MockServoState:
        return self._states[servo_id]

    def open(self) -> None:
        self._open = True

    def close(self) -> None:
        self._open = False

    def __enter__(self) -> MockServoBus:
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.close()
        return False

    def _require_open(self) -> None:
        if not self._open:
            raise RuntimeError("MockServoBus is not open.")

    def scan_ids(self, first: int = 1, last: int = 30, timeout_ms: int = 15) -> list[int]:
        del timeout_ms
        self._require_open()
        self._transactions += max(0, last - first + 1)
        return sorted(
            sid for sid, st in self._states.items() if st.online and first <= sid <= last
        )

    def refresh_all(self) -> dict[int, bool]:
        self._require_open()
        self._transactions += len(self._config.joints)
        return {j.servo_id: self._states[j.servo_id].online for j in self._config.joints}

    def inspect_all(self) -> list[ServoRegisterSnapshot]:
        self._require_open()
        self._transactions += len(self._config.joints) * 6
        out: list[ServoRegisterSnapshot] = []
        for j in self._config.joints:
            st = self._states[j.servo_id]
            if not st.online:
                out.append(
                    ServoRegisterSnapshot(
                        servo_id=j.servo_id,
                        joint_name=j.name,
                        urdf_joint=j.urdf_joint,
                        online=False,
                        angle_deg=math.nan,
                        commanded_deg=math.nan,
                        angle_offset_deg=math.nan,
                        angle_limits_deg=(math.nan, math.nan),
                        vin_mv=0,
                        vin_limits_mv=(0, 0),
                        temp_c=0,
                        temp_limit_c=0,
                        torque_enabled=False,
                        motor_mode=False,
                        led_on=False,
                        led_triggers=(False, False, False),
                    )
                )
            else:
                out.append(
                    ServoRegisterSnapshot(
                        servo_id=j.servo_id,
                        joint_name=j.name,
                        urdf_joint=j.urdf_joint,
                        online=True,
                        angle_deg=st.angle_deg,
                        commanded_deg=st.commanded_deg,
                        angle_offset_deg=st.angle_offset_deg,
                        angle_limits_deg=st.angle_limits_deg,
                        vin_mv=st.vin_mv,
                        vin_limits_mv=st.vin_limits_mv,
                        temp_c=st.temp_c,
                        temp_limit_c=st.temp_limit_c,
                        torque_enabled=st.torque_enabled,
                        motor_mode=st.motor_mode,
                        led_on=st.led_on,
                        led_triggers=st.led_triggers,
                    )
                )
        return out

    def read_angles_deg(self, *, poll_hardware: bool = True) -> list[float]:
        self._require_open()
        if poll_hardware:
            self._transactions += len(self._config.joints)
        return [
            self._states[j.servo_id].angle_deg if self._states[j.servo_id].online else math.nan
            for j in self._config.joints
        ]

    def read_telemetry(self) -> list[ServoTelemetrySample]:
        self._require_open()
        self._transactions += len(self._config.joints) * 3
        samples: list[ServoTelemetrySample] = []
        for j in self._config.joints:
            st = self._states[j.servo_id]
            samples.append(
                ServoTelemetrySample(
                    servo_id=j.servo_id,
                    joint_name=j.name,
                    angle_deg=st.angle_deg if st.online else math.nan,
                    vin_mv=st.vin_mv if st.online else 0,
                    temp_c=st.temp_c if st.online else 0,
                    valid=st.online,
                )
            )
        return samples

    def set_torque(self, enable: bool, servo_ids: Sequence[int] | None = None) -> None:
        self._require_open()
        ids = list(servo_ids) if servo_ids is not None else self._config.servo_ids
        self._writes += 1
        for sid in ids:
            if sid not in self._states:
                raise KeyError(f"Unknown Argo servo_id: {sid}")
            if self._states[sid].online:
                self._states[sid].torque_enabled = bool(enable)

    def move_sync_deg(
        self, angles_deg: Sequence[float], *, time_ms: int = 500, start: bool = True
    ) -> None:
        self._require_open()
        if time_ms < 0 or time_ms > 30_000:
            raise ValueError(f"time_ms must be in [0, 30000], got {time_ms}")
        if len(angles_deg) != len(self._config.joints):
            raise ValueError(
                f"Expected {len(self._config.joints)} joint angles, got {len(angles_deg)}"
            )
        for j, angle in zip(self._config.joints, angles_deg, strict=True):
            if not math.isfinite(angle) or not (j.min_deg <= angle <= j.max_deg):
                raise ValueError(
                    f"Servo {j.servo_id} ({j.name}) target {angle:.2f} deg outside "
                    f"[{j.min_deg:.1f}, {j.max_deg:.1f}] deg"
                )
            st = self._states[j.servo_id]
            lo, hi = st.angle_limits_deg
            if not (lo <= angle <= hi):
                raise ValueError(
                    f"Servo {j.servo_id} ({j.name}) target {angle:.2f} deg outside "
                    f"hardware limits [{lo:.1f}, {hi:.1f}] deg"
                )
        self._writes += 1
        for j, angle in zip(self._config.joints, angles_deg, strict=True):
            st = self._states[j.servo_id]
            if st.online:
                st.commanded_deg = float(angle)
                if start and st.torque_enabled:
                    st.angle_deg = float(angle)

    def move_single_deg(self, servo_id: int, angle_deg: float, *, time_ms: int = 500) -> None:
        self._require_open()
        if time_ms < 0 or time_ms > 30_000:
            raise ValueError(f"time_ms must be in [0, 30000], got {time_ms}")
        j = self._config.joint_by_id(servo_id)
        if not math.isfinite(angle_deg) or not (j.min_deg <= angle_deg <= j.max_deg):
            raise ValueError(
                f"Servo {j.servo_id} ({j.name}) target {angle_deg:.2f} deg outside "
                f"[{j.min_deg:.1f}, {j.max_deg:.1f}] deg"
            )
        st = self._states[servo_id]
        if not st.online:
            raise RuntimeError(f"Servo {servo_id} ({j.name}) is offline")
        lo, hi = st.angle_limits_deg
        if not (lo <= angle_deg <= hi):
            raise ValueError(
                f"Servo {j.servo_id} ({j.name}) target {angle_deg:.2f} deg outside "
                f"hardware limits [{lo:.1f}, {hi:.1f}] deg"
            )
        self._writes += 1
        st.commanded_deg = float(angle_deg)
        if st.torque_enabled:
            st.angle_deg = float(angle_deg)

    def broadcast_stop(self) -> bool:
        self._require_open()
        self._writes += 1
        self._stop_calls += 1
        return True

    def permanent_offset_for(self, servo_id: int) -> float:
        return self._permanent_offsets[servo_id]

    def set_angle_offset(
        self, servo_id: int, offset_deg: float, *, permanent: bool = False
    ) -> None:
        self._require_open()
        if not (-30.0 <= offset_deg <= 30.0):
            raise ValueError(f"Hiwonder EEPROM angle offset must be in [-30, 30] deg, got {offset_deg}")
        st = self._states[servo_id]
        if not st.online:
            raise RuntimeError(f"Servo {servo_id} is offline")
        self._writes += 2 if permanent else 1
        # Quantize to Hiwonder's 0.24 deg/tick signed 8-bit register resolution.
        quantized = round(round(float(offset_deg) / 0.24) * 0.24, 2)
        delta = quantized - st.angle_offset_deg
        st.angle_offset_deg = quantized
        st.angle_deg = round(st.angle_deg - self._offset_sign * delta, 2)
        if permanent:
            self._permanent_offsets[servo_id] = quantized

    def set_angle_limits(self, servo_id: int, min_deg: float, max_deg: float) -> None:
        self._require_open()
        if not (0.0 <= min_deg <= max_deg <= 240.0):
            raise ValueError(f"Angle limits must satisfy 0 <= min <= max <= 240, got ({min_deg}, {max_deg})")
        st = self._states[servo_id]
        if not st.online:
            raise RuntimeError(f"Servo {servo_id} is offline")
        self._writes += 1
        st.angle_limits_deg = (float(min_deg), float(max_deg))

    def set_vin_limits(self, servo_id: int, min_mv: int, max_mv: int) -> None:
        self._require_open()
        if not (4_500 <= min_mv < max_mv <= 14_000):
            raise ValueError(f"Vin limits must satisfy 4500 <= min < max <= 14000 mV, got ({min_mv}, {max_mv})")
        st = self._states[servo_id]
        if not st.online:
            raise RuntimeError(f"Servo {servo_id} is offline")
        self._writes += 1
        st.vin_limits_mv = (int(min_mv), int(max_mv))

    def set_temp_limit(self, servo_id: int, max_temp_c: int) -> None:
        self._require_open()
        if not (50 <= max_temp_c <= 100):
            raise ValueError(f"Temp limit must be in [50, 100] C, got {max_temp_c}")
        st = self._states[servo_id]
        if not st.online:
            raise RuntimeError(f"Servo {servo_id} is offline")
        self._writes += 1
        st.temp_limit_c = int(max_temp_c)

    def stats(self) -> ServoBusStats:
        return ServoBusStats(
            tx_bytes=self._writes * 10 + self._transactions * 6,
            rx_bytes=self._transactions * 8,
            writes=self._writes,
            transactions=self._transactions,
            timeouts=self._timeouts,
            checksum_errors=0,
            io_errors=0,
            echo_drops=0,
        )

    def last_hint(self) -> str:
        return "mock-hiwonder-bus (pure-Python simulator)"
