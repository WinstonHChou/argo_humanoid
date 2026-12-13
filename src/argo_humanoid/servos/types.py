"""Shared data types and backend protocol for Hiwonder classic bus servos."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..config import ServoBusConfig


@dataclass(frozen=True)
class ServoTelemetrySample:
    """Fast-path telemetry sample for a single Hiwonder bus servo."""

    servo_id: int
    joint_name: str
    angle_deg: float
    vin_mv: int
    temp_c: int
    valid: bool


@dataclass(frozen=True)
class ServoRegisterSnapshot:
    """Full register and telemetry snapshot for one configured servo."""

    servo_id: int
    joint_name: str
    urdf_joint: str
    online: bool
    angle_deg: float
    commanded_deg: float
    angle_offset_deg: float
    angle_limits_deg: tuple[float, float]
    vin_mv: int
    vin_limits_mv: tuple[int, int]
    temp_c: int
    temp_limit_c: int
    torque_enabled: bool
    motor_mode: bool
    led_on: bool
    led_triggers: tuple[bool, bool, bool]  # (over_temp, over_voltage, rotor_locked)


@dataclass(frozen=True)
class ServoBusStats:
    """Cumulative wire-level statistics from the servo serial bus."""

    tx_bytes: int = 0
    rx_bytes: int = 0
    writes: int = 0
    transactions: int = 0
    timeouts: int = 0
    checksum_errors: int = 0
    io_errors: int = 0
    echo_drops: int = 0

    @property
    def total_errors(self) -> int:
        return self.timeouts + self.checksum_errors + self.io_errors


@runtime_checkable
class ServoBusBackend(Protocol):
    """Protocol implemented by both ``HiwonderServoBus`` and ``MockServoBus``."""

    @property
    def config(self) -> ServoBusConfig: ...

    def open(self) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> ServoBusBackend: ...
    def __exit__(self, exc_type, exc_val, exc_tb) -> bool: ...

    def scan_ids(self, first: int = 1, last: int = 30, timeout_ms: int = 15) -> list[int]: ...
    def refresh_all(self) -> dict[int, bool]: ...
    def inspect_all(self) -> list[ServoRegisterSnapshot]: ...
    def read_angles_deg(self, *, poll_hardware: bool = True) -> list[float]: ...
    def read_telemetry(self) -> list[ServoTelemetrySample]: ...
    def set_torque(self, enable: bool, servo_ids: Sequence[int] | None = None) -> None: ...
    def move_sync_deg(
        self, angles_deg: Sequence[float], *, time_ms: int = 500, start: bool = True
    ) -> None: ...
    def move_single_deg(self, servo_id: int, angle_deg: float, *, time_ms: int = 500) -> None: ...
    def broadcast_stop(self) -> bool: ...
    def set_angle_offset(
        self, servo_id: int, offset_deg: float, *, permanent: bool = False
    ) -> None: ...
    def set_angle_limits(self, servo_id: int, min_deg: float, max_deg: float) -> None: ...
    def set_vin_limits(self, servo_id: int, min_mv: int, max_mv: int) -> None: ...
    def set_temp_limit(self, servo_id: int, max_temp_c: int) -> None: ...
    def stats(self) -> ServoBusStats: ...
    def last_hint(self) -> str: ...
