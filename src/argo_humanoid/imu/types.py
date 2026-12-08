"""Backend-agnostic IMU data types and interface protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Literal, Protocol, runtime_checkable

from ..math_utils import QuatWxyz, Vec3, projected_gravity, quat_to_euler_deg


class AccuracyLevel(IntEnum):
    """CEVA SH-2 sensor calibration accuracy levels."""

    UNRELIABLE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3

    @classmethod
    def from_int(cls, value: int) -> AccuracyLevel:
        clamped = max(0, min(3, int(value)))
        return cls(clamped)

    @classmethod
    def parse(cls, value: str | int) -> AccuracyLevel:
        if isinstance(value, int):
            return cls.from_int(value)
        key = value.strip().upper()
        if key.isdigit():
            return cls.from_int(int(key))
        try:
            return cls[key]
        except KeyError as exc:
            valid = ", ".join(m.name for m in cls)
            raise ValueError(f"Unknown accuracy level {value!r}; expected one of {valid}") from exc


@dataclass(frozen=True)
class VectorReading:
    """Calibrated 3-axis sample (accelerometer m/s^2, gyroscope rad/s, or magnetometer uT)."""

    value: Vec3
    accuracy: AccuracyLevel
    host_timestamp_ns: int
    sequence: int = 0
    bias: Vec3 | None = None


@dataclass(frozen=True)
class QuaternionReading:
    """Orientation sample ordered ``(w, x, y, z)``."""

    quaternion: QuatWxyz
    accuracy: AccuracyLevel
    host_timestamp_ns: int
    accuracy_estimate_rad: float = 0.0
    sequence: int = 0

    @property
    def euler_deg(self) -> tuple[float, float, float]:
        return quat_to_euler_deg(self.quaternion)

    @property
    def projected_gravity(self) -> Vec3:
        return projected_gravity(self.quaternion)


@dataclass(frozen=True)
class ImuSnapshot:
    """Latest cached IMU readings collected without touching the bus."""

    orientation: QuaternionReading | None = None
    accelerometer: VectorReading | None = None
    gyroscope: VectorReading | None = None
    magnetometer: VectorReading | None = None


@dataclass(frozen=True)
class BusHealth:
    """Transport health and SH-2 framing counters."""

    sensor_events: int = 0
    read_errors: int = 0
    write_errors: int = 0
    malformed_headers: int = 0
    payload_too_large: int = 0
    service_cycles: int = 0
    hub_resets: int = 0


@dataclass(frozen=True)
class DynamicCalState:
    """Active BNO08x dynamic calibration flags."""

    accel: bool = False
    gyro: bool = False
    mag: bool = False
    planar: bool = False
    on_table: bool = False


@dataclass(frozen=True)
class ImuInfo:
    """Hub identity and persistent calibration metadata."""

    backend: str
    transport: str
    product_summary: str
    oscillator_type: str = "unknown"
    sensor_orientation_wxyz: QuatWxyz | None = None
    dynamic_calibration: DynamicCalState | None = None
    extra: dict[str, str] = field(default_factory=dict)


TareMode = Literal["rotation_vector", "game_rotation_vector", "geomagnetic_rotation_vector"]


@runtime_checkable
class ImuBackend(Protocol):
    """Unified interface implemented by ``Bno085I2cImu`` and ``MockImu``."""

    def open(self) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> ImuBackend: ...
    def __exit__(self, exc_type, exc_val, exc_tb) -> bool: ...

    def get_info(self) -> ImuInfo: ...
    def enable_calibration_streams(self, mode: Literal["6dof", "9dof"], interval_us: int) -> None: ...
    def enable_runtime_streams(self, mode: Literal["6dof", "9dof"], interval_us: int) -> None: ...
    def service(self, timeout_ms: int = 5) -> None: ...
    def snapshot(self, mode: Literal["6dof", "9dof"] = "6dof") -> ImuSnapshot: ...
    def health(self) -> BusHealth: ...

    # Calibration / Tare / Mounting FRS 0x2D3E
    def set_dynamic_calibration(self, accel: bool, gyro: bool, mag: bool) -> None: ...
    def get_dynamic_calibration(self) -> DynamicCalState: ...
    def save_dcd_now(self) -> None: ...
    def set_dcd_auto_save(self, enabled: bool) -> None: ...
    def clear_dcd_and_reset(self) -> None: ...

    def set_tare_now(
        self,
        *,
        x: bool = True,
        y: bool = True,
        z: bool = True,
        basis: TareMode = "rotation_vector",
    ) -> None: ...
    def persist_tare(self) -> None: ...
    def clear_tare(self) -> None: ...

    def set_sensor_orientation(self, q_wxyz: QuatWxyz) -> None: ...
    def get_sensor_orientation(self) -> QuatWxyz | None: ...
