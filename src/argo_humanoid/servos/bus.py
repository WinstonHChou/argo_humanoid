"""Hiwonder Classic Serial Bus foundation wrapper for Argo's 10 leg servos.

Wraps ``hiwonder_bus`` (from ``externals/hiwonder-servo-classic-sdk``) with
safety-oriented lifecycle management, joint-to-servo degree conversions, and
support for the SDK's built-in ``make_simulated_bus`` for hardware-free testing.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..config import JointSpec, ServoBusConfig


def _import_hiwonder_bus() -> Any:
    try:
        import hiwonder_bus  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "The native 'hiwonder_bus' module is not installed in this Python environment.\n"
            "Build and install it from the submodule with uv:\n"
            "  uv sync --extra servos"
        ) from exc
    return hiwonder_bus


@dataclass(frozen=True)
class ServoTelemetrySample:
    """Snapshot of a single Hiwonder bus servo's telemetry."""

    servo_id: int
    joint_name: str
    angle_deg: float
    vin_mv: int
    temp_c: int
    valid: bool


def joint_rad_to_servo_deg(joint: JointSpec, angle_rad: float) -> float:
    """Convert a joint angle in radians (relative to home) to raw servo degrees [0, 240]."""
    deg = joint.home_deg + joint.offset_deg + joint.sign * math.degrees(angle_rad)
    if not (joint.min_deg <= deg <= joint.max_deg):
        raise ValueError(
            f"Joint {joint.name!r} target {deg:.2f} deg outside limits "
            f"[{joint.min_deg:.1f}, {joint.max_deg:.1f}] deg"
        )
    return deg


def servo_deg_to_joint_rad(joint: JointSpec, servo_deg: float) -> float:
    """Convert a raw servo angle in degrees to a joint angle in radians relative to home."""
    return math.radians(joint.sign * (servo_deg - joint.home_deg - joint.offset_deg))


class HiwonderServoBus:
    """Context-managed interface to the 10-servo Hiwonder bus for Argo Humanoid."""

    def __init__(self, config: ServoBusConfig, *, simulate: bool = False) -> None:
        self._config = config
        self._simulate = simulate
        self._hb: Any = None
        self._bus: Any = None
        self._servos: list[Any] = []

    @property
    def config(self) -> ServoBusConfig:
        return self._config

    def open(self) -> None:
        if self._bus is not None:
            return
        hb = _import_hiwonder_bus()
        self._hb = hb
        if self._simulate:
            self._bus = hb.make_simulated_bus(self._config.servo_ids)
        else:
            self._bus = hb.SerialBus(
                device=self._config.device,
                baudrate=self._config.baudrate,
                read_timeout_ms=self._config.read_timeout_ms,
                write_timeout_ms=self._config.write_timeout_ms,
                low_latency=self._config.low_latency,
            )
        self._servos = [hb.Servo(self._bus, j.servo_id) for j in self._config.joints]

    def close(self) -> None:
        if self._bus is not None:
            try:
                self._bus.close()
            finally:
                self._bus = None
                self._servos = []

    def __enter__(self) -> HiwonderServoBus:
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.close()
        return False

    def _require_open(self) -> Any:
        if self._bus is None:
            raise RuntimeError("HiwonderServoBus is not open.")
        return self._bus

    def scan_ids(self, first: int = 1, last: int = 30, timeout_ms: int = 15) -> list[int]:
        """Scan the serial bus for responding classic servo IDs."""
        bus = self._require_open()
        return [int(sid) for sid in bus.scan_ids(first=first, last=last, timeout_ms=timeout_ms)]

    def read_telemetry(self) -> list[ServoTelemetrySample]:
        """Poll physical angle, voltage, and temperature for all configured joints."""
        bus = self._require_open()
        raw = self._hb.read_telemetry(bus, self._servos)
        return [
            ServoTelemetrySample(
                servo_id=j.servo_id,
                joint_name=j.name,
                angle_deg=float(t.angle_deg),
                vin_mv=int(t.vin_mv),
                temp_c=int(t.temp_c),
                valid=bool(t.valid),
            )
            for j, t in zip(self._config.joints, raw, strict=True)
        ]

    def set_torque(self, enable: bool) -> None:
        """Enable or disable torque across all configured servos in a single bus write."""
        bus = self._require_open()
        self._hb.set_torque(bus, self._servos, enable)

    def move_sync_deg(
        self, angles_deg: Sequence[float], *, time_ms: int = 500, start: bool = True
    ) -> None:
        """Send synchronized raw degree targets (validated against JointSpec limits)."""
        bus = self._require_open()
        if len(angles_deg) != len(self._config.joints):
            raise ValueError(
                f"Expected {len(self._config.joints)} joint angles, got {len(angles_deg)}"
            )
        for j, angle in zip(self._config.joints, angles_deg, strict=True):
            if not (j.min_deg <= angle <= j.max_deg):
                raise ValueError(
                    f"Servo {j.servo_id} ({j.name}) target {angle:.2f} deg outside "
                    f"[{j.min_deg:.1f}, {j.max_deg:.1f}] deg"
                )
        self._hb.move_sync(bus, self._servos, list(angles_deg), time_ms=time_ms, start=start)
