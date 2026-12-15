"""Hiwonder Classic Serial Bus wrapper for Argo's 10 leg servos.

Wraps ``hiwonder_bus`` (from ``externals/hiwonder-servo-classic-sdk``) with
safety-oriented lifecycle management, joint-to-servo degree conversions,
read-only register inspection, and support for both ``hiwonder_bus``'s
simulated transport and pure-Python ``MockServoBus``.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Sequence
from typing import Any

from ..config import JointSpec, ServoBusConfig
from .mock import MockServoBus
from .types import (
    ServoBusBackend,
    ServoBusStats,
    ServoRegisterSnapshot,
    ServoTelemetrySample,
)

# Extra margin (seconds) on top of wire serialization time so USB CDC-ACM /
# kernel TTY TX buffers finish clocking out before PosixTransport::close()
# calls tcflush(fd, TCIOFLUSH).
_TX_DRAIN_MARGIN_S = 0.035
_TORQUE_RETRY_WAIT_S = 0.008
_EEPROM_WRITE_SETTLE_S = 0.020


def _import_hiwonder_bus() -> Any:
    try:
        import hiwonder_bus  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "The native 'hiwonder_bus' module is not installed in this Python environment.\n"
            "Build and install it from the submodule with uv:\n"
            "  uv sync --extra hardware"
        ) from exc
    return hiwonder_bus


def joint_rad_to_servo_deg(joint: JointSpec, angle_rad: float) -> float:
    """Convert a joint angle in radians (relative to home) to raw servo degrees [0, 240]."""
    deg = joint.home_deg + joint.offset_deg + joint.sign * math.degrees(angle_rad)
    if not math.isfinite(deg) or not (joint.min_deg <= deg <= joint.max_deg):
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
        self._servo_by_id: dict[int, Any] = {}
        self._tx_drain_deadline: float = 0.0

    @property
    def config(self) -> ServoBusConfig:
        return self._config

    def _mark_tx_bytes(self, nbytes: int) -> None:
        if self._simulate or nbytes <= 0:
            return
        wire_s = (nbytes * 10.0) / max(self._config.baudrate, 9600)
        deadline = time.monotonic() + wire_s + _TX_DRAIN_MARGIN_S
        if deadline > self._tx_drain_deadline:
            self._tx_drain_deadline = deadline

    def _wait_tx_drain(self) -> None:
        if self._simulate:
            self._tx_drain_deadline = 0.0
            return
        remaining = self._tx_drain_deadline - time.monotonic()
        if remaining > 0.0:
            time.sleep(remaining)
        self._tx_drain_deadline = 0.0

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
            if self._config.max_retries > 0:
                bus_cfg = self._bus.config
                bus_cfg.max_retries = int(self._config.max_retries)
                self._bus.update_config(bus_cfg)
        self._servos = [hb.Servo(self._bus, j.servo_id) for j in self._config.joints]
        self._servo_by_id = {
            j.servo_id: srv for j, srv in zip(self._config.joints, self._servos, strict=True)
        }
        self._tx_drain_deadline = 0.0

    def close(self) -> None:
        if self._bus is not None:
            try:
                self._wait_tx_drain()
                self._bus.close()
            finally:
                self._bus = None
                self._servos = []
                self._servo_by_id = {}
                self._tx_drain_deadline = 0.0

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

    def _servo_for(self, servo_id: int) -> Any:
        self._require_open()
        if servo_id not in self._servo_by_id:
            raise KeyError(f"Unknown Argo servo_id: {servo_id}")
        return self._servo_by_id[servo_id]

    def scan_ids(self, first: int = 1, last: int = 30, timeout_ms: int = 15) -> list[int]:
        """Scan the serial bus for responding classic servo IDs."""
        bus = self._require_open()
        return [int(sid) for sid in bus.scan_ids(first=first, last=last, timeout_ms=timeout_ms)]

    def refresh_all(self) -> dict[int, bool]:
        """Populate register caches for all configured servos without altering torque."""
        self._require_open()
        status: dict[int, bool] = {}
        for j, srv in zip(self._config.joints, self._servos, strict=True):
            status[j.servo_id] = bool(srv.refresh())
        return status

    def inspect_all(self) -> list[ServoRegisterSnapshot]:
        """Read full register state and live telemetry for every configured servo (read-only)."""
        self._require_open()
        snapshots: list[ServoRegisterSnapshot] = []
        for j, srv in zip(self._config.joints, self._servos, strict=True):
            online = bool(srv.refresh())
            if not online:
                snapshots.append(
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
                continue

            telem = srv.read_telemetry()
            angle_deg = float(telem.angle_deg) if telem.valid else math.nan
            vin_mv = int(telem.vin_mv) if telem.valid else 0
            temp_c = int(telem.temp_c) if telem.valid else 0

            cmd_deg = math.nan
            with contextlib.suppress(Exception):
                last_move = srv.get_last_instant_move()
                cmd_deg = float(last_move[0])

            lo, hi = srv.get_angle_limits(False)
            vin_lo, vin_hi = srv.get_vin_limits(False)
            trig = srv.get_led_error_triggers(False)

            snapshots.append(
                ServoRegisterSnapshot(
                    servo_id=j.servo_id,
                    joint_name=j.name,
                    urdf_joint=j.urdf_joint,
                    online=True,
                    angle_deg=angle_deg,
                    commanded_deg=cmd_deg,
                    angle_offset_deg=float(srv.get_angle_offset(False)),
                    angle_limits_deg=(float(lo), float(hi)),
                    vin_mv=vin_mv,
                    vin_limits_mv=(int(vin_lo), int(vin_hi)),
                    temp_c=temp_c,
                    temp_limit_c=int(srv.get_temp_limit(False)),
                    torque_enabled=bool(srv.is_torque_enabled(False)),
                    motor_mode=bool(srv.is_motor_mode(False)),
                    led_on=bool(srv.is_led_power_on(False)),
                    led_triggers=(bool(trig[0]), bool(trig[1]), bool(trig[2])),
                )
            )
        return snapshots

    def read_angles_deg(self, *, poll_hardware: bool = True) -> list[float]:
        """Batch-read physical angles (degrees, NaN on failure) for all configured servos."""
        bus = self._require_open()
        raw = self._hb.read_angles(bus, self._servos, poll_hardware=poll_hardware)
        return [float(a) for a in raw]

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

    def _read_torque_state(self, srv: Any) -> bool | None:
        try:
            return bool(srv.is_torque_enabled(True))
        except Exception:
            return None

    def set_torque(
        self,
        enable: bool,
        servo_ids: Sequence[int] | None = None,
        *,
        verify: bool = True,
        retries: int = 2,
    ) -> None:
        """Enable or disable torque across all (or selected) servos, verifying hardware state.

        Sends a single coalesced write first, waits for the serial TX buffer to
        drain onto the wire, and when ``verify=True`` polls each target servo's
        hardware torque register — retrying any servo individually if its frame
        was dropped by a half-duplex USB-TTL adapter buffer or glitch.
        """
        bus = self._require_open()
        want = bool(enable)
        target_ids = self._config.servo_ids if servo_ids is None else [int(sid) for sid in servo_ids]
        targets = [self._servo_for(sid) for sid in target_ids]
        if not targets:
            return

        written = self._hb.set_torque(bus, targets, want)
        self._mark_tx_bytes(int(written) if written else 7 * len(targets))
        if not verify:
            return

        self._wait_tx_drain()
        failures: list[str] = []
        for sid, srv in zip(target_ids, targets, strict=True):
            actual = self._read_torque_state(srv)
            attempt = 0
            while actual is not want and attempt < retries:
                attempt += 1
                if hasattr(srv, "try_set_torque"):
                    srv.try_set_torque(want)
                else:
                    self._hb.set_torque(bus, [srv], want)
                self._mark_tx_bytes(7)
                if not self._simulate:
                    time.sleep(_TORQUE_RETRY_WAIT_S)
                actual = self._read_torque_state(srv)
            if actual is not want:
                state_desc = "no response" if actual is None else ("still ON" if actual else "still OFF")
                failures.append(f"{sid} ({state_desc})")

        if failures:
            action = "ENABLE" if want else "DISABLE"
            raise RuntimeError(
                f"Torque {action} verification failed for servo(s): {', '.join(failures)}"
            )

    def move_sync_deg(
        self, angles_deg: Sequence[float], *, time_ms: int = 500, start: bool = True
    ) -> None:
        """Send synchronized raw degree targets (validated against JointSpec limits)."""
        bus = self._require_open()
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
        queued = self._hb.move_sync(
            bus, self._servos, [float(a) for a in angles_deg], time_ms=int(time_ms), start=start
        )
        if not queued:
            raise RuntimeError("No synchronized servo move was sent on the bus.")
        self._mark_tx_bytes(int(queued))

    def move_single_deg(self, servo_id: int, angle_deg: float, *, time_ms: int = 500) -> None:
        """Move one configured servo to ``angle_deg`` over ``time_ms`` milliseconds."""
        if time_ms < 0 or time_ms > 30_000:
            raise ValueError(f"time_ms must be in [0, 30000], got {time_ms}")
        j = self._config.joint_by_id(servo_id)
        if not math.isfinite(angle_deg) or not (j.min_deg <= angle_deg <= j.max_deg):
            raise ValueError(
                f"Servo {j.servo_id} ({j.name}) target {angle_deg:.2f} deg outside "
                f"[{j.min_deg:.1f}, {j.max_deg:.1f}] deg"
            )
        srv = self._servo_for(servo_id)
        if not srv.refresh():
            raise RuntimeError(f"Servo {servo_id} ({j.name}) did not respond to preflight")
        srv.move(float(angle_deg), time=int(time_ms), relative=False, wait=False)
        self._mark_tx_bytes(10)

    def broadcast_stop(self) -> bool:
        """Broadcast MOVE_STOP (0xFE) to halt all servos immediately."""
        bus = self._require_open()
        ok = bool(bus.broadcast_move_stop())
        if ok:
            self._mark_tx_bytes(6)
        return ok

    def set_angle_offset(
        self, servo_id: int, offset_deg: float, *, permanent: bool = False
    ) -> None:
        """Write EEPROM/RAM angle offset (+/-30 deg) on a single servo."""
        if not (-30.0 <= offset_deg <= 30.0):
            raise ValueError(
                f"Hiwonder angle offset must be in [-30, 30] deg, got {offset_deg}"
            )
        srv = self._servo_for(servo_id)
        srv.set_angle_offset(float(offset_deg), permanent=permanent)
        self._mark_tx_bytes(14 if permanent else 7)
        if not self._simulate:
            time.sleep(_EEPROM_WRITE_SETTLE_S if permanent else _TORQUE_RETRY_WAIT_S)

    def set_angle_limits(self, servo_id: int, min_deg: float, max_deg: float) -> None:
        """Write hardware angle protection limits [min_deg, max_deg] to a servo."""
        if not (0.0 <= min_deg <= max_deg <= 240.0):
            raise ValueError(
                f"Angle limits must satisfy 0 <= min <= max <= 240, got ({min_deg}, {max_deg})"
            )
        srv = self._servo_for(servo_id)
        srv.set_angle_limits(float(min_deg), float(max_deg))
        self._mark_tx_bytes(10)
        if not self._simulate:
            time.sleep(_EEPROM_WRITE_SETTLE_S)

    def set_vin_limits(self, servo_id: int, min_mv: int, max_mv: int) -> None:
        """Write hardware voltage protection window [min_mv, max_mv] to a servo."""
        if not (4_500 <= min_mv < max_mv <= 14_000):
            raise ValueError(
                f"Vin limits must satisfy 4500 <= min < max <= 14000 mV, got ({min_mv}, {max_mv})"
            )
        srv = self._servo_for(servo_id)
        srv.set_vin_limits(int(min_mv), int(max_mv))
        self._mark_tx_bytes(10)
        if not self._simulate:
            time.sleep(_EEPROM_WRITE_SETTLE_S)

    def set_temp_limit(self, servo_id: int, max_temp_c: int) -> None:
        """Write hardware overheat ceiling (50..100 C) to a servo."""
        if not (50 <= max_temp_c <= 100):
            raise ValueError(f"Temp limit must be in [50, 100] C, got {max_temp_c}")
        srv = self._servo_for(servo_id)
        srv.set_temp_limit(int(max_temp_c))
        self._mark_tx_bytes(7)
        if not self._simulate:
            time.sleep(_EEPROM_WRITE_SETTLE_S)

    def stats(self) -> ServoBusStats:
        bus = self._require_open()
        st = bus.stats()
        return ServoBusStats(
            tx_bytes=int(st.tx_bytes),
            rx_bytes=int(st.rx_bytes),
            writes=int(st.writes),
            transactions=int(st.transactions),
            timeouts=int(st.timeouts),
            checksum_errors=int(st.checksum_errors),
            io_errors=int(st.io_errors),
            echo_drops=int(st.echo_drops),
        )

    def last_hint(self) -> str:
        bus = self._require_open()
        return str(bus.last_hint())


def create_servo_bus(
    config: ServoBusConfig,
    *,
    simulate: bool = False,
    mock: bool = False,
    **mock_kwargs: Any,
) -> ServoBusBackend:
    """Instantiate either ``MockServoBus`` (pure Python) or ``HiwonderServoBus``."""
    if mock:
        return MockServoBus(config, **mock_kwargs)
    return HiwonderServoBus(config, simulate=simulate)
