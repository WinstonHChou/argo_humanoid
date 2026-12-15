"""Unified hardware interface bridging BNO085 IMU + 10 Hiwonder servos <-> 10-DOF USD/RL space.

Provides ``ArgoRobotInterface`` for both closed-loop RL policy execution and
high-level joint-space control / telemetry:

- **Observation path (Hardware -> USD/RL):**
  Polls BNO085 orientation/gyro/accel and all 10 Hiwonder servo angles, converts
  the 6 direct-drive joints via ``DIRECT_DRIVE_USD_SIGN`` and the 4 parallel
  ankle servos via warm-started Newton-Raphson FK (``AnkleKinematics``), and
  estimates filtered joint velocities (``rad/s``).
- **Action path (USD/RL -> Hardware):**
  Maps 10 USD joint targets (radians) through direct-drive signs and exact
  closed-form parallel ankle IK, enforces ``USD ∩ HW`` limits (with safe radial
  projection for unreachable ankle corners) and optional per-step slew limiting,
  and sends a single synchronized ``move_sync_deg`` command.
- **Safety supervisor:**
  Tilt cutoff (trips ``broadcast_stop`` + torque OFF), safe exit torque-OFF, and
  read-only end-to-end loop timing benchmark.
"""

from __future__ import annotations

import contextlib
import math
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..ankle_kinematics import DEFAULT_ANKLE_KINEMATICS, AnkleKinematics
from ..config import JointSpec, RobotConfig
from ..imu import create_imu
from ..imu.types import BusHealth, ImuBackend, ImuSnapshot
from ..servos import create_servo_bus
from ..servos.types import ServoBusBackend, ServoBusStats
from ..usd_limits import DIRECT_DRIVE_USD_SIGN, load_usd_joint_limits
from .state import USD_JOINT_ORDER, PhysicalObservation

_DIRECT_DRIVE_JOINT_SET = frozenset(DIRECT_DRIVE_USD_SIGN)
_ANKLE_PAIR_IDS: dict[str, tuple[int, int]] = {
    "right": (11, 12),
    "left": (21, 22),
}


class SafetyViolation(RuntimeError):
    """Raised when a runtime safety guard trips (after emergency stop is issued)."""


@dataclass(frozen=True)
class SafetyConfig:
    """Runtime safety thresholds enforced by ``ArgoRobotInterface``."""

    max_tilt_deg: float = 45.0
    max_step_rad: float | None = 0.35
    clamp_to_limits: bool = True
    disable_torque_on_exit: bool = True
    max_vel_dt_s: float = 0.5
    max_consecutive_servo_drops: int = 5

    def __post_init__(self) -> None:
        if self.max_tilt_deg < 0.0:
            raise ValueError(f"max_tilt_deg must be >= 0, got {self.max_tilt_deg}")
        if self.max_step_rad is not None and self.max_step_rad <= 0.0:
            raise ValueError(f"max_step_rad must be > 0 or None, got {self.max_step_rad}")
        if self.max_vel_dt_s <= 0.0:
            raise ValueError(f"max_vel_dt_s must be > 0, got {self.max_vel_dt_s}")
        if self.max_consecutive_servo_drops < 0:
            raise ValueError(
                f"max_consecutive_servo_drops must be >= 0, got {self.max_consecutive_servo_drops}"
            )


@dataclass(frozen=True)
class ObservationTiming:
    """Per-cycle latency breakdown in milliseconds for ``read_observation``."""

    imu_ms: float
    servo_read_ms: float
    fk_ms: float
    total_ms: float


@dataclass(frozen=True)
class CommandSummary:
    """Result of sending one joint-space target vector to the servos."""

    requested_rad: tuple[float, ...]
    applied_rad: tuple[float, ...]
    servo_targets_deg: tuple[float, ...]
    clamped_joints: tuple[str, ...]
    slew_limited_joints: tuple[str, ...]
    time_ms: int
    ik_ms: float
    servo_write_ms: float


@dataclass(frozen=True)
class LoopBenchmarkResult:
    """End-to-end read-only loop rate and latency statistics."""

    samples: int
    elapsed_s: float
    achieved_hz: float
    target_hz: float
    mean_total_ms: float
    p50_total_ms: float
    p95_total_ms: float
    max_total_ms: float
    mean_imu_ms: float
    mean_servo_ms: float
    mean_fk_ms: float
    mean_ik_ms: float
    imu_health: BusHealth
    servo_stats: ServoBusStats
    warnings: list[str] = field(default_factory=list)


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


class ArgoRobotInterface:
    """Unified IMU + 10-DOF USD/RL joint-space interface for the physical Argo biped."""

    def __init__(
        self,
        config: RobotConfig | None = None,
        *,
        imu: ImuBackend | None = None,
        servos: ServoBusBackend | None = None,
        mock: bool = False,
        simulate_servos: bool = False,
        joint_names: Sequence[str] = USD_JOINT_ORDER,
        ankle_kinematics: AnkleKinematics = DEFAULT_ANKLE_KINEMATICS,
        safety: SafetyConfig | None = None,
        vel_filter_alpha: float = 0.35,
        imu_hz: float | None = None,
        imu_service_timeout_ms: int = 1,
        use_imu_thread: bool = True,
        require_all_servos: bool = True,
        usd_path: str | Path | None = None,
    ) -> None:
        if not (0.0 < vel_filter_alpha <= 1.0):
            raise ValueError(f"vel_filter_alpha must be in (0, 1], got {vel_filter_alpha}")

        joint_tuple = tuple(joint_names)
        if set(joint_tuple) != set(USD_JOINT_ORDER) or len(joint_tuple) != len(USD_JOINT_ORDER):
            raise ValueError(
                f"joint_names must be a permutation of the 10 USD joints {USD_JOINT_ORDER}, "
                f"got {joint_tuple}"
            )

        self._config = config or RobotConfig()
        self._imu = imu if imu is not None else create_imu(self._config.imu, mock=mock)
        self._servos = (
            servos
            if servos is not None
            else create_servo_bus(self._config.servos, simulate=simulate_servos, mock=mock)
        )
        self._owns_imu = imu is None
        self._owns_servos = servos is None
        self._joint_names = joint_tuple
        self._joint_index = {name: i for i, name in enumerate(joint_tuple)}
        self._ankle_kin = ankle_kinematics
        self._safety = safety or SafetyConfig()
        self._vel_alpha = float(vel_filter_alpha)
        self._imu_hz = float(imu_hz) if imu_hz is not None else float(self._config.imu.stream_hz)
        self._imu_service_timeout_ms = max(0, int(imu_service_timeout_ms))
        self._use_imu_thread = bool(use_imu_thread)
        self._require_all_servos = require_all_servos
        self._usd_path = usd_path or self._config.usd_asset

        # Build fast lookup maps between servo bus index <-> USD joint names
        self._bus_joints: tuple[JointSpec, ...] = tuple(self._servos.config.joints)
        self._bus_index_by_id: dict[int, int] = {
            j.servo_id: idx for idx, j in enumerate(self._bus_joints)
        }
        self._direct_spec_by_usd: dict[str, tuple[int, JointSpec, int]] = {}
        for idx, j in enumerate(self._bus_joints):
            if j.urdf_joint in _DIRECT_DRIVE_JOINT_SET:
                self._direct_spec_by_usd[j.urdf_joint] = (
                    idx,
                    j,
                    DIRECT_DRIVE_USD_SIGN[j.urdf_joint],
                )
        joint_servo_indices: list[tuple[int, ...]] = []
        for usd_name in self._joint_names:
            if usd_name in self._direct_spec_by_usd:
                joint_servo_indices.append((self._direct_spec_by_usd[usd_name][0],))
            elif usd_name.startswith("right_ankle_"):
                lo_id, hi_id = _ANKLE_PAIR_IDS["right"]
                joint_servo_indices.append(
                    (self._bus_index_by_id[lo_id], self._bus_index_by_id[hi_id])
                )
            elif usd_name.startswith("left_ankle_"):
                lo_id, hi_id = _ANKLE_PAIR_IDS["left"]
                joint_servo_indices.append(
                    (self._bus_index_by_id[lo_id], self._bus_index_by_id[hi_id])
                )
            else:
                joint_servo_indices.append(())
        self._joint_servo_indices: tuple[tuple[int, ...], ...] = tuple(joint_servo_indices)

        # Load USD limits (used to tighten direct-drive & ankle targets safely)
        self._usd_limits_rad: dict[str, tuple[float, float]] = {}
        with contextlib.suppress(Exception):
            for name, lim in load_usd_joint_limits(self._usd_path).items():
                self._usd_limits_rad[name] = (
                    math.radians(lim.lower_deg),
                    math.radians(lim.upper_deg),
                )

        # Effective servo angle limits initialized from config, refreshed from HW on open()
        self._servo_limits_deg: dict[int, tuple[float, float]] = {
            j.servo_id: (j.min_deg, j.max_deg) for j in self._bus_joints
        }

        # Runtime state
        self._open = False
        self._prev_joint_ts_ns: list[int | None] = [None] * len(joint_tuple)
        self._prev_joint_pos_rad: list[float | None] = [None] * len(joint_tuple)
        self._filtered_vel_rad_s: tuple[float, ...] = (0.0,) * len(joint_tuple)
        self._ankle_fk_guess_rad: dict[str, tuple[float, float]] = {
            "right": (0.0, 0.0),
            "left": (0.0, 0.0),
        }
        self._last_observation: PhysicalObservation | None = None
        self._last_timing: ObservationTiming | None = None
        self._last_commanded_rad: dict[str, float] | None = None
        self._last_valid_raw_deg: list[float] = [j.home_deg for j in self._bus_joints]
        self._consecutive_servo_drops: list[int] = [0] * len(self._bus_joints)
        self._total_servo_read_drops = 0
        self._torque_enabled = False
        self._estop_active = False

        # Background IMU service thread (keeps BNO085 HINTN drained while servos/loops run)
        self._imu_lock = threading.Lock()
        self._imu_stop_event = threading.Event()
        self._imu_thread: threading.Thread | None = None
        self._latest_imu_snapshot: ImuSnapshot | None = None
        self._imu_thread_error: BaseException | None = None
        self._imu_gyro_ring: deque[tuple[int, int, float, float, float]] = deque(maxlen=256)
        self._last_recorded_gyro_key: tuple[int, int] | None = None

    @property
    def config(self) -> RobotConfig:
        return self._config

    @property
    def imu(self) -> ImuBackend:
        return self._imu

    @property
    def imu_hz(self) -> float:
        return self._imu_hz

    @property
    def servos(self) -> ServoBusBackend:
        return self._servos

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self._joint_names

    @property
    def ankle_kinematics(self) -> AnkleKinematics:
        return self._ankle_kin

    @property
    def safety(self) -> SafetyConfig:
        return self._safety

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def last_observation(self) -> PhysicalObservation | None:
        return self._last_observation

    @property
    def last_timing(self) -> ObservationTiming | None:
        return self._last_timing

    @property
    def servo_read_drops(self) -> int:
        return self._total_servo_read_drops

    def _record_gyro_sample_locked(self, snap: ImuSnapshot) -> None:
        gyr = snap.gyroscope
        if gyr is None:
            return
        key = (int(gyr.host_timestamp_ns), int(gyr.sequence))
        if key == self._last_recorded_gyro_key:
            return
        self._last_recorded_gyro_key = key
        self._imu_gyro_ring.append(
            (key[0], key[1], float(gyr.value[0]), float(gyr.value[1]), float(gyr.value[2]))
        )

    def drain_imu_gyro_samples(self) -> list[tuple[int, int, float, float, float]]:
        """Return and clear native-rate IMU gyro samples ``(ts_ns, seq, wx, wy, wz)``."""
        with self._imu_lock:
            samples = list(self._imu_gyro_ring)
            self._imu_gyro_ring.clear()
        return samples

    def _imu_service_loop(self) -> None:
        """Continuously drain BNO085 HINTN so SHTP continuation deadlines never expire."""
        mode = self._config.imu.mode
        timeout_ms = max(1, int(self._config.imu.service_timeout_ms))
        while not self._imu_stop_event.is_set():
            try:
                self._imu.service(timeout_ms=timeout_ms)
                snap = self._imu.snapshot(mode)
            except Exception as exc:
                if self._imu_stop_event.is_set():
                    break
                with self._imu_lock:
                    self._imu_thread_error = exc
                break
            with self._imu_lock:
                self._latest_imu_snapshot = snap
                self._record_gyro_sample_locked(snap)

    def _start_imu_thread(self) -> None:
        if not self._use_imu_thread or self._imu_thread is not None:
            return
        self._imu_stop_event.clear()
        thread = threading.Thread(
            target=self._imu_service_loop,
            name="argo-imu-service",
            daemon=True,
        )
        self._imu_thread = thread
        thread.start()

    def _stop_imu_thread(self) -> None:
        thread = self._imu_thread
        if thread is None:
            return
        self._imu_stop_event.set()
        if thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._imu_thread = None

    def open(
        self,
        *,
        imu_warmup_timeout_s: float = 2.0,
        imu_open_retries: int = 2,
    ) -> None:
        """Open servo bus + IMU, inspect servo HW limits, and start IMU runtime streaming.

        Servos are opened and inspected *before* the BNO085 starts streaming so the
        ~300–600 ms serial register probe never stalls an active I2C-SHTP stream
        (which has a 125 ms HINTN continuation deadline). Once warmed up, a
        dedicated background thread keeps HINTN drained across servo reads and sleeps.
        """
        if self._open:
            return
        self._estop_active = False
        self._prev_joint_ts_ns = [None] * len(self._joint_names)
        self._prev_joint_pos_rad = [None] * len(self._joint_names)
        self._filtered_vel_rad_s = (0.0,) * len(self._joint_names)
        self._ankle_fk_guess_rad = {"right": (0.0, 0.0), "left": (0.0, 0.0)}
        self._last_commanded_rad = None
        with self._imu_lock:
            self._latest_imu_snapshot = None
            self._imu_thread_error = None
            self._imu_gyro_ring.clear()
            self._last_recorded_gyro_key = None

        try:
            # 1. Open and inspect all 10 servos BEFORE starting IMU streaming
            self._servos.open()
            snaps = self._servos.inspect_all()
            offline = [s.servo_id for s in snaps if not s.online]
            if offline and self._require_all_servos:
                raise RuntimeError(
                    f"Cannot open ArgoRobotInterface: servo(s) {offline} are offline. "
                    "Run `argo-setup servo probe` to diagnose."
                )
            motor_mode = [s.servo_id for s in snaps if s.online and s.motor_mode]
            if motor_mode:
                raise RuntimeError(
                    f"Servo(s) {motor_mode} are in continuous motor mode instead of position mode."
                )
            self._consecutive_servo_drops = [0] * len(self._bus_joints)
            self._total_servo_read_drops = 0
            for s in snaps:
                j = self._servos.config.joint_by_id(s.servo_id)
                bus_idx = self._bus_index_by_id[s.servo_id]
                if s.online and math.isfinite(s.angle_deg):
                    self._last_valid_raw_deg[bus_idx] = float(s.angle_deg)
                else:
                    self._last_valid_raw_deg[bus_idx] = float(j.home_deg)
                if s.online and all(math.isfinite(x) for x in s.angle_limits_deg):
                    hw_lo, hw_hi = s.angle_limits_deg
                    eff_lo = max(j.min_deg, hw_lo)
                    eff_hi = min(j.max_deg, hw_hi)
                    self._servo_limits_deg[s.servo_id] = (
                        (eff_lo, eff_hi) if eff_lo <= eff_hi else (j.min_deg, j.max_deg)
                    )
                else:
                    self._servo_limits_deg[s.servo_id] = (j.min_deg, j.max_deg)
            self._torque_enabled = any(s.online and s.torque_enabled for s in snaps)

            # 2. Open BNO085 IMU and warm up runtime streams (retry once on transient I2C NACK)
            interval_us = max(5_000, int(round(1_000_000.0 / self._imu_hz)))
            attempts = max(1, int(imu_open_retries))
            last_imu_exc: Exception | None = None
            warm_snap: ImuSnapshot | None = None
            for attempt in range(attempts):
                try:
                    self._imu.open()
                    self._imu.enable_runtime_streams(self._config.imu.mode, interval_us)
                    deadline = time.monotonic() + max(0.05, imu_warmup_timeout_s)
                    while time.monotonic() < deadline:
                        self._imu.service(timeout_ms=max(1, self._config.imu.service_timeout_ms))
                        snap = self._imu.snapshot(self._config.imu.mode)
                        if snap.orientation is not None:
                            warm_snap = snap
                            break
                    if warm_snap is None:
                        snap = self._imu.snapshot(self._config.imu.mode)
                        if snap.orientation is not None:
                            warm_snap = snap
                        else:
                            raise RuntimeError(
                                f"Timed out after {imu_warmup_timeout_s:.1f}s waiting for BNO085 orientation sample."
                            )
                    last_imu_exc = None
                    break
                except (OSError, RuntimeError) as exc:
                    last_imu_exc = exc
                    with contextlib.suppress(Exception):
                        self._imu.close()
                    if attempt + 1 < attempts:
                        time.sleep(0.15)
            if last_imu_exc is not None:
                raise last_imu_exc

            with self._imu_lock:
                self._latest_imu_snapshot = warm_snap
            self._start_imu_thread()
            self._open = True
        except Exception:
            self._stop_imu_thread()
            with contextlib.suppress(Exception):
                self._imu.close()
            with contextlib.suppress(Exception):
                self._servos.close()
            raise

    def close(self) -> None:
        """Safely disable torque (if configured), stop IMU service thread, and close backends."""
        if not self._open:
            return
        try:
            if self._safety.disable_torque_on_exit:
                with contextlib.suppress(Exception):
                    self._servos.set_torque(False)
                    self._torque_enabled = False
        finally:
            self._open = False
            self._stop_imu_thread()
            with contextlib.suppress(Exception):
                self._imu.close()
            with contextlib.suppress(Exception):
                self._servos.close()

    def __enter__(self) -> ArgoRobotInterface:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.close()
        return False

    def _require_open(self) -> None:
        if not self._open:
            raise RuntimeError(
                "ArgoRobotInterface is not open. Use `with ArgoRobotInterface(cfg) as robot:`."
            )

    def set_torque(self, enable: bool) -> None:
        """Enable or disable torque across all 10 servos."""
        self._require_open()
        if enable:
            self._estop_active = False
        self._servos.set_torque(bool(enable))
        self._torque_enabled = bool(enable)

    def emergency_stop(self) -> None:
        """Immediately halt all servos via broadcast MOVE_STOP (0xFE) and turn torque OFF."""
        self._estop_active = True
        if not self._open:
            return
        with contextlib.suppress(Exception):
            self._servos.broadcast_stop()
        with contextlib.suppress(Exception):
            self._servos.set_torque(False)
            self._torque_enabled = False

    def servo_deg_to_usd_rad(self, raw_servo_deg: Sequence[float]) -> tuple[float, ...]:
        """Convert 10 raw servo angles (bus order, deg) -> 10 USD joint angles (rad)."""
        if len(raw_servo_deg) != len(self._bus_joints):
            raise ValueError(
                f"Expected {len(self._bus_joints)} raw servo angles, got {len(raw_servo_deg)}"
            )
        by_name: dict[str, float] = {}

        # 6 direct-drive joints
        for usd_name, (bus_idx, j_spec, usd_sign) in self._direct_spec_by_usd.items():
            ang = float(raw_servo_deg[bus_idx])
            if math.isfinite(ang):
                by_name[usd_name] = math.radians((ang - j_spec.home_deg) * usd_sign)
            else:
                by_name[usd_name] = math.nan

        # 4 coupled parallel ankle joints (exact Newton FK, warm-started)
        for leg, (low_id, high_id) in _ANKLE_PAIR_IDS.items():
            low_idx = self._bus_index_by_id[low_id]
            high_idx = self._bus_index_by_id[high_id]
            low_deg = float(raw_servo_deg[low_idx])
            high_deg = float(raw_servo_deg[high_idx])
            low_home = self._bus_joints[low_idx].home_deg
            high_home = self._bus_joints[high_idx].home_deg
            if math.isfinite(low_deg) and math.isfinite(high_deg):
                pitch_rad, roll_rad = self._ankle_kin.forward_kinematics_rad(
                    math.radians(low_deg - low_home),
                    math.radians(high_deg - high_home),
                    initial_guess_rad=self._ankle_fk_guess_rad[leg],
                )
                self._ankle_fk_guess_rad[leg] = (pitch_rad, roll_rad)
                by_name[f"{leg}_ankle_pitch"] = pitch_rad
                by_name[f"{leg}_ankle_roll"] = roll_rad
            else:
                by_name[f"{leg}_ankle_pitch"] = math.nan
                by_name[f"{leg}_ankle_roll"] = math.nan

        return tuple(by_name[name] for name in self._joint_names)

    def _project_ankle_target(
        self,
        leg: str,
        pitch_rad: float,
        roll_rad: float,
        *,
        clamp: bool,
    ) -> tuple[float, float, float, float, bool]:
        """Map desired ``(pitch_rad, roll_rad)`` -> ``(low_deg, high_deg, eff_pitch, eff_roll, clamped)``."""
        low_id, high_id = _ANKLE_PAIR_IDS[leg]
        low_min, low_max = self._servo_limits_deg[low_id]
        high_min, high_max = self._servo_limits_deg[high_id]

        p = float(pitch_rad)
        r = float(roll_rad)
        clamped = False

        # First check/clamp against USD ankle limits if configured
        p_lim = self._usd_limits_rad.get(f"{leg}_ankle_pitch")
        r_lim = self._usd_limits_rad.get(f"{leg}_ankle_roll")
        if p_lim is not None and (p < p_lim[0] - 1e-6 or p > p_lim[1] + 1e-6):
            if not clamp:
                raise ValueError(
                    f"{leg}_ankle_pitch target {math.degrees(p):.2f}° outside USD limits "
                    f"[{math.degrees(p_lim[0]):.1f}, {math.degrees(p_lim[1]):.1f}]°"
                )
            p = max(p_lim[0], min(p_lim[1], p))
            clamped = True
        if r_lim is not None and (r < r_lim[0] - 1e-6 or r > r_lim[1] + 1e-6):
            if not clamp:
                raise ValueError(
                    f"{leg}_ankle_roll target {math.degrees(r):.2f}° outside USD limits "
                    f"[{math.degrees(r_lim[0]):.1f}, {math.degrees(r_lim[1]):.1f}]°"
                )
            r = max(r_lim[0], min(r_lim[1], r))
            clamped = True

        def _valid_ik(pv: float, rv: float) -> tuple[float, float] | None:
            res = self._ankle_kin.try_inverse_kinematics_rad(pv, rv)
            if res is None:
                return None
            low_home = self._bus_joints[self._bus_index_by_id[low_id]].home_deg
            high_home = self._bus_joints[self._bus_index_by_id[high_id]].home_deg
            ld = low_home + math.degrees(res[0])
            hd = high_home + math.degrees(res[1])
            if (low_min <= ld <= low_max) and (high_min <= hd <= high_max):
                return (ld, hd)
            return None

        direct = _valid_ik(p, r)
        if direct is not None:
            return (direct[0], direct[1], p, r, clamped)

        if not clamp:
            raise ValueError(
                f"{leg} ankle target (pitch={math.degrees(p):.2f}°, roll={math.degrees(r):.2f}°) "
                f"is unreachable or exceeds servo limits "
                f"low=[{low_min:.1f},{low_max:.1f}]°, high=[{high_min:.1f},{high_max:.1f}]°."
            )

        # Radially project (p, r) toward (0, 0) via binary search until reachable & within HW limits
        lo_s, hi_s = 0.0, 1.0
        best = _valid_ik(0.0, 0.0)
        if best is None:
            raise ValueError(f"{leg} ankle home (0°, 0°) is outside configured servo limits.")
        best_pr = (0.0, 0.0)
        for _ in range(14):
            mid = 0.5 * (lo_s + hi_s)
            cand = _valid_ik(p * mid, r * mid)
            if cand is not None:
                best = cand
                best_pr = (p * mid, r * mid)
                lo_s = mid
            else:
                hi_s = mid
        return (best[0], best[1], best_pr[0], best_pr[1], True)

    def usd_rad_to_servo_deg(
        self,
        targets_rad: Sequence[float] | Mapping[str, float],
        *,
        clamp: bool | None = None,
    ) -> tuple[list[float], dict[str, float], list[str]]:
        """Convert USD joint targets (rad) -> 10 raw servo angles (bus order, deg).

        Returns ``(servo_angles_deg, applied_usd_rad_by_name, clamped_joint_names)``.
        """
        do_clamp = self._safety.clamp_to_limits if clamp is None else bool(clamp)
        target_map = self._normalize_target_map(targets_rad)

        servo_deg = [j.home_deg for j in self._bus_joints]
        applied_rad: dict[str, float] = {}
        clamped_joints: list[str] = []

        # 6 direct-drive joints
        for usd_name, (bus_idx, j_spec, usd_sign) in self._direct_spec_by_usd.items():
            req = target_map[usd_name]
            if not math.isfinite(req):
                raise ValueError(f"Non-finite target for joint {usd_name!r}: {req}")
            eff_rad = req
            was_clamped = False

            usd_lim = self._usd_limits_rad.get(usd_name)
            if usd_lim is not None and (eff_rad < usd_lim[0] - 1e-6 or eff_rad > usd_lim[1] + 1e-6):
                if not do_clamp:
                    raise ValueError(
                        f"Joint {usd_name!r} target {math.degrees(req):.2f}° outside USD limits "
                        f"[{math.degrees(usd_lim[0]):.1f}, {math.degrees(usd_lim[1]):.1f}]°"
                    )
                eff_rad = max(usd_lim[0], min(usd_lim[1], eff_rad))
                was_clamped = True

            raw_deg = j_spec.home_deg + usd_sign * math.degrees(eff_rad)
            s_lo, s_hi = self._servo_limits_deg[j_spec.servo_id]
            if raw_deg < s_lo - 1e-6 or raw_deg > s_hi + 1e-6:
                if not do_clamp:
                    raise ValueError(
                        f"Joint {usd_name!r} target {math.degrees(req):.2f}° -> servo ID "
                        f"{j_spec.servo_id} {raw_deg:.2f}° outside [{s_lo:.1f}, {s_hi:.1f}]°"
                    )
                raw_deg = max(s_lo, min(s_hi, raw_deg))
                eff_rad = math.radians((raw_deg - j_spec.home_deg) * usd_sign)
                was_clamped = True

            servo_deg[bus_idx] = raw_deg
            applied_rad[usd_name] = eff_rad
            if was_clamped:
                clamped_joints.append(usd_name)

        # 4 coupled parallel ankle joints (closed-form IK)
        for leg, (low_id, high_id) in _ANKLE_PAIR_IDS.items():
            p_name = f"{leg}_ankle_pitch"
            r_name = f"{leg}_ankle_roll"
            req_p = target_map[p_name]
            req_r = target_map[r_name]
            if not (math.isfinite(req_p) and math.isfinite(req_r)):
                raise ValueError(f"Non-finite ankle target for {leg}: ({req_p}, {req_r})")
            low_deg, high_deg, eff_p, eff_r, was_clamped = self._project_ankle_target(
                leg, req_p, req_r, clamp=do_clamp
            )
            servo_deg[self._bus_index_by_id[low_id]] = low_deg
            servo_deg[self._bus_index_by_id[high_id]] = high_deg
            applied_rad[p_name] = eff_p
            applied_rad[r_name] = eff_r
            if was_clamped:
                if abs(eff_p - req_p) > 1e-9:
                    clamped_joints.append(p_name)
                if abs(eff_r - req_r) > 1e-9:
                    clamped_joints.append(r_name)

        return servo_deg, applied_rad, clamped_joints

    def _normalize_target_map(
        self, targets_rad: Sequence[float] | Mapping[str, float]
    ) -> dict[str, float]:
        if isinstance(targets_rad, Mapping):
            unknown = set(targets_rad) - set(self._joint_names)
            if unknown:
                raise KeyError(f"Unknown USD joint name(s): {sorted(unknown)}")
            # Base omitted joints on last commanded pose -> last measured pose -> 0.0 home
            if self._last_commanded_rad is not None:
                base = dict(self._last_commanded_rad)
            elif self._last_observation is not None and self._last_observation.joint_pos_rad:
                base = self._last_observation.joint_pos_dict()
            else:
                base = {name: 0.0 for name in self._joint_names}
            for k, v in targets_rad.items():
                base[k] = float(v)
            return base

        if len(targets_rad) != len(self._joint_names):
            raise ValueError(
                f"Expected {len(self._joint_names)} joint targets matching {self._joint_names}, "
                f"got {len(targets_rad)}"
            )
        return {name: float(val) for name, val in zip(self._joint_names, targets_rad, strict=True)}

    def _check_tilt_safety(self, obs: PhysicalObservation) -> None:
        if self._safety.max_tilt_deg > 0.0 and obs.tilt_deg > self._safety.max_tilt_deg:
            self.emergency_stop()
            raise SafetyViolation(
                f"Body tilt {obs.tilt_deg:.1f}° exceeded safety limit {self._safety.max_tilt_deg:.1f}° "
                "(emergency STOP sent and torque DISABLED)."
            )

    def reset_velocity_estimator(self) -> None:
        """Clear previous joint samples so the next ``read_observation`` reports zero velocity."""
        n = len(self._joint_names)
        self._prev_joint_ts_ns = [None] * n
        self._prev_joint_pos_rad = [None] * n
        self._filtered_vel_rad_s = (0.0,) * n

    def read_observation(self, *, check_safety: bool = False) -> PhysicalObservation:
        """Poll IMU + 10 servos, compute USD joint positions/velocities, and return observation."""
        self._require_open()
        t0 = time.perf_counter()

        # 1. Poll all 10 servo angles; hold last valid reading on transient single-packet drops
        raw_angles = self._servos.read_angles_deg(poll_hardware=True)
        effective_angles: list[float] = []
        servo_fresh: list[bool] = []
        dropped_excess: list[tuple[int, int]] = []
        for idx, raw_val in enumerate(raw_angles):
            ang = float(raw_val)
            if math.isfinite(ang):
                self._last_valid_raw_deg[idx] = ang
                self._consecutive_servo_drops[idx] = 0
                effective_angles.append(ang)
                servo_fresh.append(True)
            else:
                self._consecutive_servo_drops[idx] += 1
                self._total_servo_read_drops += 1
                effective_angles.append(self._last_valid_raw_deg[idx])
                servo_fresh.append(False)
                if (
                    self._safety.max_consecutive_servo_drops > 0
                    and self._consecutive_servo_drops[idx] > self._safety.max_consecutive_servo_drops
                ):
                    dropped_excess.append(
                        (self._bus_joints[idx].servo_id, self._consecutive_servo_drops[idx])
                    )
        t1 = time.perf_counter()

        # 2. Grab latest IMU snapshot AFTER the ~17 ms servo poll so IMU staleness and
        #    IMU-to-servo midpoint timestamp skew are minimized.
        if self._use_imu_thread:
            with self._imu_lock:
                imu_snap = self._latest_imu_snapshot
                imu_err = self._imu_thread_error
            if imu_err is not None:
                if check_safety:
                    self.emergency_stop()
                raise RuntimeError(f"IMU background service error: {imu_err}") from imu_err
            if imu_snap is None:
                imu_snap = self._imu.snapshot(self._config.imu.mode)
        else:
            self._imu.service(timeout_ms=self._imu_service_timeout_ms)
            imu_snap = self._imu.snapshot(self._config.imu.mode)
            with self._imu_lock:
                self._record_gyro_sample_locked(imu_snap)
        t2 = time.perf_counter()

        # 3. Direct-drive mapping + warm-started ankle FK + drop-safe per-joint dq/dt
        joint_pos_rad = self.servo_deg_to_usd_rad(effective_angles)
        now_ns = time.monotonic_ns()
        alpha = self._vel_alpha
        max_vel_dt_s = self._safety.max_vel_dt_s
        new_vel: list[float] = []
        joint_fresh: list[bool] = []
        for i, cur_p in enumerate(joint_pos_rad):
            prev_ts = self._prev_joint_ts_ns[i]
            prev_p = self._prev_joint_pos_rad[i]
            prev_v = self._filtered_vel_rad_s[i]
            is_fresh = all(servo_fresh[b_idx] for b_idx in self._joint_servo_indices[i])
            joint_fresh.append(is_fresh)
            if is_fresh and math.isfinite(cur_p):
                if prev_ts is not None and prev_p is not None and math.isfinite(prev_p):
                    dt_s = (now_ns - prev_ts) * 1e-9
                    if 1e-6 < dt_s <= max_vel_dt_s:
                        raw_v = (cur_p - prev_p) / dt_s
                        new_vel.append(alpha * raw_v + (1.0 - alpha) * prev_v)
                    elif dt_s > max_vel_dt_s:
                        new_vel.append(0.0)
                    else:
                        new_vel.append(prev_v)
                else:
                    new_vel.append(0.0)
                self._prev_joint_ts_ns[i] = now_ns
                self._prev_joint_pos_rad[i] = cur_p
            else:
                # Hold last velocity on a transient dropped packet without overwriting
                # _prev_joint_ts_ns so recovery divides by the true elapsed interval.
                if prev_ts is not None and (now_ns - prev_ts) * 1e-9 > max_vel_dt_s:
                    new_vel.append(0.0)
                else:
                    new_vel.append(prev_v)
        self._filtered_vel_rad_s = tuple(new_vel)
        t3 = time.perf_counter()

        imu_age_ms: float | None = None
        if imu_snap.orientation is not None and imu_snap.orientation.host_timestamp_ns > 0:
            imu_age_ms = (now_ns - imu_snap.orientation.host_timestamp_ns) * 1e-6

        obs = PhysicalObservation.from_imu_snapshot(
            imu_snap,
            joint_pos_rad=joint_pos_rad,
            joint_vel_rad_s=self._filtered_vel_rad_s,
            joint_names=self._joint_names,
            raw_servo_deg=tuple(float(a) for a in raw_angles),
            servo_fresh=tuple(servo_fresh),
            joint_fresh=tuple(joint_fresh),
            imu_age_ms=imu_age_ms,
        )
        self._last_observation = obs
        self._last_timing = ObservationTiming(
            imu_ms=(t2 - t1) * 1000.0,
            servo_read_ms=(t1 - t0) * 1000.0,
            fk_ms=(t3 - t2) * 1000.0,
            total_ms=(t3 - t0) * 1000.0,
        )

        if check_safety:
            if dropped_excess:
                self.emergency_stop()
                details = ", ".join(f"ID {sid} ({cnt} drops)" for sid, cnt in dropped_excess)
                raise SafetyViolation(
                    f"Consecutive servo read failures exceeded limit "
                    f"({self._safety.max_consecutive_servo_drops}): {details} "
                    "(emergency STOP sent and torque DISABLED)."
                )
            self._check_tilt_safety(obs)
        return obs

    def send_joint_targets_rad(
        self,
        targets_rad: Sequence[float] | Mapping[str, float],
        *,
        time_ms: int = 20,
        apply_slew_limit: bool = True,
        check_safety: bool = True,
    ) -> CommandSummary:
        """Convert 10 USD joint targets (rad) via IK/signs and send synchronized servo move."""
        self._require_open()
        if self._estop_active:
            raise SafetyViolation(
                "Emergency stop is active. Call set_torque(True) after clearing the fault."
            )
        if check_safety and self._last_observation is not None:
            self._check_tilt_safety(self._last_observation)

        req_map = self._normalize_target_map(targets_rad)
        requested_tuple = tuple(req_map[name] for name in self._joint_names)

        # Optional per-step slew-rate clamp
        slew_limited: list[str] = []
        working_map = dict(req_map)
        max_step = self._safety.max_step_rad
        if apply_slew_limit and max_step is not None:
            ref_map: dict[str, float] | None = None
            if self._last_commanded_rad is not None:
                ref_map = self._last_commanded_rad
            elif self._last_observation is not None and self._last_observation.joint_pos_rad:
                ref_map = self._last_observation.joint_pos_dict()
            if ref_map is not None:
                for name in self._joint_names:
                    ref_v = ref_map[name]
                    if not math.isfinite(ref_v):
                        continue
                    delta = working_map[name] - ref_v
                    if abs(delta) > max_step:
                        working_map[name] = ref_v + math.copysign(max_step, delta)
                        slew_limited.append(name)

        t0 = time.perf_counter()
        servo_deg, applied_map, clamped_joints = self.usd_rad_to_servo_deg(working_map)
        t1 = time.perf_counter()

        self._servos.move_sync_deg(servo_deg, time_ms=int(time_ms), start=True)
        t2 = time.perf_counter()

        self._last_commanded_rad = dict(applied_map)
        return CommandSummary(
            requested_rad=requested_tuple,
            applied_rad=tuple(applied_map[name] for name in self._joint_names),
            servo_targets_deg=tuple(servo_deg),
            clamped_joints=tuple(clamped_joints),
            slew_limited_joints=tuple(slew_limited),
            time_ms=int(time_ms),
            ik_ms=(t1 - t0) * 1000.0,
            servo_write_ms=(t2 - t1) * 1000.0,
        )

    def move_to_usd_pose(
        self,
        targets_rad: Sequence[float] | Mapping[str, float],
        *,
        time_ms: int = 1500,
        enable_torque: bool = False,
        wait: bool = True,
    ) -> CommandSummary:
        """Smoothly move to a full USD joint pose (bypassing per-step RL slew clamping)."""
        self._require_open()
        if enable_torque and not self._torque_enabled:
            self.set_torque(True)
        summary = self.send_joint_targets_rad(
            targets_rad,
            time_ms=time_ms,
            apply_slew_limit=False,
            check_safety=False,
        )
        if wait and time_ms > 0:
            time.sleep(time_ms / 1000.0 + 0.1)
        return summary

    def move_to_home(
        self,
        *,
        time_ms: int = 1500,
        enable_torque: bool = False,
        wait: bool = True,
    ) -> CommandSummary:
        """Smoothly move all 10 USD joints to ``0.0 rad`` (straight-standing ``120.0°``)."""
        return self.move_to_usd_pose(
            [0.0] * len(self._joint_names),
            time_ms=time_ms,
            enable_torque=enable_torque,
            wait=wait,
        )

    def benchmark_loop(
        self,
        *,
        duration_s: float = 3.0,
        target_hz: float = 50.0,
    ) -> LoopBenchmarkResult:
        """Measure read-only end-to-end IMU + 10-servo poll + FK + IK latency (no motion)."""
        self._require_open()
        if duration_s <= 0.0:
            raise ValueError(f"duration_s must be > 0, got {duration_s}")
        if target_hz <= 0.0:
            raise ValueError(f"target_hz must be > 0, got {target_hz}")

        imu_ms_list: list[float] = []
        servo_ms_list: list[float] = []
        fk_ms_list: list[float] = []
        ik_ms_list: list[float] = []
        total_ms_list: list[float] = []

        t_start = time.perf_counter()
        while True:
            obs = self.read_observation(check_safety=False)
            assert self._last_timing is not None
            t_ik0 = time.perf_counter()
            self.usd_rad_to_servo_deg(obs.joint_pos_rad)
            ik_ms = (time.perf_counter() - t_ik0) * 1000.0

            imu_ms_list.append(self._last_timing.imu_ms)
            servo_ms_list.append(self._last_timing.servo_read_ms)
            fk_ms_list.append(self._last_timing.fk_ms)
            ik_ms_list.append(ik_ms)
            total_ms_list.append(self._last_timing.total_ms + ik_ms)

            if (time.perf_counter() - t_start) >= duration_s:
                break

        elapsed_s = max(1e-9, time.perf_counter() - t_start)
        n = len(total_ms_list)
        sorted_tot = sorted(total_ms_list)
        mean_tot = sum(total_ms_list) / n
        achieved_hz = n / elapsed_s

        imu_h = self._imu.health()
        srv_s = self._servos.stats()

        warnings: list[str] = []
        budget_ms = 1000.0 / target_hz
        if achieved_hz < target_hz * 0.95:
            warnings.append(
                f"Achieved {achieved_hz:.1f} Hz < target {target_hz:.1f} Hz "
                f"(mean cycle {mean_tot:.2f} ms vs {budget_ms:.2f} ms budget)"
            )
        imu_err = imu_h.read_errors + imu_h.write_errors + imu_h.malformed_headers + imu_h.hub_resets
        if imu_err > 0:
            warnings.append(f"IMU bus errors/resets detected: {imu_err}")
        srv_err = srv_s.timeouts + srv_s.checksum_errors + srv_s.io_errors
        if srv_err > 0:
            warnings.append(
                f"Servo bus errors detected: timeouts={srv_s.timeouts}, "
                f"csum={srv_s.checksum_errors}, io={srv_s.io_errors}"
            )

        return LoopBenchmarkResult(
            samples=n,
            elapsed_s=elapsed_s,
            achieved_hz=achieved_hz,
            target_hz=target_hz,
            mean_total_ms=mean_tot,
            p50_total_ms=_percentile(sorted_tot, 50.0),
            p95_total_ms=_percentile(sorted_tot, 95.0),
            max_total_ms=sorted_tot[-1],
            mean_imu_ms=sum(imu_ms_list) / n,
            mean_servo_ms=sum(servo_ms_list) / n,
            mean_fk_ms=sum(fk_ms_list) / n,
            mean_ik_ms=sum(ik_ms_list) / n,
            imu_health=imu_h,
            servo_stats=srv_s,
            warnings=warnings,
        )
