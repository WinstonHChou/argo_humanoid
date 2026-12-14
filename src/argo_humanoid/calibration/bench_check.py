"""Bench SysID check for resting IMU noise, timestamp skew, loaded holding sag, and bus voltage.

Designed to answer the remaining sim-to-real verification questions alongside
``argo-setup robot sysid``:

1. **Resting BNO085 Noise & IMU-to-Servo Timestamp Skew (read-only by default):**
   Streams unified observations via ``ArgoRobotInterface`` at the target RL rate
   (default ``30.0 Hz``) and reports per-axis gyroscope noise std (``rad/s``),
   projected gravity mean/std, linear acceleration std, attitude RPY/tilt stats,
   IMU sample age at observation completion, IMU-to-servo-poll-midpoint timestamp
   skew (``ms``), unique IMU frame ratio, and stationary ``joint_vel`` noise
   (raw ``dq/dt`` vs. EMA-filtered).
2. **Loaded Holding Sag, Stiffness ``k_p``, & Voltage Droop (``--pose ... --execute``):**
   Reads an unloaded servo telemetry baseline (``vin_mv``, ``temp_c``), moves
   smoothly to the requested pose with torque enabled, measures per-joint
   tracking sag ``Δq = q_cmd - q_meas`` across all 10 USD joints, and polls
   loaded ``vin_mv``/``temp_c`` while still under holding torque. When optional
   ``--stiffness-joint``, ``--load-kg``, and ``--lever-m`` arguments are given,
   estimates static holding stiffness ``k_p = (m * g * L) / |Δq|`` (``N·m/rad``)
   using a two-stage unloaded-vs-loaded differential deflection measurement (or
   direct ``q_cmd - q_meas`` when ``--no-baseline`` / ``--yes`` is used).
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, TextIO

from ..math_utils import quat_to_euler_deg
from ..rl.interface import ArgoRobotInterface
from ..rl.state import USD_JOINT_ORDER, PhysicalObservation
from ..servos.types import ServoTelemetrySample

_GRAVITY_M_S2 = 9.80665
_ANKLE_JOINTS = frozenset(
    ("right_ankle_pitch", "right_ankle_roll", "left_ankle_pitch", "left_ankle_roll")
)
# One Hiwonder raw tick is 0.24 deg ≈ 0.00419 rad; deflections smaller than this
# are quantization-limited so k_p should be interpreted as a lower bound.
_QUANTIZATION_FLOOR_RAD = math.radians(0.24)

_POSE_PRESETS_DEG: dict[str, dict[str, float]] = {
    "home": {name: 0.0 for name in USD_JOINT_ORDER},
    "crouch": {
        "right_hip_pitch": -35.0,
        "right_hip_roll": 0.0,
        "right_knee_pitch": 55.0,
        "right_ankle_pitch": -20.0,
        "right_ankle_roll": 0.0,
        "left_hip_pitch": -35.0,
        "left_hip_roll": 0.0,
        "left_knee_pitch": 55.0,
        "left_ankle_pitch": -20.0,
        "left_ankle_roll": 0.0,
    },
}


def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _sample_std(vals: Sequence[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / (n - 1)
    return math.sqrt(max(0.0, var))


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


def _axis_stats(samples: Sequence[tuple[float, float, float]]) -> AxisStats:
    xs = [v[0] for v in samples]
    ys = [v[1] for v in samples]
    zs = [v[2] for v in samples]
    sx = _sample_std(xs)
    sy = _sample_std(ys)
    sz = _sample_std(zs)
    return AxisStats(
        mean=(_mean(xs), _mean(ys), _mean(zs)),
        std=(sx, sy, sz),
        max_axis_std=max(sx, sy, sz),
        rms_axis_std=math.sqrt((sx * sx + sy * sy + sz * sz) / 3.0),
    )


@dataclass(frozen=True)
class BenchCheckConfig:
    """Configuration for ``argo-setup robot bench-check``."""

    duration_s: float = 5.0
    sample_hz: float = 30.0
    pose: Literal["none", "home", "crouch", "current"] = "none"
    joint_overrides_rad: dict[str, float] = field(default_factory=dict)
    move_time_ms: int = 1200
    settle_s: float = 0.5
    baseline_duration_s: float = 1.5
    stiffness_joint: str | None = None
    load_kg: float | None = None
    lever_m: float | None = None
    two_stage_load: bool = True
    vel_ema_alpha: float = 0.35

    def __post_init__(self) -> None:
        if self.duration_s <= 0.0:
            raise ValueError(f"duration_s must be > 0, got {self.duration_s}")
        if self.sample_hz <= 0.0:
            raise ValueError(f"sample_hz must be > 0, got {self.sample_hz}")
        if self.pose not in ("none", "home", "crouch", "current"):
            raise ValueError(
                f"pose must be 'none', 'home', 'crouch', or 'current', got {self.pose!r}"
            )
        if self.move_time_ms < 0:
            raise ValueError(f"move_time_ms must be >= 0, got {self.move_time_ms}")
        if self.settle_s < 0.0:
            raise ValueError(f"settle_s must be >= 0, got {self.settle_s}")
        if self.baseline_duration_s <= 0.0:
            raise ValueError(f"baseline_duration_s must be > 0, got {self.baseline_duration_s}")
        if not (0.0 < self.vel_ema_alpha <= 1.0):
            raise ValueError(f"vel_ema_alpha must be in (0, 1], got {self.vel_ema_alpha}")
        unknown = [j for j in self.joint_overrides_rad if j not in USD_JOINT_ORDER]
        if unknown:
            raise ValueError(f"Unknown USD joint override(s): {unknown}")

        stiff_args = (self.stiffness_joint is not None, self.load_kg is not None, self.lever_m is not None)
        if any(stiff_args):
            if not all(stiff_args):
                raise ValueError(
                    "Stiffness estimation requires all three of --stiffness-joint, "
                    "--load-kg, and --lever-m."
                )
            assert self.stiffness_joint is not None
            assert self.load_kg is not None
            assert self.lever_m is not None
            if self.stiffness_joint not in USD_JOINT_ORDER:
                raise ValueError(
                    f"Unknown --stiffness-joint {self.stiffness_joint!r}. "
                    f"Valid joints: {', '.join(USD_JOINT_ORDER)}"
                )
            if self.load_kg <= 0.0:
                raise ValueError(f"load_kg must be > 0, got {self.load_kg}")
            if self.lever_m <= 0.0:
                raise ValueError(f"lever_m must be > 0, got {self.lever_m}")

    @property
    def requests_actuation(self) -> bool:
        return (
            self.pose != "none"
            or bool(self.joint_overrides_rad)
            or self.stiffness_joint is not None
        )


@dataclass(frozen=True)
class AxisStats:
    """Per-axis mean and sample standard deviation for a 3D signal."""

    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    max_axis_std: float
    rms_axis_std: float


@dataclass(frozen=True)
class ImuBenchSummary:
    """Resting/holding BNO085 noise statistics and IMU-to-servo timestamp alignment."""

    samples: int
    elapsed_s: float
    achieved_hz: float
    unique_imu_frames: int
    unique_frame_ratio: float
    unique_imu_hz: float
    gyro_rad_s: AxisStats
    projected_gravity: AxisStats
    lin_acc_m_s2: AxisStats
    rpy_deg_mean: tuple[float, float, float]
    rpy_deg_std: tuple[float, float, float]
    tilt_deg_mean: float
    tilt_deg_std: float
    imu_age_ms_mean: float
    imu_age_ms_p50: float
    imu_age_ms_p95: float
    imu_age_ms_max: float
    imu_to_servo_mid_skew_ms_mean: float
    imu_to_servo_mid_skew_ms_p50: float
    imu_to_servo_mid_skew_ms_p95: float
    imu_to_servo_mid_skew_ms_min: float
    imu_to_servo_mid_skew_ms_max: float
    mean_servo_read_ms: float


@dataclass(frozen=True)
class JointVelNoiseSummary:
    """Stationary finite-difference joint velocity noise (raw vs. EMA filtered)."""

    ema_alpha: float
    direct_raw_std_mean_rad_s: float
    direct_raw_std_max_rad_s: float
    ankle_raw_std_mean_rad_s: float
    ankle_raw_std_max_rad_s: float
    direct_ema_std_mean_rad_s: float
    direct_ema_std_max_rad_s: float
    ankle_ema_std_mean_rad_s: float
    ankle_ema_std_max_rad_s: float
    per_joint_raw_std_rad_s: dict[str, float]
    per_joint_ema_std_rad_s: dict[str, float]


@dataclass(frozen=True)
class ServoPowerSnapshot:
    """Bus-wide supply voltage (mV) and temperature (°C) telemetry snapshot."""

    label: str
    valid_servos: int
    vin_mv_min: int
    vin_mv_mean: float
    vin_mv_max: int
    temp_c_min: int
    temp_c_max: int
    per_servo_vin_mv: dict[str, int]
    per_servo_temp_c: dict[str, int]


@dataclass(frozen=True)
class JointHoldEntry:
    """Per-joint holding accuracy and sag statistics."""

    joint_name: str
    commanded_deg: float | None
    measured_mean_deg: float
    measured_std_deg: float
    sag_deg: float | None
    sag_rad: float | None
    unloaded_mean_deg: float | None = None
    net_deflection_deg: float | None = None
    net_deflection_rad: float | None = None


@dataclass(frozen=True)
class StiffnessEstimate:
    """Static holding stiffness estimate ``k_p = tau / |Δq|`` for one loaded joint."""

    joint_name: str
    load_kg: float
    lever_m: float
    applied_torque_nm: float
    commanded_deg: float
    unloaded_deg: float | None
    loaded_deg: float
    sag_from_cmd_deg: float
    sag_from_cmd_rad: float
    net_deflection_deg: float | None
    net_deflection_rad: float | None
    effective_deflection_rad: float
    kp_nm_per_rad: float
    is_lower_bound: bool
    method: Literal["differential_unloaded_vs_loaded", "direct_cmd_minus_meas"]


@dataclass(frozen=True)
class _TimedSample:
    obs: PhysicalObservation
    obs_done_ns: int
    servo_read_ms: float
    imu_ms: float
    fk_ms: float


@dataclass(frozen=True)
class BenchCheckReport:
    """Complete bench-check telemetry report (serializable to JSON)."""

    timestamp_utc: str
    mode: Literal["read_only", "dry_run", "active_hold"]
    pose: str
    executed: bool
    aborted: bool
    config: dict[str, Any]
    imu: ImuBenchSummary | None
    joint_vel_noise: JointVelNoiseSummary | None
    joints: list[JointHoldEntry]
    stiffness: StiffnessEstimate | None
    power_unloaded: ServoPowerSnapshot | None
    power_loaded: ServoPowerSnapshot | None
    voltage_droop_mv: float | None
    servo_read_drops: int
    imu_errors: int
    servo_errors: int
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out_path


def summarize_power_telemetry(
    label: str,
    samples: Sequence[ServoTelemetrySample],
) -> ServoPowerSnapshot:
    """Aggregate per-servo voltage and temperature readings."""
    valid = [s for s in samples if s.valid and s.vin_mv > 0]
    vins = [int(s.vin_mv) for s in valid]
    temps = [int(s.temp_c) for s in valid]
    return ServoPowerSnapshot(
        label=label,
        valid_servos=len(valid),
        vin_mv_min=min(vins) if vins else 0,
        vin_mv_mean=_mean([float(v) for v in vins]),
        vin_mv_max=max(vins) if vins else 0,
        temp_c_min=min(temps) if temps else 0,
        temp_c_max=max(temps) if temps else 0,
        per_servo_vin_mv={str(s.servo_id): int(s.vin_mv) for s in valid},
        per_servo_temp_c={str(s.servo_id): int(s.temp_c) for s in valid},
    )


def compute_stiffness_estimate(
    *,
    joint_name: str,
    load_kg: float,
    lever_m: float,
    commanded_deg: float,
    loaded_deg: float,
    unloaded_deg: float | None = None,
) -> StiffnessEstimate:
    """Compute static holding stiffness ``k_p = (m * g * L) / |Δq|`` in N·m/rad.

    When ``unloaded_deg`` is provided (two-stage measurement at the same commanded
    pose), uses ``Δq_net = unloaded_deg - loaded_deg`` to cancel out no-load servo
    deadband. If ``|Δq|`` is smaller than one servo encoder tick (``0.24°``),
    reports a quantization-limited lower bound.
    """
    if load_kg <= 0.0 or lever_m <= 0.0:
        raise ValueError("load_kg and lever_m must be > 0")
    tau_nm = float(load_kg) * _GRAVITY_M_S2 * float(lever_m)
    sag_cmd_deg = float(commanded_deg) - float(loaded_deg)
    sag_cmd_rad = math.radians(sag_cmd_deg)

    if unloaded_deg is not None:
        net_deg = float(unloaded_deg) - float(loaded_deg)
        net_rad = math.radians(net_deg)
        eff_rad = abs(net_rad)
        method: Literal["differential_unloaded_vs_loaded", "direct_cmd_minus_meas"] = (
            "differential_unloaded_vs_loaded"
        )
    else:
        net_deg = None
        net_rad = None
        eff_rad = abs(sag_cmd_rad)
        method = "direct_cmd_minus_meas"

    is_lower_bound = eff_rad < _QUANTIZATION_FLOOR_RAD
    denom = max(eff_rad, _QUANTIZATION_FLOOR_RAD)
    kp = tau_nm / denom
    return StiffnessEstimate(
        joint_name=joint_name,
        load_kg=float(load_kg),
        lever_m=float(lever_m),
        applied_torque_nm=tau_nm,
        commanded_deg=float(commanded_deg),
        unloaded_deg=float(unloaded_deg) if unloaded_deg is not None else None,
        loaded_deg=float(loaded_deg),
        sag_from_cmd_deg=sag_cmd_deg,
        sag_from_cmd_rad=sag_cmd_rad,
        net_deflection_deg=net_deg,
        net_deflection_rad=net_rad,
        effective_deflection_rad=eff_rad,
        kp_nm_per_rad=kp,
        is_lower_bound=is_lower_bound,
        method=method,
    )


def _summarize_samples(
    timed_samples: Sequence[_TimedSample],
    *,
    elapsed_s: float,
    joint_names: tuple[str, ...],
    vel_ema_alpha: float,
    commanded_rad: dict[str, float] | None = None,
    unloaded_mean_deg_by_joint: dict[str, float] | None = None,
) -> tuple[ImuBenchSummary, JointVelNoiseSummary, list[JointHoldEntry]]:
    n = len(timed_samples)
    if n == 0:
        raise ValueError("Cannot summarize empty bench-check sample buffer.")

    gyros: list[tuple[float, float, float]] = []
    gravs: list[tuple[float, float, float]] = []
    accs: list[tuple[float, float, float]] = []
    rpys: list[tuple[float, float, float]] = []
    tilts: list[float] = []
    imu_ages_ms: list[float] = []
    imu_skews_ms: list[float] = []
    servo_reads_ms: list[float] = []
    imu_ts_list: list[int] = []

    joint_pos_deg_series: dict[str, list[float]] = {name: [] for name in joint_names}
    joint_pos_rad_series: dict[str, list[float]] = {name: [] for name in joint_names}
    sample_times_s: list[float] = []
    t0_ns = timed_samples[0].obs_done_ns

    for s in timed_samples:
        obs = s.obs
        gyros.append(obs.base_ang_vel)
        gravs.append(obs.projected_gravity)
        accs.append(obs.base_lin_acc)
        rpys.append(quat_to_euler_deg(obs.base_quat_wxyz))
        tilts.append(obs.tilt_deg)
        servo_reads_ms.append(s.servo_read_ms)
        sample_times_s.append((s.obs_done_ns - t0_ns) * 1e-9)

        if obs.timestamp_ns > 0:
            imu_ts_list.append(obs.timestamp_ns)
            age_ms = (s.obs_done_ns - obs.timestamp_ns) * 1e-6
            servo_end_ns = s.obs_done_ns - int(round((s.fk_ms + s.imu_ms) * 1e6))
            servo_mid_ns = servo_end_ns - int(round(0.5 * s.servo_read_ms * 1e6))
            skew_ms = (servo_mid_ns - obs.timestamp_ns) * 1e-6
            imu_ages_ms.append(age_ms)
            imu_skews_ms.append(skew_ms)

        pos_map = obs.joint_pos_dict()
        for name in joint_names:
            rad = pos_map[name]
            joint_pos_rad_series[name].append(rad)
            joint_pos_deg_series[name].append(math.degrees(rad))

    unique_ts = sorted(set(imu_ts_list))
    unique_frames = len(unique_ts)
    if unique_frames >= 2 and (unique_ts[-1] - unique_ts[0]) > 0:
        unique_imu_hz = (unique_frames - 1) / ((unique_ts[-1] - unique_ts[0]) * 1e-9)
    else:
        unique_imu_hz = 0.0

    sorted_ages = sorted(imu_ages_ms)
    sorted_skews = sorted(imu_skews_ms)
    rpy_stats = _axis_stats(rpys)

    imu_summary = ImuBenchSummary(
        samples=n,
        elapsed_s=elapsed_s,
        achieved_hz=n / max(1e-9, elapsed_s),
        unique_imu_frames=unique_frames,
        unique_frame_ratio=unique_frames / float(n),
        unique_imu_hz=unique_imu_hz,
        gyro_rad_s=_axis_stats(gyros),
        projected_gravity=_axis_stats(gravs),
        lin_acc_m_s2=_axis_stats(accs),
        rpy_deg_mean=rpy_stats.mean,
        rpy_deg_std=rpy_stats.std,
        tilt_deg_mean=_mean(tilts),
        tilt_deg_std=_sample_std(tilts),
        imu_age_ms_mean=_mean(imu_ages_ms),
        imu_age_ms_p50=_percentile(sorted_ages, 50.0),
        imu_age_ms_p95=_percentile(sorted_ages, 95.0),
        imu_age_ms_max=sorted_ages[-1] if sorted_ages else 0.0,
        imu_to_servo_mid_skew_ms_mean=_mean(imu_skews_ms),
        imu_to_servo_mid_skew_ms_p50=_percentile(sorted_skews, 50.0),
        imu_to_servo_mid_skew_ms_p95=_percentile(sorted_skews, 95.0),
        imu_to_servo_mid_skew_ms_min=sorted_skews[0] if sorted_skews else 0.0,
        imu_to_servo_mid_skew_ms_max=sorted_skews[-1] if sorted_skews else 0.0,
        mean_servo_read_ms=_mean(servo_reads_ms),
    )

    # Stationary finite-difference joint velocity noise (raw dq/dt vs EMA)
    per_joint_raw_std: dict[str, float] = {}
    per_joint_ema_std: dict[str, float] = {}
    for name in joint_names:
        pos = joint_pos_rad_series[name]
        raw_v: list[float] = []
        ema_v: list[float] = []
        ema_state = 0.0
        for i in range(1, n):
            dt = sample_times_s[i] - sample_times_s[i - 1]
            if dt > 1e-6:
                rv = (pos[i] - pos[i - 1]) / dt
                ema_state = vel_ema_alpha * rv + (1.0 - vel_ema_alpha) * ema_state
                raw_v.append(rv)
                ema_v.append(ema_state)
        per_joint_raw_std[name] = _sample_std(raw_v)
        per_joint_ema_std[name] = _sample_std(ema_v)

    direct_raw = [per_joint_raw_std[j] for j in joint_names if j not in _ANKLE_JOINTS]
    ankle_raw = [per_joint_raw_std[j] for j in joint_names if j in _ANKLE_JOINTS]
    direct_ema = [per_joint_ema_std[j] for j in joint_names if j not in _ANKLE_JOINTS]
    ankle_ema = [per_joint_ema_std[j] for j in joint_names if j in _ANKLE_JOINTS]

    vel_summary = JointVelNoiseSummary(
        ema_alpha=vel_ema_alpha,
        direct_raw_std_mean_rad_s=_mean(direct_raw),
        direct_raw_std_max_rad_s=max(direct_raw) if direct_raw else 0.0,
        ankle_raw_std_mean_rad_s=_mean(ankle_raw),
        ankle_raw_std_max_rad_s=max(ankle_raw) if ankle_raw else 0.0,
        direct_ema_std_mean_rad_s=_mean(direct_ema),
        direct_ema_std_max_rad_s=max(direct_ema) if direct_ema else 0.0,
        ankle_ema_std_mean_rad_s=_mean(ankle_ema),
        ankle_ema_std_max_rad_s=max(ankle_ema) if ankle_ema else 0.0,
        per_joint_raw_std_rad_s=per_joint_raw_std,
        per_joint_ema_std_rad_s=per_joint_ema_std,
    )

    joint_entries: list[JointHoldEntry] = []
    for name in joint_names:
        vals_deg = joint_pos_deg_series[name]
        meas_mean = _mean(vals_deg)
        meas_std = _sample_std(vals_deg)
        cmd_deg = math.degrees(commanded_rad[name]) if commanded_rad is not None else None
        sag_deg = (cmd_deg - meas_mean) if cmd_deg is not None else None
        sag_rad = math.radians(sag_deg) if sag_deg is not None else None

        unloaded_deg = (
            unloaded_mean_deg_by_joint.get(name) if unloaded_mean_deg_by_joint is not None else None
        )
        net_deg = (unloaded_deg - meas_mean) if unloaded_deg is not None else None
        net_rad = math.radians(net_deg) if net_deg is not None else None

        joint_entries.append(
            JointHoldEntry(
                joint_name=name,
                commanded_deg=cmd_deg,
                measured_mean_deg=meas_mean,
                measured_std_deg=meas_std,
                sag_deg=sag_deg,
                sag_rad=sag_rad,
                unloaded_mean_deg=unloaded_deg,
                net_deflection_deg=net_deg,
                net_deflection_rad=net_rad,
            )
        )

    return imu_summary, vel_summary, joint_entries


def _collect_timed_samples(
    robot: ArgoRobotInterface,
    *,
    duration_s: float,
    sample_hz: float,
) -> tuple[list[_TimedSample], float]:
    period_s = 1.0 / sample_hz
    samples: list[_TimedSample] = []
    t_start = time.perf_counter()
    next_tick = t_start
    while True:
        obs = robot.read_observation(check_safety=False)
        done_ns = time.monotonic_ns()
        timing = robot.last_timing
        samples.append(
            _TimedSample(
                obs=obs,
                obs_done_ns=done_ns,
                servo_read_ms=timing.servo_read_ms if timing is not None else 0.0,
                imu_ms=timing.imu_ms if timing is not None else 0.0,
                fk_ms=timing.fk_ms if timing is not None else 0.0,
            )
        )
        now = time.perf_counter()
        if (now - t_start) >= duration_s and len(samples) >= 2:
            break
        next_tick += period_s
        sleep_s = next_tick - now
        if sleep_s > 0.0:
            time.sleep(sleep_s)
        else:
            next_tick = now
    elapsed_s = max(1e-9, time.perf_counter() - t_start)
    return samples, elapsed_s


def _build_target_pose_rad(
    robot: ArgoRobotInterface,
    cfg: BenchCheckConfig,
    cur_obs: PhysicalObservation,
) -> dict[str, float]:
    if cfg.pose in _POSE_PRESETS_DEG:
        target = {
            name: math.radians(_POSE_PRESETS_DEG[cfg.pose][name]) for name in robot.joint_names
        }
    else:
        target = cur_obs.joint_pos_dict()
    for name, val_rad in cfg.joint_overrides_rad.items():
        target[name] = float(val_rad)
    return target


def _print_report(report: BenchCheckReport, stream: TextIO) -> None:
    if report.imu is not None:
        imu = report.imu
        gx, gy, gz = imu.gyro_rad_s.std
        gmx, gmy, gmz = imu.gyro_rad_s.mean
        prx, pry, prz = imu.projected_gravity.mean
        psx, psy, psz = imu.projected_gravity.std
        print(
            f"\n--- BNO085 IMU Noise & Alignment ({imu.samples} samples @ {imu.achieved_hz:.1f} Hz "
            f"over {imu.elapsed_s:.2f}s) ---",
            file=stream,
        )
        print(
            f"  Gyro mean (rad/s)   : ({gmx:+.5f}, {gmy:+.5f}, {gmz:+.5f})",
            file=stream,
        )
        print(
            f"  Gyro std  (rad/s)   : ({gx:.5f}, {gy:.5f}, {gz:.5f})  "
            f"[max={imu.gyro_rad_s.max_axis_std:.5f}, rms={imu.gyro_rad_s.rms_axis_std:.5f}]",
            file=stream,
        )
        print(
            f"  Proj. g mean        : ({prx:+.5f}, {pry:+.5f}, {prz:+.5f})  "
            f"[tilt={imu.tilt_deg_mean:.2f}° ± {imu.tilt_deg_std:.3f}°]",
            file=stream,
        )
        print(
            f"  Proj. g std         : ({psx:.5f}, {psy:.5f}, {psz:.5f})  "
            f"[max={imu.projected_gravity.max_axis_std:.5f}]",
            file=stream,
        )
        print(
            f"  IMU frames          : {imu.unique_imu_frames}/{imu.samples} unique "
            f"({imu.unique_frame_ratio * 100.0:.1f}%, {imu.unique_imu_hz:.1f} Hz)",
            file=stream,
        )
        print(
            f"  IMU age at obs end  : mean={imu.imu_age_ms_mean:.2f} ms, "
            f"p50={imu.imu_age_ms_p50:.2f} ms, p95={imu.imu_age_ms_p95:.2f} ms, "
            f"max={imu.imu_age_ms_max:.2f} ms",
            file=stream,
        )
        print(
            f"  IMU-to-servo skew   : mean={imu.imu_to_servo_mid_skew_ms_mean:+.2f} ms, "
            f"p50={imu.imu_to_servo_mid_skew_ms_p50:+.2f} ms, "
            f"p95={imu.imu_to_servo_mid_skew_ms_p95:+.2f} ms "
            f"(range [{imu.imu_to_servo_mid_skew_ms_min:+.2f}, {imu.imu_to_servo_mid_skew_ms_max:+.2f}] ms; "
            f"servo poll={imu.mean_servo_read_ms:.2f} ms)",
            file=stream,
        )

    if report.joint_vel_noise is not None:
        vn = report.joint_vel_noise
        print("\n--- Stationary Joint Velocity Noise (dq/dt) ---", file=stream)
        print(
            f"  Direct-drive (6)    : raw std mean={vn.direct_raw_std_mean_rad_s:.4f} "
            f"(max={vn.direct_raw_std_max_rad_s:.4f}) rad/s | "
            f"EMA({vn.ema_alpha:.2f}) mean={vn.direct_ema_std_mean_rad_s:.4f} rad/s",
            file=stream,
        )
        print(
            f"  Parallel ankles (4) : raw std mean={vn.ankle_raw_std_mean_rad_s:.4f} "
            f"(max={vn.ankle_raw_std_max_rad_s:.4f}) rad/s | "
            f"EMA({vn.ema_alpha:.2f}) mean={vn.ankle_ema_std_mean_rad_s:.4f} rad/s",
            file=stream,
        )

    if report.power_unloaded is not None or report.power_loaded is not None:
        print("\n--- Servo Supply Voltage & Temperature ---", file=stream)
        if report.power_unloaded is not None:
            p = report.power_unloaded
            print(
                f"  {p.label:<10s}: Vin min={p.vin_mv_min} mV, mean={p.vin_mv_mean:.0f} mV, "
                f"max={p.vin_mv_max} mV | Temp={p.temp_c_min}..{p.temp_c_max} °C "
                f"({p.valid_servos} servos)",
                file=stream,
            )
        if report.power_loaded is not None:
            p = report.power_loaded
            print(
                f"  {p.label:<10s}: Vin min={p.vin_mv_min} mV, mean={p.vin_mv_mean:.0f} mV, "
                f"max={p.vin_mv_max} mV | Temp={p.temp_c_min}..{p.temp_c_max} °C "
                f"({p.valid_servos} servos)",
                file=stream,
            )
        if report.voltage_droop_mv is not None:
            print(f"  Voltage droop (ΔV)  : {report.voltage_droop_mv:+.0f} mV", file=stream)

    if report.joints:
        has_cmd = any(j.commanded_deg is not None for j in report.joints)
        has_net = any(j.net_deflection_deg is not None for j in report.joints)
        if has_cmd:
            print("\n--- Joint Holding Pose & Tracking Sag (Δq = q_cmd - q_meas) ---", file=stream)
            if has_net:
                print(
                    f"  {'USD Joint':<20s} {'Cmd(deg)':>9s} {'Meas(deg)':>10s} {'Std(deg)':>8s} "
                    f"{'Sag(deg)':>9s} {'Sag(rad)':>9s} {'NetΔq(deg)':>10s}",
                    file=stream,
                )
                print("  " + "-" * 79, file=stream)
                for j in report.joints:
                    assert j.commanded_deg is not None and j.sag_deg is not None and j.sag_rad is not None
                    net_str = f"{j.net_deflection_deg:+9.2f}°" if j.net_deflection_deg is not None else "       n/a"
                    print(
                        f"  {j.joint_name:<20s} {j.commanded_deg:+8.2f}° {j.measured_mean_deg:+9.2f}° "
                        f"{j.measured_std_deg:7.3f}° {j.sag_deg:+8.2f}° {j.sag_rad:+9.4f} {net_str}",
                        file=stream,
                    )
            else:
                print(
                    f"  {'USD Joint':<20s} {'Cmd(deg)':>9s} {'Meas(deg)':>10s} {'Std(deg)':>8s} "
                    f"{'Sag(deg)':>9s} {'Sag(rad)':>9s}",
                    file=stream,
                )
                print("  " + "-" * 68, file=stream)
                for j in report.joints:
                    assert j.commanded_deg is not None and j.sag_deg is not None and j.sag_rad is not None
                    print(
                        f"  {j.joint_name:<20s} {j.commanded_deg:+8.2f}° {j.measured_mean_deg:+9.2f}° "
                        f"{j.measured_std_deg:7.3f}° {j.sag_deg:+8.2f}° {j.sag_rad:+9.4f}",
                        file=stream,
                    )
        else:
            print("\n--- Resting USD Joint Positions (read-only) ---", file=stream)
            print(f"  {'USD Joint':<20s} {'Mean(deg)':>10s} {'Std(deg)':>9s}", file=stream)
            print("  " + "-" * 42, file=stream)
            for j in report.joints:
                print(
                    f"  {j.joint_name:<20s} {j.measured_mean_deg:+9.2f}° {j.measured_std_deg:8.3f}°",
                    file=stream,
                )

    if report.stiffness is not None:
        st = report.stiffness
        bound = ">= " if st.is_lower_bound else ""
        print("\n--- Holding Stiffness Estimate (k_p = tau / |Δq|) ---", file=stream)
        print(
            f"  Joint               : {st.joint_name} "
            f"(m={st.load_kg:.3f} kg, L={st.lever_m:.3f} m -> tau={st.applied_torque_nm:.3f} N·m)",
            file=stream,
        )
        print(
            f"  Method              : {st.method} "
            f"(|Δq|={math.degrees(st.effective_deflection_rad):.2f}° / {st.effective_deflection_rad:.4f} rad)",
            file=stream,
        )
        print(
            f"  Estimated k_p       : {bound}{st.kp_nm_per_rad:.1f} N·m/rad",
            file=stream,
        )
        if st.is_lower_bound:
            print(
                "  Note                : Deflection < 1 servo encoder tick (0.24°); "
                "increase load or lever arm for an exact finite k_p.",
                file=stream,
            )

    print(
        f"\nBus health: imu_errors={report.imu_errors}, servo_errors={report.servo_errors}, "
        f"servo_read_drops={report.servo_read_drops}",
        file=stream,
    )
    for note in report.notes:
        print(f"  Note: {note}", file=stream)


def run_bench_check(
    robot: ArgoRobotInterface,
    cfg: BenchCheckConfig | None = None,
    *,
    execute: bool = False,
    yes: bool = False,
    save_report: str | Path | None = None,
    out: TextIO | None = None,
    input_fn: Callable[[str], str] = input,
) -> BenchCheckReport:
    """Run resting IMU/skew check or loaded holding sag/stiffness/voltage bench check."""
    stream = out if out is not None else sys.stdout
    bcfg = cfg or BenchCheckConfig()
    ts_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cfg_dict = asdict(bcfg)
    notes: list[str] = []

    # Case 1: Actuation was requested (--pose / --set / --stiffness-joint) without --execute -> dry-run preview
    if bcfg.requests_actuation and not execute:
        cur_obs = robot.read_observation(check_safety=False)
        target_map = _build_target_pose_rad(robot, bcfg, cur_obs)
        servo_deg, applied_rad, clamped = robot.usd_rad_to_servo_deg(target_map)
        cur_map = cur_obs.joint_pos_dict()

        print("=== Argo Bench Check (DRY RUN — no motion) ===", file=stream)
        print(
            f"Target pose: {bcfg.pose} | Duration: {bcfg.duration_s:.1f} s @ {bcfg.sample_hz:.1f} Hz",
            file=stream,
        )
        print(f"{'USD Joint':<20s} {'Cur(deg)':>9s} {'Tgt(deg)':>9s}  Note", file=stream)
        print("-" * 48, file=stream)
        for name in robot.joint_names:
            note = "clamped" if name in clamped else ""
            print(
                f"{name:<20s} {math.degrees(cur_map[name]):+8.2f}° "
                f"{math.degrees(applied_rad[name]):+8.2f}°  {note}",
                file=stream,
            )
        print("\nMapped Hiwonder servo targets:", file=stream)
        for j, sdeg in zip(robot.servos.config.joints, servo_deg, strict=True):
            print(f"  ID {j.servo_id:2d} ({j.name:<18s}): {sdeg:6.2f}°", file=stream)
        print(
            "\nDry run only — support the robot and pass --execute to enable torque and "
            "measure loaded sag, stiffness, and voltage droop.",
            file=stream,
        )
        return BenchCheckReport(
            timestamp_utc=ts_utc,
            mode="dry_run",
            pose=bcfg.pose,
            executed=False,
            aborted=False,
            config=cfg_dict,
            imu=None,
            joint_vel_noise=None,
            joints=[],
            stiffness=None,
            power_unloaded=None,
            power_loaded=None,
            voltage_droop_mv=None,
            servo_read_drops=robot.servo_read_drops,
            imu_errors=0,
            servo_errors=0,
            notes=["Dry run only; pass --execute to actuate."],
        )

    imu_h0 = robot.imu.health()
    srv_s0 = robot.servos.stats()
    drops0 = robot.servo_read_drops

    # Case 2: Pure read-only resting check (no pose/set/stiffness requested and not executing)
    if not execute:
        print(
            f"=== Argo Bench Check (READ-ONLY: {bcfg.duration_s:.1f}s @ {bcfg.sample_hz:.1f} Hz) ===",
            file=stream,
        )
        power_unloaded = summarize_power_telemetry("read_only", robot.servos.read_telemetry())
        aborted = False
        timed_samples: list[_TimedSample] = []
        elapsed_s = 0.0
        try:
            timed_samples, elapsed_s = _collect_timed_samples(
                robot,
                duration_s=bcfg.duration_s,
                sample_hz=bcfg.sample_hz,
            )
        except KeyboardInterrupt:
            aborted = True
            notes.append("Interrupted by user (Ctrl+C).")

        imu_summary: ImuBenchSummary | None = None
        vel_summary: JointVelNoiseSummary | None = None
        joint_entries: list[JointHoldEntry] = []
        if timed_samples:
            imu_summary, vel_summary, joint_entries = _summarize_samples(
                timed_samples,
                elapsed_s=elapsed_s,
                joint_names=robot.joint_names,
                vel_ema_alpha=bcfg.vel_ema_alpha,
            )

        imu_h1 = robot.imu.health()
        srv_s1 = robot.servos.stats()
        imu_err = (
            (imu_h1.read_errors - imu_h0.read_errors)
            + (imu_h1.write_errors - imu_h0.write_errors)
            + (imu_h1.malformed_headers - imu_h0.malformed_headers)
            + (imu_h1.hub_resets - imu_h0.hub_resets)
        )
        srv_err = (
            (srv_s1.timeouts - srv_s0.timeouts)
            + (srv_s1.checksum_errors - srv_s0.checksum_errors)
            + (srv_s1.io_errors - srv_s0.io_errors)
        )

        report = BenchCheckReport(
            timestamp_utc=ts_utc,
            mode="read_only",
            pose="none",
            executed=False,
            aborted=aborted,
            config=cfg_dict,
            imu=imu_summary,
            joint_vel_noise=vel_summary,
            joints=joint_entries,
            stiffness=None,
            power_unloaded=power_unloaded,
            power_loaded=None,
            voltage_droop_mv=None,
            servo_read_drops=robot.servo_read_drops - drops0,
            imu_errors=imu_err,
            servo_errors=srv_err,
            notes=notes,
        )
        _print_report(report, stream)
        if save_report is not None and not aborted:
            saved = report.save_json(save_report)
            print(f"\nSaved bench-check report -> {saved}", file=stream)
        return report

    # Case 3: Active loaded hold check (--execute)
    eff_pose_label = bcfg.pose if bcfg.pose != "none" else "current"
    print(
        f"=== Argo Bench Check (ACTIVE HOLD: pose={eff_pose_label}, "
        f"{bcfg.duration_s:.1f}s @ {bcfg.sample_hz:.1f} Hz) ===",
        file=stream,
    )
    if robot.safety.disable_torque_on_exit:
        print(
            "Safety: torque will turn OFF on exit (support the robot or pass --keep-torque).",
            file=stream,
        )

    power_unloaded = summarize_power_telemetry("unloaded", robot.servos.read_telemetry())
    cur_obs = robot.read_observation(check_safety=False)
    target_map = _build_target_pose_rad(robot, bcfg, cur_obs)

    aborted = False
    timed_samples = []
    elapsed_s = 0.0
    unloaded_mean_deg: dict[str, float] | None = None
    applied_cmd_rad: dict[str, float] | None = None
    power_loaded: ServoPowerSnapshot | None = None

    try:
        cmd_summary = robot.move_to_usd_pose(
            target_map,
            time_ms=bcfg.move_time_ms,
            enable_torque=True,
            wait=True,
        )
        applied_cmd_rad = dict(zip(robot.joint_names, cmd_summary.applied_rad, strict=True))
        if cmd_summary.clamped_joints:
            notes.append(
                f"Clamped target joint(s) to USD/HW limits: {', '.join(cmd_summary.clamped_joints)}"
            )
        if bcfg.settle_s > 0.0:
            time.sleep(bcfg.settle_s)

        # Optional two-stage unloaded baseline before hanging/applying calibrated test weight
        if bcfg.stiffness_joint is not None and bcfg.two_stage_load:
            print(
                f"Measuring unloaded holding baseline ({bcfg.baseline_duration_s:.1f}s)...",
                file=stream,
            )
            base_samples, _ = _collect_timed_samples(
                robot,
                duration_s=bcfg.baseline_duration_s,
                sample_hz=bcfg.sample_hz,
            )
            unloaded_mean_deg = {
                name: _mean([math.degrees(s.obs.joint_pos_dict()[name]) for s in base_samples])
                for name in robot.joint_names
            }
            if not yes:
                assert bcfg.load_kg is not None and bcfg.lever_m is not None
                input_fn(
                    f"Apply {bcfg.load_kg:.3f} kg at {bcfg.lever_m:.3f} m on "
                    f"{bcfg.stiffness_joint}, then press Enter to measure loaded sag: "
                )
                if bcfg.settle_s > 0.0:
                    time.sleep(bcfg.settle_s)

        print(
            f"Sampling holding pose for {bcfg.duration_s:.1f}s @ {bcfg.sample_hz:.1f} Hz...",
            file=stream,
        )
        timed_samples, elapsed_s = _collect_timed_samples(
            robot,
            duration_s=bcfg.duration_s,
            sample_hz=bcfg.sample_hz,
        )
        # Poll loaded bus voltage & temperature while torque is STILL holding load
        power_loaded = summarize_power_telemetry("loaded", robot.servos.read_telemetry())
    except KeyboardInterrupt:
        aborted = True
        notes.append("Interrupted by user (Ctrl+C); disabling torque.")
        robot.emergency_stop()

    imu_summary = None
    vel_summary = None
    joint_entries = []
    stiffness_est: StiffnessEstimate | None = None
    if timed_samples:
        imu_summary, vel_summary, joint_entries = _summarize_samples(
            timed_samples,
            elapsed_s=elapsed_s,
            joint_names=robot.joint_names,
            vel_ema_alpha=bcfg.vel_ema_alpha,
            commanded_rad=applied_cmd_rad,
            unloaded_mean_deg_by_joint=unloaded_mean_deg,
        )
        if bcfg.stiffness_joint is not None:
            assert bcfg.load_kg is not None and bcfg.lever_m is not None
            entry = next(j for j in joint_entries if j.joint_name == bcfg.stiffness_joint)
            assert entry.commanded_deg is not None
            stiffness_est = compute_stiffness_estimate(
                joint_name=bcfg.stiffness_joint,
                load_kg=bcfg.load_kg,
                lever_m=bcfg.lever_m,
                commanded_deg=entry.commanded_deg,
                loaded_deg=entry.measured_mean_deg,
                unloaded_deg=entry.unloaded_mean_deg,
            )

    droop_mv = (
        (power_unloaded.vin_mv_mean - power_loaded.vin_mv_mean)
        if (power_unloaded.valid_servos > 0 and power_loaded is not None and power_loaded.valid_servos > 0)
        else None
    )

    imu_h1 = robot.imu.health()
    srv_s1 = robot.servos.stats()
    imu_err = (
        (imu_h1.read_errors - imu_h0.read_errors)
        + (imu_h1.write_errors - imu_h0.write_errors)
        + (imu_h1.malformed_headers - imu_h0.malformed_headers)
        + (imu_h1.hub_resets - imu_h0.hub_resets)
    )
    srv_err = (
        (srv_s1.timeouts - srv_s0.timeouts)
        + (srv_s1.checksum_errors - srv_s0.checksum_errors)
        + (srv_s1.io_errors - srv_s0.io_errors)
    )

    report = BenchCheckReport(
        timestamp_utc=ts_utc,
        mode="active_hold",
        pose=eff_pose_label,
        executed=True,
        aborted=aborted,
        config=cfg_dict,
        imu=imu_summary,
        joint_vel_noise=vel_summary,
        joints=joint_entries,
        stiffness=stiffness_est,
        power_unloaded=power_unloaded,
        power_loaded=power_loaded,
        voltage_droop_mv=droop_mv,
        servo_read_drops=robot.servo_read_drops - drops0,
        imu_errors=imu_err,
        servo_errors=srv_err,
        notes=notes,
    )
    _print_report(report, stream)
    if save_report is not None and not aborted:
        saved = report.save_json(save_report)
        print(f"\nSaved bench-check report -> {saved}", file=stream)
    return report
