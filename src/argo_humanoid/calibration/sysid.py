"""Actuator System Identification (SysID) for Argo's Hiwonder servos & parallel ankles.

Measures real-hardware dynamics directly in Argo's 10-DOF USD/RL joint space via
``ArgoRobotInterface`` so sim-to-real parameters for Isaac Lab
(``DelayedPDActuatorCfg`` / ``DCMotorCfg`` / ``ImplicitActuatorCfg``) are grounded in
physical data:

1. **Closed-loop Read + IK + Write Timing Probe:**
   Measures achievable closed-loop frequency (Hz), per-stage latency breakdown
   (``read_ms``, ``ik_ms``, ``write_ms``), and bus error counts while commanding
   the full 10-servo bus without moving the robot.
2. **Bidirectional Step Response (max-speed ``time_ms=0`` or custom ``command_time_ms``):**
   Computes dead time, 10–90% rise time, effective 63.2% first-order time constant
   ``tau``, 5% settling time, peak & slew angular velocities (``rad/s``), overshoot,
   and steady-state tracking error / deadband.
3. **Multi-Frequency Sine Tracking (closed-loop at ``control_hz``):**
   Uses exact 3x3 least-squares harmonic regression on jittered host timestamps to
   measure amplitude gain ratio (linear & dB), phase lag (deg & equivalent ms delay),
   and RMS tracking error at each frequency (default ``0.5, 1.0, 2.0, 3.0 Hz``).
4. **Isaac Lab Parameter Summary:**
   Aggregates direct-drive joints and coupled parallel ankles separately (accounting
   for the ~1.41x / ~1.26x parallel linkage Jacobian) and recommends ``control_hz``,
   ``min_delay``/``max_delay`` steps, ``velocity_limit_sim``, ``tau_eff``, and
   steady-state deadband.

Safety guarantees:
- **Dry-run by default** (prints plan & verified limits without actuating).
- Automatically computes safe bidirectional ``(center, amplitude)`` inside live
  ``USD ∩ HW`` limits (e.g., shifts ``knee_pitch`` away from its ``0°`` hard stop).
- Smoothly returns to home and disables torque on normal exit or ``Ctrl+C``.
"""

from __future__ import annotations

import contextlib
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, TextIO

from ..rl.interface import ArgoRobotInterface
from ..rl.state import USD_JOINT_ORDER

_ANKLE_JOINTS = frozenset(
    ("right_ankle_pitch", "right_ankle_roll", "left_ankle_pitch", "left_ankle_roll")
)

_BASE_POSES_DEG: dict[str, dict[str, float]] = {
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


@dataclass(frozen=True)
class SysIdConfig:
    """Configuration for an actuator system-identification run."""

    joints: tuple[str, ...] = USD_JOINT_ORDER
    base_pose: Literal["home", "crouch"] = "home"
    step_deg: float = 15.0
    ankle_step_deg: float = 10.0
    sine_deg: float = 12.0
    ankle_sine_deg: float = 8.0
    sine_freqs_hz: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0)
    control_hz: float = 30.0
    command_time_ms: int = 0
    step_hold_s: float = 0.7
    sine_cycles: float = 3.0
    min_sine_duration_s: float = 1.5
    bus_probe_duration_s: float = 1.0
    margin_deg: float = 3.0
    settle_time_ms: int = 600
    include_traces: bool = True

    def __post_init__(self) -> None:
        if not self.joints:
            raise ValueError("SysIdConfig.joints cannot be empty")
        unknown = [j for j in self.joints if j not in USD_JOINT_ORDER]
        if unknown:
            raise ValueError(f"Unknown USD joint(s) in SysIdConfig: {unknown}")
        if self.base_pose not in _BASE_POSES_DEG:
            raise ValueError(f"base_pose must be 'home' or 'crouch', got {self.base_pose!r}")
        if self.step_deg < 0.0 or self.ankle_step_deg < 0.0:
            raise ValueError("Step amplitudes must be >= 0")
        if self.sine_deg < 0.0 or self.ankle_sine_deg < 0.0:
            raise ValueError("Sine amplitudes must be >= 0")
        if self.control_hz <= 0.0:
            raise ValueError(f"control_hz must be > 0, got {self.control_hz}")
        if self.command_time_ms < 0:
            raise ValueError(f"command_time_ms must be >= 0, got {self.command_time_ms}")
        if self.step_hold_s <= 0.0:
            raise ValueError(f"step_hold_s must be > 0, got {self.step_hold_s}")
        if any(f <= 0.0 for f in self.sine_freqs_hz):
            raise ValueError(f"All sine_freqs_hz must be > 0, got {self.sine_freqs_hz}")


@dataclass(frozen=True)
class JointTestPlan:
    """Verified safe operating window for a single USD joint during SysID."""

    joint_name: str
    is_ankle: bool
    base_deg: float
    center_deg: float
    min_safe_deg: float
    max_safe_deg: float
    step_amp_deg: float
    sine_amp_deg: float
    est_duration_s: float


@dataclass(frozen=True)
class ClosedLoopTimingSummary:
    """Real closed-loop (read + IK + write) bus timing statistics."""

    samples: int
    elapsed_s: float
    achieved_hz: float
    mean_total_ms: float
    p50_total_ms: float
    p95_total_ms: float
    max_total_ms: float
    mean_read_ms: float
    mean_ik_ms: float
    mean_write_ms: float
    servo_timeouts: int
    servo_checksum_errors: int
    servo_io_errors: int
    imu_errors: int


@dataclass(frozen=True)
class StepMetrics:
    """Dynamic response metrics extracted from one step transition."""

    direction: Literal["pos", "neg"]
    start_deg: float
    target_deg: float
    step_size_deg: float
    samples: int
    dead_time_ms: float | None
    rise_time_10_90_ms: float | None
    tau_63_ms: float | None
    total_63_ms: float | None
    settling_time_5pct_ms: float | None
    peak_vel_rad_s: float
    slew_vel_rad_s: float | None
    overshoot_pct: float
    steady_state_deg: float
    steady_state_err_deg: float
    trace: list[list[float]] | None = None  # [[t_s, target_rad, measured_rad], ...]


@dataclass(frozen=True)
class SineFreqMetrics:
    """Frequency-response metrics extracted from closed-loop sine tracking."""

    freq_hz: float
    amplitude_deg: float
    samples: int
    achieved_hz: float
    gain: float
    gain_db: float
    phase_lag_deg: float
    equiv_delay_ms: float
    rms_err_deg: float
    rms_err_rad: float
    mean_write_ms: float
    trace: list[list[float]] | None = None  # [[t_s, target_rad, measured_rad], ...]


@dataclass(frozen=True)
class JointSysIdResult:
    """Complete SysID results for a single USD joint."""

    plan: JointTestPlan
    steps: list[StepMetrics]
    sines: list[SineFreqMetrics]
    mean_dead_time_ms: float | None
    mean_rise_time_ms: float | None
    mean_tau_ms: float | None
    mean_slew_vel_rad_s: float | None
    mean_peak_vel_rad_s: float | None
    mean_overshoot_pct: float | None
    mean_abs_ss_err_deg: float | None
    bandwidth_3db_hz: float | None


@dataclass(frozen=True)
class ActuatorGroupRecommendation:
    """Aggregated Isaac Lab actuator guidance for direct-drive or coupled-ankle joints."""

    joints: list[str]
    mean_dead_time_ms: float | None
    mean_tau_ms: float | None
    mean_slew_vel_rad_s: float | None
    min_slew_vel_rad_s: float | None
    mean_peak_vel_rad_s: float | None
    mean_abs_ss_err_deg: float | None
    mean_bandwidth_3db_hz: float | None
    suggested_velocity_limit_rad_s: float | None
    suggested_effective_tau_s: float | None
    suggested_deadband_rad: float | None
    suggested_min_delay_steps: int
    suggested_max_delay_steps: int


@dataclass(frozen=True)
class IsaacLabActuatorSummary:
    """Top-level sim-to-real parameter recommendations for Isaac Lab."""

    recommended_control_hz: int
    control_dt_s: float
    direct_drive: ActuatorGroupRecommendation | None
    ankles: ActuatorGroupRecommendation | None


@dataclass(frozen=True)
class SysIdReport:
    """Full actuator system-identification report."""

    timestamp_utc: str
    executed: bool
    aborted: bool
    config: SysIdConfig
    plans: list[JointTestPlan]
    closed_loop_timing: ClosedLoopTimingSummary | None = None
    joint_results: list[JointSysIdResult] = field(default_factory=list)
    isaac_lab_summary: IsaacLabActuatorSummary | None = None
    report_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _mean_or_none(vals: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(v)]
    if not clean:
        return None
    return sum(clean) / len(clean)


def _first_crossing_time(
    times_s: Sequence[float],
    progress: Sequence[float],
    threshold: float,
) -> float | None:
    """Return linearly interpolated time when ``progress`` first reaches ``threshold``."""
    for i, val in enumerate(progress):
        if val >= threshold:
            if i == 0:
                return float(times_s[0])
            prev_v = progress[i - 1]
            prev_t = times_s[i - 1]
            dv = val - prev_v
            if abs(dv) < 1e-12:
                return float(times_s[i])
            frac = max(0.0, min(1.0, (threshold - prev_v) / dv))
            return float(prev_t + frac * (times_s[i] - prev_t))
    return None


def _solve_3x3(a: list[list[float]], b: list[float]) -> tuple[float, float, float] | None:
    """Solve a 3x3 linear system via Gaussian elimination with partial pivoting."""
    m = [row[:] + [rhs] for row, rhs in zip(a, b, strict=True)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return None
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
        piv_val = m[col][col]
        for r in range(col + 1, 3):
            factor = m[r][col] / piv_val
            for c in range(col, 4):
                m[r][c] -= factor * m[col][c]
    x = [0.0, 0.0, 0.0]
    for r in range(2, -1, -1):
        rhs = m[r][3] - sum(m[r][c] * x[c] for c in range(r + 1, 3))
        x[r] = rhs / m[r][r]
    return (x[0], x[1], x[2])


def _fit_harmonic(
    times_s: Sequence[float],
    values: Sequence[float],
    omega_rad_s: float,
) -> tuple[float, float, float] | None:
    """Fit ``y(t) ≈ c + a*cos(w*t) + b*sin(w*t)`` by exact ordinary least squares."""
    n = len(times_s)
    if n < 4:
        return None
    s_1 = float(n)
    s_c = s_s = s_cc = s_cs = s_ss = 0.0
    s_y = s_yc = s_ys = 0.0
    for t, y in zip(times_s, values, strict=True):
        ang = omega_rad_s * t
        c = math.cos(ang)
        s = math.sin(ang)
        s_c += c
        s_s += s
        s_cc += c * c
        s_cs += c * s
        s_ss += s * s
        s_y += y
        s_yc += y * c
        s_ys += y * s
    gram = [
        [s_1, s_c, s_s],
        [s_c, s_cc, s_cs],
        [s_s, s_cs, s_ss],
    ]
    return _solve_3x3(gram, [s_y, s_yc, s_ys])


def analyze_step_response(
    times_s: Sequence[float],
    measured_rad: Sequence[float],
    start_rad: float,
    target_rad: float,
    *,
    include_trace: bool = False,
) -> StepMetrics:
    """Extract dead time, rise time, tau, velocity, overshoot, and SS error from a step."""
    if len(times_s) != len(measured_rad) or len(times_s) < 2:
        raise ValueError("Step response requires at least 2 aligned (time, measured) samples.")

    delta = float(target_rad - start_rad)
    direction: Literal["pos", "neg"] = "pos" if delta >= 0.0 else "neg"
    abs_delta = abs(delta)
    if abs_delta < 1e-6:
        raise ValueError("Step target must differ from start_rad.")

    progress = [(float(y) - start_rad) / delta for y in measured_rad]
    n = len(measured_rad)
    tail_start = max(0, int(math.floor(0.75 * n)))
    ss_rad = sum(measured_rad[tail_start:]) / max(1, n - tail_start)
    ss_progress = (ss_rad - start_rad) / delta

    # Require crossing at least max(5% of step, 0.5 deg) so encoder noise doesn't fake t_dead
    dead_thresh = max(0.05, math.radians(0.5) / abs_delta)
    t_dead_s = _first_crossing_time(times_s, progress, min(dead_thresh, 0.5))
    t_10_s = _first_crossing_time(times_s, progress, 0.10)
    t_63_s = _first_crossing_time(times_s, progress, 0.632)
    t_90_s = _first_crossing_time(times_s, progress, 0.90)

    dead_time_ms = t_dead_s * 1000.0 if t_dead_s is not None else None
    rise_time_ms = (
        max(0.0, (t_90_s - t_10_s) * 1000.0)
        if (t_10_s is not None and t_90_s is not None)
        else None
    )
    total_63_ms = t_63_s * 1000.0 if t_63_s is not None else None
    tau_63_ms = (
        max(0.0, (t_63_s - t_dead_s) * 1000.0)
        if (t_63_s is not None and t_dead_s is not None)
        else total_63_ms
    )

    slew_vel_rad_s: float | None = None
    if rise_time_ms is not None and rise_time_ms > 1e-3:
        slew_vel_rad_s = (0.8 * abs_delta) / (rise_time_ms / 1000.0)

    # Settling time: last sample outside ±5% of steady-state progress
    settling_time_ms: float | None = None
    if ss_progress > 0.25:
        last_out = -1
        for i, p in enumerate(progress):
            if abs(p - ss_progress) > 0.05:
                last_out = i
        if last_out < n - 1:
            settling_time_ms = float(times_s[max(0, last_out)]) * 1000.0

    # Peak velocity via 2-step central difference (reduces 0.24° encoder quantization spikes)
    peak_vel = 0.0
    span = 2 if n >= 4 else 1
    for i in range(n - span):
        dt = float(times_s[i + span] - times_s[i])
        if dt > 1e-6:
            v = abs(float(measured_rad[i + span] - measured_rad[i])) / dt
            if v > peak_vel:
                peak_vel = v

    max_p = max(progress)
    overshoot_pct = max(0.0, (max_p - max(ss_progress, 1.0)) * 100.0) if ss_progress > 0.25 else 0.0

    trace = (
        [[round(float(t), 5), round(float(target_rad), 5), round(float(y), 5)] for t, y in zip(times_s, measured_rad, strict=True)]
        if include_trace
        else None
    )

    return StepMetrics(
        direction=direction,
        start_deg=round(math.degrees(start_rad), 3),
        target_deg=round(math.degrees(target_rad), 3),
        step_size_deg=round(math.degrees(abs_delta), 3),
        samples=n,
        dead_time_ms=round(dead_time_ms, 2) if dead_time_ms is not None else None,
        rise_time_10_90_ms=round(rise_time_ms, 2) if rise_time_ms is not None else None,
        tau_63_ms=round(tau_63_ms, 2) if tau_63_ms is not None else None,
        total_63_ms=round(total_63_ms, 2) if total_63_ms is not None else None,
        settling_time_5pct_ms=round(settling_time_ms, 2) if settling_time_ms is not None else None,
        peak_vel_rad_s=round(peak_vel, 3),
        slew_vel_rad_s=round(slew_vel_rad_s, 3) if slew_vel_rad_s is not None else None,
        overshoot_pct=round(overshoot_pct, 2),
        steady_state_deg=round(math.degrees(ss_rad), 3),
        steady_state_err_deg=round(math.degrees(ss_rad - target_rad), 3),
        trace=trace,
    )


def analyze_sine_response(
    times_s: Sequence[float],
    targets_rad: Sequence[float],
    measured_rad: Sequence[float],
    freq_hz: float,
    *,
    discard_s: float | None = None,
    mean_write_ms: float = 0.0,
    include_trace: bool = False,
) -> SineFreqMetrics:
    """Extract amplitude gain, phase lag, equivalent delay, and RMS error from sine tracking."""
    if not (len(times_s) == len(targets_rad) == len(measured_rad)) or len(times_s) < 6:
        raise ValueError("Sine response requires at least 6 aligned samples.")

    total_dur = float(times_s[-1] - times_s[0])
    drop_s = (
        min(1.0 / freq_hz, 0.35 * total_dur)
        if discard_s is None
        else max(0.0, float(discard_s))
    )
    t_cut = float(times_s[0]) + drop_s
    idx0 = 0
    for i, t in enumerate(times_s):
        if t >= t_cut:
            idx0 = i
            break
    if len(times_s) - idx0 < 6:
        idx0 = 0

    t_ss = [float(t) for t in times_s[idx0:]]
    u_ss = [float(u) for u in targets_rad[idx0:]]
    y_ss = [float(y) for y in measured_rad[idx0:]]

    omega = 2.0 * math.pi * float(freq_hz)
    fit_u = _fit_harmonic(t_ss, u_ss, omega)
    fit_y = _fit_harmonic(t_ss, y_ss, omega)
    if fit_u is None or fit_y is None:
        raise RuntimeError(f"Ill-conditioned harmonic fit at {freq_hz} Hz (n={len(t_ss)})")

    _, a_u, b_u = fit_u
    _, a_y, b_y = fit_y
    amp_in = math.hypot(a_u, b_u)
    amp_out = math.hypot(a_y, b_y)
    gain = (amp_out / amp_in) if amp_in > 1e-9 else 0.0
    gain_db = 20.0 * math.log10(max(gain, 1e-6))

    # For u(t) = A cos(wt - phi_u) = A cos(phi_u) cos(wt) + A sin(phi_u) sin(wt),
    # phi_u = atan2(b_u, a_u), so y(t) = G u(t - d) has phi_y = phi_u + w*d => lag = phi_y - phi_u.
    lag_rad = math.atan2(b_y, a_y) - math.atan2(b_u, a_u)
    # Wrap to (-pi/6, 11*pi/6] so small noise near 0° stays near 0° and real lag stays positive
    while lag_rad <= -math.pi / 6.0:
        lag_rad += 2.0 * math.pi
    while lag_rad > 11.0 * math.pi / 6.0:
        lag_rad -= 2.0 * math.pi

    phase_lag_deg = math.degrees(lag_rad)
    equiv_delay_ms = (lag_rad / omega) * 1000.0

    sq_err = sum((y - u) * (y - u) for u, y in zip(u_ss, y_ss, strict=True))
    rms_rad = math.sqrt(sq_err / len(u_ss))
    achieved_hz = (len(times_s) - 1) / max(1e-9, total_dur)

    trace = (
        [
            [round(float(t), 5), round(float(u), 5), round(float(y), 5)]
            for t, u, y in zip(times_s, targets_rad, measured_rad, strict=True)
        ]
        if include_trace
        else None
    )

    return SineFreqMetrics(
        freq_hz=float(freq_hz),
        amplitude_deg=round(math.degrees(amp_in), 3),
        samples=len(times_s),
        achieved_hz=round(achieved_hz, 2),
        gain=round(gain, 4),
        gain_db=round(gain_db, 2),
        phase_lag_deg=round(phase_lag_deg, 2),
        equiv_delay_ms=round(equiv_delay_ms, 2),
        rms_err_deg=round(math.degrees(rms_rad), 3),
        rms_err_rad=round(rms_rad, 5),
        mean_write_ms=round(mean_write_ms, 2),
        trace=trace,
    )


def _estimate_bandwidth_3db(sines: Sequence[SineFreqMetrics]) -> float | None:
    """Interpolate frequency where sine gain crosses -3 dB (0.7071), if crossed."""
    ordered = sorted(sines, key=lambda s: s.freq_hz)
    if len(ordered) < 2:
        return None
    thresh_db = -3.0103
    for i in range(len(ordered) - 1):
        s0, s1 = ordered[i], ordered[i + 1]
        if s0.gain_db >= thresh_db >= s1.gain_db and abs(s0.gain_db - s1.gain_db) > 1e-6:
            frac = (s0.gain_db - thresh_db) / (s0.gain_db - s1.gain_db)
            # Log-frequency interpolation (standard Bode plot)
            log_f = math.log10(s0.freq_hz) + frac * (math.log10(s1.freq_hz) - math.log10(s0.freq_hz))
            return round(10.0**log_f, 2)
    return None


def _compute_safe_joint_range_deg(
    robot: ArgoRobotInterface,
    joint_name: str,
    base_pose_rad: dict[str, float],
    margin_deg: float,
) -> tuple[float, float]:
    """Find safe ``(min_deg, max_deg)`` around ``base_pose_rad`` respecting live ``USD ∩ HW``."""
    base_deg = math.degrees(base_pose_rad[joint_name])

    def _is_valid(deg: float) -> bool:
        cand = dict(base_pose_rad)
        cand[joint_name] = math.radians(deg)
        try:
            robot.usd_rad_to_servo_deg(cand, clamp=False)
            return True
        except ValueError:
            return False

    # Search negative and positive extent via coarse scan + binary refinement
    def _find_edge(sign: float) -> float:
        max_probe = 120.0
        last_ok = base_deg
        step = 2.0
        probe = base_deg
        while abs(probe - base_deg) < max_probe:
            nxt = probe + sign * step
            if _is_valid(nxt):
                last_ok = nxt
                probe = nxt
            else:
                lo, hi = last_ok, nxt
                for _ in range(10):
                    mid = 0.5 * (lo + hi)
                    if _is_valid(mid):
                        lo = mid
                    else:
                        hi = mid
                return lo
        return last_ok

    raw_lo = _find_edge(-1.0)
    raw_hi = _find_edge(+1.0)
    safe_lo = min(base_deg, raw_lo + margin_deg)
    safe_hi = max(base_deg, raw_hi - margin_deg)
    if safe_lo > safe_hi:
        return (raw_lo, raw_hi)
    return (safe_lo, safe_hi)


def build_sysid_plan(
    robot: ArgoRobotInterface,
    config: SysIdConfig,
) -> list[JointTestPlan]:
    """Compute safe, verified bidirectional test centers & amplitudes for every requested joint."""
    base_deg_map = _BASE_POSES_DEG[config.base_pose]
    base_rad_map = {k: math.radians(v) for k, v in base_deg_map.items()}

    plans: list[JointTestPlan] = []
    for jname in config.joints:
        is_ankle = jname in _ANKLE_JOINTS
        base_deg = base_deg_map[jname]
        safe_lo, safe_hi = _compute_safe_joint_range_deg(
            robot, jname, base_rad_map, config.margin_deg
        )
        half_span = max(0.0, 0.5 * (safe_hi - safe_lo))
        desired_step = config.ankle_step_deg if is_ankle else config.step_deg
        desired_sine = config.ankle_sine_deg if is_ankle else config.sine_deg
        step_amp = min(desired_step, half_span)
        sine_amp = min(desired_sine, half_span)
        req_amp = max(step_amp, sine_amp)

        # Keep center as close to base_deg as possible while guaranteeing [center - req, center + req] fits
        lo_center = safe_lo + req_amp
        hi_center = safe_hi - req_amp
        if lo_center <= hi_center:
            center_deg = max(lo_center, min(hi_center, base_deg))
        else:
            center_deg = 0.5 * (safe_lo + safe_hi)

        # Estimate execution time for this joint
        est_s = (config.settle_time_ms / 1000.0) * 2.0 + 0.3
        if step_amp > 0.5:
            est_s += 4.0 * config.step_hold_s
        if sine_amp > 0.5:
            for f in config.sine_freqs_hz:
                est_s += max(config.min_sine_duration_s, config.sine_cycles / f)

        plans.append(
            JointTestPlan(
                joint_name=jname,
                is_ankle=is_ankle,
                base_deg=round(base_deg, 2),
                center_deg=round(center_deg, 2),
                min_safe_deg=round(safe_lo, 2),
                max_safe_deg=round(safe_hi, 2),
                step_amp_deg=round(step_amp, 2),
                sine_amp_deg=round(sine_amp, 2),
                est_duration_s=round(est_s, 1),
            )
        )
    return plans


def _probe_closed_loop_timing(
    robot: ArgoRobotInterface,
    hold_pose_rad: dict[str, float],
    duration_s: float,
    command_time_ms: int,
) -> ClosedLoopTimingSummary:
    """Measure real max closed-loop (read + IK + write) timing while holding current pose."""
    srv_before = robot.servos.stats()
    imu_before = robot.imu.health()

    read_ms_list: list[float] = []
    ik_ms_list: list[float] = []
    write_ms_list: list[float] = []
    total_ms_list: list[float] = []

    t_start = time.perf_counter()
    while True:
        c0 = time.perf_counter()
        robot.read_observation(check_safety=False)
        assert robot.last_timing is not None
        cmd = robot.send_joint_targets_rad(
            hold_pose_rad,
            time_ms=command_time_ms,
            apply_slew_limit=False,
            check_safety=False,
        )
        c1 = time.perf_counter()

        read_ms_list.append(robot.last_timing.total_ms)
        ik_ms_list.append(cmd.ik_ms)
        write_ms_list.append(cmd.servo_write_ms)
        total_ms_list.append((c1 - c0) * 1000.0)
        if (c1 - t_start) >= duration_s:
            break

    elapsed_s = max(1e-9, time.perf_counter() - t_start)
    n = len(total_ms_list)
    sorted_tot = sorted(total_ms_list)

    srv_after = robot.servos.stats()
    imu_after = robot.imu.health()
    imu_errs = (
        (imu_after.read_errors - imu_before.read_errors)
        + (imu_after.write_errors - imu_before.write_errors)
        + (imu_after.malformed_headers - imu_before.malformed_headers)
        + (imu_after.hub_resets - imu_before.hub_resets)
    )

    return ClosedLoopTimingSummary(
        samples=n,
        elapsed_s=round(elapsed_s, 3),
        achieved_hz=round(n / elapsed_s, 2),
        mean_total_ms=round(sum(total_ms_list) / n, 2),
        p50_total_ms=round(_percentile(sorted_tot, 50.0), 2),
        p95_total_ms=round(_percentile(sorted_tot, 95.0), 2),
        max_total_ms=round(sorted_tot[-1], 2),
        mean_read_ms=round(sum(read_ms_list) / n, 2),
        mean_ik_ms=round(sum(ik_ms_list) / n, 3),
        mean_write_ms=round(sum(write_ms_list) / n, 2),
        servo_timeouts=max(0, srv_after.timeouts - srv_before.timeouts),
        servo_checksum_errors=max(0, srv_after.checksum_errors - srv_before.checksum_errors),
        servo_io_errors=max(0, srv_after.io_errors - srv_before.io_errors),
        imu_errors=max(0, imu_errs),
    )


def estimate_isaac_lab_params(
    joint_results: Sequence[JointSysIdResult],
    timing: ClosedLoopTimingSummary | None,
) -> IsaacLabActuatorSummary:
    """Synthesize measured step/sine/bus SysID results into Isaac Lab actuator parameters."""
    # Pick highest standard control rate comfortably inside 85% of closed-loop bus throughput
    max_hz = timing.achieved_hz if timing is not None else 30.0
    recommended_hz = 20
    for candidate in (20, 25, 30, 40, 50):
        if candidate <= max_hz * 0.85:
            recommended_hz = candidate
    control_dt_s = 1.0 / recommended_hz
    control_dt_ms = control_dt_s * 1000.0
    write_ms = timing.mean_write_ms if timing is not None else 8.0

    def _summarize_group(items: Sequence[JointSysIdResult]) -> ActuatorGroupRecommendation | None:
        if not items:
            return None
        dead_ms = _mean_or_none([r.mean_dead_time_ms for r in items])
        tau_ms = _mean_or_none([r.mean_tau_ms for r in items])
        slew_vals = [r.mean_slew_vel_rad_s for r in items if r.mean_slew_vel_rad_s is not None]
        mean_slew = (sum(slew_vals) / len(slew_vals)) if slew_vals else None
        min_slew = min(slew_vals) if slew_vals else None
        mean_peak = _mean_or_none([r.mean_peak_vel_rad_s for r in items])
        mean_ss = _mean_or_none([r.mean_abs_ss_err_deg for r in items])
        mean_bw = _mean_or_none([r.bandwidth_3db_hz for r in items])

        # Delay steps for Isaac Lab DelayedPDActuatorCfg (sensor read + write + actuator dead time)
        eff_delay_ms = (dead_ms if dead_ms is not None else 25.0) + write_ms
        min_steps = max(1, int(math.floor(eff_delay_ms / control_dt_ms)))
        max_steps = max(min_steps + 1, int(math.ceil((eff_delay_ms + 15.0) / control_dt_ms)))

        return ActuatorGroupRecommendation(
            joints=[r.plan.joint_name for r in items],
            mean_dead_time_ms=round(dead_ms, 2) if dead_ms is not None else None,
            mean_tau_ms=round(tau_ms, 2) if tau_ms is not None else None,
            mean_slew_vel_rad_s=round(mean_slew, 3) if mean_slew is not None else None,
            min_slew_vel_rad_s=round(min_slew, 3) if min_slew is not None else None,
            mean_peak_vel_rad_s=round(mean_peak, 3) if mean_peak is not None else None,
            mean_abs_ss_err_deg=round(mean_ss, 3) if mean_ss is not None else None,
            mean_bandwidth_3db_hz=round(mean_bw, 2) if mean_bw is not None else None,
            suggested_velocity_limit_rad_s=round(mean_slew, 2) if mean_slew is not None else None,
            suggested_effective_tau_s=round(tau_ms / 1000.0, 4) if tau_ms is not None else None,
            suggested_deadband_rad=round(math.radians(mean_ss), 4) if mean_ss is not None else None,
            suggested_min_delay_steps=min_steps,
            suggested_max_delay_steps=max_steps,
        )

    direct = [r for r in joint_results if not r.plan.is_ankle]
    ankles = [r for r in joint_results if r.plan.is_ankle]
    return IsaacLabActuatorSummary(
        recommended_control_hz=recommended_hz,
        control_dt_s=round(control_dt_s, 5),
        direct_drive=_summarize_group(direct),
        ankles=_summarize_group(ankles),
    )


def _run_step_edge(
    robot: ArgoRobotInterface,
    pose_rad: dict[str, float],
    joint_name: str,
    target_rad: float,
    *,
    hold_s: float,
    command_time_ms: int,
    include_trace: bool,
) -> StepMetrics:
    """Issue a single step on ``joint_name`` and sample at max bus rate for ``hold_s``."""
    obs0 = robot.read_observation(check_safety=False)
    start_rad = obs0.joint_pos_dict()[joint_name]

    cmd_pose = dict(pose_rad)
    cmd_pose[joint_name] = target_rad

    times_s: list[float] = [0.0]
    measured_rad: list[float] = [start_rad]

    t0 = time.perf_counter()
    robot.send_joint_targets_rad(
        cmd_pose,
        time_ms=command_time_ms,
        apply_slew_limit=False,
        check_safety=False,
    )
    while True:
        obs = robot.read_observation(check_safety=False)
        t_rel = time.perf_counter() - t0
        times_s.append(t_rel)
        measured_rad.append(obs.joint_pos_dict()[joint_name])
        if t_rel >= hold_s:
            break

    return analyze_step_response(
        times_s,
        measured_rad,
        start_rad,
        target_rad,
        include_trace=include_trace,
    )


def _run_sine_freq(
    robot: ArgoRobotInterface,
    pose_rad: dict[str, float],
    joint_name: str,
    center_rad: float,
    amp_rad: float,
    freq_hz: float,
    *,
    control_hz: float,
    command_time_ms: int,
    cycles: float,
    min_duration_s: float,
    include_trace: bool,
) -> SineFreqMetrics:
    """Run closed-loop sinusoidal tracking at ``control_hz`` and compute Bode gain/phase."""
    duration_s = max(min_duration_s, cycles / freq_hz)
    period_s = 1.0 / control_hz
    omega = 2.0 * math.pi * freq_hz

    times_s: list[float] = []
    targets_rad: list[float] = []
    measured_rad: list[float] = []
    write_ms_list: list[float] = []

    t_start = time.perf_counter()
    next_tick = t_start
    cmd_pose = dict(pose_rad)
    while True:
        now = time.perf_counter()
        t_rel = now - t_start
        tgt = center_rad + amp_rad * math.sin(omega * t_rel)
        cmd_pose[joint_name] = tgt

        obs = robot.read_observation(check_safety=False)
        meas = obs.joint_pos_dict()[joint_name]
        cmd = robot.send_joint_targets_rad(
            cmd_pose,
            time_ms=command_time_ms,
            apply_slew_limit=False,
            check_safety=False,
        )

        times_s.append(t_rel)
        targets_rad.append(tgt)
        measured_rad.append(meas)
        write_ms_list.append(cmd.servo_write_ms)

        if t_rel >= duration_s:
            break
        next_tick += period_s
        sleep_s = next_tick - time.perf_counter()
        if sleep_s > 0.0:
            time.sleep(sleep_s)
        else:
            next_tick = time.perf_counter()

    return analyze_sine_response(
        times_s,
        targets_rad,
        measured_rad,
        freq_hz,
        mean_write_ms=(sum(write_ms_list) / len(write_ms_list)) if write_ms_list else 0.0,
        include_trace=include_trace,
    )


def run_actuator_sysid(
    robot: ArgoRobotInterface,
    config: SysIdConfig | None = None,
    *,
    execute: bool = False,
    save_report: str | Path | None = None,
    out: TextIO = sys.stdout,
) -> SysIdReport:
    """Plan and (when ``execute=True``) run closed-loop actuator SysID on ``robot``."""
    cfg = config or SysIdConfig()
    plans = build_sysid_plan(robot, cfg)
    total_est_s = cfg.bus_probe_duration_s + sum(p.est_duration_s for p in plans) + 2.5

    mode_str = "EXECUTE" if execute else "DRY RUN"
    print(f"=== Argo Actuator System-ID ({mode_str}) ===", file=out)
    print(
        f"Base pose: {cfg.base_pose} | Control rate: {cfg.control_hz:g} Hz | "
        f"Cmd time_ms: {cfg.command_time_ms} | Sine freqs: {list(cfg.sine_freqs_hz)} Hz",
        file=out,
    )
    print(
        f"{'USD Joint':<20s} {'Base':>7s} {'Center':>7s} {'Safe Range':>17s} "
        f"{'Step(±)':>8s} {'Sine(±)':>8s} {'Est(s)':>7s}",
        file=out,
    )
    print("-" * 80, file=out)
    for p in plans:
        print(
            f"{p.joint_name:<20s} {p.base_deg:+6.1f}° {p.center_deg:+6.1f}° "
            f"[{p.min_safe_deg:+6.1f}°, {p.max_safe_deg:+6.1f}°] "
            f"{p.step_amp_deg:6.1f}° {p.sine_amp_deg:6.1f}° {p.est_duration_s:6.1f}s",
            file=out,
        )
    print(f"Estimated total run time: ~{total_est_s:.0f} s", file=out)

    ts_utc = datetime.now(timezone.utc).isoformat()
    if not execute:
        print(
            "\nDry run only — hang/support the robot with feet clear of the ground "
            "and pass --execute to run SysID.",
            file=out,
        )
        return SysIdReport(
            timestamp_utc=ts_utc,
            executed=False,
            aborted=False,
            config=cfg,
            plans=plans,
        )

    base_pose_rad = {k: math.radians(v) for k, v in _BASE_POSES_DEG[cfg.base_pose].items()}
    aborted = False
    timing: ClosedLoopTimingSummary | None = None
    joint_results: list[JointSysIdResult] = []

    base_move_ms = 0 if cfg.settle_time_ms == 0 else max(1000, cfg.settle_time_ms)
    print("\nEnabling torque and moving to base pose...", file=out)
    try:
        robot.set_torque(True)
        robot.move_to_usd_pose(base_pose_rad, time_ms=base_move_ms, enable_torque=True, wait=True)

        # 1. Closed-loop Read + IK + Write bus timing probe (stationary)
        print(
            f"Probing closed-loop Read+IK+Write timing for {cfg.bus_probe_duration_s:g} s...",
            file=out,
        )
        timing = _probe_closed_loop_timing(
            robot,
            base_pose_rad,
            duration_s=cfg.bus_probe_duration_s,
            command_time_ms=cfg.command_time_ms,
        )
        print(
            f"  Closed-loop bus: {timing.achieved_hz:.1f} Hz "
            f"(p50={timing.p50_total_ms:.2f} ms, p95={timing.p95_total_ms:.2f} ms | "
            f"read={timing.mean_read_ms:.2f} ms, ik={timing.mean_ik_ms:.3f} ms, "
            f"write={timing.mean_write_ms:.2f} ms | "
            f"timeouts={timing.servo_timeouts}, imu_err={timing.imu_errors})",
            file=out,
        )

        # 2. Per-joint step + multi-frequency sine tests
        for plan in plans:
            jname = plan.joint_name
            center_rad = math.radians(plan.center_deg)
            pose_at_center = dict(base_pose_rad)
            pose_at_center[jname] = center_rad

            print(
                f"\n[{jname}] center={plan.center_deg:+.1f}°, "
                f"step=±{plan.step_amp_deg:.1f}°, sine=±{plan.sine_amp_deg:.1f}°...",
                file=out,
            )
            robot.move_to_usd_pose(
                pose_at_center, time_ms=cfg.settle_time_ms, wait=True
            )

            steps: list[StepMetrics] = []
            if plan.step_amp_deg > 0.5:
                amp_r = math.radians(plan.step_amp_deg)
                edge_targets = (
                    center_rad + amp_r,
                    center_rad,
                    center_rad - amp_r,
                    center_rad,
                )
                for tgt_r in edge_targets:
                    sm = _run_step_edge(
                        robot,
                        pose_at_center,
                        jname,
                        tgt_r,
                        hold_s=cfg.step_hold_s,
                        command_time_ms=cfg.command_time_ms,
                        include_trace=cfg.include_traces,
                    )
                    steps.append(sm)

            sines: list[SineFreqMetrics] = []
            if plan.sine_amp_deg > 0.5 and cfg.sine_freqs_hz:
                amp_r = math.radians(plan.sine_amp_deg)
                for freq_hz in cfg.sine_freqs_hz:
                    fm = _run_sine_freq(
                        robot,
                        pose_at_center,
                        jname,
                        center_rad,
                        amp_r,
                        freq_hz,
                        control_hz=cfg.control_hz,
                        command_time_ms=cfg.command_time_ms,
                        cycles=cfg.sine_cycles,
                        min_duration_s=cfg.min_sine_duration_s,
                        include_trace=cfg.include_traces,
                    )
                    sines.append(fm)

            # Smoothly return this joint to base pose before moving to next joint
            robot.move_to_usd_pose(base_pose_rad, time_ms=cfg.settle_time_ms, wait=True)

            mean_dead = _mean_or_none([s.dead_time_ms for s in steps])
            mean_rise = _mean_or_none([s.rise_time_10_90_ms for s in steps])
            mean_tau = _mean_or_none([s.tau_63_ms for s in steps])
            mean_slew = _mean_or_none([s.slew_vel_rad_s for s in steps])
            mean_peak = _mean_or_none([s.peak_vel_rad_s for s in steps])
            mean_ovr = _mean_or_none([s.overshoot_pct for s in steps])
            mean_ss = _mean_or_none([abs(s.steady_state_err_deg) for s in steps])
            bw_3db = _estimate_bandwidth_3db(sines)

            jr = JointSysIdResult(
                plan=plan,
                steps=steps,
                sines=sines,
                mean_dead_time_ms=round(mean_dead, 2) if mean_dead is not None else None,
                mean_rise_time_ms=round(mean_rise, 2) if mean_rise is not None else None,
                mean_tau_ms=round(mean_tau, 2) if mean_tau is not None else None,
                mean_slew_vel_rad_s=round(mean_slew, 3) if mean_slew is not None else None,
                mean_peak_vel_rad_s=round(mean_peak, 3) if mean_peak is not None else None,
                mean_overshoot_pct=round(mean_ovr, 2) if mean_ovr is not None else None,
                mean_abs_ss_err_deg=round(mean_ss, 3) if mean_ss is not None else None,
                bandwidth_3db_hz=bw_3db,
            )
            joint_results.append(jr)

            def _fmt(v: float | None, spec: str = ".1f", suffix: str = "") -> str:
                return f"{v:{spec}}{suffix}" if v is not None else "n/a"

            print(
                f"  Step: dead={_fmt(mean_dead, '.1f', 'ms')} "
                f"rise={_fmt(mean_rise, '.1f', 'ms')} "
                f"tau={_fmt(mean_tau, '.1f', 'ms')} "
                f"slew={_fmt(mean_slew, '.2f', 'rad/s')} "
                f"peak={_fmt(mean_peak, '.2f', 'rad/s')} "
                f"ss_err={_fmt(mean_ss, '.2f', '°')}",
                file=out,
            )
            if sines:
                bode_str = " | ".join(
                    f"{s.freq_hz:g}Hz: g={s.gain:.2f} lag={s.phase_lag_deg:.0f}°({s.equiv_delay_ms:.0f}ms)"
                    for s in sines
                )
                print(f"  Sine: {bode_str}", file=out)

    except KeyboardInterrupt:
        aborted = True
        print("\nSysID aborted by user — stopping servos and releasing torque.", file=out)
        robot.emergency_stop()
    finally:
        if not aborted:
            print("\nReturning to straight-standing home and disabling torque...", file=out)
            with contextlib.suppress(Exception):
                robot.move_to_home(time_ms=base_move_ms, wait=True)
        with contextlib.suppress(Exception):
            robot.set_torque(False)

    summary = estimate_isaac_lab_params(joint_results, timing) if joint_results else None

    if summary is not None:
        print("\n=== Isaac Lab Sim-to-Real Actuator Summary ===", file=out)
        print(
            f"Recommended policy control rate: {summary.recommended_control_hz} Hz "
            f"(dt = {summary.control_dt_s:.4f} s)",
            file=out,
        )
        for label, grp in (("Direct-drive", summary.direct_drive), ("Parallel ankles", summary.ankles)):
            if grp is None:
                continue
            print(f"\n[{label}] ({', '.join(grp.joints)})", file=out)
            print(
                f"  Measured: dead={grp.mean_dead_time_ms} ms, tau={grp.mean_tau_ms} ms, "
                f"slew={grp.mean_slew_vel_rad_s} rad/s (min={grp.min_slew_vel_rad_s}), "
                f"peak={grp.mean_peak_vel_rad_s} rad/s, |ss_err|={grp.mean_abs_ss_err_deg}°, "
                f"f_-3dB={grp.mean_bandwidth_3db_hz} Hz",
                file=out,
            )
            print(
                f"  Suggested DelayedPDActuatorCfg: "
                f"min_delay={grp.suggested_min_delay_steps}, "
                f"max_delay={grp.suggested_max_delay_steps} (at {summary.recommended_control_hz} Hz), "
                f"velocity_limit_sim={grp.suggested_velocity_limit_rad_s} rad/s, "
                f"tau_eff={grp.suggested_effective_tau_s} s, "
                f"deadband={grp.suggested_deadband_rad} rad",
                file=out,
            )

    saved_path_str: str | None = None
    if save_report is not None:
        out_path = Path(save_report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report = SysIdReport(
            timestamp_utc=ts_utc,
            executed=True,
            aborted=aborted,
            config=cfg,
            plans=plans,
            closed_loop_timing=timing,
            joint_results=joint_results,
            isaac_lab_summary=summary,
            report_path=str(out_path),
        )
        out_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
        saved_path_str = str(out_path)
        print(f"\nSaved SysID report to: {saved_path_str}", file=out)
        return report

    return SysIdReport(
        timestamp_utc=ts_utc,
        executed=True,
        aborted=aborted,
        config=cfg,
        plans=plans,
        closed_loop_timing=timing,
        joint_results=joint_results,
        isaac_lab_summary=summary,
        report_path=saved_path_str,
    )
