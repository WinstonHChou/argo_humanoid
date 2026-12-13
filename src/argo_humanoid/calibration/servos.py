"""Hiwonder servo bus probe, verification, monitoring, and safe pose/limit workflows."""

from __future__ import annotations

import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, TextIO

from ..servos.types import (
    ServoBusBackend,
    ServoBusStats,
    ServoRegisterSnapshot,
)
from .imu import VerificationCheck

PoseName = Literal["home", "crouch"]


@dataclass
class ServoProbeReport:
    """Snapshot returned by ``probe_servos``."""

    timestamp_utc: str
    device: str
    baudrate: int
    adapter_hint: str
    servos: list[ServoRegisterSnapshot]
    stats: ServoBusStats
    warnings: list[str] = field(default_factory=list)

    @property
    def all_online(self) -> bool:
        return all(s.online for s in self.servos)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        return out


@dataclass
class ServoVerificationResult:
    """Pass/fail result of read-only servo health and preflight verification."""

    passed: bool
    checks: list[VerificationCheck]
    online_count: int
    total_count: int
    read_angles_ms: float | None
    read_telemetry_ms: float | None
    min_vin_mv: int | None
    max_vin_mv: int | None
    max_temp_c: int | None
    stats: ServoBusStats


@dataclass
class ServoMonitorSummary:
    """Summary returned when ``monitor_servos`` finishes."""

    samples: int
    elapsed_s: float
    mean_poll_ms: float | None
    min_vin_mv: int | None
    max_vin_mv: int | None
    max_temp_c: int | None
    stats: ServoBusStats


@dataclass
class ServoPoseResult:
    """Plan and execution result for ``command_servo_pose``."""

    pose: PoseName
    executed: bool
    time_ms: int
    targets_deg: dict[int, float]
    current_deg: dict[int, float]
    max_delta_deg: float


@dataclass
class ServoJogResult:
    """Plan and execution result for ``jog_servo``."""

    servo_id: int
    joint_name: str
    executed: bool
    time_ms: int
    current_deg: float
    target_deg: float
    delta_deg: float


def _fmt_angle(val: float) -> str:
    return f"{val:6.1f}" if math.isfinite(val) else "   NaN"


def _fmt_delta(val: float) -> str:
    return f"{val:+6.1f}" if math.isfinite(val) else "   NaN"


def probe_servos(
    bus: ServoBusBackend,
    *,
    out: TextIO = sys.stdout,
) -> ServoProbeReport:
    """Read-only inspection of all configured Argo servos (never changes torque or moves)."""
    cfg = bus.config
    hint = bus.last_hint()
    snapshots = bus.inspect_all()
    stats = bus.stats()
    warnings: list[str] = []

    print("=== Argo Hiwonder Servo Probe (read-only) ===", file=out)
    print(f"Bus:      {cfg.device} @ {cfg.baudrate} baud (low_latency={cfg.low_latency})", file=out)
    if hint:
        print(f"Adapter:  {hint}", file=out)
    print("", file=out)
    print(
        f"{'ID':>3s}  {'Joint':<18s} {'Sgn':>3s} {'Angle':>7s} {'dHome':>7s} "
        f"{'Off':>6s} {'HW Limits':>13s} {'Vin(V)':>6s} {'Temp':>5s} {'Trq':>3s} {'Mode':>5s}",
        file=out,
    )
    print("-" * 89, file=out)

    for j, snap in zip(cfg.joints, snapshots, strict=True):
        if not snap.online:
            warnings.append(f"Servo {j.servo_id} ({j.name}) is offline")
            print(
                f"{j.servo_id:3d}  {j.name:<18s} {j.sign:+3d}  OFFLINE",
                file=out,
            )
            continue

        d_home = snap.angle_deg - j.home_deg if math.isfinite(snap.angle_deg) else math.nan
        lo, hi = snap.angle_limits_deg
        lim_str = f"[{lo:5.1f},{hi:5.1f}]" if (math.isfinite(lo) and math.isfinite(hi)) else "     NaN     "
        vin_v = snap.vin_mv / 1000.0
        trq_s = "ON" if snap.torque_enabled else "OFF"
        mode_s = "MOTOR" if snap.motor_mode else "SERVO"

        print(
            f"{snap.servo_id:3d}  {snap.joint_name:<18s} {j.sign:+3d} "
            f"{_fmt_angle(snap.angle_deg)}° {_fmt_delta(d_home)}° "
            f"{snap.angle_offset_deg:+5.1f}° {lim_str:>13s} "
            f"{vin_v:5.2f}V {snap.temp_c:3d}°C {trq_s:>3s} {mode_s:>5s}",
            file=out,
        )

        if snap.motor_mode:
            warnings.append(f"Servo {snap.servo_id} ({snap.joint_name}) is in continuous MOTOR mode")
        if math.isfinite(snap.angle_deg) and not (j.min_deg <= snap.angle_deg <= j.max_deg):
            warnings.append(
                f"Servo {snap.servo_id} ({snap.joint_name}) angle {snap.angle_deg:.1f}° "
                f"outside config limits [{j.min_deg:.1f}, {j.max_deg:.1f}]°"
            )
        if snap.temp_c >= 65:
            warnings.append(f"Servo {snap.servo_id} ({snap.joint_name}) is warm ({snap.temp_c}°C)")

    print("", file=out)
    print(
        f"Bus Stats: tx={stats.tx_bytes}B rx={stats.rx_bytes}B "
        f"writes={stats.writes} txns={stats.transactions} "
        f"timeouts={stats.timeouts} csum_err={stats.checksum_errors} "
        f"io_err={stats.io_errors} echo_drops={stats.echo_drops}",
        file=out,
    )
    if stats.total_errors > 0:
        warnings.append(
            f"Bus errors detected: timeouts={stats.timeouts}, "
            f"checksum_errors={stats.checksum_errors}, io_errors={stats.io_errors}"
        )
    if warnings:
        print("Warnings:", file=out)
        for w in warnings:
            print(f"  - {w}", file=out)

    return ServoProbeReport(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        device=cfg.device,
        baudrate=cfg.baudrate,
        adapter_hint=hint,
        servos=snapshots,
        stats=stats,
        warnings=warnings,
    )


def verify_servos(
    bus: ServoBusBackend,
    *,
    min_vin_mv: int = 9_500,
    max_vin_mv: int = 13_200,
    max_temp_c: int = 65,
    max_bus_errors: int = 0,
    benchmark_samples: int = 5,
    out: TextIO = sys.stdout,
) -> ServoVerificationResult:
    """Run read-only servo health, pose-limit preflight, and round-trip latency verification."""
    cfg = bus.config
    print("=== Argo Hiwonder Servo Verification (read-only) ===", file=out)
    print(f"Bus:  {cfg.device} @ {cfg.baudrate} baud ({len(cfg.joints)} joints)", file=out)

    snapshots = bus.inspect_all()
    online = [s for s in snapshots if s.online]
    total = len(snapshots)

    checks: list[VerificationCheck] = []

    missing_ids = [s.servo_id for s in snapshots if not s.online]
    checks.append(
        VerificationCheck(
            name="all_servos_online",
            passed=len(online) == total,
            detail=(
                f"{len(online)}/{total} online"
                if not missing_ids
                else f"{len(online)}/{total} online (missing: {missing_ids})"
            ),
        )
    )

    motor_ids = [s.servo_id for s in online if s.motor_mode]
    checks.append(
        VerificationCheck(
            name="position_mode",
            passed=len(online) == total and not motor_ids,
            detail="all servos in position mode"
            if not motor_ids
            else f"motor mode on IDs: {motor_ids}",
        )
    )

    vins = [s.vin_mv for s in online if s.vin_mv > 0]
    min_vin = min(vins) if vins else None
    max_vin = max(vins) if vins else None
    if min_vin is not None and max_vin is not None:
        vin_ok = (min_vin >= min_vin_mv) and (max_vin <= max_vin_mv)
        checks.append(
            VerificationCheck(
                name="supply_voltage",
                passed=vin_ok,
                detail=(
                    f"{min_vin / 1000.0:.2f}..{max_vin / 1000.0:.2f} V "
                    f"(allowed {min_vin_mv / 1000.0:.2f}..{max_vin_mv / 1000.0:.2f} V)"
                ),
            )
        )
    else:
        checks.append(
            VerificationCheck(
                name="supply_voltage",
                passed=False,
                detail="no valid voltage readings",
            )
        )

    temps = [s.temp_c for s in online if s.temp_c > 0]
    max_temp = max(temps) if temps else None
    if max_temp is not None:
        checks.append(
            VerificationCheck(
                name="temperature",
                passed=max_temp <= max_temp_c,
                detail=f"max {max_temp}°C (limit <= {max_temp_c}°C)",
            )
        )
    else:
        checks.append(
            VerificationCheck(
                name="temperature",
                passed=False,
                detail="no valid temperature readings",
            )
        )

    limit_issues: list[str] = []
    for j, snap in zip(cfg.joints, snapshots, strict=True):
        if not snap.online:
            continue
        hw_lo, hw_hi = snap.angle_limits_deg
        for pose_label, target in (("home", j.home_deg), ("crouch", j.crouch_deg)):
            if not (j.min_deg <= target <= j.max_deg):
                limit_issues.append(
                    f"ID {j.servo_id} {pose_label}={target:.1f}° outside cfg [{j.min_deg:.1f},{j.max_deg:.1f}]°"
                )
            if math.isfinite(hw_lo) and math.isfinite(hw_hi) and not (hw_lo <= target <= hw_hi):
                limit_issues.append(
                    f"ID {j.servo_id} {pose_label}={target:.1f}° outside hw [{hw_lo:.1f},{hw_hi:.1f}]°"
                )
    checks.append(
        VerificationCheck(
            name="pose_limits",
            passed=len(online) == total and not limit_issues,
            detail=(
                "home & crouch inside cfg and hardware limits"
                if not limit_issues
                else "; ".join(limit_issues[:3])
            ),
        )
    )

    read_angles_ms: float | None = None
    read_telemetry_ms: float | None = None
    if benchmark_samples > 0 and len(online) == total:
        ang_times: list[float] = []
        tel_times: list[float] = []
        for _ in range(benchmark_samples):
            t0 = time.monotonic()
            bus.read_angles_deg(poll_hardware=True)
            ang_times.append((time.monotonic() - t0) * 1000.0)
            t1 = time.monotonic()
            bus.read_telemetry()
            tel_times.append((time.monotonic() - t1) * 1000.0)
        read_angles_ms = sum(ang_times) / len(ang_times)
        read_telemetry_ms = sum(tel_times) / len(tel_times)
        checks.append(
            VerificationCheck(
                name="poll_latency",
                passed=True,
                detail=(
                    f"read_angles={read_angles_ms:.2f} ms (~{1000.0 / max(read_angles_ms, 0.01):.0f} Hz), "
                    f"read_telemetry={read_telemetry_ms:.2f} ms"
                ),
            )
        )

    stats = bus.stats()
    checks.append(
        VerificationCheck(
            name="bus_health",
            passed=stats.total_errors <= max_bus_errors,
            detail=(
                f"txns={stats.transactions}, timeouts={stats.timeouts}, "
                f"csum_err={stats.checksum_errors}, io_err={stats.io_errors}, "
                f"echo_drops={stats.echo_drops}"
            ),
        )
    )

    overall_passed = all(c.passed for c in checks)
    print("", file=out)
    for c in checks:
        tag = "PASS" if c.passed else "FAIL"
        print(f"  [{tag}] {c.name:20s} {c.detail}", file=out)
    print(f"\nVerification result: {'PASS' if overall_passed else 'FAIL'}", file=out)

    return ServoVerificationResult(
        passed=overall_passed,
        checks=checks,
        online_count=len(online),
        total_count=total,
        read_angles_ms=read_angles_ms,
        read_telemetry_ms=read_telemetry_ms,
        min_vin_mv=min_vin,
        max_vin_mv=max_vin,
        max_temp_c=max_temp,
        stats=stats,
    )


def monitor_servos(
    bus: ServoBusBackend,
    *,
    duration_s: float | None = None,
    hz: float = 10.0,
    show_delta: bool = False,
    out: TextIO = sys.stdout,
) -> ServoMonitorSummary:
    """Stream live read-only angles, voltages, temperatures, and bus poll latency."""
    cfg = bus.config
    period_s = 1.0 / max(0.5, hz)
    header_ids = " ".join(f"{j.servo_id:>6d}" for j in cfg.joints)
    mode_lbl = "delta from home (deg)" if show_delta else "physical angle (deg)"
    print(f"=== Argo Servo Monitor ({mode_lbl}, Ctrl+C to stop) ===", file=out)
    print(f"{'t(s)':>6s}  {header_ids}   {'Vin':>11s} {'Tmax':>4s} {'poll':>7s}", file=out)

    start_t = time.monotonic()
    samples = 0
    poll_times_ms: list[float] = []
    min_vin: int | None = None
    max_vin: int | None = None
    max_temp: int | None = None

    try:
        while True:
            loop_t0 = time.monotonic()
            elapsed = loop_t0 - start_t
            if duration_s is not None and elapsed >= duration_s:
                break

            t_read0 = time.monotonic()
            telem = bus.read_telemetry()
            poll_ms = (time.monotonic() - t_read0) * 1000.0
            poll_times_ms.append(poll_ms)
            samples += 1

            vals: list[str] = []
            vins: list[int] = []
            temps: list[int] = []
            for j, sample in zip(cfg.joints, telem, strict=True):
                if sample.valid and math.isfinite(sample.angle_deg):
                    v = sample.angle_deg - j.home_deg if show_delta else sample.angle_deg
                    vals.append(f"{v:+6.1f}" if show_delta else f"{v:6.1f}")
                    if sample.vin_mv > 0:
                        vins.append(sample.vin_mv)
                    if sample.temp_c > 0:
                        temps.append(sample.temp_c)
                else:
                    vals.append("   NaN")

            if vins:
                lo_v, hi_v = min(vins), max(vins)
                min_vin = lo_v if min_vin is None else min(min_vin, lo_v)
                max_vin = hi_v if max_vin is None else max(max_vin, hi_v)
                vin_str = f"{lo_v / 1000.0:4.2f}-{hi_v / 1000.0:4.2f}V"
            else:
                vin_str = "    N/A    "

            if temps:
                hi_t = max(temps)
                max_temp = hi_t if max_temp is None else max(max_temp, hi_t)
                t_str = f"{hi_t:3d}C"
            else:
                t_str = " N/A"

            print(
                f"{elapsed:6.2f}  {' '.join(vals)}   {vin_str} {t_str} {poll_ms:5.1f}ms",
                file=out,
                flush=True,
            )

            if duration_s is not None and (time.monotonic() - start_t) >= duration_s:
                break
            sleep_s = period_s - (time.monotonic() - loop_t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        print("\nMonitor stopped by user.", file=out)

    total_elapsed = time.monotonic() - start_t
    mean_poll = sum(poll_times_ms) / len(poll_times_ms) if poll_times_ms else None
    return ServoMonitorSummary(
        samples=samples,
        elapsed_s=total_elapsed,
        mean_poll_ms=mean_poll,
        min_vin_mv=min_vin,
        max_vin_mv=max_vin,
        max_temp_c=max_temp,
        stats=bus.stats(),
    )


def command_servo_pose(
    bus: ServoBusBackend,
    *,
    pose: PoseName,
    time_ms: int = 1500,
    execute: bool = False,
    enable_torque: bool = False,
    out: TextIO = sys.stdout,
) -> ServoPoseResult:
    """Preview or execute a synchronized move to Argo's ``home`` or ``crouch`` pose."""
    cfg = bus.config
    targets_list = cfg.home_angles_deg if pose == "home" else cfg.crouch_angles_deg
    snapshots = bus.inspect_all()

    current_deg: dict[int, float] = {}
    targets_deg: dict[int, float] = {}
    errors: list[str] = []
    torque_off_ids: list[int] = []
    max_delta = 0.0

    print(
        f"=== Argo Servo Pose: {pose.upper()} ({'EXECUTE' if execute else 'DRY RUN'}) ===",
        file=out,
    )
    print(f"Duration: {time_ms} ms", file=out)
    print(f"{'ID':>3s}  {'Joint':<18s} {'Current':>8s} {'Target':>8s} {'Delta':>8s} {'Trq':>4s}", file=out)
    print("-" * 58, file=out)

    for j, snap, target in zip(cfg.joints, snapshots, targets_list, strict=True):
        targets_deg[j.servo_id] = target
        current_deg[j.servo_id] = snap.angle_deg
        delta = target - snap.angle_deg if (snap.online and math.isfinite(snap.angle_deg)) else math.nan
        if math.isfinite(delta):
            max_delta = max(max_delta, abs(delta))

        trq_str = ("ON" if snap.torque_enabled else "OFF") if snap.online else "OFFLINE"
        print(
            f"{j.servo_id:3d}  {j.name:<18s} {_fmt_angle(snap.angle_deg)}° "
            f"{target:6.1f}° {_fmt_delta(delta)}° {trq_str:>4s}",
            file=out,
        )

        if not snap.online:
            errors.append(f"Servo {j.servo_id} ({j.name}) is offline")
            continue
        if snap.motor_mode:
            errors.append(f"Servo {j.servo_id} ({j.name}) is in continuous motor mode")
        if not (j.min_deg <= target <= j.max_deg):
            errors.append(
                f"Servo {j.servo_id} ({j.name}) target {target:.1f}° outside config "
                f"limits [{j.min_deg:.1f}, {j.max_deg:.1f}]°"
            )
        hw_lo, hw_hi = snap.angle_limits_deg
        if math.isfinite(hw_lo) and math.isfinite(hw_hi) and not (hw_lo <= target <= hw_hi):
            errors.append(
                f"Servo {j.servo_id} ({j.name}) target {target:.1f}° outside hardware "
                f"limits [{hw_lo:.1f}, {hw_hi:.1f}]°"
            )
        if not snap.torque_enabled:
            torque_off_ids.append(j.servo_id)

    if not execute:
        print(
            f"\nDry run only (max delta={max_delta:.1f}°). Pass --execute with the robot supported to move.",
            file=out,
        )
        return ServoPoseResult(
            pose=pose,
            executed=False,
            time_ms=time_ms,
            targets_deg=targets_deg,
            current_deg=current_deg,
            max_delta_deg=max_delta,
        )

    if errors:
        raise RuntimeError("Preflight failed:\n  - " + "\n  - ".join(errors))
    if torque_off_ids and not enable_torque:
        raise RuntimeError(
            f"Servos {torque_off_ids} have torque OFF. Support the robot and pass "
            "--enable-torque (or run `argo-setup servo torque --on`) before moving."
        )

    if enable_torque:
        bus.set_torque(True)
    bus.move_sync_deg(targets_list, time_ms=time_ms, start=True)
    print(f"\nSent synchronized {pose} pose move over {time_ms} ms.", file=out)

    return ServoPoseResult(
        pose=pose,
        executed=True,
        time_ms=time_ms,
        targets_deg=targets_deg,
        current_deg=current_deg,
        max_delta_deg=max_delta,
    )


def jog_servo(
    bus: ServoBusBackend,
    servo_id: int,
    *,
    target_deg: float | None = None,
    delta_deg: float | None = None,
    time_ms: int = 600,
    execute: bool = False,
    enable_torque: bool = False,
    out: TextIO = sys.stdout,
) -> ServoJogResult:
    """Preview or execute a safe single-servo jog (by absolute target or signed delta)."""
    if (target_deg is None) == (delta_deg is None):
        raise ValueError("Specify exactly one of target_deg or delta_deg.")

    j = bus.config.joint_by_id(servo_id)
    snapshots = {s.servo_id: s for s in bus.inspect_all()}
    snap = snapshots[servo_id]
    if not snap.online or not math.isfinite(snap.angle_deg):
        raise RuntimeError(f"Servo {servo_id} ({j.name}) is offline or angle unreadable.")
    if snap.motor_mode:
        raise RuntimeError(f"Servo {servo_id} ({j.name}) is in continuous motor mode.")

    computed_target = float(target_deg) if target_deg is not None else snap.angle_deg + float(delta_deg)
    computed_delta = computed_target - snap.angle_deg

    if not (j.min_deg <= computed_target <= j.max_deg):
        raise ValueError(
            f"Servo {servo_id} ({j.name}) target {computed_target:.1f}° outside config "
            f"limits [{j.min_deg:.1f}, {j.max_deg:.1f}]°"
        )
    hw_lo, hw_hi = snap.angle_limits_deg
    if math.isfinite(hw_lo) and math.isfinite(hw_hi) and not (hw_lo <= computed_target <= hw_hi):
        raise ValueError(
            f"Servo {servo_id} ({j.name}) target {computed_target:.1f}° outside hardware "
            f"limits [{hw_lo:.1f}, {hw_hi:.1f}]°"
        )

    print(
        f"Servo {servo_id} ({j.name}, sign={j.sign:+d}): "
        f"{snap.angle_deg:.1f}° -> {computed_target:.1f}° "
        f"(delta={computed_delta:+.1f}°, time={time_ms} ms, "
        f"torque={'ON' if snap.torque_enabled else 'OFF'})",
        file=out,
    )

    if not execute:
        print("Dry run only — pass --execute to send jog command.", file=out)
        return ServoJogResult(
            servo_id=servo_id,
            joint_name=j.name,
            executed=False,
            time_ms=time_ms,
            current_deg=snap.angle_deg,
            target_deg=computed_target,
            delta_deg=computed_delta,
        )

    if not snap.torque_enabled and not enable_torque:
        raise RuntimeError(
            f"Servo {servo_id} ({j.name}) torque is OFF. Pass --enable-torque to enable it."
        )
    if enable_torque and not snap.torque_enabled:
        bus.set_torque(True, [servo_id])
    bus.move_single_deg(servo_id, computed_target, time_ms=time_ms)
    print(f"Sent move to {computed_target:.1f}° over {time_ms} ms.", file=out)

    return ServoJogResult(
        servo_id=servo_id,
        joint_name=j.name,
        executed=True,
        time_ms=time_ms,
        current_deg=snap.angle_deg,
        target_deg=computed_target,
        delta_deg=computed_delta,
    )


def capture_servo_pose(
    bus: ServoBusBackend,
    *,
    target: PoseName,
    out: TextIO = sys.stdout,
) -> dict[int, float]:
    """Read and return current physical angles for all 10 servos to record a pose."""
    cfg = bus.config
    angles = bus.read_angles_deg(poll_hardware=True)
    captured: dict[int, float] = {}
    bad: list[int] = []

    print(f"=== Captured Servo Pose ({target.upper()}) ===", file=out)
    for j, ang in zip(cfg.joints, angles, strict=True):
        if not math.isfinite(ang):
            bad.append(j.servo_id)
            continue
        rounded = round(float(ang), 2)
        captured[j.servo_id] = rounded
        ref = j.home_deg if target == "home" else j.crouch_deg
        print(
            f"  ID {j.servo_id:2d} ({j.name:<18s}): {rounded:6.2f}° "
            f"(was {ref:6.2f}°, diff {rounded - ref:+6.2f}°)",
            file=out,
        )

    if bad:
        raise RuntimeError(f"Failed to read valid angles for servo IDs: {bad}")
    return captured


def apply_servo_limits(
    bus: ServoBusBackend,
    *,
    apply_angle_limits: bool = False,
    vin_limits_mv: tuple[int, int] | None = None,
    max_temp_c: int | None = None,
    servo_ids: Sequence[int] | None = None,
    execute: bool = False,
    out: TextIO = sys.stdout,
) -> list[int]:
    """Preview or write hardware protection limits (angle, Vin, temp) to servos."""
    if not apply_angle_limits and vin_limits_mv is None and max_temp_c is None:
        raise ValueError("Specify at least one limit to apply (angle, Vin, or temp).")

    cfg = bus.config
    target_ids = list(servo_ids) if servo_ids is not None else cfg.servo_ids
    joints = [cfg.joint_by_id(sid) for sid in target_ids]

    print(
        f"=== Argo Servo Hardware Limits ({'EXECUTE' if execute else 'DRY RUN'}) ===",
        file=out,
    )
    for j in joints:
        parts: list[str] = []
        if apply_angle_limits:
            parts.append(f"angle=[{j.min_deg:.1f}, {j.max_deg:.1f}]°")
        if vin_limits_mv is not None:
            parts.append(f"vin=[{vin_limits_mv[0]}, {vin_limits_mv[1]}] mV")
        if max_temp_c is not None:
            parts.append(f"temp<={max_temp_c}°C")
        print(f"  ID {j.servo_id:2d} ({j.name:<18s}): {', '.join(parts)}", file=out)

    if not execute:
        print("\nDry run only — pass --execute to write EEPROM protection limits.", file=out)
        return target_ids

    for j in joints:
        if apply_angle_limits:
            bus.set_angle_limits(j.servo_id, j.min_deg, j.max_deg)
        if vin_limits_mv is not None:
            bus.set_vin_limits(j.servo_id, vin_limits_mv[0], vin_limits_mv[1])
        if max_temp_c is not None:
            bus.set_temp_limit(j.servo_id, max_temp_c)

    print(f"\nUpdated hardware limits on {len(joints)} servos.", file=out)
    return target_ids
