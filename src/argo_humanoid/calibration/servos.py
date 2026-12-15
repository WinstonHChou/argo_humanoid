"""Hiwonder servo bus probe, verification, monitoring, and safe pose/limit workflows."""

from __future__ import annotations

import contextlib
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, TextIO

from ..ankle_kinematics import DEFAULT_ANKLE_KINEMATICS, AnkleKinematics
from ..servos.types import (
    ServoBusBackend,
    ServoBusStats,
    ServoRegisterSnapshot,
)
from ..usd_limits import (
    COUPLED_ANKLE_JOINTS,
    ServoUsdLimitPlan,
    load_usd_joint_limits,
    plan_usd_servo_limits,
)
from .imu import VerificationCheck

PoseName = Literal["home", "crouch"]
HomeMode = Literal["all", "step"]
AnkleLeg = Literal["both", "right", "left"]
_OFFSET_MIN_DEG = -30.0
_OFFSET_MAX_DEG = 30.0
_TICK_DEG = 0.24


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
class ServoCommsDiagnosisReport:
    """Result of read-only USB CDC-ACM, host timer, and bus-soak communication diagnosis."""

    passed: bool
    device: str
    baudrate: int
    read_timeout_ms: int
    adapter_hint: str
    sysfs_info: dict[str, str]
    host_sleep_p95_overshoot_ms: float
    host_sleep_max_overshoot_ms: float
    polls: int
    elapsed_s: float
    poll_p50_ms: float | None
    poll_p95_ms: float | None
    poll_p99_ms: float | None
    poll_max_ms: float | None
    timeouts: int
    checksum_errors: int
    io_errors: int
    echo_drops: int
    drops_by_id: dict[str, int]
    max_drops_in_poll: int
    correlated_polls_ge3: int
    severe_polls_gt50ms: int
    initial_min_vin_mv: int | None
    initial_max_vin_mv: int | None
    final_min_vin_mv: int | None
    final_max_vin_mv: int | None
    max_temp_c: int | None
    torque_enabled_ids: list[int]
    burst_events: list[dict[str, object]] = field(default_factory=list)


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


def _read_sysfs_text(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        return text if text else None
    except OSError:
        return None


def _inspect_linux_serial_device(device_path: str) -> dict[str, str]:
    """Collect best-effort Linux USB CDC-ACM / serial sysfs diagnostics (read-only)."""
    info: dict[str, str] = {}
    usbcore_auto = _read_sysfs_text(Path("/sys/module/usbcore/parameters/autosuspend"))
    if usbcore_auto is not None:
        info["usbcore_autosuspend_s"] = usbcore_auto

    dev = Path(device_path)
    tty_name = dev.name
    if dev.exists():
        with contextlib.suppress(OSError):
            resolved = dev.resolve()
            info["resolved_device"] = str(resolved)
            tty_name = resolved.name

    tty_sys = Path("/sys/class/tty") / tty_name / "device"
    if not tty_sys.exists():
        return info

    try:
        iface_dir = tty_sys.resolve()
    except OSError:
        return info

    info["sysfs_interface"] = iface_dir.name
    driver_link = iface_dir / "driver"
    if driver_link.is_symlink():
        with contextlib.suppress(OSError):
            info["driver"] = driver_link.resolve().name

    # Walk parent directories to find the owning USB device (has idVendor / idProduct)
    usb_dir: Path | None = None
    for candidate in (iface_dir, *iface_dir.parents):
        if (candidate / "idVendor").exists() and (candidate / "idProduct").exists():
            usb_dir = candidate
            break

    if usb_dir is not None:
        info["usb_bus_path"] = usb_dir.name
        for attr, key in (
            ("idVendor", "usb_vid"),
            ("idProduct", "usb_pid"),
            ("manufacturer", "usb_manufacturer"),
            ("product", "usb_product"),
            ("speed", "usb_speed_mbps"),
            ("bMaxPower", "usb_max_power"),
            ("power/control", "usb_power_control"),
            ("power/autosuspend_delay_ms", "usb_autosuspend_delay_ms"),
            ("power/runtime_status", "usb_runtime_status"),
        ):
            val = _read_sysfs_text(usb_dir / attr)
            if val is not None:
                info[key] = val

    return info


def _percentile(sorted_vals: Sequence[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(idx)
    hi = min(len(sorted_vals) - 1, math.ceil(idx))
    frac = idx - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _measure_host_sleep_jitter_ms(samples: int = 30, interval_ms: float = 10.0) -> tuple[float, float]:
    """Measure Linux scheduler overshoot on short sleeps to separate host stalls from bus stalls."""
    if samples <= 0:
        return (0.0, 0.0)
    interval_s = interval_ms / 1000.0
    overshoots: list[float] = []
    for _ in range(samples):
        t0 = time.monotonic()
        time.sleep(interval_s)
        dt_ms = (time.monotonic() - t0) * 1000.0
        overshoots.append(max(0.0, dt_ms - interval_ms))
    overshoots.sort()
    p95 = _percentile(overshoots, 95.0) or 0.0
    return (p95, overshoots[-1])


def diagnose_servo_bus(
    bus: ServoBusBackend,
    *,
    duration_s: float = 60.0,
    hz: float = 30.0,
    jitter_samples: int = 30,
    out: TextIO = sys.stdout,
) -> ServoCommsDiagnosisReport:
    """Read-only USB CDC-ACM, host timer, and high-rate servo bus soak diagnostic.

    Never enables torque or sends any motion commands. Run with torque OFF to separate
    USB CDC-ACM / cable / BusLinker / host issues from motor-load / power-rail issues.
    """
    cfg = bus.config
    hint = bus.last_hint()
    sysfs_info = _inspect_linux_serial_device(cfg.device)

    print("=== Argo Servo Communication Diagnosis (read-only) ===", file=out)
    print(
        f"Bus:        {cfg.device} @ {cfg.baudrate} baud "
        f"(read_timeout={cfg.read_timeout_ms} ms, max_retries={cfg.max_retries}, "
        f"low_latency={cfg.low_latency})",
        file=out,
    )
    if hint:
        print(f"Adapter:    {hint}", file=out)
    if sysfs_info:
        vid_pid = (
            f"{sysfs_info.get('usb_vid', '?')}:{sysfs_info.get('usb_pid', '?')}"
            if "usb_vid" in sysfs_info
            else "n/a"
        )
        print(
            f"USB sysfs:  driver={sysfs_info.get('driver', 'n/a')}  vid:pid={vid_pid}  "
            f"speed={sysfs_info.get('usb_speed_mbps', 'n/a')} Mbps  "
            f"power/control={sysfs_info.get('usb_power_control', 'n/a')}  "
            f"autosuspend_ms={sysfs_info.get('usb_autosuspend_delay_ms', 'n/a')}  "
            f"usbcore.autosuspend={sysfs_info.get('usbcore_autosuspend_s', 'n/a')}",
            file=out,
        )
        if "usb_product" in sysfs_info or "usb_manufacturer" in sysfs_info:
            print(
                f"USB device: {sysfs_info.get('usb_manufacturer', '')} "
                f"{sysfs_info.get('usb_product', '')} ({sysfs_info.get('usb_bus_path', '')})".strip(),
                file=out,
            )
        if sysfs_info.get("usb_power_control") == "auto":
            print(
                "  [WARN] USB power/control is 'auto' (autosuspend enabled on this USB device).",
                file=out,
            )

    p95_jit, max_jit = _measure_host_sleep_jitter_ms(samples=jitter_samples, interval_ms=10.0)
    print(
        f"Host timer: 10 ms sleep overshoot p95={p95_jit:.2f} ms, max={max_jit:.2f} ms "
        f"({jitter_samples} samples)",
        file=out,
    )

    init_snaps = bus.inspect_all()
    torque_on_ids = [s.servo_id for s in init_snaps if s.online and s.torque_enabled]
    init_vins = [s.vin_mv for s in init_snaps if s.online and s.vin_mv > 0]
    init_temps = [s.temp_c for s in init_snaps if s.online and s.temp_c > 0]
    init_min_vin = min(init_vins) if init_vins else None
    init_max_vin = max(init_vins) if init_vins else None
    max_temp: int | None = max(init_temps) if init_temps else None
    online_count = sum(1 for s in init_snaps if s.online)
    print(
        f"Initial:    {online_count}/{len(init_snaps)} online, "
        f"Vin={f'{init_min_vin / 1000.0:.2f}..{init_max_vin / 1000.0:.2f} V' if init_min_vin is not None and init_max_vin is not None else 'N/A'}, "
        f"Tmax={f'{max_temp} C' if max_temp is not None else 'N/A'}, "
        f"torque_ON_ids={torque_on_ids}",
        file=out,
    )
    if torque_on_ids:
        print(
            "  [NOTE] Some servos have torque ON; run with torque OFF to isolate USB/BusLinker from motor load.",
            file=out,
        )

    print(
        f"\nStarting read-only {hz:.1f} Hz bus soak for {duration_s:.1f} s "
        "(same 10-servo read_angles path as 30 Hz RL loop; Ctrl+C to stop)...",
        file=out,
        flush=True,
    )

    period_s = 1.0 / max(1.0, hz)
    drops_by_id: dict[str, int] = {str(j.servo_id): 0 for j in cfg.joints}
    poll_times_ms: list[float] = []
    burst_events: list[dict[str, object]] = []
    max_drops_in_poll = 0
    correlated_polls_ge3 = 0
    severe_polls_gt50ms = 0
    polls = 0

    s0 = bus.stats()
    prev_s = s0
    start_t = time.monotonic()
    next_progress_t = start_t + 10.0

    try:
        while True:
            loop_t0 = time.monotonic()
            elapsed = loop_t0 - start_t
            if elapsed >= duration_s:
                break

            t_read0 = time.monotonic()
            angles = bus.read_angles_deg(poll_hardware=True)
            poll_ms = (time.monotonic() - t_read0) * 1000.0
            cur_s = bus.stats()

            polls += 1
            poll_times_ms.append(poll_ms)

            failed_ids = [
                j.servo_id
                for j, a in zip(cfg.joints, angles, strict=True)
                if not math.isfinite(a)
            ]
            n_drops = len(failed_ids)
            for sid in failed_ids:
                drops_by_id[str(sid)] += 1
            if n_drops > max_drops_in_poll:
                max_drops_in_poll = n_drops
            if n_drops >= 3:
                correlated_polls_ge3 += 1
            if poll_ms > 50.0:
                severe_polls_gt50ms += 1

            d_to = cur_s.timeouts - prev_s.timeouts
            d_cs = cur_s.checksum_errors - prev_s.checksum_errors
            d_io = cur_s.io_errors - prev_s.io_errors
            d_ec = cur_s.echo_drops - prev_s.echo_drops
            prev_s = cur_s

            if n_drops >= 3 or poll_ms > 50.0:
                telem = bus.read_telemetry()
                vin_map = {t.servo_id: t.vin_mv for t in telem if t.valid and t.vin_mv > 0}
                for t in telem:
                    if t.valid and t.temp_c > 0:
                        max_temp = t.temp_c if max_temp is None else max(max_temp, t.temp_c)
                vin_summary = (
                    f"{min(vin_map.values()) / 1000.0:.2f}..{max(vin_map.values()) / 1000.0:.2f} V"
                    if vin_map
                    else "N/A"
                )
                print(
                    f"  [BURST] t={elapsed:6.2f}s poll={polls} read={poll_ms:6.2f} ms "
                    f"drops={n_drops} ids={failed_ids} "
                    f"(d_to={d_to}, d_csum={d_cs}, d_io={d_io}, d_echo={d_ec}) "
                    f"post_Vin={vin_summary}",
                    file=out,
                    flush=True,
                )
                burst_events.append(
                    {
                        "elapsed_s": round(elapsed, 3),
                        "poll": polls,
                        "poll_ms": round(poll_ms, 3),
                        "failed_ids": failed_ids,
                        "d_timeouts": d_to,
                        "d_checksum_errors": d_cs,
                        "d_io_errors": d_io,
                        "d_echo_drops": d_ec,
                        "post_vin_mv": vin_map,
                    }
                )
                prev_s = bus.stats()
            elif loop_t0 >= next_progress_t and duration_s >= 20.0:
                next_progress_t = loop_t0 + 10.0
                total_drops = sum(drops_by_id.values())
                print(
                    f"  t={elapsed:5.1f}s/{duration_s:.0f}s  polls={polls}  "
                    f"drops={total_drops}  corr>=3={correlated_polls_ge3}  >50ms={severe_polls_gt50ms}",
                    file=out,
                    flush=True,
                )

            sleep_s = period_s - (time.monotonic() - loop_t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        print("\nDiagnosis interrupted by user.", file=out)

    elapsed_s = time.monotonic() - start_t
    s1 = bus.stats()
    timeouts = s1.timeouts - s0.timeouts
    checksum_errors = s1.checksum_errors - s0.checksum_errors
    io_errors = s1.io_errors - s0.io_errors
    echo_drops = s1.echo_drops - s0.echo_drops

    final_telem = bus.read_telemetry()
    final_vins = [t.vin_mv for t in final_telem if t.valid and t.vin_mv > 0]
    final_temps = [t.temp_c for t in final_telem if t.valid and t.temp_c > 0]
    final_min_vin = min(final_vins) if final_vins else None
    final_max_vin = max(final_vins) if final_vins else None
    if final_temps:
        hi_t = max(final_temps)
        max_temp = hi_t if max_temp is None else max(max_temp, hi_t)

    sorted_ms = sorted(poll_times_ms)
    p50 = _percentile(sorted_ms, 50.0)
    p95 = _percentile(sorted_ms, 95.0)
    p99 = _percentile(sorted_ms, 99.0)
    pmax = sorted_ms[-1] if sorted_ms else None

    passed = (
        polls > 0
        and online_count == len(init_snaps)
        and correlated_polls_ge3 == 0
        and severe_polls_gt50ms == 0
    )

    print("\n--- Servo Communication Diagnosis Summary ---", file=out)
    print(f"Polls:            {polls} in {elapsed_s:.2f} s", file=out)
    if p50 is not None and p95 is not None and p99 is not None and pmax is not None:
        print(
            f"Poll latency:     p50={p50:.2f} ms  p95={p95:.2f} ms  p99={p99:.2f} ms  max={pmax:.2f} ms",
            file=out,
        )
    print(
        f"Bus errors:       timeouts={timeouts}  csum_err={checksum_errors}  "
        f"io_err={io_errors}  echo_drops={echo_drops}",
        file=out,
    )
    print(
        f"Screening:        max_drops/poll={max_drops_in_poll}  "
        f"correlated(>=3)={correlated_polls_ge3}  severe(>50ms)={severe_polls_gt50ms}",
        file=out,
    )
    drop_nonzero = {k: v for k, v in drops_by_id.items() if v > 0}
    print(f"Drops by ID:      {drop_nonzero if drop_nonzero else 'none'}", file=out)
    print(
        f"Final Vin/Temp:   "
        f"{f'{final_min_vin / 1000.0:.2f}..{final_max_vin / 1000.0:.2f} V' if final_min_vin is not None and final_max_vin is not None else 'N/A'}, "
        f"Tmax={f'{max_temp} C' if max_temp is not None else 'N/A'}",
        file=out,
    )
    print(f"Comms soak gate:  {'PASS' if passed else 'FAIL'}", file=out)

    return ServoCommsDiagnosisReport(
        passed=passed,
        device=cfg.device,
        baudrate=cfg.baudrate,
        read_timeout_ms=cfg.read_timeout_ms,
        adapter_hint=hint,
        sysfs_info=sysfs_info,
        host_sleep_p95_overshoot_ms=p95_jit,
        host_sleep_max_overshoot_ms=max_jit,
        polls=polls,
        elapsed_s=elapsed_s,
        poll_p50_ms=p50,
        poll_p95_ms=p95,
        poll_p99_ms=p99,
        poll_max_ms=pmax,
        timeouts=timeouts,
        checksum_errors=checksum_errors,
        io_errors=io_errors,
        echo_drops=echo_drops,
        drops_by_id=drops_by_id,
        max_drops_in_poll=max_drops_in_poll,
        correlated_polls_ge3=correlated_polls_ge3,
        severe_polls_gt50ms=severe_polls_gt50ms,
        initial_min_vin_mv=init_min_vin,
        initial_max_vin_mv=init_max_vin,
        final_min_vin_mv=final_min_vin,
        final_max_vin_mv=final_max_vin,
        max_temp_c=max_temp,
        torque_enabled_ids=torque_on_ids,
        burst_events=burst_events,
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


@dataclass
class ServoHomeEntry:
    """Per-servo result from manual homing calibration."""

    servo_id: int
    joint_name: str
    measured_deg: float
    old_offset_deg: float
    new_offset_deg: float
    readback_deg: float | None
    out_of_range: bool
    skipped: bool
    applied_ram: bool
    saved_eeprom: bool
    note: str = ""


@dataclass
class ServoHomeCalibrationResult:
    """Summary returned by ``calibrate_servo_homing``."""

    target_deg: float
    mode: HomeMode
    reset: bool
    dry_run: bool
    aborted: bool
    saved_eeprom: bool
    entries: list[ServoHomeEntry]
    confirmed_angles_deg: dict[int, float] = field(default_factory=dict)
    torque_disabled_on_exit: bool = False


def _quantize_offset_deg(offset_deg: float) -> float:
    return round(round(offset_deg / _TICK_DEG) * _TICK_DEG, 2)


def _read_angle_map(bus: ServoBusBackend) -> dict[int, float]:
    angles = bus.read_angles_deg(poll_hardware=True)
    return {
        j.servo_id: float(ang)
        for j, ang in zip(bus.config.joints, angles, strict=True)
    }


def _print_homing_live_table(
    bus: ServoBusBackend,
    target_ids: Sequence[int],
    old_offsets: dict[int, float],
    target_deg: float,
    out: TextIO,
) -> dict[int, float]:
    angle_map = _read_angle_map(bus)
    print(
        f"{'ID':>3s}  {'Joint':<18s} {'Current':>8s} {'dTarget':>8s} {'OldOff':>7s} {'EstNewOff':>9s}",
        file=out,
    )
    print("-" * 64, file=out)
    for sid in target_ids:
        j = bus.config.joint_by_id(sid)
        ang = angle_map.get(sid, math.nan)
        old_off = old_offsets[sid]
        delta = ang - target_deg if math.isfinite(ang) else math.nan
        est = _quantize_offset_deg(old_off + delta) if math.isfinite(delta) else math.nan
        est_s = f"{est:+7.2f}°" if math.isfinite(est) else "    NaN "
        warn = "  [>30°!]" if (math.isfinite(est) and abs(est) > _OFFSET_MAX_DEG) else ""
        print(
            f"{sid:3d}  {j.name:<18s} {_fmt_angle(ang)}° {_fmt_delta(delta)}° "
            f"{old_off:+6.1f}° {est_s}{warn}",
            file=out,
        )
    return angle_map


def _calibrate_single_home_entry(
    bus: ServoBusBackend,
    *,
    servo_id: int,
    joint_name: str,
    measured: float,
    old_off: float,
    target_deg: float,
    reset: bool,
    dry_run: bool,
) -> tuple[ServoHomeEntry, float | None]:
    """Compute, optionally apply in RAM (while torque is OFF), and verify one servo's offset."""
    if not math.isfinite(measured):
        return (
            ServoHomeEntry(
                servo_id=servo_id,
                joint_name=joint_name,
                measured_deg=measured,
                old_offset_deg=old_off,
                new_offset_deg=old_off,
                readback_deg=None,
                out_of_range=True,
                skipped=False,
                applied_ram=False,
                saved_eeprom=False,
                note="invalid angle reading",
            ),
            None,
        )

    if reset:
        cand_plus = 0.0
        cand_minus = 0.0
        delta = 0.0
    else:
        delta = measured - target_deg
        cand_plus = _quantize_offset_deg(old_off + delta)
        cand_minus = _quantize_offset_deg(old_off - delta)

    in_range_plus = _OFFSET_MIN_DEG <= cand_plus <= _OFFSET_MAX_DEG
    in_range_minus = _OFFSET_MIN_DEG <= cand_minus <= _OFFSET_MAX_DEG

    if not in_range_plus and not in_range_minus:
        return (
            ServoHomeEntry(
                servo_id=servo_id,
                joint_name=joint_name,
                measured_deg=measured,
                old_offset_deg=old_off,
                new_offset_deg=cand_plus,
                readback_deg=None,
                out_of_range=True,
                skipped=False,
                applied_ram=False,
                saved_eeprom=False,
                note="EXCEEDS ±30° firmware trim — re-index servo horn on spline",
            ),
            None,
        )

    chosen = cand_plus if in_range_plus else cand_minus
    readback: float | None = None
    applied_ram = False
    note = "dry-run" if dry_run else ("reset to 0°" if reset else "ok")
    writable_offset: float | None = None

    if not dry_run:
        bus.set_angle_offset(servo_id, chosen, permanent=False)
        applied_ram = True
        rb1 = _read_angle_map(bus).get(servo_id, math.nan)
        readback = rb1 if math.isfinite(rb1) else None

        # Auto-verify firmware offset sign while torque is OFF (shaft stationary):
        # if the error grew instead of shrinking toward target_deg, try the opposite sign.
        if (
            not reset
            and readback is not None
            and abs(delta) >= 1.0
            and abs(readback - target_deg) > abs(delta) + 0.5
            and in_range_minus
            and chosen != cand_minus
        ):
            bus.set_angle_offset(servo_id, cand_minus, permanent=False)
            rb2 = _read_angle_map(bus).get(servo_id, math.nan)
            if math.isfinite(rb2) and abs(rb2 - target_deg) < abs(readback - target_deg):
                chosen = cand_minus
                readback = rb2
                note = "ok (auto-matched inverted offset sign)"
            else:
                bus.set_angle_offset(servo_id, chosen, permanent=False)
                rb3 = _read_angle_map(bus).get(servo_id, math.nan)
                readback = rb3 if math.isfinite(rb3) else readback
        elif (
            not reset
            and readback is not None
            and abs(delta) >= 1.0
            and abs(readback - measured) < 0.3
        ):
            note = "RAM set (firmware pos_read ignores offset; verify with --home)"

        writable_offset = chosen

    return (
        ServoHomeEntry(
            servo_id=servo_id,
            joint_name=joint_name,
            measured_deg=measured,
            old_offset_deg=old_off,
            new_offset_deg=chosen,
            readback_deg=readback,
            out_of_range=False,
            skipped=False,
            applied_ram=applied_ram,
            saved_eeprom=False,
            note=note,
        ),
        writable_offset,
    )


def _move_servos_to_home(
    bus: ServoBusBackend,
    servo_ids: Sequence[int],
    target_deg: float,
    time_ms: int,
) -> None:
    """Enable torque on ``servo_ids`` and smoothly move them to ``target_deg`` (RAM home)."""
    ids = list(servo_ids)
    if not ids:
        return
    bus.set_torque(True, ids)
    if ids == bus.config.servo_ids:
        bus.move_sync_deg([target_deg] * len(ids), time_ms=time_ms, start=True)
    else:
        for sid in ids:
            bus.move_single_deg(sid, target_deg, time_ms=time_ms)
    if time_ms > 0:
        time.sleep(time_ms / 1000.0 + 0.12)


def _confirm_home_pose(
    bus: ServoBusBackend,
    online_ids: Sequence[int],
    target_deg: float,
    move_time_ms: int,
    ram_offsets: dict[int, float],
    out: TextIO,
) -> dict[int, float]:
    """Move all online servos to ``target_deg`` and print live position confirmation table."""
    print(
        f"\n=== Homing Pose Confirmation (moving {len(online_ids)} servo(s) to {target_deg:.1f}° "
        f"over {move_time_ms} ms) ===",
        file=out,
    )
    _move_servos_to_home(bus, online_ids, target_deg, move_time_ms)
    angle_map = _read_angle_map(bus)
    confirmed: dict[int, float] = {}

    print(
        f"{'ID':>3s}  {'Joint':<18s} {'Target':>8s} {'Measured':>8s} {'Error':>8s} {'RAMOff':>8s}",
        file=out,
    )
    print("-" * 64, file=out)
    for sid in online_ids:
        j = bus.config.joint_by_id(sid)
        ang = angle_map.get(sid, math.nan)
        confirmed[sid] = ang
        err = ang - target_deg if math.isfinite(ang) else math.nan
        off = ram_offsets.get(sid, 0.0)
        print(
            f"{sid:3d}  {j.name:<18s} {target_deg:7.1f}° {_fmt_angle(ang)}° "
            f"{_fmt_delta(err)}° {off:+7.2f}°",
            file=out,
        )
    return confirmed


def calibrate_servo_homing(
    bus: ServoBusBackend,
    *,
    servo_ids: Sequence[int] | None = None,
    target_deg: float = 120.0,
    mode: HomeMode = "all",
    hold_others: bool = True,
    move_time_ms: int = 1000,
    reset: bool = False,
    dry_run: bool = False,
    permanent: bool = False,
    auto_confirm: bool = False,
    prompt_fn: Callable[[str], str] = input,
    out: TextIO = sys.stdout,
) -> ServoHomeCalibrationResult:
    """Manually calibrate Hiwonder middle offsets so the placed pose equals ``target_deg`` (120°).

    Workflow:
    1. Verifies all targeted servos are online and reads their existing EEPROM angle offsets.
    2. In ``mode="all"`` (or ``reset=True``), disables torque on all targeted servos so the
       robot can be positioned freely by hand.
       In ``mode="step"`` with ``hold_others=True`` (default), enables torque on every OTHER
       online servo, moves them smoothly to their RAM homing position (``target_deg``), and
       disables torque ONLY on the currently active servo so you can clearly identify and align
       it against the straight robot. After each servo is captured, its RAM offset is written
       while limp, and it is locked back at ``target_deg`` before moving to the next servo.
    3. Unless ``dry_run=True``, moves all online servos to ``target_deg`` with torque ON so you
       can visually confirm every servo is physically at the right homing position before
       committing offsets permanently to EEPROM (``kSaveAngleOffset``).
    4. Always disables torque on all online servos before returning (including on abort or
       ``Ctrl+C``).
    """
    if not (0.0 <= target_deg <= 240.0):
        raise ValueError(f"target_deg must be in [0, 240], got {target_deg}")
    if move_time_ms < 0 or move_time_ms > 10_000:
        raise ValueError(f"move_time_ms must be in [0, 10000], got {move_time_ms}")

    cfg = bus.config
    target_ids = list(servo_ids) if servo_ids is not None else cfg.servo_ids
    if not target_ids:
        raise ValueError("No target servos specified.")

    # Validate IDs exist in config
    for sid in target_ids:
        cfg.joint_by_id(sid)

    snaps_by_id = {s.servo_id: s for s in bus.inspect_all()}
    offline = [sid for sid in target_ids if not snaps_by_id[sid].online]
    if offline:
        raise RuntimeError(
            f"Cannot calibrate homing: servo(s) {offline} are offline. "
            "Check wiring/power and run `argo-setup servo probe`."
        )

    online_ids = [j.servo_id for j in cfg.joints if snaps_by_id[j.servo_id].online]
    all_old_offsets = {
        sid: (
            float(snaps_by_id[sid].angle_offset_deg)
            if math.isfinite(snaps_by_id[sid].angle_offset_deg)
            else 0.0
        )
        for sid in online_ids
    }
    old_offsets = {sid: all_old_offsets[sid] for sid in target_ids}
    ram_offsets = dict(all_old_offsets)

    step_hold = (mode == "step") and (not reset) and hold_others
    action_hdr = (
        "RESET OFFSETS TO 0°"
        if reset
        else f"MANUAL HOMING -> {target_deg:.1f}° ({mode.upper()})"
    )
    print(f"=== Argo Servo Homing Calibration: {action_hdr} ===", file=out)

    entries: list[ServoHomeEntry] = []
    writable: list[tuple[int, float]] = []
    confirmed_angles: dict[int, float] = {}
    torque_may_be_on = any(snaps_by_id[sid].torque_enabled for sid in online_ids)
    torque_off_done = False

    def _release_all_torque(*, prompt_user: bool) -> None:
        nonlocal torque_may_be_on, torque_off_done
        if torque_may_be_on and prompt_user and not auto_confirm:
            prompt_fn(
                "\nSupport the robot — press [Enter] to turn OFF torque on all servos and exit: "
            )
        bus.set_torque(False, online_ids)
        torque_may_be_on = False
        torque_off_done = True
        print(f"Torque DISABLED on all {len(online_ids)} online servo(s).", file=out)

    try:
        if reset or mode == "all":
            # Disable torque across all online servos before manual positioning or reset.
            bus.set_torque(False, online_ids)
            torque_may_be_on = False
            torque_off_done = True
            print(
                f"Torque DISABLED on {len(online_ids)} online servo(s). "
                "Support the robot — all joints are now limp.\n",
                file=out,
            )

            captured: dict[int, float] = {}
            if reset:
                angle_map = _read_angle_map(bus)
                for sid in target_ids:
                    captured[sid] = angle_map[sid]
            else:
                angle_map = _print_homing_live_table(bus, target_ids, old_offsets, target_deg, out)
                if auto_confirm:
                    for sid in target_ids:
                        captured[sid] = angle_map[sid]
                else:
                    print(
                        f"\nManually rotate each servo to its desired {target_deg:.1f}° homing pose.",
                        file=out,
                    )
                    while True:
                        resp = prompt_fn(
                            "Press [Enter] to capture pose, 'r' + Enter to refresh readings, or 'q' to abort: "
                        ).strip().lower()
                        if resp == "q":
                            print("Aborted — no servo offsets were modified.", file=out)
                            return ServoHomeCalibrationResult(
                                target_deg=target_deg,
                                mode=mode,
                                reset=reset,
                                dry_run=dry_run,
                                aborted=True,
                                saved_eeprom=False,
                                entries=[],
                                torque_disabled_on_exit=True,
                            )
                        angle_map = _print_homing_live_table(
                            bus, target_ids, old_offsets, target_deg, out
                        )
                        if resp == "":
                            for sid in target_ids:
                                captured[sid] = angle_map[sid]
                            break

            for sid in target_ids:
                j = cfg.joint_by_id(sid)
                entry, chosen = _calibrate_single_home_entry(
                    bus,
                    servo_id=sid,
                    joint_name=j.name,
                    measured=captured[sid],
                    old_off=old_offsets[sid],
                    target_deg=target_deg,
                    reset=reset,
                    dry_run=dry_run,
                )
                entries.append(entry)
                if chosen is not None:
                    writable.append((sid, chosen))
                    ram_offsets[sid] = chosen
        else:
            # Step-by-step per-joint capture
            if step_hold:
                print(
                    f"Stepping through {len(target_ids)} servo(s): all other online servos will "
                    f"enable torque and hold at their RAM homing position ({target_deg:.1f}°) "
                    "while ONLY the active joint is released (torque OFF).",
                    file=out,
                )
                if not auto_confirm:
                    start_resp = prompt_fn(
                        f"Support the robot — press [Enter] to move other servos to {target_deg:.1f}° "
                        "home and begin (or 'q' to abort): "
                    ).strip().lower()
                    if start_resp == "q":
                        print("Aborted — no servo offsets were modified.", file=out)
                        _release_all_torque(prompt_user=False)
                        return ServoHomeCalibrationResult(
                            target_deg=target_deg,
                            mode=mode,
                            reset=reset,
                            dry_run=dry_run,
                            aborted=True,
                            saved_eeprom=False,
                            entries=[],
                            torque_disabled_on_exit=True,
                        )
            else:
                bus.set_torque(False, online_ids)
                torque_may_be_on = False
                torque_off_done = True
                print(
                    f"Torque DISABLED on {len(online_ids)} online servo(s). "
                    f"Stepping through each joint to calibrate to {target_deg:.1f}°.",
                    file=out,
                )

            lock_move_ms = min(move_time_ms, 500)
            for idx, sid in enumerate(target_ids):
                j = cfg.joint_by_id(sid)
                old_off = old_offsets[sid]

                if step_hold:
                    bus.set_torque(False, [sid])
                    if idx == 0:
                        others = [oid for oid in online_ids if oid != sid]
                        if others:
                            print(
                                f"Moving {len(others)} other online servo(s) to {target_deg:.1f}° "
                                f"RAM home over {move_time_ms} ms...",
                                file=out,
                            )
                            _move_servos_to_home(bus, others, target_deg, move_time_ms)
                            torque_may_be_on = True
                            torque_off_done = False
                    print(
                        f"\n>>> [{idx + 1}/{len(target_ids)}] Active servo ID {sid:2d} ({j.name}): "
                        f"torque OFF (all other servos held at {target_deg:.1f}° RAM home)",
                        file=out,
                    )
                else:
                    print(
                        f"\n>>> [{idx + 1}/{len(target_ids)}] Active servo ID {sid:2d} ({j.name})",
                        file=out,
                    )

                captured_ang: float | None = None
                skipped_joint = False
                while True:
                    ang = _read_angle_map(bus).get(sid, math.nan)
                    delta = ang - target_deg if math.isfinite(ang) else math.nan
                    est = _quantize_offset_deg(old_off + delta) if math.isfinite(delta) else math.nan
                    warn = "  [>30°!]" if (math.isfinite(est) and abs(est) > _OFFSET_MAX_DEG) else ""
                    print(
                        f"  ID {sid:2d} ({j.name}): current={_fmt_angle(ang)}° "
                        f"(delta={_fmt_delta(delta)}°, old_off={old_off:+.1f}°, est_new_off={est:+.2f}°){warn}",
                        file=out,
                    )
                    if auto_confirm:
                        captured_ang = ang
                        break
                    action_hint = f"capture & hold {target_deg:.1f}°" if step_hold else "capture"
                    resp = prompt_fn(
                        f"  [Enter]={action_hint} ID {sid}, 'r'=refresh, 's'=skip, 'q'=abort: "
                    ).strip().lower()
                    if resp == "q":
                        # Disable torque before rolling back RAM offsets so nothing jumps.
                        _release_all_torque(prompt_user=False)
                        if writable:
                            modified_ids = [msid for msid, _ in writable]
                            for msid in modified_ids:
                                bus.set_angle_offset(msid, old_offsets[msid], permanent=False)
                            print(
                                f"Aborted — restored original RAM offsets on servo(s) {modified_ids}.",
                                file=out,
                            )
                        else:
                            print("Aborted — no servo offsets were modified.", file=out)
                        return ServoHomeCalibrationResult(
                            target_deg=target_deg,
                            mode=mode,
                            reset=reset,
                            dry_run=dry_run,
                            aborted=True,
                            saved_eeprom=False,
                            entries=[],
                            torque_disabled_on_exit=True,
                        )
                    if resp == "s":
                        skipped_joint = True
                        break
                    if resp == "":
                        captured_ang = _read_angle_map(bus).get(sid, math.nan)
                        break

                if skipped_joint:
                    entries.append(
                        ServoHomeEntry(
                            servo_id=sid,
                            joint_name=j.name,
                            measured_deg=math.nan,
                            old_offset_deg=old_off,
                            new_offset_deg=old_off,
                            readback_deg=None,
                            out_of_range=False,
                            skipped=True,
                            applied_ram=False,
                            saved_eeprom=False,
                            note="skipped",
                        )
                    )
                    if step_hold:
                        _move_servos_to_home(bus, [sid], target_deg, lock_move_ms)
                        torque_may_be_on = True
                        torque_off_done = False
                        print(f"  Returned ID {sid:2d} to {target_deg:.1f}° RAM home (torque ON).", file=out)
                    continue

                assert captured_ang is not None
                # Apply RAM offset while THIS servo still has torque OFF (zero jump),
                # then lock it back at its RAM homing position (target_deg).
                entry, chosen = _calibrate_single_home_entry(
                    bus,
                    servo_id=sid,
                    joint_name=j.name,
                    measured=captured_ang,
                    old_off=old_off,
                    target_deg=target_deg,
                    reset=False,
                    dry_run=dry_run,
                )
                entries.append(entry)
                if chosen is not None:
                    writable.append((sid, chosen))
                    ram_offsets[sid] = chosen
                rb_msg = f", readback={entry.readback_deg:.1f}°" if entry.readback_deg is not None else ""
                print(
                    f"  Captured ID {sid:2d}: measured={_fmt_angle(entry.measured_deg)}° -> "
                    f"new_off={entry.new_offset_deg:+.2f}°{rb_msg} ({entry.note})",
                    file=out,
                )
                if step_hold:
                    _move_servos_to_home(bus, [sid], target_deg, lock_move_ms)
                    torque_may_be_on = True
                    torque_off_done = False
                    print(f"  Held ID {sid:2d} at {target_deg:.1f}° RAM home (torque ON).", file=out)

        # Print calibration summary table
        print(
            f"\n{'ID':>3s}  {'Joint':<18s} {'Measured':>8s} {'OldOff':>7s} "
            f"{'NewOff':>8s} {'Readback':>8s}  Status",
            file=out,
        )
        print("-" * 82, file=out)
        for e in entries:
            rb_s = f"{e.readback_deg:7.1f}°" if e.readback_deg is not None else "    n/a "
            print(
                f"{e.servo_id:3d}  {e.joint_name:<18s} {_fmt_angle(e.measured_deg)}° "
                f"{e.old_offset_deg:+6.1f}° {e.new_offset_deg:+7.2f}° {rb_s}  {e.note}",
                file=out,
            )

        out_of_range_ids = [e.servo_id for e in entries if e.out_of_range]
        if out_of_range_ids:
            print(
                f"\nWARNING: Servo(s) {out_of_range_ids} require > ±30° trim. "
                "Mechanically re-index the servo horn on the spline closer to 120°, then re-run.",
                file=out,
            )

        if dry_run:
            print("\nDry run only — no RAM or EEPROM offsets were written.", file=out)
            _release_all_torque(prompt_user=torque_may_be_on)
            return ServoHomeCalibrationResult(
                target_deg=target_deg,
                mode=mode,
                reset=reset,
                dry_run=True,
                aborted=False,
                saved_eeprom=False,
                entries=entries,
                torque_disabled_on_exit=True,
            )

        # Final physical homing confirmation: move ALL online servos to target_deg with torque ON
        # so the user can visually verify every joint sits at the right physical position.
        run_confirmation = True
        if not step_hold and not auto_confirm:
            conf_resp = prompt_fn(
                f"\nSupport the robot — press [Enter] to enable torque and move all servos to "
                f"{target_deg:.1f}° to confirm physical positions (or 's' to skip): "
            ).strip().lower()
            run_confirmation = conf_resp != "s"

        if run_confirmation:
            confirm_ms = min(move_time_ms, 500) if step_hold else move_time_ms
            confirmed_angles = _confirm_home_pose(
                bus, online_ids, target_deg, confirm_ms, ram_offsets, out
            )
            torque_may_be_on = True
            torque_off_done = False

        commit_eeprom = False
        if writable:
            if permanent and auto_confirm:
                commit_eeprom = True
            elif not auto_confirm:
                prompt_msg = (
                    "\nConfirm every servo is physically at the right homing position. "
                    "Save offsets permanently to servo EEPROM? [y/N]: "
                )
                ans = prompt_fn(prompt_msg).strip().lower()
                commit_eeprom = ans in ("y", "yes")

        if commit_eeprom:
            for sid, off in writable:
                bus.set_angle_offset(sid, off, permanent=True)
            entry_by_id = {e.servo_id: e for e in entries}
            for sid, _ in writable:
                entry_by_id[sid].saved_eeprom = True
            print(f"Saved angle offsets permanently to EEPROM for {len(writable)} servo(s).", file=out)
        elif writable:
            print(
                "Offsets applied in RAM only (will reset on power-cycle). "
                "Pass --permanent to commit to EEPROM.",
                file=out,
            )

        _release_all_torque(prompt_user=torque_may_be_on)

        return ServoHomeCalibrationResult(
            target_deg=target_deg,
            mode=mode,
            reset=reset,
            dry_run=False,
            aborted=False,
            saved_eeprom=commit_eeprom,
            entries=entries,
            confirmed_angles_deg=confirmed_angles,
            torque_disabled_on_exit=True,
        )
    finally:
        if not torque_off_done:
            with contextlib.suppress(Exception):
                bus.set_torque(False, online_ids)
                print(f"Torque DISABLED on all {len(online_ids)} online servo(s).", file=out)


def sync_usd_servo_limits(
    bus: ServoBusBackend,
    usd_path: str | Path,
    *,
    servo_ids: Sequence[int] | None = None,
    exact_usd: bool = False,
    execute: bool = False,
    out: TextIO = sys.stdout,
) -> list[ServoUsdLimitPlan]:
    """Preview or write hardware angle limits matched to ``robot.usda`` around ``120.0°`` home.

    By default (``exact_usd=False``), direct-drive USD limits are safely
    intersected with each servo's current hardware EEPROM limits so mechanical
    hard stops are never widened. Coupled parallel ankle servos (IDs 11, 12,
    21, 22) retain their mechanical limits.
    """
    cfg = bus.config
    target_ids = list(servo_ids) if servo_ids is not None else cfg.servo_ids
    joints = [cfg.joint_by_id(sid) for sid in target_ids]

    snaps = bus.inspect_all()
    current_hw: dict[int, tuple[float, float]] = {}
    offline_ids: set[int] = set()
    for s in snaps:
        if s.online:
            current_hw[s.servo_id] = s.angle_limits_deg
        else:
            offline_ids.add(s.servo_id)

    plans = plan_usd_servo_limits(
        joints,
        usd_path,
        current_hw_limits=current_hw,
        exact_usd=exact_usd,
    )

    mode_lbl = "EXACT USD" if exact_usd else "USD ∩ HW SAFE"
    print(
        f"=== Argo Servo Limits from USD ({mode_lbl}, {'EXECUTE' if execute else 'DRY RUN'}) ===",
        file=out,
    )
    print(f"USD: {usd_path} (home_deg = 120.0°)", file=out)
    print(
        f"{'ID':>3s}  {'Joint':<18s} {'USD Limit':>14s} {'USD@120°':>14s} "
        f"{'Current HW':>14s} {'Target':>14s}  Note",
        file=out,
    )
    print("-" * 108, file=out)
    for p in plans:
        usd_s = (
            f"[{p.usd_limit.lower_deg:+5.1f},{p.usd_limit.upper_deg:+5.1f}]"
            if p.usd_limit is not None
            else "     n/a      "
        )
        mapped_s = (
            f"[{p.usd_servo_deg[0]:5.1f},{p.usd_servo_deg[1]:5.1f}]"
            if p.usd_servo_deg is not None
            else "   coupled    "
        )
        hw_s = (
            f"[{p.current_hw_deg[0]:5.1f},{p.current_hw_deg[1]:5.1f}]"
            if p.current_hw_deg is not None
            else "   OFFLINE    "
        )
        tgt_s = f"[{p.target_deg[0]:5.1f},{p.target_deg[1]:5.1f}]"
        print(
            f"{p.servo_id:3d}  {p.joint_name:<18s} {usd_s:>14s} {mapped_s:>14s} "
            f"{hw_s:>14s} {tgt_s:>14s}  {p.note}",
            file=out,
        )

    if any(p.widens_hw for p in plans):
        print(
            "\nWARNING: --exact-usd widens one or more limits past current hardware stops. "
            "Verify physical clearance before commanding full range!",
            file=out,
        )

    if not execute:
        print(
            "\nDry run only — pass --execute to write EEPROM angle limits "
            "(and optionally --save-config to update configs/robot.json).",
            file=out,
        )
        return plans

    missing = [p.servo_id for p in plans if not p.coupled and p.servo_id in offline_ids]
    if missing:
        raise RuntimeError(f"Cannot write USD limits: servo(s) {missing} are offline.")

    written = 0
    for p in plans:
        if p.coupled:
            continue
        bus.set_angle_limits(p.servo_id, p.target_deg[0], p.target_deg[1])
        written += 1

    print(f"\nWrote USD-matched EEPROM angle limits on {written} direct-drive servo(s).", file=out)
    return plans


_LIMIT_TRACKING_WARN_DEG = 3.0


@dataclass
class ServoLimitTestEntry:
    """Per-servo plan and measured readback from ``sweep_servo_limits``."""

    servo_id: int
    joint_name: str
    coupled: bool
    home_deg: float
    hw_limits_deg: tuple[float, float]
    test_min_deg: float
    test_max_deg: float
    measured_min_deg: float | None = None
    measured_max_deg: float | None = None
    min_error_deg: float | None = None
    max_error_deg: float | None = None
    skipped: bool = False
    warning: str = ""


@dataclass
class ServoLimitTestResult:
    """Summary returned by ``sweep_servo_limits``."""

    executed: bool
    aborted: bool
    margin_deg: float
    time_ms: int
    entries: list[ServoLimitTestEntry]
    torque_disabled_on_exit: bool = False


def _read_single_telemetry(bus: ServoBusBackend, servo_id: int):
    for sample in bus.read_telemetry():
        if sample.servo_id == servo_id:
            return sample
    raise KeyError(f"Servo {servo_id} missing from telemetry response")


def _move_online_servos_to_config_home(
    bus: ServoBusBackend,
    online_ids: Sequence[int],
    time_ms: int,
) -> None:
    ids = list(online_ids)
    if not ids:
        return
    bus.set_torque(True, ids)
    if ids == bus.config.servo_ids:
        bus.move_sync_deg(bus.config.home_angles_deg, time_ms=time_ms, start=True)
    else:
        for sid in ids:
            j = bus.config.joint_by_id(sid)
            bus.move_single_deg(sid, j.home_deg, time_ms=time_ms)
    if time_ms > 0:
        time.sleep(time_ms / 1000.0 + 0.15)


def sweep_servo_limits(
    bus: ServoBusBackend,
    *,
    servo_ids: Sequence[int] | None = None,
    include_ankles: bool = False,
    margin_deg: float = 2.0,
    time_ms: int = 1500,
    hold_ms: int = 500,
    execute: bool = False,
    auto_confirm: bool = False,
    prompt_fn: Callable[[str], str] = input,
    out: TextIO = sys.stdout,
) -> ServoLimitTestResult:
    """Step each targeted servo smoothly through ``home -> min -> home -> max -> home``.

    Safety features:
    - Dry-run by default (``execute=False``) — prints exact sweep targets before any motion.
    - By default tests the 6 direct-drive joints (``13, 14, 15, 23, 24, 25``) and skips
      the coupled parallel 2-DOF ankle servos (``11, 12, 21, 22``) unless
      ``include_ankles=True`` or ankle IDs are explicitly listed in ``servo_ids``.
    - Tests the safe intersection of live HW EEPROM limits and ``robot.json`` limits,
      inset by ``margin_deg`` (default ``2.0°``).
    - Holds all other online servos at their ``120.0°`` home position while testing one
      servo at a time, reports live angle tracking error, voltage, and temperature at each
      limit, and always turns OFF torque on all servos at exit (plus broadcasts
      ``MOVE_STOP`` on abort or ``Ctrl+C``).
    """
    if margin_deg < 0.0:
        raise ValueError(f"margin_deg must be >= 0, got {margin_deg}")
    if time_ms < 0 or time_ms > 10_000:
        raise ValueError(f"time_ms must be in [0, 10000], got {time_ms}")
    if hold_ms < 0 or hold_ms > 10_000:
        raise ValueError(f"hold_ms must be in [0, 10000], got {hold_ms}")

    cfg = bus.config
    if servo_ids is not None:
        target_ids = list(servo_ids)
        for sid in target_ids:
            cfg.joint_by_id(sid)
    elif include_ankles:
        target_ids = list(cfg.servo_ids)
    else:
        target_ids = [j.servo_id for j in cfg.joints if j.name not in COUPLED_ANKLE_JOINTS]

    if not target_ids:
        raise ValueError("No target servos specified.")

    snaps_by_id = {s.servo_id: s for s in bus.inspect_all()}
    online_ids = [j.servo_id for j in cfg.joints if snaps_by_id[j.servo_id].online]

    entries: list[ServoLimitTestEntry] = []
    preflight_errors: list[str] = []
    has_coupled_targets = False

    print(
        f"=== Argo Servo Limit Sweep ({'EXECUTE' if execute else 'DRY RUN'}) ===",
        file=out,
    )
    print(
        f"Margin: {margin_deg:.1f}° inside limits | Move time: {time_ms} ms | Hold: {hold_ms} ms",
        file=out,
    )
    if servo_ids is None and not include_ankles:
        print(
            "Skipping coupled parallel ankle servos [11, 12, 21, 22] by default "
            "(pass --include-ankles or --ids to include them).",
            file=out,
        )

    print(
        f"\n{'ID':>3s}  {'Joint':<18s} {'Home':>7s} {'HW Limits':>14s} "
        f"{'Cfg Limits':>14s} {'TestMin':>8s} {'TestMax':>8s}  Note",
        file=out,
    )
    print("-" * 92, file=out)

    for sid in target_ids:
        j = cfg.joint_by_id(sid)
        snap = snaps_by_id[sid]
        coupled = j.name in COUPLED_ANKLE_JOINTS
        if coupled:
            has_coupled_targets = True

        notes: list[str] = []
        if coupled:
            notes.append("coupled ankle — watch linkage!")

        if not snap.online:
            preflight_errors.append(f"Servo {sid} ({j.name}) is offline")
            hw_limits = (j.min_deg, j.max_deg)
            hw_s = "   OFFLINE    "
            notes.append("OFFLINE")
        else:
            hw_lo, hw_hi = snap.angle_limits_deg
            if not (math.isfinite(hw_lo) and math.isfinite(hw_hi)):
                preflight_errors.append(f"Servo {sid} ({j.name}) hardware limits unreadable")
                hw_limits = (j.min_deg, j.max_deg)
                hw_s = "     NaN      "
            else:
                hw_limits = (round(float(hw_lo), 1), round(float(hw_hi), 1))
                hw_s = f"[{hw_limits[0]:5.1f},{hw_limits[1]:5.1f}]"
            if snap.motor_mode:
                preflight_errors.append(f"Servo {sid} ({j.name}) is in continuous motor mode")
                notes.append("MOTOR MODE")

        eff_lo = max(j.min_deg, hw_limits[0])
        eff_hi = min(j.max_deg, hw_limits[1])
        if eff_lo > eff_hi:
            preflight_errors.append(
                f"Servo {sid} ({j.name}) config [{j.min_deg:.1f}, {j.max_deg:.1f}]° and "
                f"HW [{hw_limits[0]:.1f}, {hw_limits[1]:.1f}]° limits do not overlap"
            )
            test_min = j.home_deg
            test_max = j.home_deg
        else:
            if not (eff_lo <= j.home_deg <= eff_hi):
                preflight_errors.append(
                    f"Servo {sid} ({j.name}) home {j.home_deg:.1f}° outside safe limits "
                    f"[{eff_lo:.1f}, {eff_hi:.1f}]°"
                )
            test_min = min(j.home_deg, max(eff_lo, round(eff_lo + margin_deg, 1)))
            test_max = max(j.home_deg, min(eff_hi, round(eff_hi - margin_deg, 1)))
            if abs(hw_limits[0] - j.min_deg) > 0.3 or abs(hw_limits[1] - j.max_deg) > 0.3:
                notes.append("HW != cfg (testing intersection)")

        cfg_s = f"[{j.min_deg:5.1f},{j.max_deg:5.1f}]"
        entry = ServoLimitTestEntry(
            servo_id=sid,
            joint_name=j.name,
            coupled=coupled,
            home_deg=j.home_deg,
            hw_limits_deg=hw_limits,
            test_min_deg=test_min,
            test_max_deg=test_max,
        )
        entries.append(entry)
        print(
            f"{sid:3d}  {j.name:<18s} {j.home_deg:6.1f}° {hw_s:>14s} {cfg_s:>14s} "
            f"{test_min:7.1f}° {test_max:7.1f}°  {'; '.join(notes)}",
            file=out,
        )

    if has_coupled_targets:
        print(
            "\nWARNING: Coupled parallel ankle servos are included. Sweeping one ankle servo "
            "alone while its partner holds 120° can bind the linkage — watch closely or use "
            "a larger --margin-deg.",
            file=out,
        )

    if not execute:
        print(
            "\nDry run only — support the robot and pass --execute to run the limit sweep.",
            file=out,
        )
        return ServoLimitTestResult(
            executed=False,
            aborted=False,
            margin_deg=margin_deg,
            time_ms=time_ms,
            entries=entries,
            torque_disabled_on_exit=False,
        )

    if preflight_errors:
        raise RuntimeError("Preflight failed:\n  - " + "\n  - ".join(preflight_errors))

    torque_may_be_on = any(snaps_by_id[sid].torque_enabled for sid in online_ids)
    torque_off_done = False

    def _emergency_stop_and_release() -> None:
        nonlocal torque_may_be_on, torque_off_done
        with contextlib.suppress(Exception):
            bus.broadcast_stop()
        bus.set_torque(False, online_ids)
        torque_may_be_on = False
        torque_off_done = True
        print(
            f"Broadcast STOP sent; torque DISABLED on all {len(online_ids)} online servo(s).",
            file=out,
        )

    def _release_all_torque(*, prompt_user: bool) -> None:
        nonlocal torque_may_be_on, torque_off_done
        if torque_may_be_on and prompt_user and not auto_confirm:
            prompt_fn(
                "\nSupport the robot — press [Enter] to turn OFF torque on all servos and exit: "
            )
        bus.set_torque(False, online_ids)
        torque_may_be_on = False
        torque_off_done = True
        print(f"Torque DISABLED on all {len(online_ids)} online servo(s).", file=out)

    def _move_and_measure(sid: int, target: float, label: str) -> tuple[float, float]:
        bus.move_single_deg(sid, target, time_ms=time_ms)
        if time_ms > 0:
            time.sleep(time_ms / 1000.0 + 0.15)
        sample = _read_single_telemetry(bus, sid)
        meas = float(sample.angle_deg) if sample.valid else math.nan
        err = meas - target if math.isfinite(meas) else math.nan
        vin_s = f"{sample.vin_mv / 1000.0:.2f}V" if sample.vin_mv > 0 else "N/A"
        temp_s = f"{sample.temp_c}°C" if sample.temp_c > 0 else "N/A"
        print(
            f"  At {label}: target={target:6.1f}°, measured={_fmt_angle(meas)}°, "
            f"err={_fmt_delta(err)}°, Vin={vin_s}, Temp={temp_s}",
            file=out,
        )
        return meas, err

    aborted = False
    try:
        if not auto_confirm:
            start_resp = prompt_fn(
                f"\nSupport the robot — press [Enter] to enable torque and move all "
                f"{len(online_ids)} online servo(s) to home (120.0°) and begin (or 'q' to abort): "
            ).strip().lower()
            if start_resp == "q":
                print("Aborted before moving.", file=out)
                _release_all_torque(prompt_user=False)
                return ServoLimitTestResult(
                    executed=False,
                    aborted=True,
                    margin_deg=margin_deg,
                    time_ms=time_ms,
                    entries=entries,
                    torque_disabled_on_exit=True,
                )

        print(
            f"\nMoving all {len(online_ids)} online servo(s) to home (120.0°) over {time_ms} ms...",
            file=out,
        )
        _move_online_servos_to_config_home(bus, online_ids, time_ms)
        torque_may_be_on = True
        torque_off_done = False

        for idx, entry in enumerate(entries):
            sid = entry.servo_id
            warnings: list[str] = []
            print(
                f"\n>>> [{idx + 1}/{len(entries)}] Servo ID {sid:2d} ({entry.joint_name}): "
                f"home={entry.home_deg:.1f}°, min={entry.test_min_deg:.1f}°, max={entry.test_max_deg:.1f}°",
                file=out,
            )

            # ---- MIN limit ----
            run_min = True
            if not auto_confirm:
                resp = prompt_fn(
                    f"  [Enter]=move to MIN ({entry.test_min_deg:.1f}°), "
                    "'x'=skip MIN, 's'=skip servo, 'q'=stop & exit: "
                ).strip().lower()
                if resp == "q":
                    aborted = True
                    _emergency_stop_and_release()
                    break
                if resp == "s":
                    entry.skipped = True
                    continue
                if resp == "x":
                    run_min = False

            if run_min:
                meas_min, err_min = _move_and_measure(sid, entry.test_min_deg, "MIN")
                entry.measured_min_deg = meas_min
                entry.min_error_deg = err_min
                if math.isfinite(err_min) and abs(err_min) > _LIMIT_TRACKING_WARN_DEG:
                    msg = f"MIN tracking err {err_min:+.1f}° (check hard stop/clearance)"
                    warnings.append(msg)
                    print(f"  WARNING: {msg}", file=out)

                if auto_confirm:
                    if hold_ms > 0:
                        time.sleep(hold_ms / 1000.0)
                else:
                    back_resp = prompt_fn(
                        f"  [Enter]=return ID {sid} to HOME ({entry.home_deg:.1f}°), 'q'=stop & exit: "
                    ).strip().lower()
                    if back_resp == "q":
                        aborted = True
                        _emergency_stop_and_release()
                        break

                bus.move_single_deg(sid, entry.home_deg, time_ms=time_ms)
                if time_ms > 0:
                    time.sleep(time_ms / 1000.0 + 0.15)
                print(f"  Returned ID {sid:2d} to HOME ({entry.home_deg:.1f}°).", file=out)

            # ---- MAX limit ----
            run_max = True
            if not auto_confirm:
                resp = prompt_fn(
                    f"  [Enter]=move to MAX ({entry.test_max_deg:.1f}°), 's'=skip MAX, 'q'=stop & exit: "
                ).strip().lower()
                if resp == "q":
                    aborted = True
                    _emergency_stop_and_release()
                    break
                if resp == "s":
                    run_max = False

            if run_max:
                meas_max, err_max = _move_and_measure(sid, entry.test_max_deg, "MAX")
                entry.measured_max_deg = meas_max
                entry.max_error_deg = err_max
                if math.isfinite(err_max) and abs(err_max) > _LIMIT_TRACKING_WARN_DEG:
                    msg = f"MAX tracking err {err_max:+.1f}° (check hard stop/clearance)"
                    warnings.append(msg)
                    print(f"  WARNING: {msg}", file=out)

                if auto_confirm:
                    if hold_ms > 0:
                        time.sleep(hold_ms / 1000.0)
                else:
                    back_resp = prompt_fn(
                        f"  [Enter]=return ID {sid} to HOME ({entry.home_deg:.1f}°), 'q'=stop & exit: "
                    ).strip().lower()
                    if back_resp == "q":
                        aborted = True
                        _emergency_stop_and_release()
                        break

                bus.move_single_deg(sid, entry.home_deg, time_ms=time_ms)
                if time_ms > 0:
                    time.sleep(time_ms / 1000.0 + 0.15)
                print(f"  Returned ID {sid:2d} to HOME ({entry.home_deg:.1f}°).", file=out)

            entry.warning = "; ".join(warnings)

        # Print summary table
        print(
            f"\n{'ID':>3s}  {'Joint':<18s} {'MinTgt':>7s} {'MinMeas':>8s} {'MinErr':>7s} "
            f"{'MaxTgt':>7s} {'MaxMeas':>8s} {'MaxErr':>7s}  Status",
            file=out,
        )
        print("-" * 88, file=out)
        for e in entries:
            min_m = f"{e.measured_min_deg:7.1f}°" if e.measured_min_deg is not None and math.isfinite(e.measured_min_deg) else "    n/a "
            min_e = f"{e.min_error_deg:+6.1f}°" if e.min_error_deg is not None and math.isfinite(e.min_error_deg) else "   n/a "
            max_m = f"{e.measured_max_deg:7.1f}°" if e.measured_max_deg is not None and math.isfinite(e.measured_max_deg) else "    n/a "
            max_e = f"{e.max_error_deg:+6.1f}°" if e.max_error_deg is not None and math.isfinite(e.max_error_deg) else "   n/a "
            status = "skipped" if e.skipped else (e.warning or "ok")
            print(
                f"{e.servo_id:3d}  {e.joint_name:<18s} {e.test_min_deg:6.1f}° {min_m} {min_e} "
                f"{e.test_max_deg:6.1f}° {max_m} {max_e}  {status}",
                file=out,
            )

        if not aborted:
            _release_all_torque(prompt_user=torque_may_be_on)

        return ServoLimitTestResult(
            executed=True,
            aborted=aborted,
            margin_deg=margin_deg,
            time_ms=time_ms,
            entries=entries,
            torque_disabled_on_exit=True,
        )
    except KeyboardInterrupt:
        print("\nInterrupted — sending emergency STOP and disabling torque.", file=out)
        _emergency_stop_and_release()
        raise
    finally:
        if not torque_off_done:
            with contextlib.suppress(Exception):
                bus.broadcast_stop()
            with contextlib.suppress(Exception):
                bus.set_torque(False, online_ids)
                print(f"Torque DISABLED on all {len(online_ids)} online servo(s).", file=out)


@dataclass
class AnkleSweepEntry:
    """One coupled ankle pose test point and measured FK readback."""

    leg: Literal["right", "left"]
    label: str
    low_id: int
    high_id: int
    target_pitch_deg: float
    target_roll_deg: float
    target_low_deg: float
    target_high_deg: float
    measured_low_deg: float | None = None
    measured_high_deg: float | None = None
    measured_pitch_deg: float | None = None
    measured_roll_deg: float | None = None
    pitch_error_deg: float | None = None
    roll_error_deg: float | None = None
    skipped: bool = False
    warning: str = ""


@dataclass
class AnkleSweepResult:
    """Summary returned by ``sweep_ankle_kinematics``."""

    executed: bool
    aborted: bool
    leg: AnkleLeg
    margin_deg: float
    time_ms: int
    entries: list[AnkleSweepEntry]
    torque_disabled_on_exit: bool = False


_ANKLE_LEG_IDS: dict[Literal["right", "left"], tuple[int, int]] = {
    "right": (11, 12),
    "left": (21, 22),
}


def sweep_ankle_kinematics(
    bus: ServoBusBackend,
    *,
    leg: AnkleLeg = "both",
    pitch_deg: float | None = None,
    roll_deg: float | None = None,
    usd_path: str | Path | None = "assets/usd/robot.usda",
    kinematics: AnkleKinematics = DEFAULT_ANKLE_KINEMATICS,
    margin_deg: float = 2.0,
    time_ms: int = 1500,
    hold_ms: int = 500,
    execute: bool = False,
    auto_confirm: bool = False,
    prompt_fn: Callable[[str], str] = input,
    out: TextIO = sys.stdout,
) -> AnkleSweepResult:
    """Preview or execute coupled 2-DOF parallel ankle motions using closed-form IK + FK.

    Moves both ankle servos simultaneously (via synchronized bus move) so the parallel
    pushrod linkage never binds, while holding all other online servos at ``120.0°`` home.
    """
    if margin_deg < 0.0:
        raise ValueError(f"margin_deg must be >= 0, got {margin_deg}")
    if time_ms < 0 or time_ms > 10_000:
        raise ValueError(f"time_ms must be in [0, 10000], got {time_ms}")
    if hold_ms < 0 or hold_ms > 10_000:
        raise ValueError(f"hold_ms must be in [0, 10000], got {hold_ms}")

    cfg = bus.config
    legs: list[Literal["right", "left"]] = (
        ["right", "left"] if leg == "both" else [leg]
    )

    usd_limits = load_usd_joint_limits(usd_path) if usd_path is not None else {}
    snaps_by_id = {s.servo_id: s for s in bus.inspect_all()}
    online_ids = [j.servo_id for j in cfg.joints if snaps_by_id[j.servo_id].online]

    j0 = kinematics.jacobian(0.0, 0.0)
    j0_inv = kinematics.jacobian_inverse(0.0, 0.0)
    geom = kinematics.geometry

    print(
        f"=== Argo Parallel Ankle Kinematics Sweep ({'EXECUTE' if execute else 'DRY RUN'}) ===",
        file=out,
    )
    print(
        f"Geometry: horn={geom.low.horn_radius_mm:.1f}/{geom.high.horn_radius_mm:.1f} mm, "
        f"pushrod={geom.low.pushrod_length_mm:.1f}/{geom.high.pushrod_length_mm:.1f} mm "
        "(identical right/left)",
        file=out,
    )
    print(
        f"J(0,0)     [d(low,high)/d(pitch,roll)]: "
        f"[{j0[0][0]:+.4f}, {j0[0][1]:+.4f}; {j0[1][0]:+.4f}, {j0[1][1]:+.4f}]",
        file=out,
    )
    print(
        f"J(0,0)^-1  [d(pitch,roll)/d(low,high)]: "
        f"[{j0_inv[0][0]:+.4f}, {j0_inv[0][1]:+.4f}; {j0_inv[1][0]:+.4f}, {j0_inv[1][1]:+.4f}]",
        file=out,
    )

    custom_pose = (pitch_deg is not None) or (roll_deg is not None)
    entries: list[AnkleSweepEntry] = []
    preflight_errors: list[str] = []

    for cur_leg in legs:
        low_id, high_id = _ANKLE_LEG_IDS[cur_leg]
        j_low = cfg.joint_by_id(low_id)
        j_high = cfg.joint_by_id(high_id)
        snap_low = snaps_by_id[low_id]
        snap_high = snaps_by_id[high_id]

        for sid, j_spec, snap in ((low_id, j_low, snap_low), (high_id, j_high, snap_high)):
            if not snap.online:
                preflight_errors.append(f"Servo {sid} ({j_spec.name}) is offline")
            elif snap.motor_mode:
                preflight_errors.append(f"Servo {sid} ({j_spec.name}) is in continuous motor mode")

        hw_low = (
            snap_low.angle_limits_deg
            if snap_low.online and all(math.isfinite(x) for x in snap_low.angle_limits_deg)
            else (j_low.min_deg, j_low.max_deg)
        )
        hw_high = (
            snap_high.angle_limits_deg
            if snap_high.online and all(math.isfinite(x) for x in snap_high.angle_limits_deg)
            else (j_high.min_deg, j_high.max_deg)
        )
        eff_low = (max(j_low.min_deg, hw_low[0]), min(j_low.max_deg, hw_low[1]))
        eff_high = (max(j_high.min_deg, hw_high[0]), min(j_high.max_deg, hw_high[1]))

        usd_p = usd_limits.get(f"{cur_leg}_ankle_pitch")
        usd_r = usd_limits.get(f"{cur_leg}_ankle_roll")
        usd_p_bounds = (usd_p.lower_deg, usd_p.upper_deg) if usd_p else (-25.0, 35.0)
        usd_r_bounds = (usd_r.lower_deg, usd_r.upper_deg) if usd_r else (-20.0, 20.0)

        ws = kinematics.workspace_limits_deg(
            eff_low,
            eff_high,
            usd_pitch_limits_deg=usd_p_bounds,
            usd_roll_limits_deg=usd_r_bounds,
        )
        print(
            f"\n{cur_leg.upper()} ankle (IDs {low_id}/{high_id}): "
            f"servo limits low=[{eff_low[0]:.1f},{eff_low[1]:.1f}]°, "
            f"high=[{eff_high[0]:.1f},{eff_high[1]:.1f}]° -> "
            f"safe pure pitch [{ws.pitch_min_deg:+.1f}°, {ws.pitch_max_deg:+.1f}°], "
            f"pure roll [{ws.roll_min_deg:+.1f}°, {ws.roll_max_deg:+.1f}°]",
            file=out,
        )

        if custom_pose:
            tp = float(pitch_deg or 0.0)
            tr = float(roll_deg or 0.0)
            waypoints = [(f"custom({tp:+.1f}°, {tr:+.1f}°)", tp, tr)]
        else:
            p_min = min(0.0, round(ws.pitch_min_deg + margin_deg, 1))
            p_max = max(0.0, round(ws.pitch_max_deg - margin_deg, 1))
            r_min = min(0.0, round(ws.roll_min_deg + margin_deg, 1))
            r_max = max(0.0, round(ws.roll_max_deg - margin_deg, 1))
            waypoints = [
                ("PITCH_MIN (dorsiflex)", p_min, 0.0),
                ("PITCH_MAX (plantarflex)", p_max, 0.0),
                ("ROLL_MIN", 0.0, r_min),
                ("ROLL_MAX", 0.0, r_max),
            ]

        print(
            f"{'Pose':<24s} {'Pitch':>7s} {'Roll':>7s} {'LowTgt':>8s} {'HighTgt':>8s} "
            f"{'TransAng':>13s}  Check",
            file=out,
        )
        print("-" * 78, file=out)

        for label, tp, tr in waypoints:
            ik = kinematics.try_inverse_kinematics_deg(tp, tr)
            if ik is None:
                preflight_errors.append(
                    f"{cur_leg} ankle {label} ({tp:+.1f}°, {tr:+.1f}°) is outside linkage reachability"
                )
                print(
                    f"{label:<24s} {tp:+6.1f}° {tr:+6.1f}° {'UNREACH':>8s} {'UNREACH':>8s} "
                    f"{'n/a':>13s}  UNREACHABLE",
                    file=out,
                )
                continue
            low_tgt, high_tgt = round(ik[0], 2), round(ik[1], 2)
            t_low, t_high = kinematics.transmission_angles_deg(math.radians(tp), math.radians(tr))
            status_parts: list[str] = []
            if not (eff_low[0] <= low_tgt <= eff_low[1]):
                preflight_errors.append(
                    f"{cur_leg} {label}: low ID {low_id} target {low_tgt:.1f}° outside "
                    f"[{eff_low[0]:.1f}, {eff_low[1]:.1f}]°"
                )
                status_parts.append("LOW OUT OF LIMIT")
            if not (eff_high[0] <= high_tgt <= eff_high[1]):
                preflight_errors.append(
                    f"{cur_leg} {label}: high ID {high_id} target {high_tgt:.1f}° outside "
                    f"[{eff_high[0]:.1f}, {eff_high[1]:.1f}]°"
                )
                status_parts.append("HIGH OUT OF LIMIT")
            if not status_parts:
                status_parts.append("ok")
            print(
                f"{label:<24s} {tp:+6.1f}° {tr:+6.1f}° {low_tgt:7.1f}° {high_tgt:7.1f}° "
                f"{t_low:5.1f}°/{t_high:5.1f}°  {'; '.join(status_parts)}",
                file=out,
            )
            entries.append(
                AnkleSweepEntry(
                    leg=cur_leg,
                    label=label,
                    low_id=low_id,
                    high_id=high_id,
                    target_pitch_deg=tp,
                    target_roll_deg=tr,
                    target_low_deg=low_tgt,
                    target_high_deg=high_tgt,
                )
            )

    if not execute:
        print(
            "\nDry run only — support the robot and pass --execute to run coupled ankle motions.",
            file=out,
        )
        return AnkleSweepResult(
            executed=False,
            aborted=False,
            leg=leg,
            margin_deg=margin_deg,
            time_ms=time_ms,
            entries=entries,
            torque_disabled_on_exit=False,
        )

    if preflight_errors:
        raise RuntimeError("Preflight failed:\n  - " + "\n  - ".join(preflight_errors))

    torque_may_be_on = any(snaps_by_id[sid].torque_enabled for sid in online_ids)
    torque_off_done = False

    def _emergency_stop_and_release() -> None:
        nonlocal torque_may_be_on, torque_off_done
        with contextlib.suppress(Exception):
            bus.broadcast_stop()
        bus.set_torque(False, online_ids)
        torque_may_be_on = False
        torque_off_done = True
        print(
            f"Broadcast STOP sent; torque DISABLED on all {len(online_ids)} online servo(s).",
            file=out,
        )

    def _release_all_torque(*, prompt_user: bool) -> None:
        nonlocal torque_may_be_on, torque_off_done
        if torque_may_be_on and prompt_user and not auto_confirm:
            prompt_fn(
                "\nSupport the robot — press [Enter] to turn OFF torque on all servos and exit: "
            )
        bus.set_torque(False, online_ids)
        torque_may_be_on = False
        torque_off_done = True
        print(f"Torque DISABLED on all {len(online_ids)} online servo(s).", file=out)

    def _command_ankle_pair(low_id: int, high_id: int, low_deg: float, high_deg: float) -> None:
        if online_ids == cfg.servo_ids:
            targets = list(cfg.home_angles_deg)
            for idx_j, j in enumerate(cfg.joints):
                if j.servo_id == low_id:
                    targets[idx_j] = low_deg
                elif j.servo_id == high_id:
                    targets[idx_j] = high_deg
            bus.move_sync_deg(targets, time_ms=time_ms, start=True)
        else:
            bus.move_single_deg(low_id, low_deg, time_ms=time_ms)
            bus.move_single_deg(high_id, high_deg, time_ms=time_ms)
        if time_ms > 0:
            time.sleep(time_ms / 1000.0 + 0.15)

    aborted = False
    try:
        if not auto_confirm:
            start_resp = prompt_fn(
                f"\nSupport the robot — press [Enter] to enable torque and move all "
                f"{len(online_ids)} online servo(s) to home (120.0°) and begin (or 'q' to abort): "
            ).strip().lower()
            if start_resp == "q":
                print("Aborted before moving.", file=out)
                _release_all_torque(prompt_user=False)
                return AnkleSweepResult(
                    executed=False,
                    aborted=True,
                    leg=leg,
                    margin_deg=margin_deg,
                    time_ms=time_ms,
                    entries=entries,
                    torque_disabled_on_exit=True,
                )

        print(
            f"\nMoving all {len(online_ids)} online servo(s) to home (120.0°) over {time_ms} ms...",
            file=out,
        )
        _move_online_servos_to_config_home(bus, online_ids, time_ms)
        torque_may_be_on = True
        torque_off_done = False

        for idx, entry in enumerate(entries):
            print(
                f"\n>>> [{idx + 1}/{len(entries)}] {entry.leg.upper()} {entry.label}: "
                f"pitch={entry.target_pitch_deg:+.1f}°, roll={entry.target_roll_deg:+.1f}° "
                f"-> ID {entry.low_id}={entry.target_low_deg:.1f}°, "
                f"ID {entry.high_id}={entry.target_high_deg:.1f}°",
                file=out,
            )
            if not auto_confirm:
                resp = prompt_fn(
                    "  [Enter]=move coupled ankle to target, 's'=skip, 'q'=stop & exit: "
                ).strip().lower()
                if resp == "q":
                    aborted = True
                    _emergency_stop_and_release()
                    break
                if resp == "s":
                    entry.skipped = True
                    continue

            _command_ankle_pair(entry.low_id, entry.high_id, entry.target_low_deg, entry.target_high_deg)
            s_low = _read_single_telemetry(bus, entry.low_id)
            s_high = _read_single_telemetry(bus, entry.high_id)
            m_low = float(s_low.angle_deg) if s_low.valid else math.nan
            m_high = float(s_high.angle_deg) if s_high.valid else math.nan
            entry.measured_low_deg = m_low
            entry.measured_high_deg = m_high

            if math.isfinite(m_low) and math.isfinite(m_high):
                try:
                    m_pitch, m_roll = kinematics.forward_kinematics_deg(
                        m_low,
                        m_high,
                        initial_guess_deg=(entry.target_pitch_deg, entry.target_roll_deg),
                    )
                    entry.measured_pitch_deg = m_pitch
                    entry.measured_roll_deg = m_roll
                    entry.pitch_error_deg = m_pitch - entry.target_pitch_deg
                    entry.roll_error_deg = m_roll - entry.target_roll_deg
                except ValueError as exc:
                    entry.warning = f"FK error: {exc}"
            else:
                entry.warning = "telemetry unreadable"

            if (
                entry.pitch_error_deg is not None
                and entry.roll_error_deg is not None
                and (
                    abs(entry.pitch_error_deg) > _LIMIT_TRACKING_WARN_DEG
                    or abs(entry.roll_error_deg) > _LIMIT_TRACKING_WARN_DEG
                )
            ):
                entry.warning = (
                    f"tracking err pitch={entry.pitch_error_deg:+.1f}°, "
                    f"roll={entry.roll_error_deg:+.1f}°"
                )

            p_s = f"{entry.measured_pitch_deg:+6.1f}°" if entry.measured_pitch_deg is not None else "   n/a "
            r_s = f"{entry.measured_roll_deg:+6.1f}°" if entry.measured_roll_deg is not None else "   n/a "
            vin_min = min(v for v in (s_low.vin_mv, s_high.vin_mv) if v > 0) if (s_low.vin_mv > 0 or s_high.vin_mv > 0) else 0
            temp_max = max(s_low.temp_c, s_high.temp_c)
            vin_s = f"{vin_min / 1000.0:.2f}V" if vin_min > 0 else "N/A"
            print(
                f"  Measured: low={_fmt_angle(m_low)}°, high={_fmt_angle(m_high)}° "
                f"=> FK pitch={p_s}, roll={r_s} (Vin={vin_s}, Temp={temp_max}°C)",
                file=out,
            )
            if entry.warning:
                print(f"  WARNING: {entry.warning}", file=out)

            if auto_confirm:
                if hold_ms > 0:
                    time.sleep(hold_ms / 1000.0)
            else:
                back = prompt_fn(
                    f"  [Enter]=return {entry.leg.upper()} ankle to HOME (0°, 0°), 'q'=stop & exit: "
                ).strip().lower()
                if back == "q":
                    aborted = True
                    _emergency_stop_and_release()
                    break

            j_lo = cfg.joint_by_id(entry.low_id)
            j_hi = cfg.joint_by_id(entry.high_id)
            _command_ankle_pair(entry.low_id, entry.high_id, j_lo.home_deg, j_hi.home_deg)
            print(f"  Returned {entry.leg.upper()} ankle to HOME (0.0°, 0.0°).", file=out)

        # Print summary
        print(
            f"\n{'Leg':<6s} {'Pose':<24s} {'Tgt(P,R)':>15s} {'MeasFK(P,R)':>15s}  Status",
            file=out,
        )
        print("-" * 74, file=out)
        for e in entries:
            tgt_s = f"({e.target_pitch_deg:+5.1f},{e.target_roll_deg:+5.1f})"
            if e.measured_pitch_deg is not None and e.measured_roll_deg is not None:
                meas_s = f"({e.measured_pitch_deg:+5.1f},{e.measured_roll_deg:+5.1f})"
            else:
                meas_s = "     n/a       "
            status = "skipped" if e.skipped else (e.warning or "ok")
            print(f"{e.leg:<6s} {e.label:<24s} {tgt_s:>15s} {meas_s:>15s}  {status}", file=out)

        if not aborted:
            _release_all_torque(prompt_user=torque_may_be_on)

        return AnkleSweepResult(
            executed=True,
            aborted=aborted,
            leg=leg,
            margin_deg=margin_deg,
            time_ms=time_ms,
            entries=entries,
            torque_disabled_on_exit=True,
        )
    except KeyboardInterrupt:
        print("\nInterrupted — sending emergency STOP and disabling torque.", file=out)
        _emergency_stop_and_release()
        raise
    finally:
        if not torque_off_done:
            with contextlib.suppress(Exception):
                bus.broadcast_stop()
            with contextlib.suppress(Exception):
                bus.set_torque(False, online_ids)
                print(f"Torque DISABLED on all {len(online_ids)} online servo(s).", file=out)



