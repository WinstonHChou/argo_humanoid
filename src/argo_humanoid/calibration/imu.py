"""CEVA Doc 1000-4044 BNO085 IMU calibration, verification, tare, and mounting routines."""

from __future__ import annotations

import json
import math
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

from ..config import ImuConfig, ImuMode
from ..imu.types import AccuracyLevel, BusHealth, ImuBackend, ImuInfo, ImuSnapshot, TareMode
from ..math_utils import (
    QuatWxyz,
    Vec3,
    body_from_sensor_to_frs_orientation,
    frs_orientation_to_body_from_sensor,
    projected_gravity,
    quat_normalize,
    quat_to_euler_deg,
    quats_equivalent,
    vec3_norm,
)

STANDARD_GRAVITY_MPS2 = 9.80665

ConfirmFn = Callable[[str], bool]


def default_confirm(prompt: str) -> bool:
    """Prompt the user on stdin and return True only for explicit 'y'/'yes'."""
    try:
        answer = input(prompt).strip().lower()
    except EOFError:
        return False
    return answer in ("y", "yes")


@dataclass
class ImuCalibrationReport:
    """Saved record of a BNO085 calibration run."""

    timestamp_utc: str
    mode: ImuMode
    backend: str
    transport: str
    product_summary: str
    oscillator_type: str
    calibration_hz: float
    target_accuracy: str
    target_mag_accuracy: str
    achieved_accel_accuracy: str
    achieved_gyro_accuracy: str
    achieved_mag_accuracy: str | None
    achieved_orientation_accuracy: str
    reached_target: bool
    dcd_saved_to_flash: bool
    mag_locked_after_save: bool
    mounting_quat_wxyz: list[float] | None
    final_euler_deg: list[float] | None
    final_projected_gravity: list[float] | None
    bus_health: dict[str, int]
    notes: list[str] = field(default_factory=list)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        return out


@dataclass
class VerificationCheck:
    """Single pass/fail check produced by ``verify_imu_calibration``."""

    name: str
    passed: bool
    detail: str


@dataclass
class ImuVerificationResult:
    """Aggregate result of post-calibration / post-power-cycle IMU verification."""

    passed: bool
    mode: ImuMode
    duration_s: float
    fresh_samples: int
    accel_accuracy: str
    gyro_accuracy: str
    mag_accuracy: str | None
    mean_accel_norm_mps2: float | None
    mean_gyro_norm_rads: float | None
    mean_projected_gravity: list[float] | None
    upright_tilt_deg: float | None
    bus_health: BusHealth
    checks: list[VerificationCheck]


def _acc_name(reading) -> str:
    return reading.accuracy.name if reading is not None else "NONE"


def _stage_guidance(
    snap: ImuSnapshot,
    mode: ImuMode,
    min_acc: AccuracyLevel,
    min_mag_acc: AccuracyLevel,
) -> str:
    acc_ok = snap.accelerometer is not None and snap.accelerometer.accuracy >= min_acc
    gyr_ok = snap.gyroscope is not None and snap.gyroscope.accuracy >= min_acc
    mag_ok = (
        True
        if mode == "6dof"
        else (snap.magnetometer is not None and snap.magnetometer.accuracy >= min_mag_acc)
    )
    if not acc_ok:
        return "Next: hold sensor steady in 4-6 distinct cube orientations (~1-2s each)"
    if not gyr_ok:
        return "Next: set sensor completely still on a flat surface (~2-3s)"
    if not mag_ok:
        return "Next: away from metal/motors, slowly sweep ~180 deg around R/P/Y"
    return "READY: all target accuracies reached!"


def is_calibration_ready(
    snap: ImuSnapshot,
    mode: ImuMode,
    min_accuracy: AccuracyLevel,
    min_mag_accuracy: AccuracyLevel,
) -> bool:
    """Return True when all required sensors meet or exceed target accuracy."""
    if snap.accelerometer is None or snap.accelerometer.accuracy < min_accuracy:
        return False
    if snap.gyroscope is None or snap.gyroscope.accuracy < min_accuracy:
        return False
    return not (
        mode == "9dof"
        and (snap.magnetometer is None or snap.magnetometer.accuracy < min_mag_accuracy)
    )


def probe_imu(
    imu: ImuBackend,
    *,
    config: ImuConfig | None = None,
    out: TextIO = sys.stdout,
) -> ImuInfo:
    """Query and print BNO085 identity, FRS 0x2D3E orientation, and dynamic calibration state."""
    info = imu.get_info()
    health = imu.health()
    print("=== BNO085 IMU Probe ===", file=out)
    print(f"Backend:        {info.backend}", file=out)
    print(f"Transport:      {info.transport}", file=out)
    print(f"Product IDs:    {info.product_summary}", file=out)
    print(f"Oscillator:     {info.oscillator_type}", file=out)
    if info.sensor_orientation_wxyz is not None:
        q_frs = info.sensor_orientation_wxyz
        q_body = frs_orientation_to_body_from_sensor(q_frs)
        r, p, y = quat_to_euler_deg(q_body)
        print(
            f"FRS 0x2D3E:     wxyz=({q_frs[0]:+.4f}, {q_frs[1]:+.4f}, {q_frs[2]:+.4f}, {q_frs[3]:+.4f})",
            file=out,
        )
        print(
            f"Body<-Sensor:   wxyz=({q_body[0]:+.4f}, {q_body[1]:+.4f}, {q_body[2]:+.4f}, {q_body[3]:+.4f}) "
            f"rpy=({r:.1f}, {p:.1f}, {y:.1f}) deg",
            file=out,
        )
    else:
        print("FRS 0x2D3E:     unset (default sensor frame)", file=out)

    if config is not None:
        expected_frs = config.frs_orientation_wxyz
        current_frs = info.sensor_orientation_wxyz or (1.0, 0.0, 0.0, 0.0)
        if quats_equivalent(current_frs, expected_frs):
            axes_note = (
                f" ({', '.join(config.sensor_axes_in_body)})"
                if config.sensor_axes_in_body
                else ""
            )
            print(f"Mounting Match: OK{axes_note}", file=out)
        else:
            print(
                f"Mounting Match: MISMATCH! Config expects FRS 0x2D3E "
                f"wxyz=({expected_frs[0]:+.4f}, {expected_frs[1]:+.4f}, "
                f"{expected_frs[2]:+.4f}, {expected_frs[3]:+.4f}).",
                file=out,
            )
            print(
                "                Run 'uv run argo-setup imu mounting --apply-config' to flash it.",
                file=out,
            )

    if info.dynamic_calibration is not None:
        dc = info.dynamic_calibration
        print(
            f"Dynamic Cal:    accel={dc.accel} gyro={dc.gyro} mag={dc.mag} "
            f"planar={dc.planar} on_table={dc.on_table}",
            file=out,
        )
    print(
        f"Bus Health:     events={health.sensor_events} read_err={health.read_errors} "
        f"write_err={health.write_errors} resets={health.hub_resets}",
        file=out,
    )
    return info


def run_imu_calibration(
    imu: ImuBackend,
    config: ImuConfig,
    *,
    mode: ImuMode | None = None,
    hz: float | None = None,
    min_accuracy: AccuracyLevel = AccuracyLevel.HIGH,
    min_mag_accuracy: AccuracyLevel = AccuracyLevel.MEDIUM,
    hold_ready_s: float = 2.0,
    max_duration_s: float | None = None,
    auto_finish: bool = False,
    auto_save: bool = False,
    lock_mag_after_save: bool = False,
    output_path: str | Path | None = None,
    print_interval_s: float = 0.5,
    confirm_fn: ConfirmFn = default_confirm,
    out: TextIO = sys.stdout,
) -> ImuCalibrationReport:
    """Execute the CEVA Doc 1000-4044 dynamic calibration workflow and optionally save DCD."""
    active_mode: ImuMode = mode or config.mode
    active_hz = hz if hz is not None else config.calibration_hz
    interval_us = max(5_000, int(round(1_000_000.0 / active_hz)))

    info = imu.get_info()
    print("=== Argo BNO085 Calibration (CEVA Doc 1000-4044) ===", file=out)
    print(f"Hub:      {info.product_summary}", file=out)
    print(f"Transport:{info.transport}", file=out)
    print(f"Mode:     {active_mode.upper()} @ {active_hz:g} Hz ({interval_us} us)", file=out)
    print(
        f"Targets:  accel>={min_accuracy.name}, gyro>={min_accuracy.name}"
        + (f", mag>={min_mag_accuracy.name}" if active_mode == "9dof" else " (mag skipped in 6-DOF)"),
        file=out,
    )
    print("", file=out)
    print("Calibration motions:", file=out)
    print("  1) Accelerometer: hold in 4-6 distinct cube faces (~1-2 s each).", file=out)
    print("  2) Gyroscope:     set completely still on a flat surface (~2-3 s).", file=out)
    if active_mode == "9dof":
        print(
            "  3) Magnetometer:  away from steel/motors/PCs, slowly sweep ~180 deg around R/P/Y.",
            file=out,
        )
    print("Press Ctrl+C at any time to stop streaming and decide whether to save DCD.", file=out)
    print("", file=out)

    # 1. Enable dynamic calibration engine on the BNO085 hub.
    imu.set_dynamic_calibration(accel=True, gyro=True, mag=(active_mode == "9dof"))
    # 2. Enable sensor reports to drive calibration and surface accuracy flags.
    imu.enable_calibration_streams(active_mode, interval_us)

    start_t = time.monotonic()
    last_print_t = 0.0
    ready_since: float | None = None
    reached_target = False
    last_snap = ImuSnapshot()

    try:
        while True:
            imu.service(timeout_ms=config.service_timeout_ms)
            now = time.monotonic()
            last_snap = imu.snapshot(active_mode)

            ready_now = is_calibration_ready(last_snap, active_mode, min_accuracy, min_mag_accuracy)
            if ready_now:
                if ready_since is None:
                    ready_since = now
                if now - ready_since >= hold_ready_s:
                    reached_target = True
            else:
                ready_since = None

            if now - last_print_t >= print_interval_s or (reached_target and auto_finish):
                last_print_t = now
                h = imu.health()
                elapsed = now - start_t
                acc_str = _acc_name(last_snap.accelerometer)
                gyr_str = _acc_name(last_snap.gyroscope)
                mag_part = (
                    f" mag={_acc_name(last_snap.magnetometer):10s}"
                    if active_mode == "9dof"
                    else ""
                )
                acc_norm = (
                    f" |a|={vec3_norm(last_snap.accelerometer.value):.2f}"
                    if last_snap.accelerometer is not None
                    else ""
                )
                rpy_part = ""
                pg_part = ""
                if last_snap.orientation is not None:
                    r, p, y = last_snap.orientation.euler_deg
                    gx, gy, gz = last_snap.orientation.projected_gravity
                    rpy_part = f" rpy=({r:+5.1f},{p:+5.1f},{y:+6.1f})"
                    pg_part = f" g=({gx:+.2f},{gy:+.2f},{gz:+.2f})"

                err_flag = ""
                if h.read_errors or h.write_errors or h.hub_resets:
                    err_flag = (
                        f" [WARN rd_err={h.read_errors} wr_err={h.write_errors} "
                        f"resets={h.hub_resets}]"
                    )

                guidance = _stage_guidance(last_snap, active_mode, min_accuracy, min_mag_accuracy)
                print(
                    f"[{elapsed:5.1f}s] acc={acc_str:10s} gyr={gyr_str:10s}{mag_part}"
                    f"{acc_norm}{rpy_part}{pg_part} ev={h.sensor_events}{err_flag} | {guidance}",
                    file=out,
                    flush=True,
                )

            if reached_target and auto_finish:
                print("\nTarget accuracy held steadily; finishing stream.", file=out)
                break
            if max_duration_s is not None and (now - start_t) >= max_duration_s:
                print(f"\nReached max duration ({max_duration_s:g} s).", file=out)
                break
    except KeyboardInterrupt:
        print("\nStreaming stopped by user.", file=out)

    health = imu.health()
    notes: list[str] = []
    if health.read_errors > 0 or health.write_errors > 0:
        notes.append(
            f"I2C bus logged errors (read={health.read_errors}, write={health.write_errors}); "
            "consider lowering --hz (e.g. 10-20 Hz) and checking wiring."
        )
    if health.hub_resets > 0:
        notes.append(f"Hub reset {health.hub_resets} time(s) during calibration.")

    dcd_saved = False
    mag_locked = False
    should_save = auto_save and reached_target
    if not auto_save:
        if not reached_target:
            print(
                "WARNING: Target accuracy was NOT reached for all sensors.",
                file=out,
            )
        should_save = confirm_fn(
            "Save calibration (DCD) to BNO085 flash ONCE? [y/N]: "
        )

    if should_save:
        imu.save_dcd_now()
        dcd_saved = True
        print("Saved Dynamic Calibration Data (DCD) to BNO085 flash.", file=out)
        if lock_mag_after_save:
            imu.set_dynamic_calibration(accel=True, gyro=True, mag=False)
            mag_locked = True
            print("Locked magnetometer dynamic calibration (accel=True, gyro=True, mag=False).", file=out)
    else:
        print("Skipped writing DCD to flash.", file=out)

    final_euler = (
        list(last_snap.orientation.euler_deg) if last_snap.orientation is not None else None
    )
    final_pg = (
        list(last_snap.orientation.projected_gravity)
        if last_snap.orientation is not None
        else None
    )

    report = ImuCalibrationReport(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        mode=active_mode,
        backend=info.backend,
        transport=info.transport,
        product_summary=info.product_summary,
        oscillator_type=info.oscillator_type,
        calibration_hz=active_hz,
        target_accuracy=min_accuracy.name,
        target_mag_accuracy=min_mag_accuracy.name,
        achieved_accel_accuracy=_acc_name(last_snap.accelerometer),
        achieved_gyro_accuracy=_acc_name(last_snap.gyroscope),
        achieved_mag_accuracy=(
            _acc_name(last_snap.magnetometer) if active_mode == "9dof" else None
        ),
        achieved_orientation_accuracy=_acc_name(last_snap.orientation),
        reached_target=reached_target,
        dcd_saved_to_flash=dcd_saved,
        mag_locked_after_save=mag_locked,
        mounting_quat_wxyz=(
            list(info.sensor_orientation_wxyz)
            if info.sensor_orientation_wxyz is not None
            else None
        ),
        final_euler_deg=final_euler,
        final_projected_gravity=final_pg,
        bus_health=asdict(health),
        notes=notes,
    )

    if output_path is not None:
        saved_file = report.save(output_path)
        print(f"Calibration report written to {saved_file}", file=out)

    return report


def verify_imu_calibration(
    imu: ImuBackend,
    config: ImuConfig,
    *,
    mode: ImuMode | None = None,
    hz: float | None = None,
    duration_s: float = 5.0,
    min_accuracy: AccuracyLevel = AccuracyLevel.MEDIUM,
    max_accel_norm_err_mps2: float = 0.5,
    max_gyro_norm_rads: float = 0.08,
    max_bus_errors: int = 0,
    expect_upright: bool = True,
    max_upright_tilt_deg: float = 15.0,
    out: TextIO = sys.stdout,
) -> ImuVerificationResult:
    """Stream stationary IMU data to verify flash DCD persistence, gravity, gyro zero-rate, and bus health."""
    active_mode: ImuMode = mode or config.mode
    active_hz = hz if hz is not None else config.stream_hz
    interval_us = max(5_000, int(round(1_000_000.0 / active_hz)))

    enable_mag = active_mode == "9dof"
    info = imu.get_info()
    print("=== Argo BNO085 Calibration Verification ===", file=out)
    print(f"Hub:      {info.product_summary}", file=out)
    print(
        f"Mode:     {active_mode.upper()} @ {active_hz:g} Hz for {duration_s:g} s "
        f"(DynCal: accel=True gyro=True mag={enable_mag})",
        file=out,
    )
    print("Keep the robot / IMU stationary and upright during verification...", file=out)

    # BNO085 boots with gyro dynamic calibration OFF by default (accel=True, gyro=False,
    # mag=True) and keeps GYROSCOPE status at UNRELIABLE until gyro ZRO tracking is enabled.
    # Enabling mode-matched dynamic calibration lets the hub lock turn-on gyro ZRO while
    # accel_accuracy + gravity_magnitude still prove flash DCD persistence.
    imu.set_dynamic_calibration(accel=True, gyro=True, mag=enable_mag)
    imu.enable_calibration_streams(active_mode, interval_us)

    start_t = time.monotonic()
    last_orient_ts = -1
    last_acc_ts = -1
    last_gyr_ts = -1
    fresh_samples = 0
    acc_norms: list[float] = []
    acc_vecs: list[Vec3] = []
    gyr_norms: list[float] = []
    proj_gs: list[Vec3] = []
    last_snap = ImuSnapshot()

    while (time.monotonic() - start_t) < duration_s:
        imu.service(timeout_ms=config.service_timeout_ms)
        snap = imu.snapshot(active_mode)
        last_snap = snap
        orient = snap.orientation
        if orient is not None and orient.host_timestamp_ns != last_orient_ts:
            last_orient_ts = orient.host_timestamp_ns
            fresh_samples += 1
            proj_gs.append(orient.projected_gravity)
        acc = snap.accelerometer
        if acc is not None and acc.host_timestamp_ns != last_acc_ts:
            last_acc_ts = acc.host_timestamp_ns
            acc_vecs.append(acc.value)
            acc_norms.append(vec3_norm(acc.value))
        gyr = snap.gyroscope
        if gyr is not None and gyr.host_timestamp_ns != last_gyr_ts:
            last_gyr_ts = gyr.host_timestamp_ns
            gyr_norms.append(vec3_norm(gyr.value))

    elapsed = time.monotonic() - start_t
    health = imu.health()

    mean_acc_norm = sum(acc_norms) / len(acc_norms) if acc_norms else None
    mean_acc_vec: Vec3 | None = None
    if acc_vecs:
        na = float(len(acc_vecs))
        mean_acc_vec = (
            sum(v[0] for v in acc_vecs) / na,
            sum(v[1] for v in acc_vecs) / na,
            sum(v[2] for v in acc_vecs) / na,
        )
    mean_gyr_norm = sum(gyr_norms) / len(gyr_norms) if gyr_norms else None
    mean_pg: list[float] | None = None
    upright_tilt_deg: float | None = None
    if proj_gs:
        n = float(len(proj_gs))
        mx = sum(g[0] for g in proj_gs) / n
        my = sum(g[1] for g in proj_gs) / n
        mz = sum(g[2] for g in proj_gs) / n
        mean_pg = [mx, my, mz]
        # Angle between body projected gravity and ideal upright (0, 0, -1)
        gn = max(1e-9, math.sqrt(mx * mx + my * my + mz * mz))
        cos_tilt = max(-1.0, min(1.0, -mz / gn))
        upright_tilt_deg = math.degrees(math.acos(cos_tilt))

    checks: list[VerificationCheck] = []
    checks.append(
        VerificationCheck(
            name="fresh_samples",
            passed=fresh_samples > 0,
            detail=f"{fresh_samples} fresh samples in {elapsed:.2f}s",
        )
    )

    orient_ok = (
        last_snap.orientation is not None
        and last_snap.orientation.accuracy >= min_accuracy
    )
    checks.append(
        VerificationCheck(
            name="orientation_accuracy",
            passed=orient_ok,
            detail=f"{_acc_name(last_snap.orientation)} (min {min_accuracy.name})",
        )
    )

    acc_ok = (
        last_snap.accelerometer is not None
        and last_snap.accelerometer.accuracy >= min_accuracy
    )
    checks.append(
        VerificationCheck(
            name="accel_accuracy",
            passed=acc_ok,
            detail=f"{_acc_name(last_snap.accelerometer)} (min {min_accuracy.name})",
        )
    )

    gyr_ok = (
        last_snap.gyroscope is not None
        and last_snap.gyroscope.accuracy >= min_accuracy
    )
    checks.append(
        VerificationCheck(
            name="gyro_accuracy",
            passed=gyr_ok,
            detail=f"{_acc_name(last_snap.gyroscope)} (min {min_accuracy.name})",
        )
    )

    if active_mode == "9dof":
        mag_ok = (
            last_snap.magnetometer is not None
            and last_snap.magnetometer.accuracy >= min_accuracy
        )
        checks.append(
            VerificationCheck(
                name="mag_accuracy",
                passed=mag_ok,
                detail=f"{_acc_name(last_snap.magnetometer)} (min {min_accuracy.name})",
            )
        )

    if mean_acc_norm is not None:
        acc_err = abs(mean_acc_norm - STANDARD_GRAVITY_MPS2)
        checks.append(
            VerificationCheck(
                name="gravity_magnitude",
                passed=acc_err <= max_accel_norm_err_mps2,
                detail=(
                    f"|a|={mean_acc_norm:.3f} m/s^2 "
                    f"(err={acc_err:.3f}, max={max_accel_norm_err_mps2:.2f})"
                ),
            )
        )
    else:
        checks.append(
            VerificationCheck(
                name="gravity_magnitude",
                passed=False,
                detail="no accelerometer samples received",
            )
        )

    if mean_gyr_norm is not None:
        checks.append(
            VerificationCheck(
                name="stationary_gyro_rate",
                passed=mean_gyr_norm <= max_gyro_norm_rads,
                detail=(
                    f"|w|={mean_gyr_norm:.4f} rad/s "
                    f"(max={max_gyro_norm_rads:.3f})"
                ),
            )
        )
    else:
        checks.append(
            VerificationCheck(
                name="stationary_gyro_rate",
                passed=False,
                detail="no gyroscope samples received",
            )
        )

    if expect_upright and upright_tilt_deg is not None and mean_pg is not None:
        acc_z_ok = True
        acc_detail = ""
        if mean_acc_vec is not None:
            min_z = STANDARD_GRAVITY_MPS2 * math.cos(math.radians(max_upright_tilt_deg)) - 1.0
            acc_z_ok = mean_acc_vec[2] >= min_z
            acc_detail = (
                f", acc=({mean_acc_vec[0]:+.2f}, {mean_acc_vec[1]:+.2f}, {mean_acc_vec[2]:+.2f})"
            )
        checks.append(
            VerificationCheck(
                name="upright_frame_alignment",
                passed=(upright_tilt_deg <= max_upright_tilt_deg) and acc_z_ok,
                detail=(
                    f"proj_g=({mean_pg[0]:+.3f}, {mean_pg[1]:+.3f}, {mean_pg[2]:+.3f}), "
                    f"tilt={upright_tilt_deg:.2f} deg (max={max_upright_tilt_deg:.1f} deg)"
                    f"{acc_detail}"
                ),
            )
        )

    total_errors = health.read_errors + health.write_errors + health.hub_resets
    checks.append(
        VerificationCheck(
            name="bus_health",
            passed=total_errors <= max_bus_errors,
            detail=(
                f"events={health.sensor_events}, read_err={health.read_errors}, "
                f"write_err={health.write_errors}, resets={health.hub_resets}"
            ),
        )
    )

    overall_passed = all(c.passed for c in checks)
    print("", file=out)
    for c in checks:
        tag = "PASS" if c.passed else "FAIL"
        print(f"  [{tag}] {c.name:24s} {c.detail}", file=out)
    print(f"\nVerification result: {'PASS' if overall_passed else 'FAIL'}", file=out)

    return ImuVerificationResult(
        passed=overall_passed,
        mode=active_mode,
        duration_s=elapsed,
        fresh_samples=fresh_samples,
        accel_accuracy=_acc_name(last_snap.accelerometer),
        gyro_accuracy=_acc_name(last_snap.gyroscope),
        mag_accuracy=_acc_name(last_snap.magnetometer) if active_mode == "9dof" else None,
        mean_accel_norm_mps2=mean_acc_norm,
        mean_gyro_norm_rads=mean_gyr_norm,
        mean_projected_gravity=mean_pg,
        upright_tilt_deg=upright_tilt_deg,
        bus_health=health,
        checks=checks,
    )


def _tilt_deg_from_quat(q_wxyz: QuatWxyz) -> float:
    pg = projected_gravity(q_wxyz)
    gz = max(-1.0, min(1.0, -float(pg[2])))
    return math.degrees(math.acos(gz))


def _wait_fresh_orientation(
    imu: ImuBackend,
    mode: ImuMode,
    *,
    min_fresh: int = 5,
    timeout_s: float = 2.0,
) -> ImuSnapshot:
    """Service the IMU until at least ``min_fresh`` distinct orientation samples arrive."""
    seen = 0
    last_key: tuple[int, int] | None = None
    last_snap = imu.snapshot(mode)
    deadline = time.monotonic() + max(0.05, timeout_s)
    while seen < min_fresh and time.monotonic() < deadline:
        imu.service(timeout_ms=20)
        snap = imu.snapshot(mode)
        last_snap = snap
        if snap.orientation is not None:
            key = (snap.orientation.sequence, snap.orientation.host_timestamp_ns)
            if key != last_key:
                last_key = key
                seen += 1
    return last_snap


def apply_imu_tare(
    imu: ImuBackend,
    *,
    x: bool = True,
    y: bool = True,
    z: bool = True,
    basis: TareMode = "game_rotation_vector",
    persist: bool = False,
    clear: bool = False,
    out: TextIO = sys.stdout,
) -> None:
    """Zero the BNO085 reference pose (tare) or clear an existing tare.

    Per CEVA SH-2 Reference Manual §6.4.4.1, the basis rotation vector MUST be
    actively streaming before ``sh2_setTareNow`` is issued; otherwise the hub has
    no live orientation sample to tare against.
    """
    if clear:
        imu.clear_tare()
        imu.service(timeout_ms=20)
        print("Cleared BNO085 tare.", file=out)
        return

    mode: ImuMode = "6dof" if basis == "game_rotation_vector" else "9dof"
    frs_before = imu.get_sensor_orientation() if persist else None

    # 1. Enable the basis rotation vector stream and wait for settled samples
    imu.enable_runtime_streams(mode, interval_us=20_000)
    before_snap = _wait_fresh_orientation(imu, mode, min_fresh=5, timeout_s=2.0)
    if before_snap.orientation is None:
        raise RuntimeError(
            f"Timed out waiting for {basis} orientation samples before taring."
        )
    rb, pb, yb = quat_to_euler_deg(before_snap.orientation.quaternion)
    tb = _tilt_deg_from_quat(before_snap.orientation.quaternion)
    print(
        f"Before tare: rpy=({rb:+6.2f}, {pb:+6.2f}, {yb:+6.2f})°  tilt={tb:.2f}°",
        file=out,
    )

    # 2. Apply tare while stream is active, then verify live orientation updated
    imu.set_tare_now(x=x, y=y, z=z, basis=basis)
    after_snap = _wait_fresh_orientation(imu, mode, min_fresh=5, timeout_s=1.5)
    print(f"Applied tare (axes=({x}, {y}, {z}), basis={basis}).", file=out)
    if after_snap.orientation is not None:
        ra, pa, ya = quat_to_euler_deg(after_snap.orientation.quaternion)
        ta = _tilt_deg_from_quat(after_snap.orientation.quaternion)
        print(
            f"After tare : rpy=({ra:+6.2f}, {pa:+6.2f}, {ya:+6.2f})°  tilt={ta:.2f}°",
            file=out,
        )

    # 3. Persist tare to flash (FRS 0x2D3E) and service so flash commit completes
    if persist:
        imu.persist_tare()
        _wait_fresh_orientation(imu, mode, min_fresh=5, timeout_s=0.5)
        frs_after = imu.get_sensor_orientation()
        print("Persisted tare to BNO085 flash.", file=out)
        if frs_after is not None:
            body_after = frs_orientation_to_body_from_sensor(frs_after)
            rf, pf, yf = quat_to_euler_deg(body_after)
            changed = frs_before is None or not quats_equivalent(frs_before, frs_after, tol=1e-4)
            status = "updated" if changed else "UNCHANGED"
            print(
                f"FRS 0x2D3E ({status}): Body<-Sensor rpy=({rf:+.2f}, {pf:+.2f}, {yf:+.2f})°",
                file=out,
            )
            if not changed and not (x and y and z):
                print(
                    "Note: BNO085 Persist Tare may ignore partial-axis tares on some firmware. "
                    "If tilt did not persist after reopen, retry with `--axes xyz --persist`.",
                    file=out,
                )


def configure_imu_mounting(
    imu: ImuBackend,
    q_body_from_sensor: QuatWxyz | None = None,
    *,
    raw_frs_quat: QuatWxyz | None = None,
    out: TextIO = sys.stdout,
) -> QuatWxyz | None:
    """Read or write persistent mounting rotation (FRS ``0x2D3E``) on the BNO085.

    Args:
        q_body_from_sensor: Standard Hamilton quaternion ``(w, x, y, z)`` transforming
            sensor-frame vectors into the robot body FLU frame (``v_body = R * v_sensor``).
            Automatically converted to the CEVA SH-2 FRS ``0x2D3E`` internal hub
            convention ``(w, -y, -x, +z)`` before flashing.
        raw_frs_quat: Optional raw CEVA FRS ``0x2D3E`` quaternion ``(Qw, Qx, Qy, Qz)``
            copied directly from the BNO08x Datasheet table (bypasses axis remapping).

    Returns:
        The standard Hamilton ``q_body_from_sensor`` quaternion ``(w, x, y, z)``,
        or ``None`` when reading an unset FRS record.
    """
    if q_body_from_sensor is not None and raw_frs_quat is not None:
        raise ValueError("Specify either q_body_from_sensor or raw_frs_quat, not both.")

    if q_body_from_sensor is None and raw_frs_quat is None:
        current_frs = imu.get_sensor_orientation()
        if current_frs is None:
            print("FRS 0x2D3E mounting orientation is unset (identity sensor frame).", file=out)
            return None
        current_body = frs_orientation_to_body_from_sensor(current_frs)
        r, p, y = quat_to_euler_deg(current_body)
        print(
            f"Current FRS 0x2D3E:   "
            f"wxyz=({current_frs[0]:+.5f}, {current_frs[1]:+.5f}, {current_frs[2]:+.5f}, {current_frs[3]:+.5f})",
            file=out,
        )
        print(
            f"Decoded Body<-Sensor: "
            f"wxyz=({current_body[0]:+.5f}, {current_body[1]:+.5f}, {current_body[2]:+.5f}, {current_body[3]:+.5f}) "
            f"rpy=({r:.1f}, {p:.1f}, {y:.1f}) deg",
            file=out,
        )
        return current_body

    if raw_frs_quat is not None:
        q_frs = quat_normalize(raw_frs_quat)
        q_body = frs_orientation_to_body_from_sensor(q_frs)
    else:
        assert q_body_from_sensor is not None
        q_body = quat_normalize(q_body_from_sensor)
        q_frs = body_from_sensor_to_frs_orientation(q_body)

    r, p, y = quat_to_euler_deg(q_body)
    imu.set_sensor_orientation(q_frs)
    print(
        f"Wrote FRS 0x2D3E:     "
        f"wxyz=({q_frs[0]:+.5f}, {q_frs[1]:+.5f}, {q_frs[2]:+.5f}, {q_frs[3]:+.5f})",
        file=out,
    )
    print(
        f"Body<-Sensor (FLU):   "
        f"wxyz=({q_body[0]:+.5f}, {q_body[1]:+.5f}, {q_body[2]:+.5f}, {q_body[3]:+.5f}) "
        f"rpy=({r:.1f}, {p:.1f}, {y:.1f}) deg",
        file=out,
    )
    print("Note: set_sensor_orientation reboots the hub; run 'uv run argo-setup imu verify' next.", file=out)
    return q_body


def reset_imu_dcd(
    imu: ImuBackend,
    *,
    force: bool = False,
    confirm_fn: ConfirmFn = default_confirm,
    out: TextIO = sys.stdout,
) -> bool:
    """Erase Dynamic Calibration Data (DCD) in BNO085 flash and reset the hub."""
    ok = force or confirm_fn(
        "Erase ALL stored BNO085 calibration (DCD) in flash and reset hub? [y/N]: "
    )
    if not ok:
        print("Aborted DCD reset.", file=out)
        return False
    imu.clear_dcd_and_reset()
    print("Cleared DCD flash and reset BNO085. Run 'imu calibrate' to recalibrate.", file=out)
    return True


def diagnose_imu(
    imu: ImuBackend,
    *,
    interval_us: int = 50_000,
    window_s: float = 0.4,
    out: TextIO = sys.stdout,
) -> None:
    """Inspect SH-2 hub errors, per-sensor Get Feature intervals, counts, and sample delivery."""
    info = imu.get_info()
    print("=== Argo BNO085 Deep Diagnostics ===", file=out)
    print(f"Hub:       {info.product_summary}", file=out)
    print(f"Transport: {info.transport}", file=out)
    if info.dynamic_calibration is not None:
        dc = info.dynamic_calibration
        print(
            f"DynCal:    accel={dc.accel} gyro={dc.gyro} mag={dc.mag} "
            f"planar={dc.planar} on_table={dc.on_table}",
            file=out,
        )

    dev = getattr(imu, "_imu", None)
    bx = getattr(imu, "_bx", None)
    if dev is None or bx is None:
        print("Low-level diagnostics are only available on the hardware BNO085 backend.", file=out)
        return

    try:
        errs = dev.get_errors(0)
        err_list = [(e.severity, e.source, e.error, e.module, e.code) for e in errs]
        print(f"Hub Errors ({len(err_list)}): {err_list}", file=out)
    except Exception as exc:
        print(f"Hub Errors: <error reading: {exc}>", file=out)

    async_log: list[tuple[str, int]] = []
    cb_id = dev.set_on_reset(lambda e: async_log.append((e.kind.name, int(e.sensor_id))))

    def check_sensor(name: str, sid: object, getter) -> None:
        async_log.clear()
        dev.enable_sensor(sid, interval_us)
        t0 = time.monotonic()
        while (time.monotonic() - t0) < window_s:
            dev.service(timeout_ms=10)

        try:
            sc_interval: int | str = dev.get_sensor_config(sid).report_interval_us
        except Exception as exc:
            sc_interval = f"ERR({exc})"
        try:
            c = dev.get_counts(sid)
            counts_str = f"off={c.offered},acc={c.accepted},on={c.on}"
        except Exception as exc:
            counts_str = f"ERR({exc})"

        sample = getter()
        print(
            f"  {name:22s} interval={sc_interval} counts=({counts_str}) "
            f"sample={sample is not None} async={async_log}",
            file=out,
        )
        if sample is not None:
            if name == "ACCELEROMETER":
                v = sample.value
                norm = vec3_norm((float(v.x), float(v.y), float(v.z)))
                print(
                    f"    -> acc=({v.x:+.3f}, {v.y:+.3f}, {v.z:+.3f}) |a|={norm:.3f} "
                    f"status={int(sample.accuracy)}",
                    file=out,
                )
            elif name == "GYROSCOPE":
                v = sample.value
                print(
                    f"    -> gyr=({v.x:+.4f}, {v.y:+.4f}, {v.z:+.4f}) status={int(sample.accuracy)}",
                    file=out,
                )
            elif name in ("GAME_ROTATION_VECTOR", "ROTATION_VECTOR"):
                q = sample.quaternion
                print(
                    f"    -> q=({q.w:+.4f}, {q.x:+.4f}, {q.y:+.4f}, {q.z:+.4f}) "
                    f"status={int(sample.accuracy)}",
                    file=out,
                )

    try:
        print("\n--- Before set_dynamic_calibration ---", file=out)
        for name, sid, getter in (
            ("GAME_ROTATION_VECTOR", bx.SensorId.GAME_ROTATION_VECTOR, dev.get_game_rotation_vector),
            ("GYROSCOPE", bx.SensorId.GYROSCOPE, dev.get_gyroscope),
            ("GYROSCOPE_RAW", bx.SensorId.GYROSCOPE_RAW, dev.get_gyroscope_raw),
            ("ACCELEROMETER", bx.SensorId.ACCELEROMETER, dev.get_accelerometer),
            ("ROTATION_VECTOR", bx.SensorId.ROTATION_VECTOR, dev.get_rotation_vector),
        ):
            check_sensor(name, sid, getter)

        print("\n--- After set_dynamic_calibration(accel=True, gyro=True, mag=False) ---", file=out)
        dev.set_dynamic_calibration(accel=True, gyro=True, mag=False)
        for name, sid, getter in (
            ("GAME_ROTATION_VECTOR", bx.SensorId.GAME_ROTATION_VECTOR, dev.get_game_rotation_vector),
            ("GYROSCOPE", bx.SensorId.GYROSCOPE, dev.get_gyroscope),
        ):
            check_sensor(name, sid, getter)
    finally:
        dev.clear_callback(cb_id)
        if hasattr(imu, "_on_async_event"):
            imu._reset_cb_id = dev.set_on_reset(imu._on_async_event)
