"""Command-line interface for Argo Humanoid physical setup and calibration."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from .calibration.bench_check import BenchCheckConfig, run_bench_check
from .calibration.imu import (
    apply_imu_tare,
    configure_imu_mounting,
    diagnose_imu,
    probe_imu,
    reset_imu_dcd,
    run_imu_calibration,
    verify_imu_calibration,
)
from .calibration.servos import (
    apply_servo_limits,
    calibrate_servo_homing,
    capture_servo_pose,
    command_servo_pose,
    diagnose_servo_bus,
    jog_servo,
    monitor_servos,
    probe_servos,
    sweep_ankle_kinematics,
    sweep_servo_limits,
    sync_usd_servo_limits,
    verify_servos,
)
from .calibration.sysid import SysIdConfig, run_actuator_sysid
from .config import ImuConfig, RobotConfig, ServoBusConfig, default_config_path, load_robot_config
from .imu import AccuracyLevel, create_imu
from .math_utils import (
    ARGO_IMU_AXES,
    MOUNTING_PRESETS,
    euler_deg_to_quat,
    quat_to_euler_deg,
    resolve_mounting_preset,
    sensor_axes_to_body_quat,
)
from .rl import (
    USD_JOINT_ORDER,
    ArgoRobotInterface,
    OnnxPolicy,
    OnnxPolicyV32,
    OnnxPolicyV34G,
    PolicyContract,
    PolicyContractV32,
    PolicyContractV34G,
    PolicyRunnerConfig,
    PolicyRunnerV32Config,
    PolicyRunnerV34GConfig,
    SafetyConfig,
    ZeroActionPolicy,
    run_policy,
    run_policy_v32,
    run_policy_v34g,
    verify_offline_runner_v32,
    verify_offline_runner_v34g,
)
from .servos import create_servo_bus


def _add_imu_hw_args(parser: argparse.ArgumentParser) -> None:
    grp = parser.add_argument_group("IMU hardware overrides (defaults from robot.json)")
    grp.add_argument("--i2c", dest="device_path", help="I2C device path (default: /dev/i2c-7)")
    grp.add_argument(
        "--address",
        type=lambda s: int(s, 0),
        help="7-bit I2C address, e.g. 0x4a or 0x4b",
    )
    grp.add_argument("--gpiochip", dest="gpio_chip_path", help="libgpiod chip (default: /dev/gpiochip0)")
    grp.add_argument("--hintn", dest="hintn_line_offset", type=int, help="HINTN GPIO line offset (default: 105)")
    grp.add_argument(
        "--nrst",
        dest="nrst_line_offset",
        type=int,
        help="NRST GPIO line offset (default: 106; use -1 for external manual reset)",
    )
    grp.add_argument(
        "--nrst-open-drain",
        action="store_true",
        default=None,
        help="Use open-drain NRST (do NOT use on Jetson Orin Nano TXB0108 header)",
    )
    grp.add_argument(
        "--mock",
        action="store_true",
        help="Use in-process software mock BNO085 instead of physical I2C hardware",
    )


def _apply_imu_overrides(base: ImuConfig, args: argparse.Namespace) -> ImuConfig:
    return ImuConfig(
        transport="mock" if args.mock else base.transport,
        device_path=args.device_path if args.device_path is not None else base.device_path,
        address=args.address if args.address is not None else base.address,
        gpio_chip_path=(
            args.gpio_chip_path if args.gpio_chip_path is not None else base.gpio_chip_path
        ),
        hintn_line_offset=(
            args.hintn_line_offset
            if args.hintn_line_offset is not None
            else base.hintn_line_offset
        ),
        nrst_line_offset=(
            args.nrst_line_offset if args.nrst_line_offset is not None else base.nrst_line_offset
        ),
        reset_open_drain=(
            True if args.nrst_open_drain else base.reset_open_drain
        ),
        advert_timeout_ms=base.advert_timeout_ms,
        mode=getattr(args, "mode", None) or base.mode,
        calibration_hz=base.calibration_hz,
        stream_hz=base.stream_hz,
        service_timeout_ms=base.service_timeout_ms,
        mounting_position_m=base.mounting_position_m,
        sensor_axes_in_body=base.sensor_axes_in_body,
        mounting_quat_wxyz=base.mounting_quat_wxyz,
    )


def _cmd_imu_probe(cfg: RobotConfig, args: argparse.Namespace) -> int:
    imu_cfg = _apply_imu_overrides(cfg.imu, args)
    with create_imu(imu_cfg, mock=args.mock) as imu:
        probe_imu(imu, config=imu_cfg)
    return 0


def _cmd_imu_calibrate(cfg: RobotConfig, args: argparse.Namespace) -> int:
    imu_cfg = _apply_imu_overrides(cfg.imu, args)
    output_path = (
        Path(args.output)
        if args.output is not None
        else Path(cfg.calibration_dir) / "imu_calibration.json"
    )
    mock_kwargs = {"initial_accuracy": AccuracyLevel.UNRELIABLE, "ramp_cycles": 6} if args.mock else {}
    with create_imu(imu_cfg, mock=args.mock, **mock_kwargs) as imu:
        report = run_imu_calibration(
            imu,
            imu_cfg,
            mode=args.mode or imu_cfg.mode,
            hz=args.hz,
            min_accuracy=AccuracyLevel.parse(args.min_accuracy),
            min_mag_accuracy=AccuracyLevel.parse(args.min_mag_accuracy),
            hold_ready_s=args.hold_ready_s,
            max_duration_s=args.max_duration_s,
            auto_finish=args.auto_finish,
            auto_save=args.yes,
            lock_mag_after_save=args.lock_mag_after_save,
            output_path=None if args.no_report else output_path,
        )
    return 0 if report.reached_target else 1


def _cmd_imu_verify(cfg: RobotConfig, args: argparse.Namespace) -> int:
    imu_cfg = _apply_imu_overrides(cfg.imu, args)
    with create_imu(imu_cfg, mock=args.mock) as imu:
        result = verify_imu_calibration(
            imu,
            imu_cfg,
            mode=args.mode or imu_cfg.mode,
            hz=args.hz,
            duration_s=args.duration,
            min_accuracy=AccuracyLevel.parse(args.min_accuracy),
            max_accel_norm_err_mps2=args.max_accel_err,
            max_gyro_norm_rads=args.max_gyro_rate,
            max_bus_errors=args.max_bus_errors,
            expect_upright=not args.no_upright_check,
            max_upright_tilt_deg=args.max_tilt_deg,
        )
    return 0 if result.passed else 1


def _cmd_imu_tare(cfg: RobotConfig, args: argparse.Namespace) -> int:
    imu_cfg = _apply_imu_overrides(cfg.imu, args)
    axes_str = args.axes.lower()
    with create_imu(imu_cfg, mock=args.mock) as imu:
        apply_imu_tare(
            imu,
            x="x" in axes_str,
            y="y" in axes_str,
            z="z" in axes_str,
            basis=args.basis,
            persist=args.persist,
            clear=args.clear,
        )
    return 0


def _cmd_imu_mounting(cfg: RobotConfig, args: argparse.Namespace) -> int:
    imu_cfg = _apply_imu_overrides(cfg.imu, args)
    target_q = None
    raw_frs_q = None
    new_axes: tuple[str, str, str] | None = None
    axes_explicit = False

    if args.apply_config:
        target_q = imu_cfg.mounting_quat_wxyz
        new_axes = imu_cfg.sensor_axes_in_body
        axes_explicit = True
    elif args.axes is not None:
        new_axes = (args.axes[0], args.axes[1], args.axes[2])
        target_q = sensor_axes_to_body_quat(*new_axes)
        axes_explicit = True
    elif args.preset is not None:
        target_q = resolve_mounting_preset(args.preset)
        if args.preset == "argo":
            new_axes = ARGO_IMU_AXES
            axes_explicit = True
        elif args.preset == "identity":
            new_axes = ("forward", "left", "up")
            axes_explicit = True
    elif args.rpy is not None:
        target_q = euler_deg_to_quat(args.rpy[0], args.rpy[1], args.rpy[2])
    elif args.quat is not None:
        target_q = (args.quat[0], args.quat[1], args.quat[2], args.quat[3])
    elif args.raw_frs_quat is not None:
        raw_frs_q = (
            args.raw_frs_quat[0],
            args.raw_frs_quat[1],
            args.raw_frs_quat[2],
            args.raw_frs_quat[3],
        )

    with create_imu(imu_cfg, mock=args.mock) as imu:
        result_q = configure_imu_mounting(imu, target_q, raw_frs_quat=raw_frs_q)

    wrote_orientation = target_q is not None or raw_frs_q is not None
    if wrote_orientation and result_q is not None and args.save_config:
        cfg.imu.mounting_quat_wxyz = result_q
        cfg.imu.sensor_axes_in_body = new_axes if axes_explicit else None
        target_path = Path(args.config) if args.config else default_config_path()
        saved = cfg.save(target_path)
        print(f"Updated mounting_quat_wxyz in {saved}")
    return 0


def _cmd_imu_reset_dcd(cfg: RobotConfig, args: argparse.Namespace) -> int:
    imu_cfg = _apply_imu_overrides(cfg.imu, args)
    with create_imu(imu_cfg, mock=args.mock) as imu:
        cleared = reset_imu_dcd(imu, force=args.yes)
    return 0 if cleared else 1


def _cmd_imu_diagnose(cfg: RobotConfig, args: argparse.Namespace) -> int:
    imu_cfg = _apply_imu_overrides(cfg.imu, args)
    with create_imu(imu_cfg, mock=args.mock) as imu:
        diagnose_imu(imu)
    return 0


def _cmd_config_show(cfg: RobotConfig, _args: argparse.Namespace) -> int:
    print(json.dumps(cfg.to_dict(), indent=2))
    return 0


def _add_servo_hw_args(parser: argparse.ArgumentParser) -> None:
    grp = parser.add_argument_group("Servo hardware overrides (defaults from robot.json)")
    grp.add_argument("--device", help="Serial device path (default from config: /dev/ttyACM0)")
    grp.add_argument("--baudrate", type=int, help="Serial baud rate (default: 115200)")
    grp.add_argument(
        "--read-timeout-ms",
        type=int,
        default=None,
        help="Per-servo serial read timeout in ms (default from config: 10)",
    )
    grp.add_argument(
        "--max-retries",
        type=int,
        default=None,
        help="Per-transaction retries on transient timeout/checksum errors (default from config: 0)",
    )
    grp.add_argument(
        "--simulate",
        action="store_true",
        help="Use hiwonder_bus C++ in-process simulator instead of serial hardware",
    )
    grp.add_argument(
        "--mock",
        action="store_true",
        help="Use pure-Python mock servo bus (no native hiwonder_bus required)",
    )


def _apply_servo_overrides(base: ServoBusConfig, args: argparse.Namespace) -> ServoBusConfig:
    read_timeout_override = getattr(args, "read_timeout_ms", None)
    max_retries_override = getattr(args, "max_retries", None)
    return ServoBusConfig(
        device=args.device if args.device is not None else base.device,
        baudrate=args.baudrate if args.baudrate is not None else base.baudrate,
        read_timeout_ms=(
            int(read_timeout_override) if read_timeout_override is not None else base.read_timeout_ms
        ),
        write_timeout_ms=base.write_timeout_ms,
        max_retries=(
            int(max_retries_override) if max_retries_override is not None else base.max_retries
        ),
        low_latency=base.low_latency,
        joints=list(base.joints),
    )


def _cmd_servo_scan(cfg: RobotConfig, args: argparse.Namespace) -> int:
    servo_cfg = _apply_servo_overrides(cfg.servos, args)
    with create_servo_bus(servo_cfg, simulate=args.simulate, mock=args.mock) as bus:
        found = bus.scan_ids(first=args.first, last=args.last)
    expected = set(servo_cfg.servo_ids)
    missing = sorted(expected - set(found))
    extra = sorted(set(found) - expected)
    print(f"Found servo IDs:    {found}")
    print(f"Expected Argo IDs:  {servo_cfg.servo_ids}")
    if missing:
        print(f"Missing IDs:        {missing}")
    if extra:
        print(f"Unexpected IDs:     {extra}")
    return 0 if not missing else 1


def _cmd_servo_probe(cfg: RobotConfig, args: argparse.Namespace) -> int:
    servo_cfg = _apply_servo_overrides(cfg.servos, args)
    with create_servo_bus(servo_cfg, simulate=args.simulate, mock=args.mock) as bus:
        report = probe_servos(bus)
    if args.output:
        saved = report.save(args.output)
        print(f"Probe report written to {saved}")
    return 0 if report.all_online else 1


def _cmd_servo_verify(cfg: RobotConfig, args: argparse.Namespace) -> int:
    servo_cfg = _apply_servo_overrides(cfg.servos, args)
    with create_servo_bus(servo_cfg, simulate=args.simulate, mock=args.mock) as bus:
        result = verify_servos(
            bus,
            min_vin_mv=args.min_vin_mv,
            max_vin_mv=args.max_vin_mv,
            max_temp_c=args.max_temp_c,
            max_bus_errors=args.max_bus_errors,
            benchmark_samples=args.benchmark_samples,
        )
    return 0 if result.passed else 1


def _cmd_servo_monitor(cfg: RobotConfig, args: argparse.Namespace) -> int:
    servo_cfg = _apply_servo_overrides(cfg.servos, args)
    with create_servo_bus(servo_cfg, simulate=args.simulate, mock=args.mock) as bus:
        monitor_servos(
            bus,
            duration_s=args.duration,
            hz=args.hz,
            show_delta=args.delta,
        )
    return 0


def _cmd_servo_diagnose(cfg: RobotConfig, args: argparse.Namespace) -> int:
    servo_cfg = _apply_servo_overrides(cfg.servos, args)
    with create_servo_bus(servo_cfg, simulate=args.simulate, mock=args.mock) as bus:
        report = diagnose_servo_bus(
            bus,
            duration_s=float(args.duration),
            hz=float(args.hz),
        )
    return 0 if report.passed else 1


def _cmd_servo_torque(cfg: RobotConfig, args: argparse.Namespace) -> int:
    servo_cfg = _apply_servo_overrides(cfg.servos, args)
    enable = bool(args.on)
    target_ids = args.ids if args.ids else None
    with create_servo_bus(servo_cfg, simulate=args.simulate, mock=args.mock) as bus:
        bus.set_torque(enable, target_ids)
    scope = f"IDs {target_ids}" if target_ids is not None else "all 10 Argo servos"
    state = "ENABLED" if enable else "DISABLED"
    print(f"Torque {state} for {scope} (verified).")
    return 0


def _cmd_servo_stop(cfg: RobotConfig, args: argparse.Namespace) -> int:
    servo_cfg = _apply_servo_overrides(cfg.servos, args)
    with create_servo_bus(servo_cfg, simulate=args.simulate, mock=args.mock) as bus:
        bus.broadcast_stop()
    print("Broadcast MOVE_STOP (0xFE) sent to servo bus.")
    return 0


def _cmd_servo_pose(cfg: RobotConfig, args: argparse.Namespace) -> int:
    servo_cfg = _apply_servo_overrides(cfg.servos, args)
    pose_name = "home" if args.home else "crouch"
    with create_servo_bus(servo_cfg, simulate=args.simulate, mock=args.mock) as bus:
        command_servo_pose(
            bus,
            pose=pose_name,
            time_ms=args.time_ms,
            execute=args.execute,
            enable_torque=args.enable_torque,
        )
    return 0


def _cmd_servo_jog(cfg: RobotConfig, args: argparse.Namespace) -> int:
    servo_cfg = _apply_servo_overrides(cfg.servos, args)
    with create_servo_bus(servo_cfg, simulate=args.simulate, mock=args.mock) as bus:
        jog_servo(
            bus,
            args.id,
            target_deg=args.target,
            delta_deg=args.delta,
            time_ms=args.time_ms,
            execute=args.execute,
            enable_torque=args.enable_torque,
        )
    return 0


def _cmd_servo_capture(cfg: RobotConfig, args: argparse.Namespace) -> int:
    servo_cfg = _apply_servo_overrides(cfg.servos, args)
    with create_servo_bus(servo_cfg, simulate=args.simulate, mock=args.mock) as bus:
        captured = capture_servo_pose(bus, target=args.target)
    if args.save_config:
        for j in cfg.servos.joints:
            if args.target == "home":
                j.home_deg = captured[j.servo_id]
            else:
                j.crouch_deg = captured[j.servo_id]
        target_path = Path(args.config) if args.config else default_config_path()
        saved = cfg.save(target_path)
        print(f"Saved captured {args.target} pose to {saved}")
    return 0


def _save_usd_limits_to_config(
    cfg: RobotConfig,
    plans: Sequence,
    config_path: str | None,
) -> None:
    by_id = {p.servo_id: p for p in plans}
    for j in cfg.servos.joints:
        plan = by_id.get(j.servo_id)
        if plan is not None and not plan.coupled:
            j.min_deg, j.max_deg = plan.target_deg
    target_path = Path(config_path) if config_path else default_config_path()
    saved = cfg.save(target_path)
    print(f"Saved USD-matched angle limits to {saved}")


def _cmd_servo_limits(cfg: RobotConfig, args: argparse.Namespace) -> int:
    servo_cfg = _apply_servo_overrides(cfg.servos, args)
    vin_limits = None
    if args.vin_min is not None or args.vin_max is not None:
        if args.vin_min is None or args.vin_max is None:
            raise ValueError("Specify both --vin-min and --vin-max together.")
        vin_limits = (args.vin_min, args.vin_max)

    if args.from_usd:
        usd_path = args.usd or cfg.usd_asset
        with create_servo_bus(servo_cfg, simulate=args.simulate, mock=args.mock) as bus:
            plans = sync_usd_servo_limits(
                bus,
                usd_path,
                servo_ids=args.ids,
                exact_usd=args.exact_usd,
                execute=args.execute,
            )
            if vin_limits is not None or args.temp_max is not None:
                apply_servo_limits(
                    bus,
                    apply_angle_limits=False,
                    vin_limits_mv=vin_limits,
                    max_temp_c=args.temp_max,
                    servo_ids=args.ids,
                    execute=args.execute,
                )
        if args.save_config:
            _save_usd_limits_to_config(cfg, plans, args.config)
        return 0

    with create_servo_bus(servo_cfg, simulate=args.simulate, mock=args.mock) as bus:
        apply_servo_limits(
            bus,
            apply_angle_limits=args.apply_angle_limits,
            vin_limits_mv=vin_limits,
            max_temp_c=args.temp_max,
            servo_ids=args.ids,
            execute=args.execute,
        )
    return 0


def _cmd_servo_calibrate_home(cfg: RobotConfig, args: argparse.Namespace) -> int:
    servo_cfg = _apply_servo_overrides(cfg.servos, args)
    usd_path = args.usd or cfg.usd_asset
    with create_servo_bus(servo_cfg, simulate=args.simulate, mock=args.mock) as bus:
        result = calibrate_servo_homing(
            bus,
            servo_ids=args.ids,
            target_deg=args.target_deg,
            mode=args.mode,
            hold_others=not args.no_hold_others,
            move_time_ms=args.move_time_ms,
            reset=args.reset,
            dry_run=args.dry_run,
            permanent=args.permanent,
            auto_confirm=args.yes,
        )
        plans = None
        if args.sync_usd_limits and not result.aborted:
            print("")
            plans = sync_usd_servo_limits(
                bus,
                usd_path,
                servo_ids=args.ids,
                exact_usd=args.exact_usd,
                execute=not args.dry_run,
            )
    if plans is not None and args.save_config and not result.aborted:
        _save_usd_limits_to_config(cfg, plans, args.config)
    if any(e.out_of_range for e in result.entries):
        return 1
    return 0


def _cmd_servo_test_limits(cfg: RobotConfig, args: argparse.Namespace) -> int:
    servo_cfg = _apply_servo_overrides(cfg.servos, args)
    with create_servo_bus(servo_cfg, simulate=args.simulate, mock=args.mock) as bus:
        result = sweep_servo_limits(
            bus,
            servo_ids=args.ids,
            include_ankles=args.include_ankles,
            margin_deg=args.margin_deg,
            time_ms=args.time_ms,
            hold_ms=args.hold_ms,
            execute=args.execute,
            auto_confirm=args.yes,
        )
    if result.aborted or any(e.warning for e in result.entries):
        return 1
    return 0


def _cmd_servo_test_ankles(cfg: RobotConfig, args: argparse.Namespace) -> int:
    servo_cfg = _apply_servo_overrides(cfg.servos, args)
    usd_path = args.usd or cfg.usd_asset
    with create_servo_bus(servo_cfg, simulate=args.simulate, mock=args.mock) as bus:
        result = sweep_ankle_kinematics(
            bus,
            leg=args.leg,
            pitch_deg=args.pitch_deg,
            roll_deg=args.roll_deg,
            usd_path=usd_path,
            margin_deg=args.margin_deg,
            time_ms=args.time_ms,
            hold_ms=args.hold_ms,
            execute=args.execute,
            auto_confirm=args.yes,
        )
    if result.aborted or any(e.warning for e in result.entries):
        return 1
    return 0


def _add_robot_hw_args(parser: argparse.ArgumentParser) -> None:
    grp = parser.add_argument_group("Robot hardware overrides (defaults from robot.json)")
    grp.add_argument("--device", help="Servo serial device path (default from config: /dev/ttyACM0)")
    grp.add_argument("--baudrate", type=int, help="Servo serial baud rate (default: 115200)")
    grp.add_argument(
        "--read-timeout-ms",
        type=int,
        default=None,
        help="Per-servo serial read timeout in ms (default from config: 10)",
    )
    grp.add_argument(
        "--max-retries",
        type=int,
        default=None,
        help="Per-transaction retries on transient timeout/checksum errors (default from config: 0)",
    )
    grp.add_argument("--i2c", dest="device_path", help="IMU I2C device path (default: /dev/i2c-7)")
    grp.add_argument("--imu-hz", type=float, default=None, help="IMU stream rate in Hz (default from config)")
    grp.add_argument(
        "--simulate",
        action="store_true",
        help="Use hiwonder_bus C++ simulator for servos (IMU still uses hardware unless --mock)",
    )
    grp.add_argument(
        "--mock",
        action="store_true",
        help="Use pure-Python mock IMU + mock servo bus (no hardware required)",
    )


def _apply_robot_overrides(cfg: RobotConfig, args: argparse.Namespace) -> RobotConfig:
    imu_cfg = ImuConfig(
        transport=cfg.imu.transport,
        device_path=args.device_path if args.device_path is not None else cfg.imu.device_path,
        address=cfg.imu.address,
        gpio_chip_path=cfg.imu.gpio_chip_path,
        hintn_line_offset=cfg.imu.hintn_line_offset,
        nrst_line_offset=cfg.imu.nrst_line_offset,
        reset_open_drain=cfg.imu.reset_open_drain,
        advert_timeout_ms=cfg.imu.advert_timeout_ms,
        mode=cfg.imu.mode,
        calibration_hz=cfg.imu.calibration_hz,
        stream_hz=args.imu_hz if args.imu_hz is not None else cfg.imu.stream_hz,
        service_timeout_ms=cfg.imu.service_timeout_ms,
        mounting_position_m=cfg.imu.mounting_position_m,
        sensor_axes_in_body=cfg.imu.sensor_axes_in_body,
        mounting_quat_wxyz=cfg.imu.mounting_quat_wxyz,
    )
    servo_cfg = _apply_servo_overrides(cfg.servos, args)
    return RobotConfig(
        name=cfg.name,
        usd_asset=cfg.usd_asset,
        rl_task=cfg.rl_task,
        imu=imu_cfg,
        servos=servo_cfg,
        calibration_dir=cfg.calibration_dir,
    )


def _cmd_robot_state(cfg: RobotConfig, args: argparse.Namespace) -> int:
    eff_cfg = _apply_robot_overrides(cfg, args)
    safety = SafetyConfig(disable_torque_on_exit=False)
    period_s = 1.0 / max(0.5, float(args.hz))
    unit = "rad" if args.radians else "deg"

    with ArgoRobotInterface(
        eff_cfg,
        mock=args.mock,
        simulate_servos=args.simulate,
        safety=safety,
        imu_hz=args.imu_hz,
    ) as robot:
        print(
            f"=== Argo Unified Robot State (read-only, units={unit}, {args.hz:.1f} Hz) ==="
        )
        print("Press Ctrl+C to stop.\n")
        start_t = time.monotonic()
        try:
            while True:
                loop_t0 = time.monotonic()
                obs = robot.read_observation(check_safety=False)
                timing = robot.last_timing
                roll_b, pitch_b, yaw_b = quat_to_euler_deg(obs.base_quat_wxyz)
                gx, gy, gz = obs.projected_gravity
                wx, wy, wz = obs.base_ang_vel
                elapsed = loop_t0 - start_t
                t_ms = timing.total_ms if timing is not None else 0.0
                print(
                    f"[t={elapsed:6.2f}s | {t_ms:4.1f}ms] "
                    f"IMU rpy=({roll_b:+5.1f},{pitch_b:+5.1f},{yaw_b:+5.1f})° "
                    f"tilt={obs.tilt_deg:4.1f}° g=({gx:+.2f},{gy:+.2f},{gz:+.2f}) "
                    f"w=({wx:+.2f},{wy:+.2f},{wz:+.2f}) rad/s"
                )
                pos_map = obs.joint_pos_dict()
                vel_map = obs.joint_vel_dict()
                for leg in ("right", "left"):
                    items: list[str] = []
                    for suffix, short in (
                        ("hip_pitch", "HP"),
                        ("hip_roll", "HR"),
                        ("knee_pitch", "KP"),
                        ("ankle_pitch", "AP"),
                        ("ankle_roll", "AR"),
                    ):
                        jname = f"{leg}_{suffix}"
                        p = pos_map[jname]
                        v = vel_map[jname]
                        if args.radians:
                            items.append(f"{short}={p:+.3f}({v:+.2f})")
                        else:
                            items.append(f"{short}={math.degrees(p):+5.1f}°")
                    print(f"  {leg:<5s}: " + "  ".join(items))

                if args.once:
                    break
                if args.duration is not None and (time.monotonic() - start_t) >= args.duration:
                    break
                sleep_s = period_s - (time.monotonic() - loop_t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
        except KeyboardInterrupt:
            print("\nStopped by user.")
    return 0


def _cmd_robot_benchmark(cfg: RobotConfig, args: argparse.Namespace) -> int:
    eff_cfg = _apply_robot_overrides(cfg, args)
    safety = SafetyConfig(disable_torque_on_exit=False)
    with ArgoRobotInterface(
        eff_cfg,
        mock=args.mock,
        simulate_servos=args.simulate,
        safety=safety,
        imu_hz=args.imu_hz,
    ) as robot:
        res = robot.benchmark_loop(duration_s=args.duration, target_hz=args.target_hz)

    print("=== Argo Unified Interface Loop Benchmark (read-only) ===")
    print(f"Samples:       {res.samples} in {res.elapsed_s:.2f} s")
    print(f"Achieved rate: {res.achieved_hz:.1f} Hz (target: {res.target_hz:.1f} Hz)")
    print(
        f"Cycle time:    mean={res.mean_total_ms:.2f} ms, "
        f"p50={res.p50_total_ms:.2f} ms, p95={res.p95_total_ms:.2f} ms, max={res.max_total_ms:.2f} ms"
    )
    print(
        f"Breakdown:     IMU={res.mean_imu_ms:.2f} ms | "
        f"ServoRead={res.mean_servo_ms:.2f} ms | "
        f"AnkleFK={res.mean_fk_ms:.3f} ms | AnkleIK={res.mean_ik_ms:.3f} ms"
    )
    print(
        f"IMU health:    events={res.imu_health.sensor_events}, "
        f"read_err={res.imu_health.read_errors}, write_err={res.imu_health.write_errors}, "
        f"resets={res.imu_health.hub_resets}"
    )
    print(
        f"Servo bus:     txns={res.servo_stats.transactions}, "
        f"timeouts={res.servo_stats.timeouts}, csum_err={res.servo_stats.checksum_errors}, "
        f"io_err={res.servo_stats.io_errors}"
    )
    if res.warnings:
        print("\nWarnings:")
        for w in res.warnings:
            print(f"  - {w}")
        return 1
    print("\nBenchmark result: PASS")
    return 0


_USD_CROUCH_DEG: dict[str, float] = {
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
}


def _cmd_robot_command(cfg: RobotConfig, args: argparse.Namespace) -> int:
    eff_cfg = _apply_robot_overrides(cfg, args)
    targets_rad: dict[str, float] = {}
    if args.home:
        targets_rad = {name: 0.0 for name in USD_JOINT_ORDER}
    elif args.crouch:
        targets_rad = {name: math.radians(val) for name, val in _USD_CROUCH_DEG.items()}

    if args.set:
        for item in args.set:
            if "=" not in item:
                raise ValueError(f"Expected JOINT=VALUE in --set, got {item!r}")
            jname, raw_val = item.split("=", 1)
            jname = jname.strip()
            if jname not in USD_JOINT_ORDER:
                raise ValueError(
                    f"Unknown USD joint {jname!r}. Valid joints: {', '.join(USD_JOINT_ORDER)}"
                )
            v = float(raw_val)
            targets_rad[jname] = v if args.radians else math.radians(v)

    if not targets_rad:
        raise ValueError("Specify --home, --crouch, and/or --set JOINT=VALUE.")

    safety = SafetyConfig(
        disable_torque_on_exit=bool(args.execute and args.torque_off_on_exit),
        clamp_to_limits=not args.no_clamp,
    )
    with ArgoRobotInterface(
        eff_cfg,
        mock=args.mock,
        simulate_servos=args.simulate,
        safety=safety,
        imu_hz=args.imu_hz,
    ) as robot:
        obs = robot.read_observation(check_safety=False)
        servo_deg, applied_rad, clamped = robot.usd_rad_to_servo_deg(targets_rad)

        print(
            f"=== Argo USD Joint Command ({'EXECUTE' if args.execute else 'DRY RUN'}) ==="
        )
        print(f"Duration: {args.time_ms} ms")
        print(f"{'USD Joint':<20s} {'Cur(deg)':>9s} {'Tgt(deg)':>9s} {'Tgt(rad)':>9s}  Note")
        print("-" * 62)
        cur_map = obs.joint_pos_dict()
        for name in robot.joint_names:
            note = "clamped" if name in clamped else ""
            print(
                f"{name:<20s} {math.degrees(cur_map[name]):+8.2f}° "
                f"{math.degrees(applied_rad[name]):+8.2f}° {applied_rad[name]:+8.4f}  {note}"
            )
        print("\nMapped Hiwonder servo targets:")
        for j, sdeg in zip(robot.servos.config.joints, servo_deg, strict=True):
            print(f"  ID {j.servo_id:2d} ({j.name:<18s}): {sdeg:6.2f}°")

        if not args.execute:
            print("\nDry run only — support the robot and pass --execute to move.")
            return 0

        robot.move_to_usd_pose(
            targets_rad,
            time_ms=args.time_ms,
            enable_torque=args.enable_torque,
            wait=True,
        )
        print(f"\nExecuted synchronized USD joint move over {args.time_ms} ms.")
        if args.hold_s > 0:
            time.sleep(args.hold_s)
    return 0


def _cmd_robot_sysid(cfg: RobotConfig, args: argparse.Namespace) -> int:
    eff_cfg = _apply_robot_overrides(cfg, args)
    if args.joints:
        joints = tuple(args.joints)
    elif args.leg == "right":
        joints = tuple(j for j in USD_JOINT_ORDER if j.startswith("right_"))
    elif args.leg == "left":
        joints = tuple(j for j in USD_JOINT_ORDER if j.startswith("left_"))
    else:
        joints = USD_JOINT_ORDER

    sysid_cfg = SysIdConfig(
        joints=joints,
        base_pose=args.base_pose,
        step_deg=float(args.step_deg),
        ankle_step_deg=float(args.ankle_step_deg),
        sine_deg=float(args.sine_deg),
        ankle_sine_deg=float(args.ankle_sine_deg),
        sine_freqs_hz=tuple(float(f) for f in args.freqs),
        control_hz=float(args.control_hz),
        command_time_ms=int(args.command_time_ms),
        step_hold_s=float(args.step_hold_s),
        sine_cycles=float(args.sine_cycles),
        min_sine_duration_s=float(args.min_sine_duration_s),
        bus_probe_duration_s=float(args.bus_probe_s),
        margin_deg=float(args.margin_deg),
        settle_time_ms=int(args.settle_time_ms),
        include_traces=not args.no_traces,
    )

    report_path: Path | None = None
    if args.execute and not args.no_save:
        report_path = (
            Path(args.save_report)
            if args.save_report
            else Path(eff_cfg.calibration_dir) / "actuator_sysid.json"
        )

    safety = SafetyConfig(disable_torque_on_exit=bool(args.execute))
    with ArgoRobotInterface(
        eff_cfg,
        mock=args.mock,
        simulate_servos=args.simulate,
        safety=safety,
        imu_hz=args.imu_hz,
    ) as robot:
        res = run_actuator_sysid(
            robot,
            sysid_cfg,
            execute=args.execute,
            save_report=report_path,
        )
    return 130 if res.aborted else 0


def _cmd_robot_bench_check(cfg: RobotConfig, args: argparse.Namespace) -> int:
    eff_cfg = _apply_robot_overrides(cfg, args)

    overrides_rad: dict[str, float] = {}
    if args.set:
        for item in args.set:
            if "=" not in item:
                raise ValueError(f"Expected JOINT=VALUE for --set, got {item!r}")
            jname, raw_val = item.split("=", 1)
            jname = jname.strip()
            if jname not in USD_JOINT_ORDER:
                raise ValueError(
                    f"Unknown USD joint {jname!r}. Valid joints: {', '.join(USD_JOINT_ORDER)}"
                )
            v = float(raw_val)
            overrides_rad[jname] = v if args.radians else math.radians(v)

    bcfg = BenchCheckConfig(
        duration_s=float(args.duration),
        sample_hz=float(args.hz),
        pose=args.pose,
        joint_overrides_rad=overrides_rad,
        move_time_ms=int(args.move_time_ms),
        settle_s=float(args.settle_s),
        baseline_duration_s=float(args.baseline_s),
        stiffness_joint=args.stiffness_joint,
        load_kg=float(args.load_kg) if args.load_kg is not None else None,
        lever_m=float(args.lever_m) if args.lever_m is not None else None,
        two_stage_load=not args.no_baseline,
    )

    report_path: Path | None = None
    if not args.no_save and (args.execute or not bcfg.requests_actuation):
        report_path = (
            Path(args.save_report)
            if args.save_report
            else Path(eff_cfg.calibration_dir) / "bench_check.json"
        )

    safety = SafetyConfig(disable_torque_on_exit=bool(args.execute and not args.keep_torque))
    with ArgoRobotInterface(
        eff_cfg,
        mock=args.mock,
        simulate_servos=args.simulate,
        safety=safety,
        imu_hz=args.imu_hz,
    ) as robot:
        res = run_bench_check(
            robot,
            bcfg,
            execute=args.execute,
            yes=args.yes,
            save_report=report_path,
        )
    return 130 if res.aborted else 0


def _cmd_robot_run_policy(cfg: RobotConfig, args: argparse.Namespace) -> int:
    eff_cfg = _apply_robot_overrides(cfg, args)

    if args.policy:
        contract = PolicyContract.load(args.policy)
    elif args.zero_policy:
        contract = PolicyContract.default_sim2real_30hz()
    else:
        default_candidates = (
            Path("policies/argo_sim2real_30hz.json"),
            Path("externals/argo_humanoid_rl/outputs/exported/argo_sim2real_30hz.json"),
        )
        found = next((p for p in default_candidates if p.exists()), None)
        if found is None:
            raise FileNotFoundError(
                "No policy JSON/ONNX specified and none found at policies/argo_sim2real_30hz.json "
                "or externals/argo_humanoid_rl/outputs/exported/argo_sim2real_30hz.json. "
                "Pass --policy <path-to-json-or-onnx> or --zero-policy."
            )
        contract = PolicyContract.load(found)

    if args.zero_policy:
        policy = ZeroActionPolicy(action_dim=contract.action_dim)
    else:
        if contract.onnx_path is None:
            raise ValueError(
                f"Policy contract {contract.metadata_path} does not specify an onnx_file."
            )
        policy = OnnxPolicy(
            contract.onnx_path,
            expected_obs_dim=contract.obs_dim,
            expected_action_dim=contract.action_dim,
        )

    rcfg = PolicyRunnerConfig(
        target_cmd=(float(args.vx), float(args.vy), float(args.wz)),
        duration_s=float(args.duration) if args.duration is not None else None,
        standup_ms=int(args.standup_ms),
        settle_s=float(args.settle_s),
        stand_hold_s=float(args.stand_hold_s),
        cmd_ramp_s=float(args.cmd_ramp_s),
        action_clip=None if args.no_action_clip else float(args.action_clip),
        command_time_ms=int(args.command_time_ms),
        tilt_warn_deg=float(args.tilt_warn_deg),
        allow_out_of_range_cmd=bool(args.allow_out_of_range_cmd),
        verify_zero_obs=not args.skip_verify,
        log_jsonl=Path(args.log_jsonl) if args.log_jsonl else None,
    )

    safety = SafetyConfig(
        max_tilt_deg=float(args.max_tilt_deg),
        max_step_rad=None if args.max_step_rad <= 0.0 else float(args.max_step_rad),
        disable_torque_on_exit=bool(args.execute and not args.keep_torque),
    )

    try:
        with ArgoRobotInterface(
            eff_cfg,
            mock=args.mock,
            simulate_servos=args.simulate,
            joint_names=contract.joint_names,
            safety=safety,
            vel_filter_alpha=float(args.vel_alpha),
            imu_hz=args.imu_hz,
        ) as robot:
            summary = run_policy(
                robot,
                contract,
                policy,
                rcfg,
                execute=args.execute,
                yes=args.yes,
            )
    finally:
        policy.close()

    if summary.safety_tripped:
        return 1
    if summary.aborted:
        return 130
    return 0


def _resolve_v32_contract(policy_arg: str | None) -> PolicyContractV32:
    if policy_arg:
        return PolicyContractV32.load(policy_arg)
    default_candidates = (
        Path("policies/v32_transfer/argo_sim2real_v32_30hz.json"),
        Path("policies/argo_sim2real_v32_30hz.json"),
        Path("externals/argo_humanoid_rl/outputs/exported/argo_sim2real_v32_30hz.json"),
    )
    found = next((p for p in default_candidates if p.exists()), None)
    if found is None:
        raise FileNotFoundError(
            "No V3.2 policy JSON/ONNX specified and none found at "
            "policies/v32_transfer/argo_sim2real_v32_30hz.json or policies/argo_sim2real_v32_30hz.json. "
            "Pass --policy <path-to-argo_sim2real_v32_30hz.json>."
        )
    return PolicyContractV32.load(found)


def _cmd_robot_verify_policy_v32(cfg: RobotConfig, args: argparse.Namespace) -> int:
    contract = _resolve_v32_contract(args.policy)
    if contract.onnx_path is None:
        raise ValueError(
            f"V3.2 policy contract {contract.metadata_path} does not specify an onnx_file."
        )
    policy = OnnxPolicyV32(
        contract.onnx_path,
        expected_obs_dim=contract.obs_dim,
        expected_action_dim=contract.action_dim,
    )
    try:
        verify_offline_runner_v32(
            cfg,
            contract,
            policy,
            parity_npz_path=Path(args.parity_npz) if args.parity_npz else None,
        )
    finally:
        policy.close()
    return 0


def _cmd_robot_run_policy_v32(cfg: RobotConfig, args: argparse.Namespace) -> int:
    eff_cfg = _apply_robot_overrides(cfg, args)
    contract = _resolve_v32_contract(args.policy)
    if contract.onnx_path is None:
        raise ValueError(
            f"V3.2 policy contract {contract.metadata_path} does not specify an onnx_file."
        )
    policy = OnnxPolicyV32(
        contract.onnx_path,
        expected_obs_dim=contract.obs_dim,
        expected_action_dim=contract.action_dim,
    )

    mode = str(args.mode)
    target_vx = (0.0 if mode == "stand" else 0.20) if args.vx is None else float(args.vx)

    rcfg = PolicyRunnerV32Config(
        mode=mode,  # type: ignore[arg-type]
        target_vx=target_vx,
        total_steps=int(args.steps),
        walk_hold_steps=int(args.walk_hold_steps),
        walk_plateau_steps=int(args.walk_plateau_steps),
        standup_ms=int(args.standup_ms),
        settle_s=float(args.settle_s),
        action_clip=float(contract.action_clip),
        command_time_ms=0,
        tilt_warn_deg=float(args.tilt_warn_deg),
        max_launch_tilt_deg=(
            float(args.max_launch_tilt_deg) if args.max_launch_tilt_deg is not None else None
        ),
        allow_above_020=bool(args.allow_above_020),
        verify_parity=not args.skip_verify,
        parity_npz_path=Path(args.parity_npz) if args.parity_npz else None,
        log_jsonl=Path(args.log_jsonl) if args.log_jsonl else None,
        overwrite_log=bool(args.overwrite_log),
    )

    safety = SafetyConfig(
        max_tilt_deg=float(args.max_tilt_deg),
        max_step_rad=float(contract.max_step_rad),
        disable_torque_on_exit=bool(args.execute and not args.keep_torque),
    )

    try:
        with ArgoRobotInterface(
            eff_cfg,
            mock=args.mock,
            simulate_servos=args.simulate,
            joint_names=contract.joint_names,
            safety=safety,
            vel_filter_alpha=1.0,
            imu_hz=args.imu_hz,
        ) as robot:
            summary = run_policy_v32(
                robot,
                contract,
                policy,
                rcfg,
                execute=args.execute,
                yes=args.yes,
            )
    finally:
        policy.close()

    if summary.safety_tripped:
        return 1
    if summary.aborted:
        return 130
    return 0


def _resolve_v34g_contract(policy_arg: str | None) -> PolicyContractV34G:
    if policy_arg:
        return PolicyContractV34G.load(policy_arg)
    default_candidates = (
        Path("policies/v34g_transfer/argo_sim2real_v34g_30hz.json"),
        Path("policies/exported/argo_sim2real_v34g_30hz.json"),
    )
    found = next((p for p in default_candidates if p.exists()), None)
    if found is None:
        raise FileNotFoundError(
            "No V3.4G policy JSON/ONNX specified and none found at "
            "policies/v34g_transfer/argo_sim2real_v34g_30hz.json. "
            "Pass --policy <path-to-argo_sim2real_v34g_30hz.json>."
        )
    return PolicyContractV34G.load(found)


def _cmd_robot_verify_policy_v34g(cfg: RobotConfig, args: argparse.Namespace) -> int:
    contract = _resolve_v34g_contract(args.policy)
    if contract.onnx_path is None:
        raise ValueError(
            f"V3.4G policy contract {contract.metadata_path} does not specify an onnx_file."
        )
    policy = OnnxPolicyV34G(
        contract.onnx_path,
        expected_obs_dim=contract.obs_dim,
        expected_action_dim=contract.action_dim,
    )
    try:
        verify_offline_runner_v34g(
            cfg,
            contract,
            policy,
            parity_npz_path=Path(args.parity_npz) if args.parity_npz else None,
        )
    finally:
        policy.close()
    return 0


def _cmd_robot_run_policy_v34g(cfg: RobotConfig, args: argparse.Namespace) -> int:
    eff_cfg = _apply_robot_overrides(cfg, args)
    contract = _resolve_v34g_contract(args.policy)
    if contract.onnx_path is None:
        raise ValueError(
            f"V3.4G policy contract {contract.metadata_path} does not specify an onnx_file."
        )
    policy = OnnxPolicyV34G(
        contract.onnx_path,
        expected_obs_dim=contract.obs_dim,
        expected_action_dim=contract.action_dim,
    )

    mode = str(args.mode)
    target_vx = (
        (0.0 if mode == "stand" else contract.gait_clock.qualified_plateau_m_s)
        if args.vx is None
        else float(args.vx)
    )
    total_steps = (
        (600 if mode == "stand" else 720) if args.steps is None else int(args.steps)
    )

    rcfg = PolicyRunnerV34GConfig(
        mode=mode,  # type: ignore[arg-type]
        target_vx=target_vx,
        total_steps=total_steps,
        walk_hold_steps=int(args.walk_hold_steps),
        walk_ramp_steps=int(args.walk_ramp_steps),
        walk_plateau_steps=int(args.walk_plateau_steps),
        walk_cancel_step=(
            int(args.walk_cancel_step) if args.walk_cancel_step is not None else None
        ),
        standup_ms=int(args.standup_ms),
        settle_s=float(args.settle_s),
        action_clip=float(contract.action_clip),
        command_time_ms=0,
        tilt_warn_deg=float(args.tilt_warn_deg),
        max_launch_tilt_deg=(
            float(args.max_launch_tilt_deg) if args.max_launch_tilt_deg is not None else None
        ),
        verify_parity=not args.skip_verify,
        parity_npz_path=Path(args.parity_npz) if args.parity_npz else None,
        log_jsonl=Path(args.log_jsonl) if args.log_jsonl else None,
        overwrite_log=bool(args.overwrite_log),
    )

    safety = SafetyConfig(
        max_tilt_deg=float(args.max_tilt_deg),
        max_step_rad=float(contract.max_step_rad),
        disable_torque_on_exit=bool(args.execute and not args.keep_torque),
    )

    try:
        with ArgoRobotInterface(
            eff_cfg,
            mock=args.mock,
            simulate_servos=args.simulate,
            joint_names=contract.joint_names,
            safety=safety,
            vel_filter_alpha=1.0,
            imu_hz=args.imu_hz,
        ) as robot:
            summary = run_policy_v34g(
                robot,
                contract,
                policy,
                rcfg,
                execute=args.execute,
                yes=args.yes,
            )
    finally:
        policy.close()

    if summary.safety_tripped:
        return 1
    if summary.aborted:
        return 130
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="argo-setup",
        description="Physical setup, calibration, and diagnostics for the Argo humanoid.",
    )
    parser.add_argument(
        "--config",
        help="Path to robot configuration JSON (default: configs/robot.json)",
    )
    top = parser.add_subparsers(dest="group", required=True)

    # ---- imu group ----
    imu_parser = top.add_parser("imu", help="BNO085 IMU probe, calibration, verification, tare, mounting")
    imu_sub = imu_parser.add_subparsers(dest="imu_cmd", required=True)

    p_probe = imu_sub.add_parser("probe", help="Read product IDs, oscillator, FRS orientation, and bus health")
    _add_imu_hw_args(p_probe)
    p_probe.set_defaults(handler=_cmd_imu_probe)

    p_cal = imu_sub.add_parser("calibrate", help="Run CEVA Doc 1000-4044 dynamic calibration and save DCD")
    _add_imu_hw_args(p_cal)
    p_cal.add_argument("--mode", choices=("6dof", "9dof"), help="6dof (accel+gyro, recommended) or 9dof (+mag)")
    p_cal.add_argument("--hz", type=float, help="Calibration stream rate in Hz (default from config: 20)")
    p_cal.add_argument("--min-accuracy", default="HIGH", help="Target accel/gyro accuracy (UNRELIABLE/LOW/MEDIUM/HIGH)")
    p_cal.add_argument("--min-mag-accuracy", default="MEDIUM", help="Target mag accuracy for 9dof")
    p_cal.add_argument("--hold-ready-s", type=float, default=2.0, help="Seconds target accuracy must stay stable")
    p_cal.add_argument("--max-duration-s", type=float, default=None, help="Optional timeout in seconds")
    p_cal.add_argument("--auto-finish", action="store_true", help="Exit stream automatically once target held")
    p_cal.add_argument("--yes", action="store_true", help="Save DCD automatically when target accuracy is reached")
    p_cal.add_argument(
        "--lock-mag-after-save",
        action="store_true",
        help="Disable ongoing mag dynamic calibration after saving DCD to prevent yaw jumps near metal",
    )
    p_cal.add_argument("--output", help="Calibration JSON report path (default: configs/calibration/imu_calibration.json)")
    p_cal.add_argument("--no-report", action="store_true", help="Do not write a JSON calibration report")
    p_cal.set_defaults(handler=_cmd_imu_calibrate)

    p_ver = imu_sub.add_parser("verify", help="Verify DCD persistence, gravity norm, gyro bias, and I2C health")
    _add_imu_hw_args(p_ver)
    p_ver.add_argument("--mode", choices=("6dof", "9dof"), help="6dof or 9dof")
    p_ver.add_argument("--hz", type=float, help="Stream rate in Hz (default from config: 20)")
    p_ver.add_argument("--duration", type=float, default=5.0, help="Verification window in seconds")
    p_ver.add_argument("--min-accuracy", default="MEDIUM", help="Minimum starting/ending accuracy (default: MEDIUM)")
    p_ver.add_argument("--max-accel-err", type=float, default=0.5, help="Max |accel|-g error in m/s^2")
    p_ver.add_argument("--max-gyro-rate", type=float, default=0.08, help="Max stationary |gyro| in rad/s")
    p_ver.add_argument("--max-bus-errors", type=int, default=0, help="Maximum allowed bus errors/resets")
    p_ver.add_argument("--no-upright-check", action="store_true", help="Skip upright Z-up tilt check")
    p_ver.add_argument("--max-tilt-deg", type=float, default=15.0, help="Max upright tilt angle in degrees")
    p_ver.set_defaults(handler=_cmd_imu_verify)

    p_tare = imu_sub.add_parser("tare", help="Zero the BNO085 reference pose (tare) or clear it")
    _add_imu_hw_args(p_tare)
    p_tare.add_argument("--axes", default="xyz", choices=("x", "y", "z", "xy", "xz", "yz", "xyz"), help="Axes to tare")
    p_tare.add_argument(
        "--basis",
        default="game_rotation_vector",
        choices=("game_rotation_vector", "rotation_vector", "geomagnetic_rotation_vector"),
        help="Tare reference basis (default: game_rotation_vector for 6-DOF)",
    )
    p_tare.add_argument("--persist", action="store_true", help="Save tare to BNO085 flash")
    p_tare.add_argument("--clear", action="store_true", help="Clear active/persisted tare instead")
    p_tare.set_defaults(handler=_cmd_imu_tare)

    p_mnt = imu_sub.add_parser("mounting", help="Read or write persistent mounting rotation (FRS 0x2D3E)")
    _add_imu_hw_args(p_mnt)
    mnt_grp = p_mnt.add_mutually_exclusive_group()
    mnt_grp.add_argument("--show", action="store_true", help="Read current FRS 0x2D3E mounting orientation")
    mnt_grp.add_argument(
        "--apply-config",
        action="store_true",
        help="Flash the mounting orientation configured in robot.json (default: Argo +X left, +Y up, +Z forward)",
    )
    mnt_grp.add_argument(
        "--axes",
        nargs=3,
        metavar=("X_DIR", "Y_DIR", "Z_DIR"),
        help="Where sensor +X, +Y, +Z point in robot FLU frame (Argo: left up forward)",
    )
    mnt_grp.add_argument(
        "--preset",
        choices=sorted(MOUNTING_PRESETS),
        help="Named mounting preset (e.g. argo, identity, z90, z180, x180)",
    )
    mnt_grp.add_argument("--rpy", nargs=3, type=float, metavar=("ROLL", "PITCH", "YAW"), help="Body<-sensor intrinsic ZYX degrees")
    mnt_grp.add_argument("--quat", nargs=4, type=float, metavar=("W", "X", "Y", "Z"), help="Body<-sensor Hamilton quaternion (w,x,y,z)")
    mnt_grp.add_argument(
        "--raw-frs-quat",
        nargs=4,
        type=float,
        metavar=("QW", "QX", "QY", "QZ"),
        help="Raw CEVA FRS 0x2D3E quaternion written verbatim without internal axis remap",
    )
    p_mnt.add_argument("--save-config", action="store_true", help="Also persist mounting_quat_wxyz to robot.json")
    p_mnt.set_defaults(handler=_cmd_imu_mounting)

    p_rst = imu_sub.add_parser("reset-dcd", help="Clear DCD flash and reset BNO085 to start calibration fresh")
    _add_imu_hw_args(p_rst)
    p_rst.add_argument("--yes", action="store_true", help="Skip confirmation prompt")
    p_rst.set_defaults(handler=_cmd_imu_reset_dcd)

    p_diag = imu_sub.add_parser(
        "diagnose",
        help="Read SH-2 hub error queue, per-sensor feature intervals, counts, and sample delivery",
    )
    _add_imu_hw_args(p_diag)
    p_diag.set_defaults(handler=_cmd_imu_diagnose)

    # ---- config group ----
    cfg_parser = top.add_parser("config", help="Inspect robot physical configuration")
    cfg_sub = cfg_parser.add_subparsers(dest="cfg_cmd", required=True)
    p_cfg_show = cfg_sub.add_parser("show", help="Print effective robot configuration as JSON")
    p_cfg_show.set_defaults(handler=_cmd_config_show)

    # ---- servo group ----
    srv_parser = top.add_parser(
        "servo", help="Hiwonder classic bus servo diagnostics, verification, poses, and limits"
    )
    srv_sub = srv_parser.add_subparsers(dest="srv_cmd", required=True)

    p_scan = srv_sub.add_parser("scan", help="Scan Hiwonder bus and compare against Argo's 10 servo IDs")
    _add_servo_hw_args(p_scan)
    p_scan.add_argument("--first", type=int, default=1, help="Lowest servo ID to scan")
    p_scan.add_argument("--last", type=int, default=30, help="Highest servo ID to scan")
    p_scan.set_defaults(handler=_cmd_servo_scan)

    p_sprobe = srv_sub.add_parser(
        "probe", help="Read-only inspection of all 10 servos (angles, offsets, limits, Vin, temp, torque)"
    )
    _add_servo_hw_args(p_sprobe)
    p_sprobe.add_argument("--output", help="Optional JSON path to save the probe snapshot")
    p_sprobe.set_defaults(handler=_cmd_servo_probe)

    p_sver = srv_sub.add_parser(
        "verify", help="Read-only preflight health check and 10-servo poll latency benchmark"
    )
    _add_servo_hw_args(p_sver)
    p_sver.add_argument("--min-vin-mv", type=int, default=9_500, help="Minimum allowed supply voltage in mV (default: 9500)")
    p_sver.add_argument("--max-vin-mv", type=int, default=13_200, help="Maximum allowed supply voltage in mV (default: 13200)")
    p_sver.add_argument("--max-temp-c", type=int, default=65, help="Maximum allowed servo temperature in C (default: 65)")
    p_sver.add_argument("--max-bus-errors", type=int, default=0, help="Maximum allowed timeouts/checksum/IO errors")
    p_sver.add_argument("--benchmark-samples", type=int, default=5, help="Number of batch read cycles to time (default: 5)")
    p_sver.set_defaults(handler=_cmd_servo_verify)

    p_smon = srv_sub.add_parser("monitor", help="Stream live read-only servo angles, Vin, temp, and poll latency")
    _add_servo_hw_args(p_smon)
    p_smon.add_argument("--hz", type=float, default=10.0, help="Display rate in Hz (default: 10)")
    p_smon.add_argument("--duration", type=float, default=None, help="Optional duration in seconds (default: until Ctrl+C)")
    p_smon.add_argument("--delta", action="store_true", help="Display delta from home (120 deg) instead of raw angle")
    p_smon.set_defaults(handler=_cmd_servo_monitor)

    p_sdiag = srv_sub.add_parser(
        "diagnose",
        help="Read-only USB CDC-ACM sysfs check, host timer jitter check, and 30 Hz bus soak test",
    )
    _add_servo_hw_args(p_sdiag)
    p_sdiag.add_argument("--duration", type=float, default=60.0, help="Soak duration in seconds (default: 60)")
    p_sdiag.add_argument("--hz", type=float, default=30.0, help="Polling rate in Hz (default: 30)")
    p_sdiag.set_defaults(handler=_cmd_servo_diagnose)

    p_strq = srv_sub.add_parser("torque", help="Enable or disable servo torque")
    _add_servo_hw_args(p_strq)
    trq_grp = p_strq.add_mutually_exclusive_group(required=True)
    trq_grp.add_argument("--on", action="store_true", help="Enable torque")
    trq_grp.add_argument("--off", action="store_true", help="Disable torque")
    p_strq.add_argument("--ids", type=int, nargs="+", help="Optional subset of servo IDs (default: all 10)")
    p_strq.set_defaults(handler=_cmd_servo_torque)

    p_sstop = srv_sub.add_parser("stop", help="Broadcast MOVE_STOP (0xFE) to halt all servos immediately")
    _add_servo_hw_args(p_sstop)
    p_sstop.set_defaults(handler=_cmd_servo_stop)

    p_spose = srv_sub.add_parser(
        "pose", help="Preview or execute a synchronized move to Argo's home (120 deg) or crouch pose"
    )
    _add_servo_hw_args(p_spose)
    pose_grp = p_spose.add_mutually_exclusive_group(required=True)
    pose_grp.add_argument("--home", action="store_true", help="Target straight standing home pose (120 deg)")
    pose_grp.add_argument("--crouch", action="store_true", help="Target crouch pose from robot.json")
    p_spose.add_argument("--time-ms", type=int, default=1500, help="Synchronized move duration in ms (default: 1500)")
    p_spose.add_argument("--execute", action="store_true", help="Actually send commands (dry-run by default)")
    p_spose.add_argument("--enable-torque", action="store_true", help="Enable torque before moving if any servo is limp")
    p_spose.set_defaults(handler=_cmd_servo_pose)

    p_sjog = srv_sub.add_parser(
        "jog", help="Preview or execute a single-servo move to verify sign/direction or clearance"
    )
    _add_servo_hw_args(p_sjog)
    p_sjog.add_argument("--id", type=int, required=True, help="Target servo ID (e.g. 11..15 or 21..25)")
    jog_grp = p_sjog.add_mutually_exclusive_group(required=True)
    jog_grp.add_argument("--target", type=float, help="Absolute target angle in raw servo degrees")
    jog_grp.add_argument("--delta", type=float, help="Signed delta in degrees relative to current angle")
    p_sjog.add_argument("--time-ms", type=int, default=600, help="Move duration in ms (default: 600)")
    p_sjog.add_argument("--execute", action="store_true", help="Actually send move command (dry-run by default)")
    p_sjog.add_argument("--enable-torque", action="store_true", help="Enable torque on this servo if currently off")
    p_sjog.set_defaults(handler=_cmd_servo_jog)

    p_scap = srv_sub.add_parser(
        "capture", help="Capture current physical angles from all 10 servos (optionally save to robot.json)"
    )
    _add_servo_hw_args(p_scap)
    p_scap.add_argument("--target", choices=("home", "crouch"), required=True, help="Pose slot to compare/update")
    p_scap.add_argument("--save-config", action="store_true", help="Persist captured angles to robot.json")
    p_scap.set_defaults(handler=_cmd_servo_capture)

    p_slim = srv_sub.add_parser(
        "limits", help="Preview or write hardware EEPROM protection limits (angle, Vin, temperature)"
    )
    _add_servo_hw_args(p_slim)
    p_slim.add_argument("--apply-angle-limits", action="store_true", help="Write [min_deg, max_deg] from robot.json to each servo")
    p_slim.add_argument(
        "--from-usd",
        action="store_true",
        help="Compute angle limits from robot.usda centered at 120 deg home (safely clamped to current HW stops by default)",
    )
    p_slim.add_argument("--usd", help="Optional override path to robot.usda (default from robot.json)")
    p_slim.add_argument(
        "--exact-usd",
        action="store_true",
        help="With --from-usd: use exact USD bounds even where wider than current HW stops",
    )
    p_slim.add_argument(
        "--save-config",
        action="store_true",
        help="With --from-usd: also save computed limits to configs/robot.json",
    )
    p_slim.add_argument("--vin-min", type=int, help="Hardware minimum voltage limit in mV (e.g. 9000)")
    p_slim.add_argument("--vin-max", type=int, help="Hardware maximum voltage limit in mV (e.g. 12000)")
    p_slim.add_argument("--temp-max", type=int, help="Hardware overheat cutoff in C (50..100, e.g. 75)")
    p_slim.add_argument("--ids", type=int, nargs="+", help="Optional subset of servo IDs (default: all 10)")
    p_slim.add_argument("--execute", action="store_true", help="Actually write EEPROM limits (dry-run by default)")
    p_slim.set_defaults(handler=_cmd_servo_limits)

    p_shome = srv_sub.add_parser(
        "calibrate-home",
        help="Disable torque, manually place servos at 120 deg home, and calibrate hardware middle offsets",
    )
    _add_servo_hw_args(p_shome)
    p_shome.add_argument(
        "--ids",
        type=int,
        nargs="+",
        help="Optional subset of servo IDs to calibrate (default: all 10)",
    )
    p_shome.add_argument(
        "--target-deg",
        type=float,
        default=120.0,
        help="Desired home angle in raw servo degrees (default: 120.0)",
    )
    p_shome.add_argument(
        "--mode",
        choices=("all", "step"),
        default="all",
        help=(
            "'all' relaxes all servos together; 'step' releases one servo at a time while moving "
            "and holding all other servos at 120 deg RAM home (torque turns OFF on exit)"
        ),
    )
    p_shome.add_argument(
        "--no-hold-others",
        action="store_true",
        help="With --mode step: keep all servos limp instead of holding other servos at 120 deg RAM home",
    )
    p_shome.add_argument(
        "--move-time-ms",
        type=int,
        default=1000,
        help="Smooth move duration in ms when homing other servos or confirming final pose (default: 1000)",
    )
    p_shome.add_argument(
        "--reset",
        action="store_true",
        help="Reset hardware angle offsets to 0.0 deg instead of capturing a manual pose",
    )
    p_shome.add_argument(
        "--dry-run",
        action="store_true",
        help="Disable torque and preview computed offsets without writing RAM or EEPROM",
    )
    p_shome.add_argument(
        "--permanent",
        action="store_true",
        help="Commit calibrated offsets permanently to servo EEPROM (survives power-cycle)",
    )
    p_shome.add_argument(
        "--yes",
        action="store_true",
        help="Capture immediately without interactive prompts (and auto-confirm --permanent)",
    )
    p_shome.add_argument(
        "--sync-usd-limits",
        action="store_true",
        help="After homing, also sync direct-drive angle limits to robot.usda around 120 deg",
    )
    p_shome.add_argument("--usd", help="Optional override path to robot.usda (default from robot.json)")
    p_shome.add_argument(
        "--exact-usd",
        action="store_true",
        help="With --sync-usd-limits: use exact USD bounds even where wider than current HW stops",
    )
    p_shome.add_argument(
        "--save-config",
        action="store_true",
        help="With --sync-usd-limits: persist synced angle limits to configs/robot.json",
    )
    p_shome.set_defaults(handler=_cmd_servo_calibrate_home)

    p_stest = srv_sub.add_parser(
        "test-limits",
        help="Safely sweep each servo through home -> min -> home -> max -> home (dry-run by default)",
    )
    _add_servo_hw_args(p_stest)
    p_stest.add_argument(
        "--ids",
        type=int,
        nargs="+",
        help="Optional subset of servo IDs to test (default: 6 direct-drive joints 13, 14, 15, 23, 24, 25)",
    )
    p_stest.add_argument(
        "--include-ankles",
        action="store_true",
        help="Include coupled parallel 2-DOF ankle servos (11, 12, 21, 22) when --ids is not specified",
    )
    p_stest.add_argument(
        "--margin-deg",
        type=float,
        default=2.0,
        help="Safety inset inside min/max limits in degrees (default: 2.0; pass 0 for exact limits)",
    )
    p_stest.add_argument(
        "--time-ms",
        type=int,
        default=1500,
        help="Smooth move duration per leg in ms (default: 1500)",
    )
    p_stest.add_argument(
        "--hold-ms",
        type=int,
        default=500,
        help="Pause at each limit in ms when using --yes auto mode (default: 500)",
    )
    p_stest.add_argument(
        "--execute",
        action="store_true",
        help="Actually enable torque and move servos (dry-run by default)",
    )
    p_stest.add_argument(
        "--yes",
        action="store_true",
        help="Run sweep automatically without per-move interactive prompts",
    )
    p_stest.set_defaults(handler=_cmd_servo_test_limits)

    p_sank = srv_sub.add_parser(
        "test-ankles",
        help="Inspect Jacobian and sweep coupled 2-DOF parallel ankles in pure pitch/roll (dry-run by default)",
    )
    _add_servo_hw_args(p_sank)
    p_sank.add_argument(
        "--leg",
        choices=("both", "right", "left"),
        default="both",
        help="Which ankle(s) to test: both, right (11/12), or left (21/22)",
    )
    p_sank.add_argument(
        "--pitch-deg",
        type=float,
        default=None,
        help="Optional single target ankle pitch in deg (FLU +Y; negative = dorsiflexion, positive = plantarflexion)",
    )
    p_sank.add_argument(
        "--roll-deg",
        type=float,
        default=None,
        help="Optional single target ankle roll in deg (FLU +X)",
    )
    p_sank.add_argument("--usd", help="Optional override path to robot.usda (default from robot.json)")
    p_sank.add_argument(
        "--margin-deg",
        type=float,
        default=2.0,
        help="Safety inset inside pure-pitch/roll USD ∩ HW limits in degrees (default: 2.0)",
    )
    p_sank.add_argument(
        "--time-ms",
        type=int,
        default=1500,
        help="Smooth synchronized move duration in ms (default: 1500)",
    )
    p_sank.add_argument(
        "--hold-ms",
        type=int,
        default=500,
        help="Pause at each pose in ms when using --yes auto mode (default: 500)",
    )
    p_sank.add_argument(
        "--execute",
        action="store_true",
        help="Actually enable torque and move coupled ankle servos (dry-run by default)",
    )
    p_sank.add_argument(
        "--yes",
        action="store_true",
        help="Run sweep automatically without per-move interactive prompts",
    )
    p_sank.set_defaults(handler=_cmd_servo_test_ankles)

    # ---- robot group (unified IMU + 10-DOF USD/RL interface) ----
    rob_parser = top.add_parser(
        "robot", help="Unified IMU + 10-DOF USD/RL joint-space state, commands, and loop benchmark"
    )
    rob_sub = rob_parser.add_subparsers(dest="rob_cmd", required=True)

    p_rstate = rob_sub.add_parser(
        "state",
        help="Stream live unified PhysicalObservation (IMU + 10 USD joints via ankle FK)",
    )
    _add_robot_hw_args(p_rstate)
    p_rstate.add_argument("--hz", type=float, default=10.0, help="Display rate in Hz (default: 10)")
    p_rstate.add_argument("--duration", type=float, default=None, help="Optional duration in seconds")
    p_rstate.add_argument("--once", action="store_true", help="Read and print a single snapshot, then exit")
    p_rstate.add_argument("--radians", action="store_true", help="Display joint positions/velocities in rad & rad/s")
    p_rstate.set_defaults(handler=_cmd_robot_state)

    p_rbench = rob_sub.add_parser(
        "benchmark",
        help="Read-only end-to-end IMU + 10-servo poll + FK/IK latency and achievable Hz benchmark",
    )
    _add_robot_hw_args(p_rbench)
    p_rbench.add_argument("--duration", type=float, default=3.0, help="Benchmark duration in seconds (default: 3.0)")
    p_rbench.add_argument("--target-hz", type=float, default=50.0, help="Target RL control rate in Hz (default: 50.0)")
    p_rbench.set_defaults(handler=_cmd_robot_benchmark)

    p_rcmd = rob_sub.add_parser(
        "command",
        help="Preview or execute a synchronized move in 10-DOF USD joint coordinates (dry-run by default)",
    )
    _add_robot_hw_args(p_rcmd)
    pose_sel = p_rcmd.add_mutually_exclusive_group()
    pose_sel.add_argument("--home", action="store_true", help="Target 0.0 deg on all 10 USD joints")
    pose_sel.add_argument("--crouch", action="store_true", help="Target balanced USD crouch pose (hip -35°, knee +55°, ankle -20°)")
    p_rcmd.add_argument(
        "--set",
        nargs="+",
        metavar="JOINT=VAL",
        help="Override specific USD joints (degrees by default, or --radians), e.g. right_knee_pitch=30 right_ankle_pitch=-15",
    )
    p_rcmd.add_argument("--radians", action="store_true", help="Interpret --set values as radians instead of degrees")
    p_rcmd.add_argument("--time-ms", type=int, default=1500, help="Synchronized move duration in ms (default: 1500)")
    p_rcmd.add_argument("--hold-s", type=float, default=0.0, help="Optional seconds to hold after move completes")
    p_rcmd.add_argument("--no-clamp", action="store_true", help="Error instead of clamping targets that exceed USD/HW limits")
    p_rcmd.add_argument("--execute", action="store_true", help="Actually send move command (dry-run by default)")
    p_rcmd.add_argument("--enable-torque", action="store_true", help="Enable torque before moving")
    p_rcmd.add_argument(
        "--torque-off-on-exit",
        action="store_true",
        help="Disable torque on all servos before exiting",
    )
    p_rcmd.set_defaults(handler=_cmd_robot_command)

    p_rsysid = rob_sub.add_parser(
        "sysid",
        help="Run actuator system identification (closed-loop timing, step & sine response) for Isaac Lab",
    )
    _add_robot_hw_args(p_rsysid)
    p_rsysid.add_argument(
        "--leg",
        choices=("both", "right", "left"),
        default="both",
        help="Which leg(s) to test when --joints is not specified (default: both)",
    )
    p_rsysid.add_argument(
        "--joints",
        nargs="+",
        metavar="USD_JOINT",
        help="Optional explicit subset of USD joints (e.g. right_hip_pitch right_knee_pitch right_ankle_pitch)",
    )
    p_rsysid.add_argument(
        "--base-pose",
        choices=("home", "crouch"),
        default="home",
        help="Nominal base pose around which joints are tested (default: home)",
    )
    p_rsysid.add_argument("--step-deg", type=float, default=15.0, help="Direct-drive step amplitude in deg (default: 15.0)")
    p_rsysid.add_argument("--ankle-step-deg", type=float, default=10.0, help="Ankle step amplitude in deg (default: 10.0)")
    p_rsysid.add_argument("--sine-deg", type=float, default=12.0, help="Direct-drive sine amplitude in deg (default: 12.0)")
    p_rsysid.add_argument("--ankle-sine-deg", type=float, default=8.0, help="Ankle sine amplitude in deg (default: 8.0)")
    p_rsysid.add_argument(
        "--freqs",
        nargs="+",
        type=float,
        default=[0.5, 1.0, 2.0, 3.0],
        help="Sine tracking test frequencies in Hz (default: 0.5 1.0 2.0 3.0)",
    )
    p_rsysid.add_argument("--control-hz", type=float, default=30.0, help="Closed-loop sine control rate in Hz (default: 30.0)")
    p_rsysid.add_argument(
        "--command-time-ms",
        type=int,
        default=0,
        help="Hiwonder move duration in ms during step/sine commands (default: 0 = max speed)",
    )
    p_rsysid.add_argument("--step-hold-s", type=float, default=0.7, help="Hold & sample duration per step edge in s (default: 0.7)")
    p_rsysid.add_argument("--sine-cycles", type=float, default=3.0, help="Minimum sine cycles per frequency (default: 3.0)")
    p_rsysid.add_argument(
        "--min-sine-duration-s",
        type=float,
        default=1.5,
        help="Minimum sine test duration per frequency in s (default: 1.5)",
    )
    p_rsysid.add_argument(
        "--bus-probe-s",
        type=float,
        default=1.0,
        help="Stationary closed-loop Read+IK+Write bus probe duration in s (default: 1.0)",
    )
    p_rsysid.add_argument("--margin-deg", type=float, default=3.0, help="Safety margin inside USD ∩ HW limits in deg (default: 3.0)")
    p_rsysid.add_argument("--settle-time-ms", type=int, default=600, help="Smooth transition duration between poses in ms (default: 600)")
    p_rsysid.add_argument("--no-traces", action="store_true", help="Omit raw time-series traces from saved JSON report")
    p_rsysid.add_argument("--save-report", help="Path for JSON SysID report (default: configs/calibration/actuator_sysid.json)")
    p_rsysid.add_argument("--no-save", action="store_true", help="Do not write a JSON report file on --execute")
    p_rsysid.add_argument(
        "--execute",
        action="store_true",
        help="Actually enable torque and run SysID sweeps (dry-run by default; support robot with feet clear!)",
    )
    p_rsysid.set_defaults(handler=_cmd_robot_sysid)

    p_rbchk = rob_sub.add_parser(
        "bench-check",
        help="Measure resting IMU noise & timestamp skew, loaded holding sag/k_p, and servo voltage droop",
    )
    _add_robot_hw_args(p_rbchk)
    p_rbchk.add_argument("--duration", type=float, default=5.0, help="Sampling duration in seconds (default: 5.0)")
    p_rbchk.add_argument("--hz", type=float, default=30.0, help="Sampling rate in Hz (default: 30.0)")
    p_rbchk.add_argument(
        "--pose",
        choices=("none", "home", "crouch", "current"),
        default="none",
        help="Holding pose for loaded sag/voltage check (default: none = read-only resting check)",
    )
    p_rbchk.add_argument(
        "--set",
        nargs="+",
        metavar="JOINT=VAL",
        help="Override specific USD joints (degrees by default, or --radians), e.g. right_knee_pitch=30",
    )
    p_rbchk.add_argument("--radians", action="store_true", help="Interpret --set values as radians instead of degrees")
    p_rbchk.add_argument("--move-time-ms", type=int, default=1200, help="Smooth move duration to pose in ms (default: 1200)")
    p_rbchk.add_argument("--settle-s", type=float, default=0.5, help="Settle wait before sampling in s (default: 0.5)")
    p_rbchk.add_argument(
        "--baseline-s",
        type=float,
        default=1.5,
        help="Unloaded holding baseline duration in s for two-stage k_p test (default: 1.5)",
    )
    p_rbchk.add_argument(
        "--stiffness-joint",
        help="USD joint name for static holding stiffness k_p = (m * g * L) / |Δq| estimate",
    )
    p_rbchk.add_argument("--load-kg", type=float, help="Applied test mass in kg (with --stiffness-joint & --lever-m)")
    p_rbchk.add_argument("--lever-m", type=float, help="Moment arm from joint axis to load in meters")
    p_rbchk.add_argument(
        "--no-baseline",
        action="store_true",
        help="Skip two-stage unloaded baseline prompt and use direct q_cmd - q_meas for k_p",
    )
    p_rbchk.add_argument(
        "--keep-torque",
        action="store_true",
        help="With --execute: keep servo torque ON after finishing (default turns torque OFF on exit)",
    )
    p_rbchk.add_argument("--yes", action="store_true", help="Non-interactive mode (skip load-application prompt)")
    p_rbchk.add_argument(
        "--save-report",
        help="Path for JSON report (default: configs/calibration/bench_check.json)",
    )
    p_rbchk.add_argument("--no-save", action="store_true", help="Do not write a JSON report file")
    p_rbchk.add_argument(
        "--execute",
        action="store_true",
        help="Enable torque and hold target pose to measure loaded sag, stiffness, and voltage droop",
    )
    p_rbchk.set_defaults(handler=_cmd_robot_bench_check)

    p_rpol = rob_sub.add_parser(
        "run-policy",
        help="Preview or run a standalone 30 Hz ONNX RL locomotion policy (dry-run by default)",
    )
    _add_robot_hw_args(p_rpol)
    p_rpol.add_argument(
        "--policy",
        help=(
            "Path to exported policy .json contract or .onnx model "
            "(default: policies/argo_sim2real_30hz.json or externals/argo_humanoid_rl/outputs/exported/argo_sim2real_30hz.json)"
        ),
    )
    p_rpol.add_argument(
        "--zero-policy",
        action="store_true",
        help="Run a zero-action policy (holds default_joint_pos through the 30 Hz loop without ONNX)",
    )
    p_rpol.add_argument("--vx", type=float, default=0.0, help="Target forward velocity command in m/s (default: 0.0)")
    p_rpol.add_argument("--vy", type=float, default=0.0, help="Target lateral velocity command in m/s (default: 0.0)")
    p_rpol.add_argument("--wz", type=float, default=0.0, help="Target yaw rate command in rad/s (default: 0.0)")
    p_rpol.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional active loop duration in seconds (default: run until Ctrl+C)",
    )
    p_rpol.add_argument(
        "--standup-ms",
        type=int,
        default=1500,
        help="Smooth move duration to default_joint_pos before starting loop in ms (default: 1500)",
    )
    p_rpol.add_argument(
        "--settle-s",
        type=float,
        default=1.0,
        help="Settle wait at default_joint_pos before launching policy in s (default: 1.0)",
    )
    p_rpol.add_argument(
        "--stand-hold-s",
        type=float,
        default=1.0,
        help="Hold cmd=(0,0,0) at the start of the active policy loop before ramping in s (default: 1.0)",
    )
    p_rpol.add_argument(
        "--cmd-ramp-s",
        type=float,
        default=1.0,
        help="Linear ramp duration from cmd=(0,0,0) to target (vx,vy,wz) in s (default: 1.0)",
    )
    p_rpol.add_argument(
        "--max-tilt-deg",
        type=float,
        default=35.0,
        help="Emergency-stop body tilt threshold in degrees (default: 35.0)",
    )
    p_rpol.add_argument(
        "--tilt-warn-deg",
        type=float,
        default=2.5,
        help="Pre-launch upright tilt warning threshold in degrees (default: 2.5)",
    )
    p_rpol.add_argument(
        "--max-step-rad",
        type=float,
        default=0.35,
        help="Per-step joint target slew clamp in radians (0 disables; default: 0.35)",
    )
    p_rpol.add_argument(
        "--action-clip",
        type=float,
        default=4.0,
        help="Hardware safety clamp on raw policy action outputs (default: 4.0)",
    )
    p_rpol.add_argument("--no-action-clip", action="store_true", help="Disable raw policy action safety clamp")
    p_rpol.add_argument(
        "--vel-alpha",
        type=float,
        default=1.0,
        help="Joint velocity EMA alpha (default: 1.0 = raw 30 Hz dq/dt matching sim2real training)",
    )
    p_rpol.add_argument(
        "--command-time-ms",
        type=int,
        default=0,
        help="Hiwonder servo move time_ms during 30 Hz policy loop (default: 0 = max speed matching SysID)",
    )
    p_rpol.add_argument(
        "--allow-out-of-range-cmd",
        action="store_true",
        help="Do not clamp (vx, vy, wz) to contract hardware_limits.command_ranges",
    )
    p_rpol.add_argument("--skip-verify", action="store_true", help="Skip ONNX zero-obs parity check")
    p_rpol.add_argument("--log-jsonl", help="Optional path to record per-step JSONL telemetry")
    p_rpol.add_argument(
        "--keep-torque",
        action="store_true",
        help="Keep torque ON after clean --duration exit (Ctrl+C or safety trips still E-stop)",
    )
    p_rpol.add_argument("--yes", action="store_true", help="Skip pre-launch confirmation prompt")
    p_rpol.add_argument(
        "--execute",
        action="store_true",
        help="Enable torque, stand up to default_joint_pos, and run the 30 Hz policy loop (dry-run by default)",
    )
    p_rpol.set_defaults(handler=_cmd_robot_run_policy)

    p_v32_ver = rob_sub.add_parser(
        "verify-policy-v32",
        help="Offline verification gate for 41-D Argo V3.2/V3.3B policies (SHA256, NPZ parity, gait clock, servo mapping; motors disabled)",
    )
    p_v32_ver.add_argument(
        "--policy",
        help=(
            "Path to V3.2/V3.3B policy .json contract or .onnx model "
            "(default: policies/v32_transfer/argo_sim2real_v32_30hz.json; "
            "for V3.3B pass policies/v33b_transfer/argo_sim2real_v33b_30hz.json)"
        ),
    )
    p_v32_ver.add_argument(
        "--parity-npz",
        help="Optional explicit path to policy .parity.npz (auto-discovered beside JSON)",
    )
    p_v32_ver.set_defaults(handler=_cmd_robot_verify_policy_v32)

    p_rpol_v32 = rob_sub.add_parser(
        "run-policy-v32",
        help="Preview or run a dedicated 41-D Argo V3.2/V3.3B policy with gait clock (dry-run by default)",
    )
    _add_robot_hw_args(p_rpol_v32)
    p_rpol_v32.add_argument(
        "--policy",
        help=(
            "Path to V3.2/V3.3B policy .json contract or .onnx model "
            "(default: policies/v32_transfer/argo_sim2real_v32_30hz.json; "
            "for V3.3B pass policies/v33b_transfer/argo_sim2real_v33b_30hz.json)"
        ),
    )
    p_rpol_v32.add_argument(
        "--parity-npz",
        help="Optional explicit path to policy .parity.npz (auto-discovered beside JSON)",
    )
    p_rpol_v32.add_argument(
        "--mode",
        choices=["stand", "walk-profile"],
        default="stand",
        help="Supervised test mode: 'stand' (vx=0) or 'walk-profile' (exact ramp/plateau/ramp-down; default: stand)",
    )
    p_rpol_v32.add_argument(
        "--vx",
        type=float,
        default=None,
        help="Plateau vx in m/s for --mode walk-profile (default: 0.0 in stand, 0.20 in walk-profile)",
    )
    p_rpol_v32.add_argument(
        "--steps",
        type=int,
        default=600,
        help="Number of 30 Hz control decisions (default: 600 = 20.0 s)",
    )
    p_rpol_v32.add_argument(
        "--walk-hold-steps",
        type=int,
        default=60,
        help=(
            "Standing hold frames before vx ramp in --mode walk-profile "
            "(default: 60 = 2.0 s; use 180 = 6.0 s with --steps 720 for the protected 6 s hold walk)"
        ),
    )
    p_rpol_v32.add_argument(
        "--walk-plateau-steps",
        type=int,
        default=30,
        help=(
            "Full-speed plateau frames between 30-frame ramp-up and 30-frame ramp-down in --mode walk-profile "
            "(default: 30 = 1.0 s, stop=hold+90; use 60 = 2.0 s for extended stop=hold+120)"
        ),
    )
    p_rpol_v32.add_argument(
        "--standup-ms",
        type=int,
        default=1500,
        help="Smooth move duration to default_joint_pos before starting loop in ms (default: 1500)",
    )
    p_rpol_v32.add_argument(
        "--settle-s",
        type=float,
        default=1.0,
        help="Settle wait at default_joint_pos before launching policy in s (default: 1.0)",
    )
    p_rpol_v32.add_argument(
        "--max-tilt-deg",
        type=float,
        default=35.0,
        help="Emergency-stop body tilt threshold in degrees (default: 35.0)",
    )
    p_rpol_v32.add_argument(
        "--tilt-warn-deg",
        type=float,
        default=2.5,
        help="Pre-launch upright tilt warning threshold in degrees (default: 2.5)",
    )
    p_rpol_v32.add_argument(
        "--max-launch-tilt-deg",
        type=float,
        default=None,
        help="Optional hard pre-launch upright tilt gate in degrees (e.g. 2.0); blocks launch until leveled",
    )
    p_rpol_v32.add_argument(
        "--allow-above-020",
        action="store_true",
        help="Allow target vx > 0.20 m/s (disabled by default until 0.20 m/s logs are reviewed)",
    )
    p_rpol_v32.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip pre-flight parity NPZ check (not recommended for hardware runs)",
    )
    p_rpol_v32.add_argument("--log-jsonl", help="Path to record V3.2 JSONL telemetry (will not overwrite existing file)")
    p_rpol_v32.add_argument(
        "--overwrite-log",
        action="store_true",
        help="Allow overwriting an existing --log-jsonl file",
    )
    p_rpol_v32.add_argument(
        "--keep-torque",
        action="store_true",
        help="Keep torque ON after clean exit (Ctrl+C or safety trips still E-stop)",
    )
    p_rpol_v32.add_argument("--yes", action="store_true", help="Skip pre-launch confirmation prompt")
    p_rpol_v32.add_argument(
        "--execute",
        action="store_true",
        help="Enable torque, stand up to default_joint_pos, and execute the V3.2 30 Hz loop (dry-run by default)",
    )
    p_rpol_v32.set_defaults(handler=_cmd_robot_run_policy_v32)

    p_v34g_ver = rob_sub.add_parser(
        "verify-policy-v34g",
        help="Offline verification gate for 43-D Argo V3.4G-Cushion policy (SHA256, 4-profile NPZ replay, preparatory clock, servo mapping; motors disabled)",
    )
    p_v34g_ver.add_argument(
        "--policy",
        help=(
            "Path to V3.4G policy .json contract or .onnx model "
            "(default: policies/v34g_transfer/argo_sim2real_v34g_30hz.json)"
        ),
    )
    p_v34g_ver.add_argument(
        "--parity-npz",
        help="Optional explicit path to V3.4G .parity.npz (auto-discovered beside JSON)",
    )
    p_v34g_ver.set_defaults(handler=_cmd_robot_verify_policy_v34g)

    p_rpol_v34g = rob_sub.add_parser(
        "run-policy-v34g",
        help="Preview or run the dedicated 43-D Argo V3.4G-Cushion policy with preparatory gait clock (dry-run by default)",
    )
    _add_robot_hw_args(p_rpol_v34g)
    p_rpol_v34g.add_argument(
        "--policy",
        help=(
            "Path to V3.4G policy .json contract or .onnx model "
            "(default: policies/v34g_transfer/argo_sim2real_v34g_30hz.json)"
        ),
    )
    p_rpol_v34g.add_argument(
        "--parity-npz",
        help="Optional explicit path to V3.4G .parity.npz (auto-discovered beside JSON)",
    )
    p_rpol_v34g.add_argument(
        "--mode",
        choices=["stand", "walk-profile"],
        default="stand",
        help="Supervised test mode: 'stand' (vx=0) or 'walk-profile' (qualified 0.18 m/s ramp/plateau/ramp-down; default: stand)",
    )
    p_rpol_v34g.add_argument(
        "--vx",
        type=float,
        default=None,
        help="Plateau vx in m/s for --mode walk-profile (default: 0.0 in stand, 0.18 in walk-profile; >0.18 refused)",
    )
    p_rpol_v34g.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Number of 30 Hz control decisions (default: 600 = 20.0 s in stand, 720 = 24.0 s in walk-profile)",
    )
    p_rpol_v34g.add_argument(
        "--walk-hold-steps",
        type=int,
        default=180,
        help="Initial standing hold frames before vx ramp in --mode walk-profile (default: 180 = 6.0 s)",
    )
    p_rpol_v34g.add_argument(
        "--walk-ramp-steps",
        type=int,
        default=30,
        help="Ramp-up and ramp-down duration in frames for --mode walk-profile (default: 30 = 1.0 s)",
    )
    p_rpol_v34g.add_argument(
        "--walk-plateau-steps",
        type=int,
        default=30,
        help=(
            "Full-speed plateau frames between ramp-up and ramp-down in --mode walk-profile "
            "(default: 30 = short 0.18 profile stop=270; use 240 for extended stop=480)"
        ),
    )
    p_rpol_v34g.add_argument(
        "--walk-cancel-step",
        type=int,
        default=None,
        help="Optional zero-based decision frame to cancel vx to 0.0 (e.g. 186 for preparation cancellation test)",
    )
    p_rpol_v34g.add_argument(
        "--standup-ms",
        type=int,
        default=1500,
        help="Smooth move duration to default_joint_pos before starting loop in ms (default: 1500)",
    )
    p_rpol_v34g.add_argument(
        "--settle-s",
        type=float,
        default=1.0,
        help="Settle wait at default_joint_pos before launching policy in s (default: 1.0)",
    )
    p_rpol_v34g.add_argument(
        "--max-tilt-deg",
        type=float,
        default=35.0,
        help="Emergency-stop body tilt threshold in degrees (default: 35.0)",
    )
    p_rpol_v34g.add_argument(
        "--tilt-warn-deg",
        type=float,
        default=2.5,
        help="Pre-launch upright tilt warning threshold in degrees (default: 2.5)",
    )
    p_rpol_v34g.add_argument(
        "--max-launch-tilt-deg",
        type=float,
        default=None,
        help="Optional hard pre-launch upright tilt gate in degrees (e.g. 2.0); blocks launch until leveled",
    )
    p_rpol_v34g.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip pre-flight parity NPZ check (not recommended for hardware runs)",
    )
    p_rpol_v34g.add_argument(
        "--log-jsonl",
        help="Path to record V3.4G JSONL telemetry (will not overwrite existing file)",
    )
    p_rpol_v34g.add_argument(
        "--overwrite-log",
        action="store_true",
        help="Allow overwriting an existing --log-jsonl file",
    )
    p_rpol_v34g.add_argument(
        "--keep-torque",
        action="store_true",
        help="Keep torque ON after clean exit (Ctrl+C or safety trips still E-stop)",
    )
    p_rpol_v34g.add_argument("--yes", action="store_true", help="Skip pre-launch confirmation prompt")
    p_rpol_v34g.add_argument(
        "--execute",
        action="store_true",
        help="Enable torque, stand up to default_joint_pos, and execute the V3.4G 30 Hz loop (dry-run by default)",
    )
    p_rpol_v34g.set_defaults(handler=_cmd_robot_run_policy_v34g)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_robot_config(args.config)
    try:
        return int(args.handler(cfg, args))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
