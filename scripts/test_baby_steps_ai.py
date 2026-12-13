#!/usr/bin/env python3
"""Slow, open-loop baby steps. Dry-run by default; use an overhead support on hardware."""

import argparse
import time
from dataclasses import dataclass
from math import isfinite


SERVO_IDS = (11, 12, 13, 14, 15, 21, 22, 23, 24, 25)
# Raw motor order per leg: ankle low, ankle high, knee pitch, hip roll, hip pitch.
# Both ankle motors contribute to both foot axes.
HOME_DEG = (120.0,) * len(SERVO_IDS)  # straight standing pose, in raw servo degrees
# Keep the original crouch, but verify both soles are flat in this pose first.
CROUCH_DEG = (130.0, 100.0, 90.0, 120.0, 180.0, 130.0, 100.0, 90.0, 120.0, 60.0)
HIP_ROLL_SHIFT_DEG = 8.0
HIP_SWEEP_DEG = 4.0
SWING_KNEE_DEG = 18.0
SWING_HIP_LIFT_GAIN = 0.5
SETTLE_MS = 100
CROUCH_TEST_HOLD_MS = 1500
LOAD_TEST_HOLD_MS = 1500
LIFT_TEST_HOLD_MS = 400

# Optional bench-tuned raw motor offsets, ((11, 12), (21, 22)), in degrees.
# Load-left trim should raise the left edge of each unloaded foot relative to
# its shin; load right uses the opposite offsets. Swing trim is added only to
# the lifted foot (e.g. a small toe-up motion if it scuffs). Leave at zero to
# hold the ankle motors at their crouch targets during the gait.
ANKLE_LOAD_LEFT_TRIM_DEG = ((12.0, 12.0), (12.0, 12.0))
ANKLE_SWING_TRIM_DEG = ((0.0, 0.0), (0.0, 0.0))


@dataclass(frozen=True)
class Phase:
    name: str
    time_ms: int
    offsets_deg: tuple[float, ...] | None  # None means absolute standing home
    check_tracking: bool = False
    hold_ms: int = 0


def leg_offsets(leg: int, load: int, hip: float, lift: float) -> tuple[float, ...]:
    # Ankle pairs are already raw motor offsets. Only the knee and hip
    # offsets use physical directions and need servo signs.
    # leg: 0 = right leg (IDs 11-15, -Y), 1 = left leg (IDs 21-25, +Y).
    # load: +1 toward the left foot (IDs 21-25), -1 toward the right (IDs 11-15), 0 centered.
    low, high = ANKLE_LOAD_LEFT_TRIM_DEG[leg]
    swing_low, swing_high = ANKLE_SWING_TRIM_DEG[leg] if lift else (0.0, 0.0)
    # Positive knee = flex, hip roll = leg toward robot's left (+Y), hip pitch = thigh forward.
    # Extra swing hip flex offsets some backward foot travel from knee flexion.
    return (
        load * low + swing_low,
        load * high + swing_high,
        lift,
        -load * HIP_ROLL_SHIFT_DEG,
        hip + SWING_HIP_LIFT_GAIN * lift,
    )


def build_plan(
    steps: int,
    shift_only: bool = False,
    lift_test: str | None = None,
    *,
    load_test: str | None = None,
    crouch_only: bool = False,
) -> list[Phase]:
    phases = [Phase("Crouch", 1800, (0.0,) * len(SERVO_IDS),
                    hold_ms=CROUCH_TEST_HOLD_MS if crouch_only else 0)]
    if crouch_only:
        return phases

    hip_targets = [0.0, 0.0]  # sagittal sweep, right (11-15) then left (21-25)

    def add(name, time_ms, *, load=0, swing=None, lift=0.0, check_tracking=False, hold_ms=0):
        offsets = tuple(
            angle
            for leg, hip in enumerate(hip_targets)
            for angle in leg_offsets(leg, load, hip, lift if leg == swing else 0.0)
        )
        phases.append(Phase(name, time_ms, offsets, check_tracking, hold_ms))

    if shift_only or load_test is not None:
        for stance_name, load in (("left", 1), ("right", -1)):
            if load_test is not None and stance_name != load_test:
                continue
            hold_ms = LOAD_TEST_HOLD_MS if load_test is not None else 0
            add(f"Load {stance_name} (both feet down)", 650, load=load, hold_ms=hold_ms)
            add("Recenter", 600)
        return phases

    if lift_test is not None:
        swing, stance_name, load = (0, "left", 1) if lift_test == "right" else (1, "right", -1)
        add(f"Load {stance_name}", 650, load=load, check_tracking=True)
        add(f"Lift {lift_test}", 450, load=load, swing=swing, lift=SWING_KNEE_DEG, check_tracking=True)
        add(f"Plant {lift_test}", 500, load=load)
        add("Recenter", 600)
        return phases

    for step in range(steps + 1):
        swing = step % 2
        stance = 1 - swing
        swing_name, stance_name = ("right", "left") if swing == 0 else ("left", "right")
        # While both feet are down, move the legs relative to the pelvis in the
        # opposite direction to the desired pelvis shift over the stance foot.
        load = 1 if stance == 1 else -1
        closing = step == steps
        label = "Close" if closing else f"Step {step + 1}"
        add(f"{label}: load {stance_name}", 650, load=load)
        add(f"{label}: lift {swing_name}", 450, load=load, swing=swing, lift=SWING_KNEE_DEG)

        # Keep the stance knee at crouch flexion and sweep its hip rearward as
        # the swing foot advances. On the last step bring the feet back abreast.
        hip_targets[swing] = 0.0 if closing else HIP_SWEEP_DEG
        hip_targets[stance] = 0.0 if closing else -HIP_SWEEP_DEG
        add(f"{label}: advance {swing_name}", 650, load=load, swing=swing, lift=SWING_KNEE_DEG)
        add(f"{label}: plant {swing_name}", 500, load=load)
        add(f"{label}: recenter", 600)
    return phases


def servo_targets(phases: list[Phase], signs: list[int]) -> list[tuple[float, ...]]:
    # Ankle entries are already motor offsets, so leave their signs unchanged.
    motor_signs = (1, 1, *signs[:3], 1, 1, *signs[3:])
    return [
        HOME_DEG if phase.offsets_deg is None else tuple(
            base + sign * delta
            for base, sign, delta in zip(CROUCH_DEG, motor_signs, phase.offsets_deg)
        )
        for phase in phases
    ]


def run_plan(bus, phases, targets):
    from hiwonder_bus import Servo, move_sync

    servos = [Servo(bus, servo_id) for servo_id in SERVO_IDS]
    # Unlike initialize(), refresh() populates the register cache without changing torque.
    for servo in servos:
        if not servo.refresh():
            raise RuntimeError(f"Servo {servo.id} did not respond to preflight")
        if servo.is_motor_mode():
            raise RuntimeError(f"Servo {servo.id} must be in position mode")
        if not servo.is_torque_enabled():
            raise RuntimeError(f"Servo {servo.id} torque is off; enable it with the robot supported")

    limits = [servo.get_angle_limits() for servo in servos]
    for phase, angles in zip(phases, targets):
        for servo_id, angle, (lo, hi) in zip(SERVO_IDS, angles, limits):
            if not all(map(isfinite, (angle, lo, hi))) or not lo <= angle <= hi:
                raise RuntimeError(
                    f"{phase.name}: servo {servo_id} target {angle:.1f}° "
                    f"outside reported limits [{lo:.1f}, {hi:.1f}]°"
                )

    try:
        for phase, angles in zip(phases, targets):
            print(phase.name, flush=True)
            if not move_sync(bus, servos, angles, time_ms=phase.time_ms, start=True):
                raise RuntimeError(f"{phase.name}: no synchronized move was sent")
            time.sleep((phase.time_ms + SETTLE_MS) / 1000)
            if phase.check_tracking:
                for servo, target in zip(servos, angles):
                    if servo.id % 10 not in (3, 4, 5):  # knees and hips
                        continue
                    ok, measured = servo.try_get_physical_angle()
                    if ok and isfinite(measured):
                        print(f"  {servo.id}: target {target:.1f}°, measured {measured:.1f}° "
                              f"(error {measured - target:+.1f}°)", flush=True)
                    else:
                        print(f"  {servo.id}: angle read unavailable", flush=True)
                time.sleep(LIFT_TEST_HOLD_MS / 1000)
            if phase.hold_ms:
                print(f"  Holding for {phase.hold_ms / 1000:g} s", flush=True)
                time.sleep(phase.hold_ms / 1000)
    finally:
        print("No further moves queued. Torque is unchanged; support the robot before handling it.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="send commands to hardware")
    parser.add_argument("--device", default="/dev/ttyACM0", help="serial device")
    parser.add_argument("--return-home", action="store_true",
                        help="stand straight (all servos at 120°) after the selected test or gait")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--steps", type=int, choices=range(1, 11), default=1,
                      help="alternating forward steps before one closing step (default: 1)")
    mode.add_argument("--crouch-only", action="store_true", help="test just the crouch pose, with no shifts or lifts")
    mode.add_argument("--shift-only", action="store_true", help="test both weight shifts without lifting")
    mode.add_argument("--load-test", choices=("left", "right"),
                      help="shift onto the selected foot, hold, and recenter without lifting")
    mode.add_argument("--lift-test", choices=("left", "right"),
                      help="lift one foot in place and report knee/hip angle tracking")
    parser.add_argument(
        "--signs", type=int, choices=(-1, 1), nargs=6, metavar="SIGN",
        help="signs for knee and hips only, in ID order 13 14 15 23 24 25",
    )
    args = parser.parse_args(argv)
    # Crouch-only uses raw servo poses; there are no signed gait offsets.
    signs = [1] * 6 if args.crouch_only else args.signs
    if args.execute and signs is None:
        parser.error("--execute requires --signs for the six knee and hip servos")

    phases = build_plan(args.steps, args.shift_only, args.lift_test,
                        load_test=args.load_test, crouch_only=args.crouch_only)
    if args.return_home:
        phases.append(Phase("Stand at home", 1800, None))
    targets = servo_targets(phases, signs) if signs is not None else None
    if not args.execute:
        if targets is not None:
            print(f"Dry run: servo targets (deg), ID order: {', '.join(map(str, SERVO_IDS))}")
        else:
            print("Dry run: offsets from crouch (deg), right leg (11-15) then left leg (21-25).")
            print("Per leg: ankle low and high (raw), knee pitch, hip roll, hip pitch (physical).")
        rows = targets if targets is not None else [phase.offsets_deg for phase in phases]
        for phase, angles in zip(phases, rows):
            suffix = ""
            if angles is None:
                angles = HOME_DEG
                suffix = " (absolute servo targets)"
            if phase.hold_ms:
                suffix += f" (hold {phase.hold_ms / 1000:g} s)"
            values = " ".join(f"{angle:6.1f}" for angle in angles)
            print(f"{phase.name:24s} {phase.time_ms:4d} ms  {values}{suffix}")
        return 0

    from hiwonder_bus import SerialBus

    bus = SerialBus(device=args.device, read_timeout_ms=50, write_timeout_ms=100)
    try:
        run_plan(bus, phases, targets)
    except KeyboardInterrupt:
        return 130
    finally:
        bus.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
