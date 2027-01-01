# ARGO — Autonomous Robot for Gait Optimization

**ARGO** is a 10-DOF biped with five actuated joints per leg. I designed, built, and taught it to walk with reinforcement learning. It began as my solo project for Robotics Studio (MECE 4611) at Columbia University. The name also comes from the *Argo*, the ship that carried Jason and the Argonauts in Greek myth.

I train policies in [Isaac Lab](https://github.com/WinstonHChou/argo_humanoid_rl), export them to ONNX, and run them on ARGO’s onboard Jetson Orin Nano. This repository contains the Python tools for hardware bring-up, calibration, and control.

![ARGO’s open-front USD model, the physical robot standing on hardwood, and the rear model showing the vented enclosure](docs/images/argo-platform.jpg)

*ARGO during a stationary weight-transfer trial (center), flanked by front and rear views of its [USD model](assets/usd/robot.usda).*

▶ **[Watch ARGO in action on YouTube](https://youtu.be/Zesgk2-hcI8)** · MECE 4611 Robotics Studio, Winston Chou

Hardware stack:
- **IMU:** Adafruit BNO085 over **Jetson Orin Nano 40-pin I²C** (`/dev/i2c-7`, `0x4A`, `HINTN=gpiochip0:105`, `NRST=gpiochip0:106`) via [`externals/bno08x-linux-sdk`](externals/bno08x-linux-sdk) (`bno08x_sdk`).
- **Actuators:** 10× Hiwonder Classic Serial Bus servos (IDs `11–15` right leg, `21–25` left leg on `/dev/ttyACM0`) via [`externals/hiwonder-servo-classic-sdk`](externals/hiwonder-servo-classic-sdk) (`hiwonder_bus`).

---

## Project Layout

```text
argo_humanoid/
├── pyproject.toml                       # PEP 621 package & `argo-setup` entry point
├── configs/
│   ├── robot.json                       # Jetson IMU pins, 10-servo joint map, RL task
│   └── calibration/                     # Saved calibration reports (imu_calibration.json, ...)
├── src/argo_humanoid/
│   ├── config.py                        # RobotConfig, ImuConfig, ServoBusConfig, JointSpec
│   ├── math_utils.py                    # Quaternions (w,x,y,z), ZYX Euler, projected gravity
│   ├── usd_limits.py                    # USD revolute joint limit parser & USD ∩ HW mapping
│   ├── ankle_kinematics.py              # Exact CAD 2-DOF parallel ankle IK, FK, Jacobian
│   ├── imu/                             # Bno085I2cImu (bno08x_sdk) + software MockImu
│   ├── calibration/                     # IMU (CEVA 1000-4044) & servo homing/limit/ankle sweeps
│   ├── servos/                          # HiwonderServoBus (hiwonder_bus) + MockServoBus
│   ├── rl/
│   │   ├── state.py                     # PhysicalObservation & 10-DOF USD_JOINT_ORDER
│   │   └── interface.py                 # Unified ArgoRobotInterface (IMU + 10 servos + ankle IK/FK + safety)
│   └── cli.py                           # Unified `argo-setup` CLI
├── scripts/                             # Existing bench gait scripts
├── tests/                               # Offline unit & CLI test suite
└── externals/
    ├── bno08x-linux-sdk/
    ├── hiwonder-servo-classic-sdk/
    └── argo_humanoid_rl/
```

---

## Hardware Wiring Checklist (Jetson Orin Nano + Adafruit BNO085)

![Front, side and rear photographs of ARGO’s electronics bay, hip servos and vented back panel](docs/images/argo-electronics.jpg)

*Left to right: the Jetson and wiring inside the torso, the hip servo mount, and the vented rear panel.*

> **Why I²C only?** On the Jetson Orin Nano Dev Kit carrier board (`P3768-A04`), every 40-pin header signal except the I²C pins (3 & 5) passes through a TI `TXB0108` level shifter, which conflicts with the Adafruit breakout's `BSS138 + 10 kΩ` pull-ups on SPI and native UART. Direct I²C on `/dev/i2c-7` is the validated wiring without extra buffer hardware.

With power **OFF**:
1. Ensure **both `PS0` and `PS1` solder bridges are open** (LOW at reset → I²C mode).
2. Wire the breakout:

| Adafruit BNO085 | Jetson Orin Nano 40-pin Header |
| --- | --- |
| `VIN` | Pin 1 (3.3 V) |
| `GND` | Pin 6 (GND) |
| `SDA` | Pin 3 (`/dev/i2c-7`) |
| `SCL` | Pin 5 (`/dev/i2c-7`) |
| `INT` (`HINTN`) | Pin 29 (`PQ.05` → `/dev/gpiochip0` offset `105`) |
| `RST` (`NRST`) | Pin 31 (`PQ.06` → `/dev/gpiochip0` offset `106`, push-pull) |
| `DI` (`SA0`) | Unconnected / default LOW (`0x4A`) |

*(If `RST` is left unwired for manual reset, pass `--nrst -1` or set `"nrst_line_offset": -1` in `configs/robot.json`.)*

---

## Installation on Jetson Orin Nano (uv)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and the native build headers for the C++/pybind11 submodules:

```bash
# 1. System dependencies for building the pybind11 SDKs
sudo apt-get update
sudo apt-get install -y python3-dev libgpiod-dev cmake ninja-build g++

# 2. Sync the project environment via uv
# Phase 1 (IMU only):
uv sync --extra imu

# Phase 1 + Phase 2 (IMU + Hiwonder servos):
uv sync --extra hardware
```

*(For offline development / testing without hardware or native build tools, run `uv sync` alone — use `--mock` with any `uv run argo-setup imu ...` command. Both native submodules are wired as editable path sources in `[tool.uv.sources]` in `pyproject.toml`.)*

---

## Phase 1: IMU Calibration Runbook

### 1. Probe the BNO085 over I²C
Verify SH-2 boot advertisement, firmware version, oscillator type, and current FRS `0x2D3E` mounting rotation:

```bash
uv run argo-setup imu probe
```

### 2. Flash ARGO's Mounting Orientation to FRS `0x2D3E`
ARGO's USD/RL torso frame (`assets/usd/robot.usda`, `/Robot/torso` crotch origin) is right-handed **FLU** (`+X` forward, `+Y` left, `+Z` up). The Adafruit BNO085 is physically mounted slightly forward on the crotch at `(+16.82 mm, 0, 0)` (`mounting_position_m = [0.01682, 0.0, 0.0]`) with:

- Sensor **`+X` → Left** (`+Y_body`)
- Sensor **`+Y` → Up** (`+Z_body`)
- Sensor **`+Z` → Forward** (`+X_body`)

This gives standard Hamilton `body ← sensor` quaternion `(w, x, y, z) = (+0.5, +0.5, +0.5, +0.5)` and CEVA SH-2 FRS `0x2D3E` quaternion `(Qw, Qx, Qy, Qz) = (+0.5, -0.5, -0.5, +0.5)` (pre-configured in `configs/robot.json`). Flash it once to the BNO085:

```bash
# Inspect current FRS 0x2D3E mounting on the hub
uv run argo-setup imu mounting --show

# Flash ARGO's mounting from configs/robot.json (equivalent to --preset argo or --axes left up forward)
uv run argo-setup imu mounting --apply-config
```

Once flashed, standing upright reports `accel ≈ (0, 0, +9.81) m/s²` and `projected_gravity ≈ (0, 0, -1)`.

### 3. Run CEVA Doc 1000-4044 Dynamic Calibration
For a biped with servos and metal near the torso, **`6dof` (`GAME_ROTATION_VECTOR`, accel + gyro)** is the default and recommended mode (avoids magnetic yaw jumps). Use `--mode 9dof` only away from metal/motors/PCs.

```bash
# Recommended 6-DOF calibration at safe 20 Hz I2C rate
uv run argo-setup imu calibrate --mode 6dof --hz 20

# Optional 9-DOF calibration (accel + gyro + mag), locking mag after flash save
uv run argo-setup imu calibrate --mode 9dof --hz 20 --lock-mag-after-save
```

Follow the on-screen CEVA motions:
1. **Accelerometer ("6-face cube"):** hold steady in 4–6 distinct orientations (~1–2 s each).
2. **Gyroscope (zero-rate offset):** leave completely motionless on a flat surface (~2–3 s).
3. **Magnetometer (9-DOF only):** slowly sweep ~180° and back around roll, pitch, and yaw away from metal/motors.

Once accuracies hold at `HIGH` (or `MEDIUM`/`HIGH` for mag), press `Ctrl+C` (or pass `--auto-finish`) and confirm `[y/N]` to call `save_dcd_now()` **once** (protecting flash endurance). A JSON report is written to `configs/calibration/imu_calibration.json`.

### 4. Power-Cycle & Verify Flash DCD Persistence
Power-cycle the BNO085 (or reboot), place the robot upright and still, and verify:

```bash
uv run argo-setup imu verify --mode 6dof --duration 6
```

This checks that:
- Accel & gyro start immediately at `MEDIUM`/`HIGH` accuracy (confirming DCD persisted across reset),
- Stationary `|accel| ≈ 9.81 m/s²` and `|gyro| ≈ 0 rad/s`,
- Upright `projected_gravity ≈ (0, 0, -1)` within tilt tolerance,
- Zero I²C read/write errors and zero unexpected hub resets.

### 5. Optional: Tare & Fresh DCD Reset

```bash
# Zero current standing pose (optionally persist to flash)
uv run argo-setup imu tare --axes xyz --basis game_rotation_vector --persist

# Clear active/persisted tare
uv run argo-setup imu tare --clear

# Erase flash DCD and reset hub if bad calibration was saved
uv run argo-setup imu reset-dcd
```

---

## Phase 2: Servo Bring-up & Verification

ARGO uses 10 Hiwonder classic serial bus servos on `/dev/ttyACM0` (`115200` baud): IDs `11–15` (right leg) and `21–25` (left leg). All straight-standing `home_deg` targets sit at `120.0°`, with `left_hip_pitch` (ID `25`) mirrored at `sign = -1` (matching `scripts/test_baby_steps_ai.py --signs 1 1 1 1 1 -1`).

```bash
# 1. Read-only bus scan, full register probe, and health/latency verification
uv run argo-setup servo scan
uv run argo-setup servo probe
uv run argo-setup servo verify

# 2. Live read-only monitor (physical angles or delta from 120 deg home)
uv run argo-setup servo monitor --delta

# 3. Safe pose moves (dry-run by default; support the robot before --execute)
uv run argo-setup servo pose --home
uv run argo-setup servo pose --home --execute --enable-torque
uv run argo-setup servo pose --crouch --execute

# 4. Single-servo jog & emergency broadcast stop / torque control
uv run argo-setup servo jog --id 15 --delta 5
uv run argo-setup servo stop
uv run argo-setup servo torque --off

# 5. Manual 120° homing calibration (captures placed pose, confirms final 120° pose, turns torque OFF on exit)
uv run argo-setup servo calibrate-home                   # all 10 servos limp together -> confirm 120° pose -> EEPROM prompt -> torque OFF
uv run argo-setup servo calibrate-home --mode step       # one joint limp at a time; all other servos move to & hold 120° RAM home -> final confirmation -> torque OFF
uv run argo-setup servo calibrate-home --ids 11 12       # subset of servos
uv run argo-setup servo calibrate-home --reset           # reset hardware offsets back to 0°

# 6. Keep direct-drive angle limits matched with assets/usd/robot.usda around 120° home
uv run argo-setup servo limits --from-usd                # preview USD ∩ HW safe limits (dry run)
uv run argo-setup servo limits --from-usd --execute --save-config

# 7. Sweep direct-drive servos to their min/max limits (dry-run by default; torque OFF on exit)
uv run argo-setup servo test-limits                      # preview sweep targets (2° safety margin)
uv run argo-setup servo test-limits --execute            # interactive step-through: home -> min -> home -> max -> home
uv run argo-setup servo test-limits --ids 13 23 --margin-deg 0 --execute

# 8. Test coupled 2-DOF parallel ankles using exact CAD IK/FK & Jacobian (both servos move synchronously)
uv run argo-setup servo test-ankles                      # print Jacobian, workspace bounds, and sweep plan (dry run)
uv run argo-setup servo test-ankles --execute            # interactive pure-pitch & pure-roll sweep
uv run argo-setup servo test-ankles --leg right --pitch-deg -15 --roll-deg 0 --execute
```

---

## Phase 3: Unified Robot Interface (`ArgoRobotInterface` & `argo-setup robot`)

`ArgoRobotInterface` bridges the BNO085 IMU and all 10 Hiwonder servos into the 10-DOF USD/RL joint space (`USD_JOINT_ORDER`, or any custom policy joint permutation):
- **Direct-drive mapping:** converts servos `13–15` / `23–25` to/from USD radians using `home_deg = 120.0°` and exact USD signs (`usd_limits.py`).
- **Coupled 2-DOF parallel ankles:** converts servos `11/12` and `21/22` ↔ `(ankle_pitch, ankle_roll)` via warm-started damped Newton-Raphson FK and closed-form 3D sphere-circle IK (with radial workspace projection for unreachable corners).
- **Observation & safety:** builds `PhysicalObservation` (`projected_gravity`, `base_ang_vel`, `joint_pos`, `joint_vel` via EMA finite-difference), enforces `USD ∩ HW` limits, per-step slew clamping, and automatic `broadcast_stop` + torque-OFF tilt cutoff (`SafetyViolation`).

```bash
# 1. Read-only live USD-space observation stream (IMU + 10-DOF joints & velocities)
uv run argo-setup robot state --once
uv run argo-setup robot state --hz 20 --radians

# 2. Measure achievable real-hardware read/FK loop rate (read-only)
uv run argo-setup robot benchmark --duration 5 --target-hz 50

# 3. Command USD-space poses (dry-run by default; support the robot before --execute)
uv run argo-setup robot command --crouch
uv run argo-setup robot command --crouch --execute --enable-torque --time-ms 800
uv run argo-setup robot command --home --set right_ankle_pitch=-10 --set left_ankle_pitch=-10 --execute

# 4. Actuator System-ID (closed-loop timing, step & multi-frequency sine response -> Isaac Lab JSON report)
uv run argo-setup robot sysid                             # preview safe per-joint test plan (dry run)
uv run argo-setup robot sysid --leg right --execute       # fast 1-leg SysID (support robot with feet clear!)
uv run argo-setup robot sysid --execute                   # full 10-DOF SysID -> configs/calibration/actuator_sysid.json

# 5. Bench SysID check (resting IMU noise & timestamp skew, loaded holding sag/k_p, and Vin droop)
uv run argo-setup robot bench-check                       # read-only resting IMU noise, skew & unloaded Vin
uv run argo-setup robot bench-check --pose crouch --execute --duration 5   # loaded crouch sag & Vin droop
uv run argo-setup robot bench-check --pose home --execute --stiffness-joint right_knee_pitch --load-kg 0.5 --lever-m 0.15

# 6. Standalone 30 Hz ONNX RL policy deployment (install ONNX runtime once: `uv sync --extra hardware --extra rl`)
uv run argo-setup robot run-policy --policy policies/argo_sim2real_30hz.json   # dry run: zero-obs parity check + live IMU tilt check
uv run argo-setup robot run-policy --policy policies/argo_sim2real_30hz.json --execute --vx 0.0   # tethered stand-still
uv run argo-setup robot run-policy --policy policies/argo_sim2real_30hz.json --execute --vx 0.10 --log-jsonl logs/walk_010.jsonl
```

Python usage inside a policy loop:

```python
from argo_humanoid import ArgoRobotInterface, RobotConfig, SafetyConfig

cfg = RobotConfig.load("configs/robot.json")
with ArgoRobotInterface(cfg, safety=SafetyConfig(max_tilt_deg=45.0)) as robot:
    robot.set_torque(True)
    obs = robot.read_observation()           # PhysicalObservation (26-D via obs.to_policy_vector())
    robot.send_joint_targets_rad([0.0] * 10, time_ms=20)
```

---

## Testing Without Hardware

```bash
# Sync dev environment (pytest + ruff, no native SDK build required)
uv sync

# Run the full unit + CLI test suite and linter
uv run pytest
uv run ruff check src tests

# Dry-run any IMU, servo, or robot interface command with the software simulator
uv run argo-setup imu probe --mock
uv run argo-setup imu calibrate --mock --auto-finish --hold-ready-s 0 --yes
uv run argo-setup imu verify --mock --duration 1
uv run argo-setup servo probe --mock
uv run argo-setup servo verify --mock
uv run argo-setup robot state --mock --once
uv run argo-setup robot benchmark --mock --duration 0.2
uv run argo-setup robot command --mock --crouch
uv run argo-setup robot sysid --mock --leg right
```

---

## Next Physical Setup Phases
- **RL Policy Runner:** Load an exported TorchScript/ONNX locomotion policy from `externals/argo_humanoid_rl` on top of `ArgoRobotInterface` (`obs.to_policy_vector()` → `send_joint_targets_rad()`) using the actuator parameters identified by `argo-setup robot sysid`.
