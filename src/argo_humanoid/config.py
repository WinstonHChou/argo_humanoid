"""Configuration dataclasses and JSON persistence for the Argo physical robot."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from .math_utils import (
    ARGO_IMU_AXES,
    ARGO_MOUNTING_QUAT_WXYZ,
    QuatWxyz,
    Vec3,
    body_from_sensor_to_frs_orientation,
    quat_normalize,
    sensor_axes_to_body_quat,
)

ImuMode = Literal["6dof", "9dof"]


@dataclass
class ImuConfig:
    """BNO085 IMU configuration defaulting to the validated Jetson Orin Nano I2C setup.

    Hardware defaults:
    - Jetson Orin Nano Dev Kit (P3768-A04) 40-pin header I2C (pins 3 & 5,
      ``/dev/i2c-7``), ``HINTN`` on Pin 29 (``gpiochip0:105``), push-pull
      ``NRST`` on Pin 31 (``gpiochip0:106``).
    - Argo physical mounting on the crotch (``/Robot/torso`` FLU frame:
      ``+X`` forward, ``+Y`` left, ``+Z`` up):
      - Position offset: ``(+0.01682, 0.0, 0.0)`` m (``+16.82 mm`` forward in ``+X``,
        aligned in ``Y`` and ``Z`` with ``/Robot/torso`` origin).
      - Orientation: sensor ``+X`` left, ``+Y`` up, ``+Z`` forward, corresponding to
        ``mounting_quat_wxyz = (0.5, 0.5, 0.5, 0.5)`` and CEVA FRS ``0x2D3E``
        ``frs_orientation_wxyz = (0.5, -0.5, -0.5, 0.5)``.
    """

    transport: Literal["i2c", "mock"] = "i2c"
    device_path: str = "/dev/i2c-7"
    address: int = 0x4A
    gpio_chip_path: str = "/dev/gpiochip0"
    hintn_line_offset: int = 105
    nrst_line_offset: int = 106  # Set < 0 if RST is disconnected (external manual reset)
    reset_open_drain: bool = False  # Must be False (push-pull) on Jetson TXB0108 header
    advert_timeout_ms: int = 5000
    mode: ImuMode = "6dof"
    calibration_hz: float = 20.0
    stream_hz: float = 50.0
    service_timeout_ms: int = 5
    mounting_position_m: Vec3 = (0.01682, 0.0, 0.0)
    sensor_axes_in_body: tuple[str, str, str] | None = ARGO_IMU_AXES
    mounting_quat_wxyz: QuatWxyz = ARGO_MOUNTING_QUAT_WXYZ

    def __post_init__(self) -> None:
        if self.transport not in ("i2c", "mock"):
            raise ValueError(f"Unsupported IMU transport: {self.transport!r}")
        if self.mode not in ("6dof", "9dof"):
            raise ValueError(f"IMU mode must be '6dof' or '9dof', got {self.mode!r}")
        if not (0x08 <= self.address <= 0x77):
            raise ValueError(f"I2C address out of 7-bit range: 0x{self.address:02x}")
        if self.calibration_hz <= 0 or self.calibration_hz > 200:
            raise ValueError(f"calibration_hz must be in (0, 200], got {self.calibration_hz}")
        if self.stream_hz <= 0 or self.stream_hz > 200:
            raise ValueError(f"stream_hz must be in (0, 200], got {self.stream_hz}")
        if len(self.mounting_position_m) != 3:
            raise ValueError("mounting_position_m must have 3 elements (x, y, z) in meters")
        self.mounting_position_m = (
            float(self.mounting_position_m[0]),
            float(self.mounting_position_m[1]),
            float(self.mounting_position_m[2]),
        )
        if self.sensor_axes_in_body is not None:
            if len(self.sensor_axes_in_body) != 3:
                raise ValueError("sensor_axes_in_body must have 3 direction labels (x, y, z)")
            self.sensor_axes_in_body = (
                str(self.sensor_axes_in_body[0]),
                str(self.sensor_axes_in_body[1]),
                str(self.sensor_axes_in_body[2]),
            )
            # Validate axis labels form a right-handed frame.
            sensor_axes_to_body_quat(*self.sensor_axes_in_body)
        if len(self.mounting_quat_wxyz) != 4:
            raise ValueError("mounting_quat_wxyz must have 4 elements (w, x, y, z)")
        self.mounting_quat_wxyz = quat_normalize(
            (
                float(self.mounting_quat_wxyz[0]),
                float(self.mounting_quat_wxyz[1]),
                float(self.mounting_quat_wxyz[2]),
                float(self.mounting_quat_wxyz[3]),
            )
        )

    @property
    def frs_orientation_wxyz(self) -> QuatWxyz:
        """CEVA SH-2 FRS ``0x2D3E`` quaternion ``(w, x, y, z)`` matching ``mounting_quat_wxyz``."""
        return body_from_sensor_to_frs_orientation(self.mounting_quat_wxyz)

    @property
    def hardware_reset_on_open(self) -> bool:
        """Whether Bno085.open() should toggle NRST automatically."""
        return self.nrst_line_offset >= 0

    @property
    def calibration_interval_us(self) -> int:
        """SH-2 report interval in microseconds for calibration."""
        return max(5_000, int(round(1_000_000.0 / self.calibration_hz)))

    @property
    def stream_interval_us(self) -> int:
        """SH-2 report interval in microseconds for runtime streaming."""
        return max(5_000, int(round(1_000_000.0 / self.stream_hz)))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ImuConfig:
        raw = dict(data)
        if "mounting_position_m" in raw:
            raw["mounting_position_m"] = tuple(raw["mounting_position_m"])
        if raw.get("sensor_axes_in_body") is not None:
            raw["sensor_axes_in_body"] = tuple(raw["sensor_axes_in_body"])
        if "mounting_quat_wxyz" in raw:
            raw["mounting_quat_wxyz"] = tuple(raw["mounting_quat_wxyz"])
        elif raw.get("sensor_axes_in_body") is not None:
            raw["mounting_quat_wxyz"] = sensor_axes_to_body_quat(*raw["sensor_axes_in_body"])
        if isinstance(raw.get("address"), str):
            raw["address"] = int(raw["address"], 0)
        return cls(**raw)


@dataclass
class JointSpec:
    """Mapping between a physical Hiwonder bus servo and a USD/RL joint."""

    name: str
    urdf_joint: str
    servo_id: int
    home_deg: float = 120.0
    crouch_deg: float = 120.0
    sign: int = 1
    offset_deg: float = 0.0
    min_deg: float = 0.0
    max_deg: float = 240.0

    def __post_init__(self) -> None:
        if not (0 <= self.servo_id <= 253):
            raise ValueError(f"Invalid Hiwonder servo_id {self.servo_id} for {self.name}")
        if self.sign not in (-1, 1):
            raise ValueError(f"Joint sign must be -1 or +1, got {self.sign}")
        if not (0.0 <= self.min_deg <= self.max_deg <= 240.0):
            raise ValueError(
                f"Invalid angle limits [{self.min_deg}, {self.max_deg}] for {self.name}"
            )


def default_argo_joints() -> list[JointSpec]:
    """Return the 10-DOF Argo biped joint table matching robot.usda and baby-steps scripts.

    Uses Argo's anatomical FLU naming (matching ``assets/usd/robot.usda``):
    - IDs ``11–15``: anatomical **right** leg (``-Y`` side in FLU)
    - IDs ``21–25``: anatomical **left** leg (``+Y`` side in FLU)

    Every servo's straight-standing home position sits at ``120.0 deg``.
    Confirmed motor direction signs (from ``test_baby_steps_ai.py --signs 1 1 1 1 1 -1``
    for IDs ``13, 14, 15, 23, 24, 25``): all joints ``+1`` except ``left_hip_pitch``
    (ID ``25``) which is mirrored at ``-1``.
    """
    return [
        JointSpec("right_ankle_low", "right_ankle_pitch", 11, 120.0, 130.0, sign=1, min_deg=72.5, max_deg=157.9),
        JointSpec("right_ankle_high", "right_ankle_roll", 12, 120.0, 100.0, sign=1, min_deg=86.9, max_deg=167.5),
        JointSpec("right_knee_pitch", "right_knee_pitch", 13, 120.0, 90.0, sign=1, min_deg=49.9, max_deg=143.5),
        JointSpec("right_hip_roll", "right_hip_roll", 14, 120.0, 120.0, sign=1, min_deg=75.6, max_deg=130.6),
        JointSpec("right_hip_pitch", "right_hip_pitch", 15, 120.0, 180.0, sign=1, min_deg=84.5, max_deg=222.2),
        JointSpec("left_ankle_low", "left_ankle_pitch", 21, 120.0, 130.0, sign=1, min_deg=75.6, max_deg=157.0),
        JointSpec("left_ankle_high", "left_ankle_roll", 22, 120.0, 100.0, sign=1, min_deg=86.9, max_deg=167.5),
        JointSpec("left_knee_pitch", "left_knee_pitch", 23, 120.0, 90.0, sign=1, min_deg=46.6, max_deg=139.7),
        JointSpec("left_hip_roll", "left_hip_roll", 24, 120.0, 120.0, sign=1, min_deg=106.3, max_deg=166.8),
        JointSpec("left_hip_pitch", "left_hip_pitch", 25, 120.0, 60.0, sign=-1, min_deg=27.4, max_deg=160.3),
    ]


@dataclass
class ServoBusConfig:
    """Hiwonder Classic Serial Bus configuration (LX-16A / LX-224 / HTD-35H / etc.)."""

    device: str = "/dev/ttyACM0"
    baudrate: int = 115200
    read_timeout_ms: int = 10
    write_timeout_ms: int = 100
    max_retries: int = 0
    low_latency: bool = True
    joints: list[JointSpec] = field(default_factory=default_argo_joints)

    def __post_init__(self) -> None:
        if self.read_timeout_ms <= 0:
            raise ValueError(f"read_timeout_ms must be > 0, got {self.read_timeout_ms}")
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {self.max_retries}")

    @property
    def servo_ids(self) -> list[int]:
        return [j.servo_id for j in self.joints]

    @property
    def home_angles_deg(self) -> list[float]:
        return [j.home_deg for j in self.joints]

    @property
    def crouch_angles_deg(self) -> list[float]:
        return [j.crouch_deg for j in self.joints]

    def joint_by_id(self, servo_id: int) -> JointSpec:
        for j in self.joints:
            if j.servo_id == servo_id:
                return j
        raise KeyError(f"Unknown Argo servo_id: {servo_id}")

    def joint_by_name(self, name: str) -> JointSpec:
        for j in self.joints:
            if j.name == name:
                return j
        raise KeyError(f"Unknown Argo joint name: {name!r}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ServoBusConfig:
        raw = dict(data)
        joints_raw = raw.pop("joints", None)
        joints = (
            [JointSpec(**j) for j in joints_raw]
            if joints_raw is not None
            else default_argo_joints()
        )
        return cls(**raw, joints=joints)


@dataclass
class RobotConfig:
    """Top-level physical configuration for the Argo humanoid."""

    name: str = "argo_humanoid"
    usd_asset: str = "assets/usd/robot.usda"
    rl_task: str = "ArgoHumanoidRl-Locomotion-Argo"
    imu: ImuConfig = field(default_factory=ImuConfig)
    servos: ServoBusConfig = field(default_factory=ServoBusConfig)
    calibration_dir: str = "configs/calibration"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["imu"]["mounting_position_m"] = list(self.imu.mounting_position_m)
        data["imu"]["mounting_quat_wxyz"] = list(self.imu.mounting_quat_wxyz)
        if self.imu.sensor_axes_in_body is not None:
            data["imu"]["sensor_axes_in_body"] = list(self.imu.sensor_axes_in_body)
        return data

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> RobotConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            name=raw.get("name", "argo_humanoid"),
            usd_asset=raw.get("usd_asset", "assets/usd/robot.usda"),
            rl_task=raw.get("rl_task", "ArgoHumanoidRl-Locomotion-Argo"),
            imu=ImuConfig.from_dict(raw["imu"]) if "imu" in raw else ImuConfig(),
            servos=(
                ServoBusConfig.from_dict(raw["servos"])
                if "servos" in raw
                else ServoBusConfig()
            ),
            calibration_dir=raw.get("calibration_dir", "configs/calibration"),
        )


def default_config_path() -> Path:
    """Locate ``configs/robot.json`` relative to the repo root or CWD."""
    cwd_candidate = Path.cwd() / "configs" / "robot.json"
    if cwd_candidate.exists():
        return cwd_candidate
    repo_candidate = Path(__file__).resolve().parents[2] / "configs" / "robot.json"
    return repo_candidate


def load_robot_config(path: str | Path | None = None) -> RobotConfig:
    """Load ``RobotConfig`` from ``path``, or fall back to repo defaults."""
    target = Path(path) if path is not None else default_config_path()
    if target.exists():
        return RobotConfig.load(target)
    return RobotConfig()
