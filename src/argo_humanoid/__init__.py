"""Physical robot setup, calibration, and hardware interface for Argo Humanoid."""

from .ankle_kinematics import ARGO_ANKLE_GEOMETRY, DEFAULT_ANKLE_KINEMATICS, AnkleKinematics
from .config import ImuConfig, JointSpec, RobotConfig, ServoBusConfig
from .rl import (
    USD_JOINT_ORDER,
    ArgoRobotInterface,
    CommandSummary,
    LoopBenchmarkResult,
    ObservationTiming,
    PhysicalObservation,
    SafetyConfig,
    SafetyViolation,
)

__all__ = [
    "ARGO_ANKLE_GEOMETRY",
    "DEFAULT_ANKLE_KINEMATICS",
    "USD_JOINT_ORDER",
    "AnkleKinematics",
    "ArgoRobotInterface",
    "CommandSummary",
    "ImuConfig",
    "JointSpec",
    "LoopBenchmarkResult",
    "ObservationTiming",
    "PhysicalObservation",
    "RobotConfig",
    "SafetyConfig",
    "SafetyViolation",
    "ServoBusConfig",
    "__version__",
]

__version__ = "0.1.0"
