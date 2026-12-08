"""Physical robot setup, calibration, and hardware interface for Argo Humanoid."""

from .config import ImuConfig, JointSpec, RobotConfig, ServoBusConfig

__all__ = [
    "ImuConfig",
    "JointSpec",
    "RobotConfig",
    "ServoBusConfig",
    "__version__",
]

__version__ = "0.1.0"
