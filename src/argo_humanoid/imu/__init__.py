"""IMU driver factory and data types for Argo Humanoid."""

from __future__ import annotations

from ..config import ImuConfig
from .bno085 import Bno085I2cImu
from .mock import MockImu
from .types import (
    AccuracyLevel,
    BusHealth,
    DynamicCalState,
    ImuBackend,
    ImuInfo,
    ImuSnapshot,
    QuaternionReading,
    TareMode,
    VectorReading,
)


def create_imu(config: ImuConfig, *, mock: bool = False, **mock_kwargs) -> ImuBackend:
    """Create a BNO085 I2C backend or software ``MockImu`` according to config/flags."""
    if mock or config.transport == "mock":
        return MockImu(config, **mock_kwargs)
    return Bno085I2cImu(config)


__all__ = [
    "AccuracyLevel",
    "Bno085I2cImu",
    "BusHealth",
    "DynamicCalState",
    "ImuBackend",
    "ImuInfo",
    "ImuSnapshot",
    "MockImu",
    "QuaternionReading",
    "TareMode",
    "VectorReading",
    "create_imu",
]
