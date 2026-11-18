"""Astra-guided reinforcement-learning experiment infrastructure."""

from .env import MockAngryBirdsEnv, MockLevel, MockTarget
from .hcr import HCRAction, HCRLevel, HillClimbEnv, MockHillClimbEnv, default_hcr_levels
from .android import (
    AgentDeviceTransport,
    DriveButtonCalibration,
    DeviceTransport,
    DryRunTransport,
    FrameDifferenceDetector,
    SlingCalibration,
    execute_drive_action,
    execute_shot,
)
from .parsewave import AstraShotProposal, PiParsewaveClient, StaticAstraClient
from .trajectory import ShotRecord, TrajectoryStore

__all__ = [
    "AstraShotProposal",
    "AgentDeviceTransport",
    "DriveButtonCalibration",
    "DeviceTransport",
    "DryRunTransport",
    "FrameDifferenceDetector",
    "HCRAction",
    "HCRLevel",
    "HillClimbEnv",
    "MockAngryBirdsEnv",
    "MockLevel",
    "MockTarget",
    "MockHillClimbEnv",
    "PiParsewaveClient",
    "ShotRecord",
    "StaticAstraClient",
    "TrajectoryStore",
    "SlingCalibration",
    "default_hcr_levels",
    "execute_drive_action",
    "execute_shot",
]
