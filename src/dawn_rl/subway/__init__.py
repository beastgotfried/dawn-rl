"""Subway Surfers Gymnasium RL environment and Android emulator gRPC tooling."""
from __future__ import annotations

from .backend import (
    FakeSubwayBackend,
    SubwayBackend,
    SubwayBackendError,
    SubwayGrpcBackend,
    discover_emulator_grpc_token,
    resolve_grpc_authorization,
)
from .config import (
    SubwayControlConfig,
    SubwayDetectionConfig,
    SubwayEnvConfig,
    SubwayObservationConfig,
    SubwayRewardConfig,
    SubwayTransportConfig,
    SubwayUIConfig,
)
from .env import (
    ACTION_NAMES,
    SubwayAction,
    SubwayEnvError,
    SubwaySurfersEnv,
    make_subway_env,
    register_subway_env,
)
from .vision import (
    ScreenReading,
    SubwayScreenDetector,
    SubwayScreenState,
    compute_frame_motion,
    preprocess_observation,
)

__all__ = [
    "ACTION_NAMES",
    "FakeSubwayBackend",
    "ScreenReading",
    "SubwayAction",
    "SubwayBackend",
    "SubwayBackendError",
    "SubwayControlConfig",
    "SubwayDetectionConfig",
    "SubwayEnvConfig",
    "SubwayEnvError",
    "SubwayGrpcBackend",
    "SubwayObservationConfig",
    "SubwayRewardConfig",
    "SubwayScreenDetector",
    "SubwayScreenState",
    "SubwaySurfersEnv",
    "SubwayTransportConfig",
    "SubwayUIConfig",
    "compute_frame_motion",
    "discover_emulator_grpc_token",
    "make_subway_env",
    "preprocess_observation",
    "register_subway_env",
    "resolve_grpc_authorization",
]
