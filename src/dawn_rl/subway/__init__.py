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
from .features import (
    SINGLE_STEP_FEATURE_DIM,
    LaneFeatureSummary,
    estimate_player_lane_and_guard,
    extract_lane_grid,
    pack_feature_vector,
)
from .imitation import (
    BCResult,
    HumanSwipeListener,
    SubwayVisionBot,
    record_demonstrations,
    train_behavior_cloning,
)
from .sim_env import SubwaySimConfig, SubwaySimEnv, register_subway_sim_env
from .vision import (
    ScreenReading,
    SubwayScreenDetector,
    SubwayScreenState,
    compute_frame_motion,
    preprocess_observation,
)

__all__ = [
    "ACTION_NAMES",
    "BCResult",
    "FakeSubwayBackend",
    "HumanSwipeListener",
    "LaneFeatureSummary",
    "SINGLE_STEP_FEATURE_DIM",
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
    "SubwaySimConfig",
    "SubwaySimEnv",
    "SubwaySurfersEnv",
    "SubwayTransportConfig",
    "SubwayUIConfig",
    "SubwayVisionBot",
    "compute_frame_motion",
    "discover_emulator_grpc_token",
    "estimate_player_lane_and_guard",
    "extract_lane_grid",
    "make_subway_env",
    "pack_feature_vector",
    "preprocess_observation",
    "record_demonstrations",
    "register_subway_env",
    "register_subway_sim_env",
    "resolve_grpc_authorization",
    "train_behavior_cloning",
]
