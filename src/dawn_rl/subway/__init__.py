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
from .learner import (
    SubwayPPOConfig,
    SubwayPPOLearner,
    SubwayRolloutBatch,
    flip_telemetry_horizontal,
    train_dawn_bc,
)
from .overlay import SubwayOverlayClient, compute_pathway_confidences
from .policy import (
    SubwayImpalaActorCritic,
    SubwayPolicyConfig,
    lane_action_mask,
    load_subway_checkpoint,
    save_subway_checkpoint,
)
from .runner import SubwayLiveRuntime
from .sim_env import SubwaySimConfig, SubwaySimEnv, register_subway_sim_env
from .stream import StreamFrame, SubwayStreamClient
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
    "StreamFrame",
    "SubwayAction",
    "SubwayBackend",
    "SubwayBackendError",
    "SubwayControlConfig",
    "SubwayDetectionConfig",
    "SubwayEnvConfig",
    "SubwayEnvError",
    "SubwayGrpcBackend",
    "SubwayImpalaActorCritic",
    "SubwayLiveRuntime",
    "SubwayObservationConfig",
    "SubwayOverlayClient",
    "SubwayPPOConfig",
    "SubwayPPOLearner",
    "SubwayPolicyConfig",
    "SubwayRewardConfig",
    "SubwayRolloutBatch",
    "SubwayScreenDetector",
    "SubwayScreenState",
    "SubwaySimConfig",
    "SubwaySimEnv",
    "SubwayStreamClient",
    "SubwaySurfersEnv",
    "SubwayTransportConfig",
    "SubwayUIConfig",
    "SubwayVisionBot",
    "compute_frame_motion",
    "compute_pathway_confidences",
    "discover_emulator_grpc_token",
    "estimate_player_lane_and_guard",
    "extract_lane_grid",
    "flip_telemetry_horizontal",
    "lane_action_mask",
    "load_subway_checkpoint",
    "make_subway_env",
    "pack_feature_vector",
    "preprocess_observation",
    "record_demonstrations",
    "register_subway_env",
    "register_subway_sim_env",
    "resolve_grpc_authorization",
    "save_subway_checkpoint",
    "train_behavior_cloning",
    "train_dawn_bc",
]
