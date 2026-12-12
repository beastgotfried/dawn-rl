"""Configuration dataclasses for the Subway Surfers Gymnasium environment."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SubwayTransportConfig:
    endpoint: str = "127.0.0.1:8554"
    authorization_file: str | None = "artifacts/subway/eval_auth.txt"
    auto_discover_token: bool = True
    capture_width: int = 540
    capture_height: int = 1200
    display_width: int = 1080
    display_height: int = 2400
    display: int = 0
    rpc_timeout_seconds: float = 3.0

    def __post_init__(self) -> None:
        if self.capture_width <= 0 or self.capture_height <= 0:
            raise ValueError("capture dimensions must be positive")
        if self.display_width <= 0 or self.display_height <= 0:
            raise ValueError("display dimensions must be positive")
        if self.rpc_timeout_seconds <= 0.0:
            raise ValueError("rpc_timeout_seconds must be positive")


@dataclass(frozen=True)
class SubwayObservationConfig:
    obs_mode: str = "pixels"  # "pixels" (CHW uint8 CNN) or "features" (3-lane sim-to-real float32 MLP)
    obs_width: int = 84
    obs_height: int = 120
    frame_stack: int = 4
    grayscale: bool = False
    crop_top_fraction: float = 0.05
    crop_bottom_fraction: float = 0.02
    mask_overlay_band: tuple[float, float] | None = (0.818, 0.922)

    def __post_init__(self) -> None:
        if self.obs_mode not in ("pixels", "features"):
            raise ValueError("obs_mode must be 'pixels' or 'features'")
        if self.obs_width < 16 or self.obs_height < 16:
            raise ValueError("obs dimensions must be >= 16")
        if self.frame_stack < 1:
            raise ValueError("frame_stack must be >= 1")
        if not (0.0 <= self.crop_top_fraction < 0.5):
            raise ValueError("crop_top_fraction must be in [0.0, 0.5)")
        if not (0.0 <= self.crop_bottom_fraction < 0.5):
            raise ValueError("crop_bottom_fraction must be in [0.0, 0.5)")
        if self.crop_top_fraction + self.crop_bottom_fraction >= 0.8:
            raise ValueError("combined vertical crop must leave >= 20% height")

    @property
    def channels_per_frame(self) -> int:
        return 1 if self.grayscale else 3

    @property
    def observation_shape(self) -> tuple[int, ...]:
        if self.obs_mode == "features":
            from .features import SINGLE_STEP_FEATURE_DIM
            return (self.frame_stack * SINGLE_STEP_FEATURE_DIM,)
        return (self.channels_per_frame * self.frame_stack, self.obs_height, self.obs_width)


@dataclass(frozen=True)
class SubwayControlConfig:
    step_interval_seconds: float = 0.14
    post_action_delay_seconds: float = 0.06
    swipe_duration_seconds: float = 0.065
    swipe_steps: int = 8
    enable_hoverboard: bool = False
    max_step_gap_seconds: float = 2.0
    reset_timeout_seconds: float = 25.0
    intro_settle_seconds: float = 1.05
    max_episode_seconds: float = 300.0
    freeze_frame_limit: int = 18
    freeze_mean_abs_diff_threshold: float = 1.2

    def __post_init__(self) -> None:
        if self.step_interval_seconds < 0.0:
            raise ValueError("step_interval_seconds must be >= 0")
        if self.post_action_delay_seconds < 0.0:
            raise ValueError("post_action_delay_seconds must be >= 0")
        if self.swipe_duration_seconds <= 0.0:
            raise ValueError("swipe_duration_seconds must be > 0")
        if self.swipe_steps < 2:
            raise ValueError("swipe_steps must be >= 2")
        if self.max_step_gap_seconds <= 0.0:
            raise ValueError("max_step_gap_seconds must be > 0")
        if self.reset_timeout_seconds <= 0.0:
            raise ValueError("reset_timeout_seconds must be > 0")
        if self.max_episode_seconds <= 0.0:
            raise ValueError("max_episode_seconds must be > 0")
        if self.freeze_frame_limit < 2:
            raise ValueError("freeze_frame_limit must be >= 2")


@dataclass(frozen=True)
class SubwayRewardConfig:
    alive_reward_base: float = 0.10
    alive_reward_growth_per_step: float = 0.0001
    alive_reward_cap: float = 0.20
    crash_penalty: float = -10.0
    action_cost: float = -0.02
    flapping_penalty: float = -0.05
    flapping_window_steps: int = 3
    coin_reward: float = 0.0
    coin_reward_max_per_step: float = 0.10
    stumble_penalty: float = 0.0
    # Auxiliary roof-shaping rewards; zero keeps the plain survival objective.
    roof_step_reward: float = 0.0
    ramp_entry_reward: float = 0.0

    def __post_init__(self) -> None:
        if self.alive_reward_base < 0.0:
            raise ValueError("alive_reward_base must be >= 0")
        if self.alive_reward_cap < self.alive_reward_base:
            raise ValueError("alive_reward_cap must be >= alive_reward_base")
        if self.flapping_window_steps < 2:
            raise ValueError("flapping_window_steps must be >= 2")
        if self.coin_reward < 0.0:
            raise ValueError("coin_reward must be >= 0")
        if self.coin_reward_max_per_step < 0.0:
            raise ValueError("coin_reward_max_per_step must be >= 0")
        if self.stumble_penalty > 0.0:
            raise ValueError("stumble_penalty must be <= 0")
        if self.roof_step_reward < 0.0 or self.ramp_entry_reward < 0.0:
            raise ValueError("roof rewards must be >= 0")


@dataclass(frozen=True)
class SubwayUIConfig:
    pause_button_tap: tuple[int, int] = (92, 216)
    play_button_tap: tuple[int, int] = (855, 2285)
    title_play_tap: tuple[int, int] = (320, 1980)
    modal_close_tap: tuple[int, int] = (992, 572)
    high_score_continue_tap: tuple[int, int] = (540, 2200)
    revive_skip_tap: tuple[int, int] = (540, 260)
    resume_button_tap: tuple[int, int] = (815, 2285)
    swipe_left: tuple[int, int, int, int] = (860, 1200, 420, 1200)
    swipe_right: tuple[int, int, int, int] = (420, 1200, 860, 1200)
    swipe_up: tuple[int, int, int, int] = (540, 1550, 540, 850)
    swipe_down: tuple[int, int, int, int] = (540, 800, 540, 1750)
    hoverboard_tap: tuple[int, int] = (540, 1200)


@dataclass(frozen=True)
class SubwayDetectionConfig:
    # ROIs in capture coordinates (540x1200): (x0, y0, x1, y1)
    pause_roi: tuple[int, int, int, int] = (18, 80, 74, 136)
    # Rows (540-wide pixels) by which the top HUD sits above the first device layout, which
    # had a camera cutout. 0 on that device; 64 on a screen with no cutout.
    hud_top_shift: int = 0
    play_green_roi: tuple[int, int, int, int] = (350, 1112, 505, 1172)
    revive_card_roi: tuple[int, int, int, int] = (45, 510, 495, 740)
    high_score_roi: tuple[int, int, int, int] = (20, 100, 520, 400)
    pause_blue_min: float = 0.35
    pause_white_min: float = 0.10
    play_green_min: float = 0.35
    revive_white_min: float = 0.45
    high_score_orange_min: float = 0.55


@dataclass(frozen=True)
class SubwayEnvConfig:
    schema_version: int = 1
    transport: SubwayTransportConfig = field(default_factory=SubwayTransportConfig)
    observation: SubwayObservationConfig = field(default_factory=SubwayObservationConfig)
    control: SubwayControlConfig = field(default_factory=SubwayControlConfig)
    reward: SubwayRewardConfig = field(default_factory=SubwayRewardConfig)
    ui: SubwayUIConfig = field(default_factory=SubwayUIConfig)
    detection: SubwayDetectionConfig = field(default_factory=SubwayDetectionConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SubwayEnvConfig:
        ui_raw = dict(raw.get("ui") or {})
        ui_kwargs = {k: tuple(int(v) for v in val) for k, val in ui_raw.items()}
        det_raw = dict(raw.get("detection") or {})
        det_kwargs: dict[str, Any] = {}
        for k, val in det_raw.items():
            if k.endswith("_roi"):
                det_kwargs[k] = tuple(int(v) for v in val)
            elif k == "hud_top_shift":
                det_kwargs[k] = int(val)
            else:
                det_kwargs[k] = float(val)
        obs_raw = dict(raw.get("observation") or {})
        if obs_raw.get("mask_overlay_band") is not None:
            obs_raw["mask_overlay_band"] = tuple(float(v) for v in obs_raw["mask_overlay_band"])
        return cls(
            schema_version=int(raw.get("schema_version", 1)),
            transport=SubwayTransportConfig(**(raw.get("transport") or {})),
            observation=SubwayObservationConfig(**obs_raw),
            control=SubwayControlConfig(**(raw.get("control") or {})),
            reward=SubwayRewardConfig(**(raw.get("reward") or {})),
            ui=SubwayUIConfig(**ui_kwargs),
            detection=SubwayDetectionConfig(**det_kwargs),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> SubwayEnvConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
