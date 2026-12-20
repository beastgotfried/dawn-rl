"""Bounded on-policy collection and PPO supervision for a live racing env.

This module never manufactures images/rewards or opens a device connection.
``RaceEnvironment`` must implement the continuous-frame/held-control loop and
fail on rejected, expired, stale or ambiguous transitions. A successful
``halt`` means controls are released AND gameplay is paused/terminal; it is
not merely a request to stop. No optimizer or telemetry work happens before
that acknowledgement. Test environments exercise this contract but do not
establish real-game readiness.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, Protocol

import numpy as np
import torch

from .fast_inference import get_or_sync_onnx_runner
from .hcr import HCRAction
from .hill_memory import HillHistory, MEMORY_NAMES
from .fuel_vision import FULL_TOPUP_MINIMUM_FRACTION, FULL_TOPUP_MINIMUM_INCREASE
from .live_env import LiveEnvironmentError, LiveRaceEnv, LiveTimingError, TerminalBeforeDispatch
from .ppo import PPOTrainer, RolloutBatch
from .telemetry import DrivingTelemetryTracker, SUPPORTED_TELEMETRY_DIMS, TELEMETRY_V10_DIM
from .race_vision import RewardUnavailable
from .thread_runtime import collection_thread_qos
from .training_boundary import consume_reward_boundary
from .visual_reward import DRIVING_FIELDS, DRIVING_NUMERIC_FIELDS, DRIVING_BOOL_FIELDS, verified_support


class RaceEnvironment(Protocol):
    def reset(self) -> tuple[dict[str, np.ndarray], dict]: ...
    def step(self, action: HCRAction) -> tuple[dict[str, np.ndarray], float, bool, bool, dict]: ...
    def halt(self) -> None: ...
    def close(self) -> None: ...


class CollectionError(RuntimeError):
    """A pending rollout is unusable and must never reach the optimizer."""


class CollectionCancelled(CollectionError):
    """Cancellation before completion discards the pending rollout."""


_COLLECTION_PHASES = frozenset({"pre_reset", "reset", "observation", "inference",
                               "action", "outcome", "bootstrap", "final_checks", "post_halt", "prepare_optimization"})
_COLLECTION_ERROR_TYPES = frozenset({"CollectionCancelled", "CollectionError", "LiveTimingError",
                                    "LiveEnvironmentError", "RewardUnavailable", "KeyboardInterrupt",
                                    "SystemExit", "ExternalError"})
_COLLECTION_REASON_MESSAGES = {
    "observation is stale before inference": "stale_before_inference",
    "continuous frame stream timed out": "frame_stream_timeout",
    "screen/history changed while choosing the action": "decision_history_changed",
    "invalid screen or discontinuous history during an action": "outcome_history_invalid",
    "invalid screen or source gap during an action": "outcome_source_invalid",
    "sampled action lacks a matching accepted control receipt": "action_receipt_mismatch",
    "action outcome crossed a stream boundary": "stream_epoch_changed",
    "policy changed during the on-policy rollout": "policy_changed",
    "travelled distance is unreadable beyond the configured grace period": "distance_unreadable",
    "travelled-distance jump exceeds the configured physical bound": "distance_jump",
}
_COLLECTION_ERROR_REASONS = frozenset(_COLLECTION_REASON_MESSAGES.values()) | frozenset({
    "cancelled", "collection_contract", "timing_guard", "environment_guard", "reward_guard",
    "interrupted", "external_error",
})


def _collection_error_summary(error: BaseException | None) -> dict | None:
    """Describe a prior failure without copying arbitrary exception text or type names."""
    if error is None:
        return None
    for kind, reason in ((CollectionCancelled, "cancelled"), (CollectionError, "collection_contract"),
                         (LiveTimingError, "timing_guard"), (LiveEnvironmentError, "environment_guard"),
                         (RewardUnavailable, "reward_guard"), (KeyboardInterrupt, "interrupted"),
                         (SystemExit, "interrupted")):
        if isinstance(error, kind):
            # Only exact project exception types may contribute a known message
            # code. Never stringify unknown exceptions, including subclasses.
            if type(error) is kind and len(error.args) == 1 and type(error.args[0]) is str:
                reason = _COLLECTION_REASON_MESSAGES.get(error.args[0], reason)
            return {"error_type": kind.__name__, "reason": reason}
    return {"error_type": "ExternalError", "reason": "external_error"}


def sanitize_collection_failure(value: object) -> dict | None:
    """Allowlist the collector context retained when its final halt also fails."""
    if not isinstance(value, dict):
        return None
    raw = value.get("prior_error")
    prior = None
    if isinstance(raw, dict):
        kind, reason = raw.get("error_type"), raw.get("reason")
        prior = {
            "error_type": kind if isinstance(kind, str) and kind in _COLLECTION_ERROR_TYPES else "ExternalError",
            "reason": reason if isinstance(reason, str) and reason in _COLLECTION_ERROR_REASONS else "external_error",
        }
    phase = value.get("phase")
    reason = value.get("termination_reason")
    steps = value.get("completed_partial_steps")
    return {
        "prior_error": prior,
        "phase": phase if isinstance(phase, str) and phase in _COLLECTION_PHASES else "unknown",
        "completed_partial_steps": steps if type(steps) is int and 0 <= steps <= 16384 else None,
        "termination_reason": reason if isinstance(reason, str) and reason in (
            "terminal", "time_limit", "rollout_limit", "environment_truncation") else None,
        "halt_confirmed": value.get("halt_confirmed") is True,
    }


def _integer(value: object, name: str, maximum: int, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return int(value)


def _finite(value: object, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    return float(value)


@dataclass(frozen=True)
class CollectorConfig:
    max_steps: int = 512
    max_episode_seconds: float = 120.0

    def __post_init__(self):
        # At default resolution each transition uses about 150 KB of uint8
        # storage. Bound this before constructing an accidentally huge rollout.
        object.__setattr__(self, "max_steps", _integer(self.max_steps, "max_steps", 16384))
        object.__setattr__(self, "max_episode_seconds", _finite(
            self.max_episode_seconds, "max_episode_seconds", positive=True))


@dataclass(frozen=True)
class BatchCollectionConfig:
    """Explicit bounds for multiple stopped episode segments under one policy.

    The storage limit covers the final raw uint8 observations, not peak memory:
    concatenation, validation copies and training tensors require extra space.
    A target-sized last segment may end in a real bootstrap-preserving
    truncation. An episode cap returns a smaller, explicitly marked batch;
    cancellation, deadline or any mechanical failure discards the whole batch.
    """

    target_steps: int = 2048
    max_episodes: int = 16
    max_seconds: float = 600.0
    max_observation_bytes: int = 512 * 1024 * 1024
    finish_active_episode_max_steps: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "target_steps", _integer(self.target_steps, "target_steps", 16384))
        object.__setattr__(self, "max_episodes", _integer(self.max_episodes, "max_episodes", 256))
        object.__setattr__(self, "max_seconds", _finite(self.max_seconds, "max_seconds", positive=True))
        object.__setattr__(self, "max_observation_bytes", _integer(
            self.max_observation_bytes, "max_observation_bytes", 4 * 1024**3))
        if self.finish_active_episode_max_steps is not None:
            ceiling = _integer(self.finish_active_episode_max_steps, "finish_active_episode_max_steps", 16384)
            if ceiling < self.target_steps:
                raise ValueError("finish_active_episode_max_steps must be >= target_steps")
            object.__setattr__(self, "finish_active_episode_max_steps", ceiling)


@dataclass(frozen=True)
class TrainingLimits:
    max_updates: int = 10
    max_transitions: int = 5120
    max_seconds: float = 600.0
    max_collection_retries: int = 0

    def __post_init__(self):
        object.__setattr__(self, "max_updates", _integer(self.max_updates, "max_updates", 1_000_000))
        object.__setattr__(self, "max_transitions", _integer(self.max_transitions, "max_transitions", 100_000_000))
        object.__setattr__(self, "max_seconds", _finite(self.max_seconds, "max_seconds", positive=True))
        object.__setattr__(self, "max_collection_retries", _integer(
            self.max_collection_retries, "max_collection_retries", 100, minimum=0))


@dataclass(frozen=True)
class FrozenEvaluation:
    """Diagnostics only. Deterministic action frequencies are not PPO samples."""

    metrics: dict[str, Any]
    transitions: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class CollectedRollout:
    batch: RolloutBatch
    metrics: dict[str, Any]
    transitions: tuple[dict[str, Any], ...] = ()
    completed_histories: tuple[HillHistory, ...] = ()


def _images(observation: object, trainer: PPOTrainer, *, telemetry: np.ndarray | None = None) -> dict[str, torch.Tensor]:
    shapes = trainer.model.config.observation_shapes
    has_telemetry = "telemetry" in shapes
    visual_keys = {"screen", "fuel", "rpm"}
    if not isinstance(observation, dict):
        raise CollectionError("environment observation must contain exactly screen, fuel and rpm")
    if has_telemetry:
        if set(observation) == visual_keys:
            if telemetry is None:
                raise CollectionError("telemetry-enabled policy requires causal telemetry vector")
        elif set(observation) != set(shapes):
            raise CollectionError("environment observation must contain screen, fuel, rpm (and optional telemetry)")
    elif set(observation) != visual_keys:
        raise CollectionError("environment observation must contain exactly screen, fuel and rpm")
    result = {}
    for name in ("screen", "fuel", "rpm"):
        shape = shapes[name]
        value = observation[name]
        if not isinstance(value, np.ndarray) or value.dtype != np.uint8 or value.shape != shape:
            raise CollectionError(f"environment {name} must be RGB-history uint8 with model shape {shape}")
        result[name] = torch.from_numpy(np.array(value, copy=True, order="C"))
    if has_telemetry:
        t_shape = shapes["telemetry"]
        if telemetry is not None and 'telemetry' in observation:
            raise CollectionError('environment cannot replace collector-owned telemetry')
        t_value = observation["telemetry"] if "telemetry" in observation else telemetry
        if (not isinstance(t_value, np.ndarray) or t_value.dtype != np.float32
                or t_value.shape != t_shape or not bool(np.isfinite(t_value).all())):
            raise CollectionError(f"telemetry must be finite float32 with model shape {t_shape}")
        result["telemetry"] = torch.from_numpy(np.array(t_value, copy=True, order="C"))
    return result


def _policy_stamp(trainer: PPOTrainer) -> tuple:
    # Tensor versions detect ordinary in-place optimizer/model mutation during
    # collection, in addition to the explicit learner-version contract.
    return (trainer.policy_version, trainer.optimizer_steps,
            tuple((id(value), value._version) for value in trainer.model.parameters()),
            tuple((id(value), value._version) for value in trainer.model.buffers()))


def _forward(trainer: PPOTrainer, images: dict[str, torch.Tensor]):
    """Pure same-frame computation: no categorical RNG or reward access."""
    runner = get_or_sync_onnx_runner(trainer, _policy_stamp(trainer))
    if runner is not None:
        return runner.forward(images)
    with torch.inference_mode():
        return trainer.model({name: tensor.unsqueeze(0).to(trainer.device) for name, tensor in images.items()})


class _ActionBalance:
    """One frozen episode's cumulative model probabilities and action counts."""

    def __init__(self):
        self.mass = torch.zeros(len(HCRAction), dtype=torch.float64, device='cpu')
        self.counts = torch.zeros_like(self.mass)

    def choose(self, logits: torch.Tensor) -> torch.Tensor:
        if (logits.shape != (1, len(HCRAction)) or not logits.is_floating_point()
                or not torch.isfinite(logits).all()):
            raise CollectionError('invalid frozen action logits')
        self.mass.add_(logits[0].to(device='cpu', dtype=torch.float64).softmax(0))
        action = (self.mass - self.counts).argmax().reshape(1)
        self.counts[action] += 1.
        return action


def _sample(trainer: PPOTrainer, images: dict[str, torch.Tensor], *, prepared_output=None,
            deterministic: bool = False, balance: _ActionBalance | None = None):
    with torch.inference_mode():
        if balance is not None:
            logits, values = _forward(trainer, images) if prepared_output is None else prepared_output
            action, log_prob, entropy, value = trainer.model.get_action_and_value_from_output(
                logits, values, action=balance.choose(logits))
        elif prepared_output is None:
            runner = get_or_sync_onnx_runner(trainer, _policy_stamp(trainer))
            if runner is not None:
                logits, values = runner.forward(images)
                action, log_prob, entropy, value = trainer.model.get_action_and_value_from_output(
                    logits, values, deterministic=deterministic)
            else:
                action, log_prob, entropy, value = trainer.model.get_action_and_value(
                    {name: tensor.unsqueeze(0).to(trainer.device) for name, tensor in images.items()},
                    deterministic=deterministic,
                )
        else:
            action, log_prob, entropy, value = trainer.model.get_action_and_value_from_output(
                *prepared_output, deterministic=deterministic)
        if action.shape != (1,) or action.dtype not in (torch.int32, torch.int64):
            raise CollectionError("policy returned invalid action")
        for name, tensor in (("log probability", log_prob), ("entropy", entropy), ("value", value)):
            if tensor.shape != (1,):
                raise CollectionError(f"policy returned invalid {name}")
        # One single host transfer replaces seven separate MPS->CPU pipeline
        # stalls per tick when running on an accelerator.
        packed = torch.cat((
            log_prob.reshape(1).to(dtype=torch.float32),
            entropy.reshape(1).to(dtype=torch.float32),
            value.reshape(1).to(dtype=torch.float32),
            action.reshape(1).to(dtype=torch.float32),
        )).cpu().tolist()
        lp_val, ent_val, val_val = float(packed[0]), float(packed[1]), float(packed[2])
        act_int = int(action.cpu().item()) if action.device.type == "cpu" else int(round(packed[3]))
        for name, scalar in (("log probability", lp_val), ("entropy", ent_val), ("value", val_val)):
            if not math.isfinite(scalar):
                raise CollectionError(f"policy returned invalid {name}")
        if lp_val > 1e-6:
            raise CollectionError("policy log probability cannot be positive")
        try:
            selected = HCRAction(act_int)
        except ValueError as exc:
            raise CollectionError("policy action is outside the HCR action space") from exc
        return selected, lp_val, val_val, ent_val


def _value(trainer: PPOTrainer, images: dict[str, torch.Tensor]) -> float:
    runner = get_or_sync_onnx_runner(trainer, _policy_stamp(trainer))
    if runner is not None:
        _, value = runner.forward(images)
    else:
        with torch.inference_mode():
            _, value = trainer.model({name: tensor.unsqueeze(0).to(trainer.device) for name, tensor in images.items()})
    if value.shape != (1,):
        raise CollectionError("policy returned invalid bootstrap value")
    val_val = float(value.cpu().item())
    if not math.isfinite(val_val):
        raise CollectionError("policy returned invalid bootstrap value")
    return val_val


def _audit_observation(audit: dict, prefix: str, metadata: dict) -> None:
    if metadata.get("observation_captured_at") is not None:
        audit[prefix + "_observation_captured_at"] = _finite(
            metadata["observation_captured_at"], "observation_captured_at")
    for name in ("source_sequence_id", "stream_epoch", "observation_generation", "history_invalidations", "history_valid_frames"):
        if metadata.get(name) is not None:
            raw = metadata[name]
            if isinstance(raw, bool) or not isinstance(raw, Integral) or raw < 0:
                raise CollectionError(f"invalid {name} provenance")
            audit[prefix + "_" + name] = int(raw)
    if "history_frame_timestamps" in metadata or "history_frame_sequence_ids" in metadata:
        timestamps = metadata.get("history_frame_timestamps")
        sequences = metadata.get("history_frame_sequence_ids")
        if (not isinstance(timestamps, (list, tuple)) or not isinstance(sequences, (list, tuple))
                or len(timestamps) != 4 or len(sequences) != 4
                or any(isinstance(seq, bool) or not isinstance(seq, Integral) or seq < 0
                       for seq in sequences)):
            raise CollectionError("invalid four-frame history provenance")
        try:
            timestamps = [_finite(value, "history timestamp") for value in timestamps]
        except ValueError as exc:
            raise CollectionError("invalid history timestamp provenance") from exc
        if (any(b <= a for a, b in zip(timestamps, timestamps[1:]))
                or any(b <= a for a, b in zip(sequences, sequences[1:]))
                or timestamps[-1] != metadata.get("observation_captured_at")
                or sequences[-1] != metadata.get("source_sequence_id")):
            raise CollectionError("history must contain four genuine chronological frames ending at the head")
        audit[prefix + "_history_frame_timestamps"] = timestamps
        audit[prefix + "_history_frame_sequence_ids"] = [int(seq) for seq in sequences]
    else:
        # A terminal overlay has no new policy history; do not retain the
        # preceding gameplay history when extending its transition audit.
        audit.pop(prefix + "_history_frame_timestamps", None)
        audit.pop(prefix + "_history_frame_sequence_ids", None)


def _reward_baseline(metadata: dict) -> dict | None:
    """Retain the reset measurement used for the first progress delta."""
    raw = metadata.get("reward_baseline")
    if raw is None:
        return None  # Legacy/offline adapters may not supply reset provenance.
    if not isinstance(raw, dict):
        raise CollectionError("reset reward baseline must be a dictionary")
    baseline = {}
    try:
        for name in ("distance_m", "confidence", "state_confidence", "captured_at"):
            baseline[name] = _finite(raw[name], "reset baseline " + name)
        for name in ("source_sequence_id", "stream_epoch"):
            value = raw[name]
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError("invalid reset baseline sequence")
            baseline[name] = int(value)
        for name in ("observation_generation", "history_invalidations"):
            if name in raw:
                value = raw[name]
                if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                    raise ValueError("invalid reset baseline history identity")
                baseline[name] = int(value)
        if (baseline["distance_m"] < 0 or baseline["captured_at"] < 0
                or not 0 <= baseline["confidence"] <= 1
                or not 0 <= baseline["state_confidence"] <= 1
                or baseline["stream_epoch"] != metadata.get("stream_epoch")
                or baseline["source_sequence_id"] > metadata.get("source_sequence_id", -1)
                or baseline["captured_at"] > metadata.get("observation_captured_at", -1)):
            raise ValueError("reset baseline disagrees with reset observation")
    except (KeyError, TypeError, ValueError) as exc:
        raise CollectionError("invalid reset reward baseline provenance") from exc
    return baseline


def _action_metrics(rows: list[dict]) -> dict[str, int | float | None]:
    """Describe accepted complete rows, never unexecuted candidate samples.

    Counts and observed run lengths need no clock. Time-based measurements
    require every acknowledged schedule timestamp and strictly increasing
    order. A run duration ends only at an observed action change; the last
    open run is excluded because its release time is not in the audit rows.
    These are scheduling measurements, not measured game-effective durations.
    """
    actions = [row["actions"] for row in rows]
    count = len(actions)
    changes = [index for index in range(1, count) if actions[index] != actions[index - 1]]
    result: dict[str, int | float | None] = {
        "action_switches": len(changes),
        "action_switch_fraction": len(changes) / (count - 1) if count > 1 else None,
        "observed_action_run_mean_steps": count / (len(changes) + 1) if count else None,
        "action_schedule_span_seconds": None,
        "action_switches_per_second": None,
        "completed_action_runs": 0,
        "completed_action_run_mean_seconds": None,
    }
    for action in HCRAction:
        total = actions.count(int(action))
        result[f"action_{action.name.lower()}_count"] = total
        result[f"action_{action.name.lower()}_fraction"] = total / count if count else None
    scheduled = [row["audit"].get("scheduled_at") for row in rows]
    if (count < 2 or any(isinstance(value, bool) or not isinstance(value, Real)
                         or not math.isfinite(value) for value in scheduled)
            or any(later <= earlier for earlier, later in zip(scheduled, scheduled[1:]))):
        return result
    span = float(scheduled[-1] - scheduled[0])
    result["action_schedule_span_seconds"] = span
    result["action_switches_per_second"] = len(changes) / span
    if changes:
        starts = [0, *changes[:-1]]
        durations = [scheduled[end] - scheduled[start] for start, end in zip(starts, changes)]
        result["completed_action_runs"] = len(durations)
        result["completed_action_run_mean_seconds"] = float(sum(durations) / len(durations))
    return result


_ENV_METRICS = (
    "observations_processed", "observed_source_hz", "scheduled_action_hz", "stream_epoch",
    "publication_age_p50_ms", "publication_age_p95_ms", "publication_age_p99_ms",
    "source_age_at_schedule_p95_ms", "action_interval_p95_ms",
    "action_interval_p99_ms", "action_interval_max_ms",
    "control_wake_lateness_p95_ms", "control_wake_lateness_max_ms",
    "source_interval_p95_ms", "source_interval_max_ms",
)


def _collection_measurements(rows, inference_times, env, *, environment_metrics=None) -> dict:
    metrics = _action_metrics(rows)
    metrics.update(inference_samples=len(inference_times),
                   inference_p95_ms=float(np.percentile(inference_times, 95)) if inference_times else None,
                   inference_p99_ms=float(np.percentile(inference_times, 99)) if inference_times else None,
                   inference_max_ms=max(inference_times) if inference_times else None)
    if environment_metrics is not None or callable(getattr(env, "metrics", None)):
        measured = environment_metrics if environment_metrics is not None else env.metrics()
        if not isinstance(measured, dict):
            raise CollectionError("environment metrics must be a dictionary")
        for name in _ENV_METRICS:
            if measured.get(name) is not None:
                metrics[name] = _finite(measured[name], name)
    return metrics


_PROGRESS_FIELDS = ("reward_progress_version", "progress_max_before_m", "progress_max_distance_m",
                    "progress_new_max_m", "progress_scale", "progress_contiguous", "progress_distance_trusted")


def _audit_driving_reward(audit, info, components, expected_config=None):
    version = info.get("driving_reward_version", 1)
    expected = getattr(expected_config, "driving_reward_version", version)
    if type(version) is not int or version not in (1, 2) or expected != version:
        raise CollectionError("driving reward version disagrees with configuration")
    if version == 1:
        if "reward_recovery" in info or "reward_landing" in info or info.get("reward_progress_version", 1) != 1:
            raise CollectionError("legacy reward cannot carry P2 reward")
        return
    from .visual_reward import VisualRewardConfig
    cfg = expected_config or VisualRewardConfig(driving_reward_version=2)
    if any(name not in info for name in (*DRIVING_FIELDS, *_PROGRESS_FIELDS)):
        raise CollectionError("P2 reward lacks explicit evidence")
    for name in (*DRIVING_NUMERIC_FIELDS, "reward_recovery", "reward_landing"):
        audit[name] = None if info[name] is None else _finite(info[name], name)
    for name in DRIVING_BOOL_FIELDS:
        if type(info[name]) is not bool:
            raise CollectionError("P2 evidence flags must be explicit booleans")
        audit[name] = info[name]
    for name in _PROGRESS_FIELDS:
        if name in ("progress_contiguous", "progress_distance_trusted"):
            if type(info[name]) is not bool:
                raise CollectionError("P2 progress flags must be explicit booleans")
            audit[name] = info[name]
        else:
            audit[name] = _finite(info[name], name)
    if type(info["reward_progress_version"]) is not int or info["reward_progress_version"] != 2:
        raise CollectionError("P2 progress and driving versions must agree")
    action = info['driving_action']
    if action is not None and (type(action) is not int or action not in (0, 1, 2)):
        raise CollectionError('invalid driving action identity')
    audit.update(driving_reward_version=version, reward_progress_version=info['reward_progress_version'],
                 driving_action=action, driving_stall_reason=info['driving_stall_reason'])
    eligible = info["driving_evidence_eligible"]
    chain = info["driving_contiguous"]
    dt = audit["driving_dt_seconds"]
    delta = audit["driving_distance_delta_m"]
    distance = info.get("distance_m")
    angle = info.get("body_angle_deg")
    bonus = audit["reward_recovery"]
    landing = audit['reward_landing']
    total = audit['landing_bonus_episode_total']
    if (landing is None or total is None or not 0 <= landing <= cfg.stable_landing_bonus
            or not landing <= total <= cfg.stable_landing_episode_cap + 1e-9):
        raise CollectionError('landing reward exceeds configured limits')
    if landing:
        error = _finite(info.get('air_balance_touchdown_error_deg'), 'landing error')
        if (not eligible or info.get('air_balance_phase') != 'touchdown' or audit['progress_new_max_m'] <= 0
                or not 0 <= error <= cfg.landing_deadband_deg or bonus or components['reward_stall']
                or components['reward_topple_risk'] or info.get('reward_air_balance')
                or not math.isclose(landing, min(cfg.stable_landing_bonus, cfg.stable_landing_episode_cap - total + landing), abs_tol=1e-8)):
            raise CollectionError('landing reward lacks stable touchdown evidence')
    if bonus is None or bonus < 0 or bonus > cfg.recovery_bonus + 1e-9:
        raise CollectionError("P2 recovery bonus violates bounds")
    for name in ("driving_dt_seconds", "driving_new_progress_m", "driving_no_motion_seconds",
                 "driving_inverted_seconds", "driving_stall_charged_seconds", "driving_recovery_total"):
        if audit[name] is None or audit[name] < 0:
            raise CollectionError("P2 duration and counters must be nonnegative")
    if (audit["driving_recovery_total"] > cfg.recovery_episode_cap + 1e-9
            or audit["driving_recovery_total"] + 1e-9 < bonus
            or (chain and (not eligible or not 0 < dt <= cfg.max_sample_gap_seconds or delta is None))
            or (not chain and (dt != 0 or delta is not None))):
        raise CollectionError("P2 temporal/cap evidence is inconsistent")
    if (info.get("executed_action") is not None and audit["driving_action"] is not None
            and audit["driving_action"] != info["executed_action"]):
        raise CollectionError("P2 held pedal evidence disagrees with executed action")
    if bonus and (components["reward_topple_risk"] or info.get("reward_air_balance", 0.0)):
        raise CollectionError("P2 recovery cannot coincide with posture cost")
    if eligible and (info.get("reward_deferred") is True or distance is None or angle is None
                     or not verified_support(angle, info, cfg) or not info["driving_grounded"]
                     or info.get("visual_reward_suppressed") is not None
                     or info.get("airborne") is not False or info.get("single_wheel_contact") is not False):
        raise CollectionError("P2 reward lacks confirmed ground/pose/distance")
    reason = info["driving_stall_reason"]
    penalty = -components["reward_stall"]
    charged = audit["driving_stall_charged_seconds"]
    stationary = reason == 'stationary_inversion'
    still = audit['stationary_inverted_seconds']
    if (still is None or still < 0 or stationary != (still > cfg.stationary_inversion_seconds)
            or (still and (not cfg.stationary_inversion_seconds or angle is None or abs(angle) < cfg.inverted_degrees
                           or distance is None or not audit['progress_distance_trusted'] or info.get('reward_deferred')
                           or info.get('visual_reward_suppressed') is not None or info.get('ground_valid') is not False
                           or info.get('airborne') is not False or info['driving_grounded'] or eligible or bonus))):
        raise CollectionError('stationary inversion lacks measured posture and distance')
    limit = min(cfg.max_sample_gap_seconds, still - cfg.stationary_inversion_seconds) if stationary else dt
    speed = audit['visual_speed_radii_s']
    rollback = audit['uphill_rollback_seconds']
    if speed is not None and (not cfg.uphill_rollback_cost_per_second or abs(speed) > 24 or angle is None
                              or distance is None or info.get('reward_deferred') or info.get('visual_reward_suppressed')):
        raise CollectionError('invalid visual speed evidence')
    if (rollback is None or rollback < 0 or (reason == 'uphill_rollback') != (rollback > .3)
            or (rollback and (not chain or delta > 0 or action not in (0, 1) or abs(angle) >= 85
                              or speed is None or speed >= -1 or not 10 <= _finite(info.get('terrain_slope_under_deg'), 'slope') <= 90))):
        raise CollectionError('uphill rollback lacks verified motion')
    if reason not in (None, 'held_pedal', 'inverted', 'stationary_inversion', 'uphill_rollback') or not 0 <= charged <= limit + 1e-9:
        raise CollectionError("P2 stall interval is invalid")
    if penalty:
        rate = {'held_pedal': cfg.motion_stall_cost_per_second,
                'uphill_rollback': cfg.uphill_rollback_cost_per_second}.get(reason, cfg.inverted_cost_per_second)
        if (not (chain or stationary) or reason is None or charged <= 0 or penalty > charged * rate + 1e-9
                or _finite(info.get("stall_penalty_episode_total"), "P2 stall total") > cfg.stall_episode_cap + 1e-9
                or info["stall_penalty_episode_total"] + 1e-9 < penalty
                or components["reward_topple_risk"] or info.get("reward_air_balance", 0.0)):
            raise CollectionError("P2 stall cost lacks duration/cap or duplicates posture cost")
        previous_paid = info["stall_penalty_episode_total"] - penalty
        expected_penalty = min(charged * rate, max(0.0, cfg.stall_episode_cap - previous_paid))
        if not math.isclose(penalty, expected_penalty, abs_tol=1e-8):
            raise CollectionError("P2 stall cost disagrees with configured rate/cap")
        if reason == "held_pedal" and (delta != 0 or audit["driving_action"] not in (1, 2)
                or audit["driving_no_motion_seconds"] <= cfg.motion_stall_grace_seconds):
            raise CollectionError("P2 no-motion cost requires held pedal and measured stagnation")
        if reason == "inverted" and (abs(angle) < cfg.inverted_degrees
                or audit["driving_inverted_seconds"] <= cfg.inverted_grace_seconds):
            raise CollectionError("P2 inverted cost lacks sustained inversion")
    if bonus:
        previous_bonus = audit["driving_recovery_total"] - bonus
        if not math.isclose(bonus, min(cfg.recovery_bonus, max(0.0, cfg.recovery_episode_cap - previous_bonus)), abs_tol=1e-8):
            raise CollectionError("P2 recovery bonus disagrees with configured rate/cap")
        anchor = audit["driving_recovery_anchor_m"]
        slope = info.get("terrain_slope_under_deg")
        if (not chain or not info["driving_recovery_confirmed"] or anchor is None
                or audit["driving_new_progress_m"] <= 0 or distance < anchor + cfg.recovery_min_new_progress_m
                or slope is None or abs(angle) >= 60 or abs((angle-slope+180) % 360-180) > 30
                or penalty):
            raise CollectionError("P2 recovery lacks stable verified new progress")
    before, frontier, new, scale = (audit[name] for name in (
        "progress_max_before_m", "progress_max_distance_m", "progress_new_max_m", "progress_scale"))
    trusted = audit["progress_distance_trusted"]
    if (frontier < before or new < 0 or scale < 0
            or not math.isclose(components["reward_progress"], new * scale, abs_tol=1e-8)
            or (trusted and (distance is None or not math.isclose(frontier, max(before, distance), abs_tol=1e-8)))
            or (not trusted and (new != 0 or frontier != before))
            or (new > 0 and (not trusted or not info["progress_contiguous"]
                           or info.get("game_state") == "terminal"
                           or not math.isclose(new, max(0.0, distance-before), abs_tol=1e-8)))):
        raise CollectionError("P2 max-progress accounting is inconsistent")
    if info.get("reward_deferred") is True and (bonus or penalty or new):
        raise CollectionError("deferred P2 evidence cannot pay rewards")


_LEGACY_REWARD_COMPONENTS = ("reward_progress", "reward_terminal", "reward_refuel", "reward_stall")
_REWARD_COMPONENTS = (*_LEGACY_REWARD_COMPONENTS, "reward_topple_risk")
_OPTIONAL_REWARD_COMPONENTS = ("reward_air_balance", "reward_recovery", "reward_landing")
_AIR_BALANCE_NUMERIC_FIELDS = (
    "air_balance_penalty_episode_total", "air_balance_touchdown_penalty",
    "air_balance_touchdown_error_deg", "wheel_lift_throttle_penalty",
    "rear_clearance_radii", "front_clearance_radii",
    "min_wheel_clearance_radii", "clearance_rate_radii_s", "air_time_seconds",
    "terrain_slope_under_deg", "terrain_slope_ahead_deg", "pitch_vs_terrain_deg",
)
_AIR_BALANCE_BOOL_FIELDS = ("ground_valid", "airborne", "single_wheel_contact")
_AIR_BALANCE_PHASES = frozenset({"grounded", "outgoing", "airborne", "incoming", "touchdown", "unknown"})
_TOPPLE_MEASUREMENTS = ("topple_risk_dt_seconds", "topple_risk_sustained_seconds",
                        "topple_risk_sample_count", "topple_risk_outward_degrees",
                        "topple_risk_outward_rate_deg_s", "topple_risk_charged_seconds",
                        "topple_penalty_incident_total", "topple_penalty_episode_total")
_TOPPLE_V2_MEASUREMENTS = ("topple_risk_anchor_angle_deg", "topple_risk_peak_angle_deg")
_TOPPLE_V3_MEASUREMENTS = (
    "topple_risk_anchor_signed_angle_deg", "topple_risk_relative_rotation_deg",
    "topple_risk_rotation_direction", "topple_risk_peak_outward_degrees",
    "topple_risk_reversal_degrees", "topple_risk_wrapped_delta_deg",
    "topple_risk_incident_direction",
)
_TOPPLE_V3_REASONS = ("topple_risk_recovery_reason", "topple_risk_break_reason")
_TOPPLE_ELIGIBILITY_FIELDS = ("topple_eligibility_version", "topple_posture_only",
                             "topple_frame_eligible", "topple_pose_accepted")
_VISUAL_MEASUREMENTS = ("fuel_fraction", "body_angle_deg", "near_vertical_stall_seconds",
                        "stall_penalty_episode_total", "refuel_events_paid", "visual_measurement_ms",
                        "refuel_event_timestamp", "refuel_minimum_increase", "refuel_confirmation_samples",
                        "refuel_confirmation_seconds", "refuel_source_sequence_id", "refuel_detector_version",
                        "refuel_baseline_fraction", "refuel_minimum_sustained_fraction",
                        *_TOPPLE_MEASUREMENTS, *_TOPPLE_V2_MEASUREMENTS,
                        *_TOPPLE_V3_MEASUREMENTS)


def _audit_topple_eligibility(info: dict, expected_config=None) -> bool:
    """Versioned distance-independent pose evidence, never inferred from cost."""
    version = info.get("topple_eligibility_version", 1)
    detector = info.get("topple_detector_version", 1)
    posture_only = info.get("topple_posture_only", False)
    if (type(version) is not int or version not in (1, 2)
            or type(posture_only) is not bool
            or version == 2 and (type(detector) is not int or detector != 3)):
        raise CollectionError("invalid topple eligibility version or marker")
    if expected_config is not None and (
            version != expected_config.topple_eligibility_version
            or detector != expected_config.topple_detector_version):
        raise CollectionError("topple eligibility does not match environment configuration")
    if version == 1:
        if posture_only or any(name in info for name in ("topple_frame_eligible", "topple_pose_accepted")):
            raise CollectionError("legacy topple eligibility cannot claim posture-only evidence")
        return False
    if (any(name not in info for name in _TOPPLE_ELIGIBILITY_FIELDS)
            or type(info["topple_frame_eligible"]) is not bool
            or type(info["topple_pose_accepted"]) is not bool):
        raise CollectionError("pose eligibility requires explicit same-frame gates")
    frame, pose = info["topple_frame_eligible"], info["topple_pose_accepted"]
    angle = info.get("body_angle_deg")
    valid_pose = type(angle) in (int, float) and math.isfinite(angle) and -180 <= angle <= 180
    if pose != valid_pose or pose and not frame:
        raise CollectionError("pose eligibility disagrees with accepted angle")
    if (frame and (info.get("terminated") is True or info.get("game_state", "gameplay") != "gameplay")
            or (not frame) != (info.get("visual_reward_suppressed") == "ineligible_frame")):
        raise CollectionError("pose eligibility disagrees with gameplay state")
    if frame:
        for key in ("stream_epoch", "observation_generation", "history_invalidations", "source_sequence_id"):
            value = info.get(key, info.get("outcome_" + key))
            if type(value) is not int or value < 0:
                raise CollectionError("pose eligibility lacks source provenance")
        value = info.get("observation_captured_at", info.get("outcome_observation_captured_at"))
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise CollectionError("pose eligibility lacks timestamp provenance")
    expected = (frame and pose and info.get("reward_deferred") is True and info.get("distance_m") is None)
    if posture_only != expected or posture_only and info.get("visual_reward_suppressed") != "distance_deferred":
        raise CollectionError("posture-only marker disagrees with deferred distance evidence")
    return posture_only


def _audit_topple_excursion(audit: dict, info: dict, penalty: float, *, expected_config=None) -> None:
    """Check v2 scalar evidence; independent monitoring also replays history."""
    required = (*_TOPPLE_MEASUREMENTS, *_TOPPLE_V2_MEASUREMENTS)
    if any(audit.get(name) is None for name in required):
        raise CollectionError("topple excursion lacks pose/time/cap evidence")
    max_gap = expected_config.max_sample_gap_seconds if expected_config is not None else 0.25
    cost_rate = expected_config.topple_cost_per_second if expected_config is not None else 0.25
    inc_cap = expected_config.topple_incident_cap if expected_config is not None else 0.5
    ep_cap = expected_config.topple_episode_cap if expected_config is not None else 1.0
    tilt_deg = expected_config.topple_tilt_degrees if expected_config is not None else 65.0
    sustain_s = expected_config.topple_sustain_seconds if expected_config is not None else 0.15
    min_rot = expected_config.topple_min_rotation_degrees if expected_config is not None else 14.0
    dt, sustained, samples, outward, rate, charged, incident, total = (
        audit[name] for name in _TOPPLE_MEASUREMENTS)
    anchor, peak = (audit[name] for name in _TOPPLE_V2_MEASUREMENTS)
    confirmed, persisting = audit["topple_risk_confirmed"], audit["topple_risk_persisting"]
    if (samples % 1 or not 0 <= dt <= max_gap + 1e-12 or not -360 <= rate <= 360
            or charged > dt+1e-12 or incident > inc_cap+1e-9 or total > ep_cap+1e-9
            or incident+1e-9 < penalty or total+1e-9 < incident
            or penalty > charged*cost_rate+1e-9):
        raise CollectionError("topple excursion evidence violates time/cap bounds")
    if samples == 0:
        if (confirmed or persisting or penalty or
                any((dt, sustained, outward, rate, charged, incident, anchor, peak))):
            raise CollectionError("inactive topple excursion contains active evidence")
        return
    angle = audit.get("body_angle_deg")
    if (angle is None or not 60 <= abs(angle) <= 180 or not tilt_deg <= anchor <= peak <= 180
            or peak+1e-9 < abs(angle)
            or not math.isclose(outward, max(0., abs(angle)-anchor), abs_tol=1e-8)
            or info.get("distance_m") is None or info.get("reward_deferred") is True
            or audit["visual_reward_suppressed"] is not None
            or (samples == 1 and any((dt, sustained, rate)))
            or (samples > 1 and (dt <= 0 or sustained+1e-12 < dt))):
        raise CollectionError("topple excursion lacks eligible contiguous posture evidence")
    _finite(info["distance_m"], "topple risk measured distance")
    if confirmed:
        if (samples < 3 or sustained < sustain_s-1e-12 or peak-anchor < min_rot-1e-12
                or peak-abs(angle) >= 10):
            raise CollectionError("topple excursion lacks sustained outward confirmation")
    elif (persisting or charged or penalty or abs(angle) < tilt_deg or peak-abs(angle) > 5):
        raise CollectionError("unconfirmed topple excursion cannot charge or persist")
    if persisting:
        if (not confirmed or samples < 4 or dt <= 0
                or not math.isclose(charged, dt, abs_tol=1e-12)
                or sustained-dt < sustain_s-1e-12):
            raise CollectionError("persisting topple excursion lacks a prior confirmation")
    elif charged or penalty or (confirmed and outward < min_rot-1e-12):
        raise CollectionError("topple confirmation cannot backfill a reward interval")


def _audit_topple_relative(audit: dict, info: dict, penalty: float, *, expected_config=None) -> None:
    """Audit v3 relative rotation evidence without treating inversion as recovery.

    Version three integrates signed, wrapped motion from the high-tilt anchor.
    It therefore permits an unfolded peak above 180 degrees while requiring the
    body angle to agree with the wrapped anchor plus relative rotation.  A
    reversal or qualified upright image must end the incident before a new
    sample can seed another excursion; the episode cap remains retained.
    """
    required = (*_TOPPLE_MEASUREMENTS, *_TOPPLE_V2_MEASUREMENTS, *_TOPPLE_V3_MEASUREMENTS)
    if (any(audit.get(name) is None for name in required)
            or any(name not in info for name in _TOPPLE_V3_REASONS)):
        raise CollectionError("relative topple excursion lacks explicit evidence")
    max_gap = expected_config.max_sample_gap_seconds if expected_config is not None else 0.25
    cost_rate = expected_config.topple_cost_per_second if expected_config is not None else 0.25
    inc_cap = expected_config.topple_incident_cap if expected_config is not None else 0.5
    ep_cap = expected_config.topple_episode_cap if expected_config is not None else 1.0
    tilt_deg = expected_config.topple_tilt_degrees if expected_config is not None else 65.0
    sustain_s = expected_config.topple_sustain_seconds if expected_config is not None else 0.15
    min_rot = expected_config.topple_min_rotation_degrees if expected_config is not None else 14.0
    dt, sustained, samples, outward, rate, charged, incident, total = (
        audit[name] for name in _TOPPLE_MEASUREMENTS)
    anchor_abs, peak_angle = (audit[name] for name in _TOPPLE_V2_MEASUREMENTS)
    anchor, relative, direction, peak_outward, reversal, wrapped, incident_direction = (
        audit[name] for name in _TOPPLE_V3_MEASUREMENTS)
    recovery_reason, break_reason = (info[name] for name in _TOPPLE_V3_REASONS)
    audit.update({name: info[name] for name in _TOPPLE_V3_REASONS})
    confirmed, persisting = audit["topple_risk_confirmed"], audit["topple_risk_persisting"]
    incident_confirmed = info.get("topple_risk_incident_confirmed")
    if (type(incident_confirmed) is not bool or incident_direction not in (-1, 0, 1)
            or incident_confirmed != (incident_direction != 0)
            or (confirmed or incident > 0) and not incident_confirmed
            or recovery_reason is not None and (incident_confirmed or incident)):
        raise CollectionError("relative topple retained incident evidence is inconsistent")
    audit["topple_risk_incident_confirmed"] = incident_confirmed
    if (samples % 1 or samples < 0 or not all(
            math.isfinite(float(value)) for value in
            (dt, sustained, outward, rate, charged, incident, total,
             anchor_abs, peak_angle, anchor, relative, peak_outward, reversal, wrapped))
            or not 0 <= dt <= max_gap + 1e-12 or not -360 <= rate <= 360
            or not -45 <= wrapped <= 45 or charged > dt + 1e-12
            or incident > inc_cap + 1e-9 or total > ep_cap + 1e-9
            or incident + 1e-9 < penalty or total + 1e-9 < incident
            or penalty > charged * cost_rate + 1e-9):
        raise CollectionError("relative topple evidence violates time/cap bounds")
    if recovery_reason not in (None, "relative_reversal", "upright_orientation"):
        raise CollectionError("unknown relative topple recovery reason")
    if break_reason not in (None, "context", "missing_pose", "ineligible", "disabled",
                            "time_gap", "ambiguous_jump", "invalid_pose", "invalid_timestamp",
                            "below_entry"):
        raise CollectionError("unknown relative topple break reason")
    if direction not in (-1, 0, 1):
        raise CollectionError("relative topple direction is invalid")
    if samples == 0:
        # A break can retain incident/episode caps, but cannot leak active
        # posture, motion, charge, or confirmation into the next sample.
        if (confirmed or persisting or penalty or direction != 0
                or any((dt, sustained, outward, rate, charged, anchor_abs, peak_angle,
                        anchor, relative, peak_outward, reversal, wrapped))):
            raise CollectionError("inactive relative topple excursion contains active evidence")
        return
    angle = audit.get("body_angle_deg")
    if (angle is None or not math.isfinite(float(angle)) or not 60 <= abs(angle) <= 180
            or not tilt_deg <= abs(anchor) <= 180 or anchor_abs != abs(anchor)
            or direction != (incident_direction if incident_confirmed else (1 if anchor > 0 else -1))
            or peak_outward < max(0., direction * relative) - 1e-8
            or not math.isclose(peak_angle, anchor_abs + peak_outward, abs_tol=1e-8)
            or not math.isclose(reversal, max(0., peak_outward - direction * relative), abs_tol=1e-8)
            or not math.isclose(outward, max(0., direction * relative), abs_tol=1e-8)
            or (not audit.get("topple_posture_only", False) and (
                info.get("distance_m") is None or info.get("reward_deferred") is True
                or audit.get("visual_reward_suppressed") is not None))):
        raise CollectionError("relative topple pose or direction evidence is inconsistent")
    if dt > 0 and not math.isclose(rate, direction * wrapped / dt, abs_tol=1e-7):
        raise CollectionError("relative topple rate evidence is inconsistent")
    # Compare against the wrapped physical angle; equivalent turns are not
    # allowed to masquerade as an upright recovery.
    wrapped_angle = (anchor + relative + 180.0) % 360.0 - 180.0
    if not math.isclose((wrapped_angle - float(angle) + 180) % 360 - 180, 0., abs_tol=1e-6):
        raise CollectionError("relative topple angle does not match the body pose")
    if samples == 1 and any((dt, sustained, rate, wrapped, relative, peak_outward, reversal)):
        raise CollectionError("first relative topple sample must have zero motion evidence")
    if samples > 1 and (dt <= 0 or sustained + 1e-12 < dt):
        raise CollectionError("relative topple sample lacks contiguous time evidence")
    if (recovery_reason is not None or break_reason is not None) and (
            samples > 1 or confirmed or persisting or charged or penalty):
        raise CollectionError("relative topple evidence break cannot preserve or charge an excursion")
    if confirmed:
        if (samples < 3 or sustained < sustain_s - 1e-12 or peak_outward < min_rot - 1e-12
                or reversal >= 10 - 1e-12):
            raise CollectionError("relative topple lacks sustained outward confirmation")
    elif (persisting or charged or penalty
          or (reversal >= 10 - 1e-12 if incident_confirmed else reversal > 5 + 1e-12)
          or abs(angle) < tilt_deg):
        raise CollectionError("unconfirmed relative topple cannot charge or persist")
    if persisting:
        if (samples < 4 or dt <= 0 or not math.isclose(charged, dt, abs_tol=1e-12)
                or sustained - dt < sustain_s - 1e-12):
            raise CollectionError("relative topple persistence lacks prior confirmation")
    elif charged or penalty or (confirmed and outward < min_rot - 1e-12):
        raise CollectionError("relative topple confirmation cannot backfill reward")
    if penalty:
        if not audit.get("topple_posture_only", False) and (info.get("distance_m") is None or info.get("reward_deferred") is True
                or audit.get("visual_reward_suppressed") is not None):
            raise CollectionError("relative topple penalty lacks trusted distance evidence")
        if not audit.get("topple_posture_only", False):
            _finite(info["distance_m"], "relative topple measured distance")


def _audit_visual_reward(audit: dict, info: dict, reward: float, *, expected_config=None) -> None:
    """Require a complete additive accounting when optional shaping is enabled."""
    if not any(name in info for name in _REWARD_COMPONENTS):
        if getattr(expected_config, "driving_reward_version", 1) == 2:
            raise CollectionError("configured P2 reward requires complete component accounting")
        return
    try:
        components = {name: _finite(info[name], name) for name in _LEGACY_REWARD_COMPONENTS}
        components["reward_topple_risk"] = _finite(info.get("reward_topple_risk", 0.0), "reward_topple_risk")
        has_air_balance = "reward_air_balance" in info
        air_balance_reward = _finite(info.get("reward_air_balance", 0.0), "reward_air_balance")
        recovery_reward = _finite(info.get("reward_recovery", 0.0), "reward_recovery")
        landing_reward = _finite(info.get('reward_landing', 0.0), 'reward_landing')
    except (KeyError, TypeError, ValueError) as exc:
        raise CollectionError("visual reward component accounting is incomplete") from exc
    if (components["reward_terminal"] > 0 or components["reward_refuel"] < 0
            or components["reward_stall"] > 0 or components["reward_topple_risk"] > 0
            or air_balance_reward > 0
            or recovery_reward < 0
            or not math.isclose(sum(components.values()) + air_balance_reward + recovery_reward + landing_reward,
                                reward, abs_tol=1e-8)):
        raise CollectionError("visual reward components disagree with the transition reward")
    _audit_driving_reward(audit, info, components, expected_config)
    posture_only = _audit_topple_eligibility(info, expected_config)
    if info.get("reward_deferred") is True and (
            recovery_reward or landing_reward or any(components[name] for name in _LEGACY_REWARD_COMPONENTS)
            or (components["reward_topple_risk"] or air_balance_reward) and not posture_only):
        raise CollectionError("deferred reward permits only explicitly eligible posture cost")
    audit.update({name: info[name] for name in _TOPPLE_ELIGIBILITY_FIELDS if name in info})
    audit.update(components)
    if has_air_balance:
        audit["reward_air_balance"] = air_balance_reward
    for name in _VISUAL_MEASUREMENTS:
        audit[name] = None if info.get(name) is None else _finite(info[name], name)
    for name in _AIR_BALANCE_NUMERIC_FIELDS:
        if name in info:
            audit[name] = None if info.get(name) is None else _finite(info[name], name)
    for name in _AIR_BALANCE_BOOL_FIELDS:
        if name in info:
            if type(info[name]) is not bool:
                raise CollectionError(f"{name} must be an explicit boolean")
            audit[name] = info[name]
    if "air_balance_phase" in info:
        phase = info["air_balance_phase"]
        if phase not in _AIR_BALANCE_PHASES:
            raise CollectionError("unknown air_balance_phase")
        audit["air_balance_phase"] = phase
    topple_version = info.get("topple_detector_version", 1)
    if type(topple_version) is not int or topple_version not in (1, 2, 3):
        raise CollectionError("unknown topple detector version")
    audit["topple_detector_version"] = topple_version
    for name in ("stall_penalty_episode_total", "refuel_events_paid",
                 *_TOPPLE_MEASUREMENTS, *_TOPPLE_V2_MEASUREMENTS,
                 *_TOPPLE_V3_MEASUREMENTS):
        if topple_version in (2, 3) and name in ("topple_risk_outward_rate_deg_s",
                                                  "topple_risk_anchor_signed_angle_deg",
                                                  "topple_risk_relative_rotation_deg",
                                                  "topple_risk_rotation_direction",
                                                  "topple_risk_wrapped_delta_deg",
                                                  "topple_risk_incident_direction"):
            continue
        if audit.get(name) is not None and audit[name] < 0:
            raise CollectionError("visual reward counters must be nonnegative")
    confirmed = info.get("topple_risk_confirmed", False)
    if type(confirmed) is not bool or (topple_version in (2, 3) and "topple_risk_confirmed" not in info):
        raise CollectionError("topple risk confirmation must be an explicit boolean")
    audit["topple_risk_confirmed"] = confirmed
    persisting = info.get("topple_risk_persisting", False)
    if type(persisting) is not bool or (topple_version == 1 and persisting):
        raise CollectionError("topple risk persistence must match its detector version")
    if topple_version in (2, 3) and "topple_risk_persisting" not in info:
        raise CollectionError("topple excursion lacks explicit persistence evidence")
    audit["topple_risk_persisting"] = persisting
    if audit.get("refuel_events_paid") is not None and audit["refuel_events_paid"] % 1:
        raise CollectionError("paid refuel count must be integral")
    if type(info.get("refuel_detected")) is not bool:
        raise CollectionError("refuel detection must be an explicit boolean")
    audit["refuel_detected"] = info["refuel_detected"]
    version = info.get("refuel_detector_version", 1)
    if type(version) is not int or version not in (1, 2):
        raise CollectionError("unknown refuel detector version")
    audit["refuel_detector_version"] = version
    mode = info.get("refuel_detection_mode")
    if mode not in (None, "large_rise", "full_topup"):
        raise CollectionError("unknown refuel detection mode")
    audit["refuel_detection_mode"] = mode
    if components["reward_refuel"] > 0 or info["refuel_detected"]:
        required = ("refuel_event_timestamp", "refuel_minimum_increase", "refuel_confirmation_samples",
                    "refuel_confirmation_seconds", "refuel_source_sequence_id")
        if any(audit.get(name) is None for name in required):
            raise CollectionError("refuel reward lacks confirmed event evidence")
        minimum_increase = 0.25
        if version == 2:
            baseline = audit["refuel_baseline_fraction"]
            sustained = audit["refuel_minimum_sustained_fraction"]
            if (mode is None or baseline is None or sustained is None
                    or not 0 <= baseline <= sustained <= 1
                    or not math.isclose(sustained-baseline, audit["refuel_minimum_increase"], abs_tol=1e-8)):
                raise CollectionError("refuel detector evidence is incomplete or inconsistent")
            if mode == "full_topup":
                minimum_increase = FULL_TOPUP_MINIMUM_INCREASE
                if sustained < FULL_TOPUP_MINIMUM_FRACTION-1e-12:
                    raise CollectionError("full topup lacks a confirmed full gauge")
        elif mode == "full_topup":
            raise CollectionError("legacy refuel detector cannot pay a full topup")
        if (not minimum_increase-1e-12 <= audit["refuel_minimum_increase"] <= 1
                or audit["refuel_confirmation_samples"] < 3
                or audit["refuel_confirmation_samples"] % 1
                or not .15-1e-12 <= audit["refuel_confirmation_seconds"] <= 1
                or audit["refuel_source_sequence_id"] < 0 or audit["refuel_source_sequence_id"] % 1
                or audit["refuel_event_timestamp"] < 0):
            raise CollectionError("refuel event evidence violates confirmation bounds")
        if (info.get("observation_captured_at") is not None
                and not 0 <= info["observation_captured_at"]-audit["refuel_event_timestamp"] <= 4):
            raise CollectionError("refuel event evidence is stale or from the future")
        if (info.get("source_sequence_id") is not None
                and audit["refuel_source_sequence_id"] > info["source_sequence_id"]):
            raise CollectionError("refuel event sequence is from the future")
    suppressed = info.get("visual_reward_suppressed")
    if suppressed not in (None, "ineligible_frame", "distance_deferred"):
        raise CollectionError("unknown visual reward suppression reason")
    audit["visual_reward_suppressed"] = suppressed
    if suppressed == "ineligible_frame" and (any(components[name] for name in
                                                ("reward_refuel", "reward_stall", "reward_topple_risk"))
                                           or air_balance_reward != 0.0):
        raise CollectionError("ineligible frame cannot pay visual reward")
    if air_balance_reward < 0.0:
        ab_total = audit.get("air_balance_penalty_episode_total")
        ab_cap = expected_config.air_balance_episode_cap if expected_config is not None else None
        if (audit.get("body_angle_deg") is None or audit.get("ground_valid") is not True
                or ab_total is None or ab_total + 1e-9 < -air_balance_reward
                or (ab_cap is not None and ab_total > ab_cap + 1e-9)):
            raise CollectionError("air balance penalty lacks valid ground/pose/cap evidence")
    if components["reward_stall"] < 0 and info.get("driving_reward_version", 1) == 1:
        if (audit.get("body_angle_deg") is None or info.get("distance_m") is None
                or audit.get("near_vertical_stall_seconds") is None
                or audit["near_vertical_stall_seconds"] <= 0
                or audit.get("stall_penalty_episode_total") is None
                or audit["stall_penalty_episode_total"]+1e-9 < -components["reward_stall"]):
            raise CollectionError("stall penalty lacks measured posture/distance/time/cap evidence")
        _finite(info["distance_m"], "stall measured distance")
    if topple_version == 2:
        _audit_topple_excursion(audit, info, -components["reward_topple_risk"], expected_config=expected_config)
    elif topple_version == 3:
        _audit_topple_relative(audit, info, -components["reward_topple_risk"], expected_config=expected_config)
    elif components["reward_topple_risk"] < 0:
        if any(audit.get(name) is None for name in _TOPPLE_MEASUREMENTS):
            raise CollectionError("topple risk penalty lacks confirmed pose/time/cap evidence")
        dt, sustained, samples, outward, rate, charged, incident, total = (
            audit[name] for name in _TOPPLE_MEASUREMENTS)
        angle = audit.get("body_angle_deg")
        penalty = -components["reward_topple_risk"]
        if (not confirmed or angle is None or not 65 <= abs(angle) <= 180
                or not 0 < dt <= .25 or sustained < .15-1e-12
                or samples != 3 or outward < 14-1e-12 or not 0 < rate <= 360
                or not 0 < charged <= dt+1e-12
                or charged > max(0., sustained-.15)+1e-12
                or incident+1e-9 < penalty or total+1e-9 < incident
                or info.get("distance_m") is None or info.get("reward_deferred") is True
                or suppressed is not None):
            raise CollectionError("topple risk penalty evidence violates confirmation bounds")
        _finite(info["distance_m"], "topple risk measured distance")


def _extend_terminal(row: dict, previous_info: dict, extension: TerminalBeforeDispatch, *, expected_config=None) -> dict:
    """Finish the previous held action without inventing another execution."""
    info = extension.info
    if (not isinstance(info, dict) or info.get("game_state") != "terminal"
            or row["terminated"] or row["truncated"]):
        raise CollectionError("late terminal does not extend an active gameplay transition")
    try:
        reward = _finite(extension.reward, "terminal extension reward")
        total = _finite(row["rewards"] + reward, "combined terminal reward")
        deferred_seconds = _finite(info.get("reward_deferred_seconds", 0.0), "reward_deferred_seconds")
        if info.get("reward_deferred", False) is not False or deferred_seconds != 0:
            raise CollectionError("late terminal cannot defer its reward")
        audit = dict(row["audit"])
        # A terminal overlay may have no readable distance. Keep the final
        # accepted gameplay measurement with its original image provenance,
        # independently of whether visual reward shaping is enabled.
        audit["pre_terminal_distance_evidence"] = {
            name: row["audit"].get(name) for name in (
                "distance_m", "raw_distance_m", "distance_confidence",
                "reward_deferred", "reward_deferred_seconds",
                "outcome_source_sequence_id", "outcome_stream_epoch",
                "outcome_observation_captured_at")}
        _audit_observation(audit, "outcome", info)
        for name in ("observation_generation", "history_invalidations", "history_valid_frames"):
            if previous_info.get(name) is not None and info.get(name) is None:
                raise CollectionError("late terminal is missing outcome provenance")
        for name in ("observation_captured_at", "source_sequence_id"):
            if previous_info.get(name) is not None:
                if info.get(name) is None or info[name] <= previous_info[name]:
                    raise CollectionError("late terminal outcome must follow the preceding outcome")
        for name in ("history_invalidations", "episode_id", "stream_epoch"):
            if previous_info.get(name) is not None and info.get(name) != previous_info[name]:
                raise CollectionError("late terminal crossed an invalid history or episode boundary")
        for name in ("distance_m", "raw_distance_m", "distance_confidence"):
            audit[name] = None if info.get(name) is None else _finite(info[name], name)
    except (ValueError, TypeError) as exc:
        raise CollectionError("late terminal has invalid reward or outcome provenance") from exc
    audit.update(reward=total, next_value=0.0, terminated=True, truncated=False,
                 pre_terminal_reward_deferred=row["audit"]["reward_deferred"],
                 pre_terminal_reward_deferred_seconds=row["audit"]["reward_deferred_seconds"],
                 reward_deferred=False, reward_deferred_seconds=0.0,
                 late_terminal=True, terminal_extension_reward=reward)
    if any(name in info or name in row["audit"] for name in _REWARD_COMPONENTS):
        extension_audit = {}
        _audit_visual_reward(extension_audit, info, reward, expected_config=expected_config)
        if extension_audit.get("topple_eligibility_version", 1) != row["audit"].get("topple_eligibility_version", 1):
            raise CollectionError("late terminal changed topple eligibility mode")
        if not all(name in row["audit"] and name in extension_audit for name in _LEGACY_REWARD_COMPONENTS):
            raise CollectionError("late terminal changed reward accounting mode")
        if extension_audit["reward_topple_risk"]:
            raise CollectionError("late terminal extension cannot charge topple risk")
        if extension_audit.get("driving_reward_version", 1) != row["audit"].get("driving_reward_version", 1):
            raise CollectionError("late terminal changed driving reward version")
        if (extension_audit.get("driving_reward_version") == 2 and
                (extension_audit.get("reward_recovery", 0.0) or extension_audit.get('reward_landing', 0.0)
                 or extension_audit["reward_stall"]
                 or extension_audit["reward_progress"] or extension_audit["reward_refuel"])):
            raise CollectionError("late terminal cannot invent P2 gameplay rewards")
        if extension_audit.get("reward_air_balance", 0.0):
            raise CollectionError("late terminal extension cannot charge air balance cost")
        audit["pre_terminal_visual_reward_evidence"] = {
            name: row["audit"].get(name, 0.0 if name == "reward_topple_risk" else None)
            for name in (*_REWARD_COMPONENTS, *_VISUAL_MEASUREMENTS,
                "distance_m", "refuel_detected", "visual_reward_suppressed", "outcome_observation_captured_at",
                "refuel_detection_mode", "topple_detector_version", "topple_risk_confirmed",
                "topple_risk_persisting", "topple_risk_incident_confirmed", *_TOPPLE_V3_MEASUREMENTS, *_TOPPLE_V3_REASONS,
                "outcome_source_sequence_id", "outcome_stream_epoch", "outcome_observation_generation",
                "outcome_history_invalidations")}
        audit["pre_terminal_visual_reward_evidence"].update({
            name: row["audit"][name] for name in _TOPPLE_ELIGIBILITY_FIELDS if name in row["audit"]})
        audit["terminal_extension_components"] = {name: extension_audit[name] for name in _REWARD_COMPONENTS}
        audit.update(extension_audit)
        for name in _REWARD_COMPONENTS:
            audit[name] = row["audit"].get(name, 0.0) + extension_audit[name]
        if "reward_air_balance" in row["audit"] or "reward_air_balance" in extension_audit:
            audit["reward_air_balance"] = (row["audit"].get("reward_air_balance", 0.0)
                                           + extension_audit.get("reward_air_balance", 0.0))
        if "driving_reward_version" in row["audit"]:
            # Terminal overlay carries no new gameplay evidence; preserve the
            # measured gameplay provenance behind combined component totals.
            retained_driving = {name: row["audit"][name] for name in (*DRIVING_FIELDS, *_PROGRESS_FIELDS)}
            audit.update(retained_driving)
            audit["pre_terminal_visual_reward_evidence"].update(retained_driving)
            audit["pre_terminal_visual_reward_evidence"].update({
                name: row["audit"][name] for name in (
                    "reward_air_balance", "air_balance_phase", *_AIR_BALANCE_NUMERIC_FIELDS,
                    *_AIR_BALANCE_BOOL_FIELDS) if name in row["audit"]})
            audit["terminal_extension_components"]["reward_air_balance"] = extension_audit.get("reward_air_balance", 0.0)
            audit["terminal_extension_components"]["reward_recovery"] = extension_audit.get("reward_recovery", 0.0)
            audit['terminal_extension_components']['reward_landing'] = extension_audit['reward_landing']
        if row["audit"].get("reward_topple_risk", 0.0) < 0:
            for name in (*_TOPPLE_MEASUREMENTS, *_TOPPLE_V2_MEASUREMENTS,
                         *_TOPPLE_V3_MEASUREMENTS, *_TOPPLE_V3_REASONS,
                         "topple_detector_version", "topple_risk_confirmed", "topple_risk_persisting",
                         "topple_risk_incident_confirmed"):
                audit[name] = row["audit"].get(name)
        # Preserve an event measured in the preceding gameplay part as well.
        audit["refuel_detected"] = row["audit"].get("refuel_detected", False) or extension_audit["refuel_detected"]
        for name in ("refuel_event_timestamp", "refuel_minimum_increase", "refuel_confirmation_samples",
                     "refuel_confirmation_seconds", "refuel_source_sequence_id", "refuel_detection_mode",
                     "refuel_baseline_fraction", "refuel_minimum_sustained_fraction"):
            if extension_audit.get(name) is None and row["audit"].get(name) is not None:
                audit[name] = row["audit"][name]
    row.update(rewards=total, next_values=0.0, terminated=True, truncated=False, audit=audit)
    return info


def collect_rollout(
    trainer: PPOTrainer, env: RaceEnvironment, config: CollectorConfig | None = None,
    *, deadline: float | None = None, stop_event: threading.Event | None = None,
    clock: Callable[[], float] = time.monotonic, deterministic: bool = False,
) -> CollectedRollout:
    """Collect a complete stopped rollout, retaining every discarded attempt's count."""
    return _collect_stopped(trainer, env, config, deadline=deadline, stop_event=stop_event,
                            clock=clock, deterministic=deterministic, balance=None)


def evaluate_balanced(
    trainer: PPOTrainer, env: RaceEnvironment, config: CollectorConfig | None = None,
    *, deadline: float | None = None, stop_event: threading.Event | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> FrozenEvaluation:
    """Match cumulative action probabilities for one frozen race, without random draws.

    Each transition reports the selected action's original model log probability,
    not a sampling likelihood for the deterministic selector.
    """
    return _collect_stopped(trainer, env, config, deadline=deadline, stop_event=stop_event,
                            clock=clock, deterministic=True, balance=_ActionBalance())


def _collect_stopped(trainer, env, config, *, deadline, stop_event, clock, deterministic, balance):
    attempt = {"phase": "pre_reset", "completed_partial_steps": 0,
               "termination_reason": None, "halt_confirmed": False, "prior_error": None}
    qos_evidence = {}
    try:
        with collection_thread_qos() as qos_evidence:
            rollout = _collect_rollout(trainer, env, config, deadline=deadline, stop_event=stop_event,
                                       clock=clock, deterministic=deterministic, balance=balance, _attempt=attempt)
        # Restoration and its readback precede any batch reaching PPO.
        if qos_evidence.get("qos_restore_attempted") and not qos_evidence.get("qos_restore_verified"):
            raise CollectionError("collection thread scheduling priority restoration was not verified")
        rollout.metrics["collection_thread_qos"] = dict(qos_evidence)
        return rollout
    except BaseException as exc:
        # The wrapper also covers post-halt validation, tensor construction,
        # metrics and GC failures. No partially built batch escapes this boundary.
        # An adapter may reuse an exception object. Only this invocation's
        # context is authoritative; never inherit another attempt's annotation.
        context = dict(attempt)
        if context["prior_error"] is None and not context.get("halt_failed"):
            context["prior_error"] = _collection_error_summary(exc)
        try:
            exc.collection_failure = sanitize_collection_failure(context)
            exc.discarded_steps = context["completed_partial_steps"]
            exc.halt_confirmed = context["halt_confirmed"]
            diagnostics = getattr(exc, "collection_diagnostics", None)
            diagnostics = dict(diagnostics) if isinstance(diagnostics, dict) else {}
            diagnostics["collection_thread_qos"] = dict(qos_evidence)
            exc.collection_diagnostics = diagnostics
        except Exception:
            pass  # Diagnostics cannot replace the actual failure.
        raise


def _collect_rollout(
    trainer: PPOTrainer, env: RaceEnvironment, config: CollectorConfig | None = None,
    *, deadline: float | None = None, stop_event: threading.Event | None = None,
    clock: Callable[[], float] = time.monotonic, deterministic: bool = False,
    balance: _ActionBalance | None = None, _attempt: dict,
) -> CollectedRollout | FrozenEvaluation:
    """Collect one episode/cutoff from one unchanged categorical policy.

    Every return is preceded by a successful ``env.halt()``. An exception,
    cancellation, failed acknowledgement, or policy mutation discards the
    ENTIRE pending rollout. ``max_steps`` and time cutoffs are true collection
    truncations with a final pre-reset bootstrap. True terminals bootstrap zero.
    Wall-time bounds are checked between env calls; env calls must themselves
    have finite timeouts and independent pedal expiry.
    """
    if not isinstance(trainer, PPOTrainer):
        raise TypeError("trainer must be PPOTrainer")
    cfg = config if config is not None else CollectorConfig()
    if not isinstance(cfg, CollectorConfig):
        raise TypeError("config must be CollectorConfig")
    if type(deterministic) is not bool:
        raise TypeError("deterministic must be a boolean")
    selection: dict[str, Any] = {'deterministic': True} if deterministic else {}
    if balance is not None:
        if not deterministic:
            raise ValueError('probability matching is evaluation-only')
        selection['balance'] = balance
    if deadline is not None:
        deadline = _finite(deadline, "deadline")
    trainer.model.eval()
    expected_visual_config = getattr(getattr(env, "visual_reward", None), "config", None)
    stamp = _policy_stamp(trainer)
    rows: list[dict] = []
    started = clock()
    final_info: dict = {}
    cutoff_reason = None
    inference_times: list[float] = []
    ended = started
    halt_started = started
    timing_error: LiveTimingError | None = None
    collection_error: BaseException | None = None
    environment_metrics: dict = {}
    prepare_optimization_seconds: float | None = None
    maintenance_ready = False
    _attempt["phase"] = "pre_reset"

    def check_policy():
        if _policy_stamp(trainer) != stamp or trainer.model.training:
            raise CollectionError("policy changed during the on-policy rollout")

    def check_cancel():
        if stop_event is not None and stop_event.is_set():
            raise CollectionCancelled("collection cancelled; pending rollout discarded")

    def check_observation(info: dict):
        if ("game_state" in info or isinstance(env, LiveRaceEnv)) and info.get("game_state") != "gameplay":
            raise CollectionError("inference requires verified gameplay")
        if isinstance(env, LiveRaceEnv) and ('observation_captured_at' not in info or 'history_frame_sequence_ids' not in info):
            raise CollectionError('missing live frame evidence before inference')
        if 'history_frame_sequence_ids' in info or 'history_frame_timestamps' in info:
            _audit_observation({}, 'decision', info)
        if "observation_captured_at" not in info:
            return  # Non-device test adapters may omit provenance metadata.
        try:
            captured = _finite(info["observation_captured_at"], "observation_captured_at")
            maximum = _finite(info.get("max_frame_age_seconds", 0.05), "max_frame_age_seconds", positive=True)
        except ValueError as exc:
            raise CollectionError("invalid observation timing metadata") from exc
        if balance is not None and isinstance(env, LiveRaceEnv):
            latest = env.capture.latest(timeout=env.config.frame_timeout_seconds)
            if (latest.invalidations != info.get('history_invalidations')
                    or latest.generation != info.get('observation_generation')
                    or latest.reading.state != 'gameplay' or latest.valid_frames != 4
                    or not .9 <= latest.reading.state_confidence <= 1):
                raise CollectionError('invalidated history during frozen evaluation')
        age = clock() - captured
        if age < 0:
            raise CollectionError("observation is from an incompatible future clock before inference")
        if age >= maximum:
            raise LiveTimingError("observation is stale before inference")
        if info.get("history_valid_frames") != 4:
            raise CollectionError("live observation requires four genuine history frames")

    def sample(images, info):
        _attempt["phase"] = "inference"
        check_observation(info)
        before = clock()
        result = _sample(trainer, images, **selection)
        after = clock()
        inference_times.append((after - before) * 1000)
        return (*result, before, after)

    # Cyclic GC can stall Python inference and native-frame perception together.
    # Reference counting remains active; defer only automatic cyclic collection
    # for this bounded episode and its final halt. Retire an owned transport
    # before explicit reclamation so a paused reader cannot hold its frame lock
    # across GC. Never relax the physical stopped-state or worker-join guards.
    gc_was_enabled = gc.isenabled()
    halt_confirmed = False
    halt_processing_completed = False
    if gc_was_enabled:
        gc.disable()
    try:
        check_cancel()
        if deadline is not None and clock() >= deadline:
            raise CollectionCancelled("run deadline reached before reset")
        _attempt["phase"] = "reset"
        prepare_overlap = getattr(env, 'prepare_outcome_overlap', None)
        if callable(prepare_overlap):
            prepare_overlap()
        observation, reset_info = env.reset()
        _attempt["phase"] = "observation"
        if not isinstance(reset_info, dict):
            raise CollectionError("reset info must be a dictionary")
        reward_baseline = _reward_baseline(reset_info)
        check_cancel()
        check_policy()
        episode_started = clock()
        episode_deadline = episode_started + cfg.max_episode_seconds
        if deadline is not None:
            episode_deadline = min(episode_deadline, deadline)
        if clock() >= episode_deadline:
            raise CollectionCancelled("run deadline reached during reset")
        telemetry_dim = trainer.model.config.telemetry_dim
        window = trainer.model.config.telemetry_window
        history = None
        telemetry = None
        if window > 1:
            if not isinstance(observation, dict) or 'telemetry' in observation:
                raise CollectionError('recurrent history must come from the collector')
            history = np.zeros((window, telemetry_dim), dtype=np.float32)
        hill = HillHistory(trainer.course_memory) if trainer.course_memory is not None else None
        tracker: DrivingTelemetryTracker | None = None
        if telemetry_dim > 0 and (not isinstance(observation, dict) or "telemetry" not in observation):
            tracker_dim = TELEMETRY_V10_DIM if hill else telemetry_dim
            if tracker_dim not in SUPPORTED_TELEMETRY_DIMS:
                raise CollectionError(
                    f"built-in telemetry tracker supports {SUPPORTED_TELEMETRY_DIMS} features, not {telemetry_dim}")
            tracker = DrivingTelemetryTracker(dim=tracker_dim)
            telemetry = tracker.reset(reset_info)
            if hill is not None:
                history[-1, :tracker_dim] = telemetry
                history[-1, tracker_dim:] = hill.observe(reset_info, None)
            elif history is not None:
                history[-1] = telemetry
        current = _images(observation, trainer, telemetry=history if history is not None else telemetry)
        current_info = reset_info
        selected = sample(current, reset_info)
        for index in range(cfg.max_steps):
            check_cancel()
            check_policy()
            if clock() >= episode_deadline:
                if not rows:
                    raise CollectionCancelled("run deadline reached before first dispatch")
                rows[-1]["truncated"] = True
                cutoff_reason = "time_limit"
                break
            action, log_prob, value, entropy, inference_started, inference_completed = selected
            if balance is not None:
                check_observation(current_info)
            prepared_next = None

            def prepare_next(observation, metadata):
                nonlocal prepared_next
                if prepared_next is not None:
                    raise CollectionError('outcome callback invoked twice')
                check_cancel()
                check_policy()
                check_observation(metadata)
                images = _images(observation, trainer)
                check_observation(metadata)
                before = clock()
                output = _forward(trainer, images)
                after = clock()
                check_cancel()
                check_policy()
                prepared_next = (images, dict(metadata), output, before, after, observation)

            try:
                _attempt["phase"] = "action"
                # When causal telemetry is enabled, let step() finish its visual
                # measurement first so the next forward sees same-frame pose,
                # fuel, speed, and stall duration (CPU forward is ~1.3 ms).
                overlap_step = None if tracker is not None else getattr(env, 'step_with_outcome_callback', None)
                next_observation, reward, terminated, truncated, info = (
                    overlap_step(action, prepare_next) if callable(overlap_step) else env.step(action))
            except TerminalBeforeDispatch as extension:
                check_cancel()
                check_policy()
                if not rows:
                    raise CollectionError("late terminal has no previously executed action") from extension
                final_info = _extend_terminal(rows[-1], current_info, extension,
                                              expected_config=expected_visual_config)
                cutoff_reason = "terminal"
                break
            _attempt["phase"] = "outcome"
            check_cancel()
            check_policy()
            if not isinstance(info, dict):
                raise CollectionError("step info must be a dictionary")
            if current_info.get("stream_epoch") is not None and info.get("stream_epoch") != current_info["stream_epoch"]:
                raise CollectionError("action outcome crossed a stream boundary")
            executed = info.get("executed_action")
            if (info.get("action_accepted") is not True or isinstance(executed, bool)
                    or not isinstance(executed, Integral) or int(executed) != int(action)):
                raise CollectionError("sampled action lacks a matching accepted control receipt")
            if ("source_sequence_id" in current_info and "action_source_sequence_id" in info
                    and current_info["source_sequence_id"] != info["action_source_sequence_id"]):
                raise CollectionError("accepted action was tied to a different source observation")
            if type(terminated) is not bool or type(truncated) is not bool:
                raise CollectionError("terminal and truncation flags must be booleans")
            try:
                checked_reward = _finite(reward, "reward")
            except ValueError as exc:
                raise CollectionError("environment returned a nonfinite or invalid reward") from exc
            if tracker is not None and not terminated:
                if history is not None:
                    if any(info.get(k) != current_info.get(k) for k in (
                            'episode_id', 'observation_generation', 'history_invalidations')):
                        raise CollectionError('recurrent history crossed a source boundary')
                    if (info.get('source_sequence_id', -1) <= current_info.get('source_sequence_id', -1)
                            or not 0 < info.get('observation_captured_at', 0) - current_info.get('observation_captured_at', 0)
                            <= tracker.max_sample_gap_seconds):
                        raise CollectionError('recurrent history requires consecutive source observations')
                telemetry = tracker.update(int(action), info)
                if history is not None:
                    history[:-1] = history[1:]
                    history[-1, :tracker_dim] = telemetry
                    if hill is not None:
                        history[-1, tracker_dim:] = hill.observe(info, int(action))
            if prepared_next is None:
                following = _images(next_observation, trainer, telemetry=history if history is not None else telemetry)
            else:
                following, prepared_info, prepared_output, prepared_started, prepared_ended, prepared_observation = prepared_next
                if prepared_observation is not next_observation:
                    raise CollectionError('prepared inference belongs to another image object')
                for name in ('observation_captured_at', 'source_sequence_id', 'stream_epoch',
                             'observation_generation', 'history_invalidations', 'history_valid_frames',
                             'history_frame_timestamps', 'history_frame_sequence_ids',
                             'max_frame_age_seconds', 'episode_id', 'game_state'):
                    if prepared_info.get(name) != info.get(name):
                        raise CollectionError('prepared inference belongs to another outcome')
            last = index + 1 == cfg.max_steps
            timed_out = clock() >= episode_deadline
            if not terminated and not truncated and (last or timed_out):
                truncated = True
                cutoff_reason = "time_limit" if timed_out else "rollout_limit"
            elif terminated:
                cutoff_reason = "terminal"
            elif truncated:
                cutoff_reason = "environment_truncation"
            if terminated:
                next_value = 0.0
            elif truncated:
                _attempt["phase"] = "bootstrap"
                if prepared_next is None:
                    check_observation(info)
                    next_value = _value(trainer, following)
                else:
                    next_value_tensor = prepared_output[1]
                    if next_value_tensor.shape != (1,) or not bool(torch.isfinite(next_value_tensor).all()):
                        raise CollectionError('policy returned invalid bootstrap value')
                    next_value = float(next_value_tensor.item())
            else:
                # This one forward pass supplies both the bootstrap for this
                # transition and the categorical sample for the next tick.
                if prepared_next is None:
                    selected = sample(following, info)
                else:
                    _attempt['phase'] = 'inference'
                    # Only select an action after the prepared outcome survives truncation checks.
                    result = _sample(trainer, following, prepared_output=prepared_output, **selection)
                    after = clock()
                    inference_times.append((after-prepared_started)*1000)
                    selected = (*result, prepared_started, after)
                next_value = selected[2]
            _attempt["phase"] = "outcome"
            check_policy()
            audit = {"index": index, "action": int(action), "old_log_probability": log_prob,
                     "value": value, "reward": checked_reward, "next_value": next_value,
                     "terminated": terminated, "truncated": truncated,
                     "policy_version": stamp[0], "action_accepted": True,
                     "inference_started_at": inference_started, "inference_completed_at": inference_completed}
            if index == 0 and reward_baseline is not None:
                audit["reward_baseline"] = reward_baseline
            if history is not None:
                audit['decision_telemetry'] = current['telemetry'][-1].tolist()
                audit['telemetry_window_valid'] = min(window, index + 1)
            if 'game_state' in current_info:
                audit['decision_game_state'] = current_info['game_state']
            for prefix, metadata in (("decision", current_info), ("outcome", info)):
                _audit_observation(audit, prefix, metadata)
            for name in ("scheduled_at", "action_dispatched_at", "effective_input_at", "source_age_at_schedule_ms",
                         "action_interval_ms", "action_lease_expires_at", "distance_m",
                         "raw_distance_m", "distance_confidence", "control_wake_lateness_ms",
                         "prior_lease_remaining_at_ack_ms", "clock_offset_drift_seconds",
                         "outcome_age_at_selection_ms", "outcome_selection_to_reward_ms", "action_dispatch_to_ack_ms"):
                audit[name] = None if info.get(name) is None else _finite(info[name], name)
            if audit["scheduled_at"] is not None:
                audit["inference_completed_to_schedule_ms"] = (audit["scheduled_at"]-inference_completed)*1000
                audit["inference_completed_to_ack_ms"] = audit["inference_completed_to_schedule_ms"]
            if audit["action_dispatched_at"] is not None:
                audit["inference_completed_to_dispatch_ms"] = (audit["action_dispatched_at"]-inference_completed)*1000
            truncation_reason = info.get("truncation_reason")
            if truncation_reason is not None:
                if truncation_reason not in ("time_limit", "episode_time_limit", "rollout_limit", "environment_truncation",
                                             "distance_unreadable", "clock_renewal_margin"):
                    raise CollectionError("unknown truncation reason")
                audit["truncation_reason"] = truncation_reason
            expirations = info.get("lease_expirations")
            if expirations is not None and (type(expirations) is not int or expirations < 0):
                raise CollectionError("invalid lease-expiration provenance")
            audit["lease_expirations"] = expirations
            deferred = info.get("reward_deferred", False)
            if type(deferred) is not bool:
                raise CollectionError("reward_deferred must be an explicit boolean")
            deferred_seconds = _finite(info.get("reward_deferred_seconds", 0.0), "reward_deferred_seconds")
            # Reward deferral is collector provenance, so pass it into the
            # visual audit before eligibility is checked.  In particular, an
            # opt-in posture-only topple sample is valid only when the
            # distance measurement is explicitly deferred; inferring this
            # from a missing distance would allow forged or ambiguous rows.
            _audit_visual_reward(audit, {**info, "terminated": terminated,
                                         "reward_deferred": deferred,
                                         "reward_deferred_seconds": deferred_seconds},
                                 checked_reward, expected_config=expected_visual_config)
            posture_cost = (audit.get("topple_posture_only") is True
                            and math.isclose(
                                checked_reward,
                                audit.get("reward_topple_risk", 0.0) + audit.get("reward_air_balance", 0.0),
                                abs_tol=1e-8))
            if (deferred_seconds < 0 or (not deferred and deferred_seconds != 0)
                    or (deferred and (deferred_seconds == 0 or info.get("distance_m") is not None
                                      or checked_reward != 0 and not posture_cost or terminated))):
                raise CollectionError("deferred progress reward has inconsistent measurement provenance")
            audit.update(reward_deferred=deferred, reward_deferred_seconds=deferred_seconds)
            if rows and audit.get("driving_reward_version", 1) != rows[0]["audit"].get("driving_reward_version", 1):
                raise CollectionError("driving reward version changed within a rollout")
            if rows and audit.get("driving_reward_version") == 2:
                previous_audit = rows[-1]["audit"]
                if audit["driving_contiguous"]:
                    expected_delta = info["distance_m"] - previous_audit["distance_m"]
                    expected_dt = audit["outcome_observation_captured_at"] - previous_audit["outcome_observation_captured_at"]
                    if (not previous_audit["driving_evidence_eligible"]
                            or not math.isclose(audit["driving_distance_delta_m"], expected_delta, abs_tol=1e-8)
                            or not math.isclose(audit["driving_dt_seconds"], expected_dt, abs_tol=1e-8)):
                        raise CollectionError("P2 motion evidence disagrees with consecutive source observations")
                if (not math.isclose(audit['landing_bonus_episode_total'] - previous_audit['landing_bonus_episode_total'],
                                     audit['reward_landing'], abs_tol=1e-8)
                        or audit["progress_max_before_m"] != previous_audit["progress_max_distance_m"]
                        or audit["driving_recovery_total"] + 1e-9 < previous_audit["driving_recovery_total"]
                        or not math.isclose(audit["driving_recovery_total"] - previous_audit["driving_recovery_total"],
                                            audit["reward_recovery"], abs_tol=1e-8)):
                    raise CollectionError("P2 episode counters or frontier changed inconsistently")
            if rows and (("reward_progress" in rows[0]["audit"]) != ("reward_progress" in audit)):
                raise CollectionError("reward accounting mode changed within a rollout")
            rows.append({"observations": current if balance is None else None,
                         "actions": int(action), "rewards": checked_reward,
                         "values": value, "old_log_probs": log_prob, "next_values": next_value,
                         "terminated": terminated, "truncated": truncated, "entropy": entropy,
                         "audit": audit})
            _attempt["completed_partial_steps"] = len(rows)
            current, current_info, final_info = following, info, info
            if terminated or truncated:
                break
        _attempt["phase"] = "final_checks"
        check_cancel()
        check_policy()
        ended = clock()
    except BaseException as exc:
        collection_error = exc
        _attempt["prior_error"] = _collection_error_summary(exc)
        # Collector guards can fail outside env.step(). Preserve the current
        # observation before halt clears it or stopped frames replace history.
        # Evidence capture is best-effort and must retain the original failure.
        try:
            latch_failure = getattr(env, "latch_collection_failure", None)
            if callable(latch_failure):
                latch_failure(_attempt["phase"], exc)
        except BaseException:
            pass
        # Exceptions may be reused by an adapter; old halt context is not
        # evidence about this collection attempt.
        try:
            exc.collection_failure = None
        except Exception:
            pass
        if isinstance(exc, LiveTimingError):
            # Only this collector can confirm that its failed attempt has stopped
            # physical gameplay. Clear any prior annotation on reused exceptions.
            exc.halt_confirmed = False
            exc.collection_diagnostics = None
            timing_error = exc
        raise
    finally:
        try:
            # Failure here intentionally prevents any collected data being returned.
            # PPO must not start if physical pause/release could not be established.
            _attempt["termination_reason"] = cutoff_reason if collection_error is None else None
            halt_started = clock()
            try:
                env.halt()
                halt_confirmed = True
                _attempt["halt_confirmed"] = True
            except BaseException as exc:
                _attempt["halt_failed"] = True
                if isinstance(exc, LiveTimingError):
                    # A reused timing exception from halt cannot carry a previous
                    # attempt's successful acknowledgement into this failed halt.
                    exc.halt_confirmed = False
                # Halt remains the raised failure and blocks PPO/retry. Preserve the
                # preceding failure (or normal terminal/cutoff) before finally masks
                # it; no arbitrary message, exception name or traceback is exported.
                try:
                    exc.collection_failure = sanitize_collection_failure({
                        "prior_error": _collection_error_summary(collection_error),
                        "phase": _attempt["phase"], "completed_partial_steps": len(rows),
                        "termination_reason": cutoff_reason if collection_error is None else None,
                    })
                except Exception:
                    pass  # Diagnostic attachment cannot replace the halt failure.
                raise
            halt_seconds = max(0.0, clock() - halt_started)
            if collection_error is None:
                _attempt["phase"] = "post_halt"
                # Read the completed epoch once while automatic GC is disabled.
                # Later batch/metrics work must not touch a retired transport.
                read_metrics = getattr(env, "metrics", None)
                if callable(read_metrics):
                    measured = read_metrics()
                    if not isinstance(measured, dict):
                        raise CollectionError("environment metrics must be a dictionary")
                    environment_metrics = dict(measured)
                prepare_optimization = getattr(env, "prepare_optimization", None)
                if callable(prepare_optimization):
                    _attempt["phase"] = "prepare_optimization"
                    before = clock()
                    prepare_optimization()
                    prepare_optimization_seconds = max(0.0, clock()-before)
                # Retirement failures cannot reach this point or release a
                # usable rollout. Legacy offline adapters may have no hook.
                maintenance_ready = True
            if timing_error is not None:
                # A timing failure cannot mask concurrent parameter mutation.
                # Failed halt or changed policy prevents the retry annotation.
                check_policy()
                timing_error.discarded_steps = len(rows)
                timing_error.halt_confirmed = True
                # Diagnostics describe only the completed partial rows. They do
                # not turn the discarded attempt into learner data, and a metrics
                # reporting failure must not mask the original timing exception.
                diagnostics = {"completed_partial_steps": len(rows), "halt_seconds": halt_seconds}
                try:
                    diagnostics.update(_collection_measurements(rows, inference_times, env))
                except Exception as exc:
                    diagnostics["measurement_error_type"] = type(exc).__name__
                timing_error.collection_diagnostics = diagnostics
            halt_processing_completed = True
        finally:
            # Restore the caller's process-wide setting even if reset, halt,
            # policy validation, cancellation, or GC maintenance raises. A GC
            # maintenance failure must not replace an existing collector error.
            unwinding_error = collection_error is not None or not halt_processing_completed
            try:
                # Failed collections have not established clean transport
                # retirement; defer explicit GC to cleanup instead of freezing
                # a live producer/consumer inside stopped-state maintenance.
                if gc_was_enabled and halt_confirmed and maintenance_ready:
                    try:
                        gc.collect()
                    except BaseException:
                        if not unwinding_error:
                            raise
            finally:
                if gc_was_enabled:
                    gc.enable()
                else:
                    gc.disable()

    _attempt["phase"] = "post_halt"
    check_cancel()
    check_policy()
    mode = "deterministic" if deterministic else "stochastic"
    metrics = {
        "action_selection_mode": "balanced" if balance is not None else mode,
        "behavior_policy_version": stamp[0],
        "collected_steps": len(rows), "episode_return": sum(row["rewards"] for row in rows),
        "collection_seconds": max(0.0, ended - started),
        "episode_seconds": max(0.0, ended - episode_started), "halt_seconds": halt_seconds,
        "sampling_entropy_mean": sum(row["entropy"] for row in rows) / len(rows),
        "termination_reason": cutoff_reason, "halt_confirmed": True,
        "episode_complete": bool(rows[-1]["terminated"]),
        "reward_deferred_steps": sum(row["audit"]["reward_deferred"] for row in rows),
        **_collection_measurements(rows, inference_times, env, environment_metrics=environment_metrics),
    }
    if history is not None:
        metrics['telemetry_window'] = window
        metrics['telemetry_dim'] = telemetry_dim
        if tracker_dim == TELEMETRY_V10_DIM:
            from .telemetry import TELEMETRY_V10_FEATURE_NAMES
            latest = torch.tensor([row['audit']['decision_telemetry'] for row in rows], dtype=torch.float32)
            names = TELEMETRY_V10_FEATURE_NAMES + (MEMORY_NAMES if hill else ())
            metrics['valid_measurements'] = {name: int(latest[:, i].sum())
                for i, name in enumerate(names) if name.endswith('_valid')}
            if hill is not None:
                metrics.update(memory_races=hill.course.races, memory_sections=len(hill.approaches),
                               memory_hits=int(latest[:, names.index('section_known')].sum()),
                               ahead_hits=int(latest[:, names.index('ahead_known')].sum()),
                               rollback_sections=len(hill.rollbacks))
    if prepare_optimization_seconds is not None:
        metrics["prepare_optimization_seconds"] = prepare_optimization_seconds
    if rows and "reward_progress" in rows[0]["audit"]:
        metrics.update({name: sum(row["audit"][name] for row in rows) for name in _REWARD_COMPONENTS})
        if "reward_air_balance" in rows[0]["audit"]:
            metrics["reward_air_balance"] = sum(row["audit"].get("reward_air_balance", 0.0) for row in rows)
            metrics["air_steps"] = sum(1 for row in rows if row["audit"].get("airborne") is True)
            metrics["air_touchdown_events"] = sum(
                1 for row in rows if row["audit"].get("air_balance_phase") == "touchdown")
            metrics["air_touchdown_penalties"] = sum(
                1 for row in rows if (row["audit"].get("air_balance_touchdown_penalty") or 0.0) > 0.0)
        if "reward_recovery" in rows[0]["audit"]:
            metrics["reward_recovery"] = sum(row["audit"]["reward_recovery"] for row in rows)
            metrics['reward_landing'] = sum(row['audit']['reward_landing'] for row in rows)
            metrics['rollback_cost_steps'] = sum(row['audit']['driving_stall_reason'] == 'uphill_rollback'
                                                  and row['audit']['reward_stall'] < 0 for row in rows)
            metrics["successful_recoveries"] = sum(row["audit"]["reward_recovery"] > 0 for row in rows)
            metrics["held_pedal_stall_steps"] = sum(row["audit"].get("driving_stall_reason") == "held_pedal"
                                                     and row["audit"]["reward_stall"] < 0 for row in rows)
            metrics["inverted_cost_steps"] = sum(row["audit"].get("driving_stall_reason") in ('inverted', 'stationary_inversion')
                                                 and row["audit"]["reward_stall"] < 0 for row in rows)
        metrics["refuel_events_detected"] = sum(row["audit"]["refuel_detected"] for row in rows)
        visual_times = [row["audit"]["visual_measurement_ms"] for row in rows
                        if row["audit"].get("visual_measurement_ms") is not None]
        metrics["visual_measurement_p95_ms"] = float(np.percentile(visual_times, 95)) if visual_times else None
    for name in ("distance_m", "max_distance_m", "capture_hz", "control_hz",
                 "frame_age_p95_ms", "frame_age_p99_ms", "tick_interval_p95_ms",
                 "inference_p95_ms", "missed_ticks"):
        value = final_info.get(name)
        if value is not None:
            metrics[name] = _finite(value, name)
    # A time cutoff can be discovered after sampling the next policy action.
    # Keep audit flags aligned with the final, actual rollout boundary.
    for row in rows:
        row["audit"]["truncated"] = row["truncated"]
    transitions = tuple(row["audit"] for row in rows)
    if balance is not None:
        return FrozenEvaluation(metrics, transitions)
    batch = RolloutBatch(
        observations={name: torch.stack([row["observations"][name] for row in rows])
                      for name in trainer.model.config.observation_shapes},
        **{name: torch.tensor([row[name] for row in rows], dtype=dtype) for name, dtype in (
            ("actions", torch.int64), ("rewards", torch.float32), ("values", torch.float32),
            ("old_log_probs", torch.float32), ("next_values", torch.float32),
            ("terminated", torch.bool), ("truncated", torch.bool))},
        policy_version=stamp[0],
    )
    completed = (hill,) if hill is not None and metrics['episode_complete'] and not deterministic else ()
    return CollectedRollout(batch, metrics, transitions, completed)


def collect_training_batch(
    trainer: PPOTrainer, env: RaceEnvironment, config: BatchCollectionConfig,
    *, collector_config: CollectorConfig | None = None, deadline: float | None = None,
    stop_event: threading.Event | None = None, clock: Callable[[], float] = time.monotonic,
) -> CollectedRollout:
    """Collect bounded episode segments without changing the behavior policy.

    Every segment goes through the ordinary provenance/release/reset contract.
    No partial failed segment or earlier pending segment escapes on failure.
    Per-episode metrics remain separate: a combined batch is not one race.
    """
    if not isinstance(trainer, PPOTrainer) or not isinstance(config, BatchCollectionConfig):
        raise TypeError("trainer and config must be PPOTrainer and BatchCollectionConfig")
    cfg = collector_config if collector_config is not None else CollectorConfig()
    if not isinstance(cfg, CollectorConfig):
        raise TypeError("collector_config must be CollectorConfig")
    dtypes = trainer.model.config.observation_dtypes
    raw_bytes_per_step = sum(
        math.prod(shape) * (4 if dtypes[name] == torch.float32 else 1)
        for name, shape in trainer.model.config.observation_shapes.items()
    )
    hard_cap = config.finish_active_episode_max_steps or config.target_steps
    if raw_bytes_per_step * hard_cap > config.max_observation_bytes:
        raise ValueError("batch target exceeds the raw observation storage cap")
    started = clock()
    until = started + config.max_seconds
    if deadline is not None:
        until = min(until, _finite(deadline, "deadline"))
    trainer.model.eval()
    stamp = _policy_stamp(trainer)
    segments: list[CollectedRollout] = []
    count = 0

    def check_boundary():
        if _policy_stamp(trainer) != stamp or trainer.model.training:
            raise CollectionError("policy changed during the on-policy rollout")
        if stop_event is not None and stop_event.is_set():
            raise CollectionCancelled("batch cancelled; pending episodes discarded")
        if clock() >= until:
            raise CollectionCancelled("batch deadline reached; pending episodes discarded")

    try:
        while count < config.target_steps and len(segments) < config.max_episodes:
            check_boundary()
            remaining_cap = hard_cap - count
            segment = collect_rollout(
                trainer, env, CollectorConfig(min(cfg.max_steps, remaining_cap),
                                             cfg.max_episode_seconds),
                deadline=until, stop_event=stop_event, clock=clock,
            )
            # Keep ownership local until all boundary checks succeed. The last
            # row must mark the reset boundary so GAE cannot leak across races.
            segments.append(segment)
            count += segment.batch.size
            if (count > hard_cap or segment.batch.policy_version != stamp[0]
                    or segment.metrics.get("halt_confirmed") is not True
                    or not bool((segment.batch.terminated[-1] | segment.batch.truncated[-1]).item())):
                raise CollectionError("completed episode lacks frozen-policy halt/boundary evidence")
            check_boundary()
        check_boundary()
        batches = [segment.batch for segment in segments]
        merged = RolloutBatch(
            observations={name: torch.cat([batch.observations[name] for batch in batches])
                          for name in trainer.model.config.observation_shapes},
            **{name: torch.cat([getattr(batch, name) for batch in batches]) for name in (
                "actions", "rewards", "values", "old_log_probs", "next_values", "terminated", "truncated")},
            policy_version=stamp[0],
        )
        check_boundary()
        episode_metrics = [dict(segment.metrics, batch_episode_index=index)
                           for index, segment in enumerate(segments)]
        transitions = tuple(dict(row, index=row_index, batch_episode_index=index,
                                 episode_transition_index=row.get("index"))
                            for row_index, (index, row) in enumerate(
                                (index, row) for index, segment in enumerate(segments)
                                for row in segment.transitions))
        metrics = {
            "metric_scope": "multi_episode_batch", "collected_steps": count,
            "episodes_collected": len(segments), "episode_metrics": episode_metrics,
            "terminal_episodes": sum(bool(segment.batch.terminated[-1]) for segment in segments),
            "truncated_episodes": sum(bool(segment.batch.truncated[-1]) for segment in segments),
            "batch_target_steps": config.target_steps, "batch_target_reached": count >= config.target_steps,
            "batch_stop_reason": "target_steps" if count >= config.target_steps else "episode_limit",
            "batch_reward_sum": sum(segment.metrics["episode_return"] for segment in segments),
            "collection_seconds": max(0.0, clock()-started), "halt_confirmed": True,
            "action_selection_mode": "stochastic", "behavior_policy_version": stamp[0],
            "raw_observation_bytes": count*raw_bytes_per_step,
            "raw_observation_byte_cap": config.max_observation_bytes,
        }
        completed = tuple(h for segment in segments for h in segment.completed_histories)
        return CollectedRollout(merged, metrics, transitions, completed)
    except BaseException as exc:
        failed = sanitize_collection_failure(getattr(exc, "collection_failure", None))
        failed_partial = failed.get("completed_partial_steps") if failed else 0
        discarded = count + failed_partial if failed_partial is not None else None
        context = failed or {"prior_error": _collection_error_summary(exc), "phase": "post_halt",
                             "termination_reason": None, "halt_confirmed": bool(segments)}
        context["completed_partial_steps"] = discarded
        try:
            exc.collection_failure = sanitize_collection_failure(context)
            exc.discarded_steps = discarded
            exc.halt_confirmed = context["halt_confirmed"]
            diagnostics = getattr(exc, "collection_diagnostics", None)
            exc.collection_diagnostics = {
                **(diagnostics if isinstance(diagnostics, dict) else {}),
                "batch_completed_episodes_discarded": len(segments),
                "batch_completed_steps_discarded": count,
                "batch_failed_partial_steps": failed_partial,
                "batch_episode_metrics": [segment.metrics for segment in segments],
            }
        except Exception:
            pass
        raise


def _atomic_json(path: Path, value: dict) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(value, stream, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def run_training(
    trainer: PPOTrainer, env: RaceEnvironment, run_dir: str | Path,
    *, limits: TrainingLimits | None = None, collector_config: CollectorConfig | None = None,
    batch_config: BatchCollectionConfig | None = None,
    recorder: Any = None, stop_event: threading.Event | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Run a finite session; reset -> collect -> confirmed halt -> PPO -> save.

    Pass an already loaded PPOTrainer to resume, including restored RNG state.
    Fresh callers should seed Torch before creating the model; this function
    never resets a resumed RNG. Run directories must not contain prior status,
    events or checkpoint files. Existing model files are never overwritten.
    Exceptions persist a failed status, close the env, and propagate to the CLI.
    Limits apply to this invocation, independently of resumed learner counters.
    Confirmed-halt LiveTimingError attempts may be reset and retried under one
    invocation-wide retry budget. Their partial rows never reach PPO, logs of
    accepted transitions, or checkpoints. All other collection errors are fatal.
    """
    if not isinstance(trainer, PPOTrainer):
        raise TypeError("trainer must be PPOTrainer")
    bound = limits if limits is not None else TrainingLimits()
    cfg = collector_config if collector_config is not None else CollectorConfig()
    if not isinstance(bound, TrainingLimits) or not isinstance(cfg, CollectorConfig):
        raise TypeError("limits and collector_config must use their configuration dataclasses")
    if batch_config is not None and not isinstance(batch_config, BatchCollectionConfig):
        raise TypeError("batch_config must be BatchCollectionConfig or None")
    directory = Path(run_dir).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("status.json", "events.jsonl", "checkpoint-initial.pt", "checkpoint-latest.pt"):
        if (directory / name).exists():
            raise FileExistsError(f"run directory already contains {name}; use a new run directory")
    if any(directory.glob("checkpoint-policy-*.pt")):
        raise FileExistsError("run directory contains immutable policy checkpoints; use a new run directory")
    if recorder is not None and not callable(getattr(recorder, "on_ppo_update", None)):
        raise TypeError("recorder must expose on_ppo_update")
    started = clock()
    initial_counters = {name: getattr(trainer, name) for name in (
        "policy_version", "optimizer_steps", "rollouts_processed", "transitions_processed")}
    state: dict[str, Any] = {
        "schema_version": 1, "status": "starting", "training_started": False,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "limits": asdict(bound), "collector": asdict(cfg), "initial_counters": initial_counters,
        "training_batch": asdict(batch_config) if batch_config is not None else None,
        "updates_completed": 0, "transitions_collected": 0, "last_checkpoint": None,
        "discarded_rollouts": 0, "collection_retries": 0,
        "failed_collection_attempts": 0, "discarded_completed_steps": 0,
        "durable_checkpoint": None,
        "immutable_checkpoints": [],
        "checkpoint_retention": {
            "mode": "all_completed_policies" if batch_config is not None else "initial_and_latest",
            "maximum_policy_files": bound.max_updates + 1 if batch_config is not None else 2,
            "estimated_payload_bytes_per_policy": 3 * sum(
                value.numel() * value.element_size() for value in trainer.model.parameters()),
            "estimate_scope": "model plus two Adam moments; serialization, buffers and RNG add overhead",
        },
        "device": trainer.device, "environment_class": type(env).__name__,
        "source_validation": "Environment adapter is responsible for live provenance and readiness",
    }
    original_observer = trainer.observer
    collection_metrics: dict = {}

    def observer(owner, batch, metrics):
        combined = {**metrics, **collection_metrics}
        failures = []
        callbacks = []
        if recorder is not None:
            callbacks.append(recorder.on_ppo_update)
        if original_observer is not None and original_observer not in callbacks:
            callbacks.append(original_observer)
        for callback in callbacks:
            try:
                callback(owner, batch, dict(combined))
            except Exception as exc:
                failures.append(type(exc).__name__)
        if failures:
            raise RuntimeError("diagnostic observer failed after committed update")

    def publish(status: str, **values):
        state.update(status=status, elapsed_seconds=max(0.0, clock() - started), **values)
        state["learner_counters"] = {name: getattr(trainer, name) for name in initial_counters}
        _atomic_json(directory / "status.json", state)

    def event(event_name: str, /, **values):
        payload = {"event": event_name, "elapsed_seconds": max(0.0, clock() - started), **values}
        with (directory / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(payload, allow_nan=False) + "\n")
            stream.flush()

    def save_checkpoint(name: str) -> Path:
        if batch_config is None:
            checkpoint = trainer.save_checkpoint(directory / name)
        else:
            # A KL guard can reject every optimizer minibatch, retaining the
            # policy version while advancing rollout counters. Preserve that
            # completed attempt separately rather than overwrite its weights.
            destination = directory / f"checkpoint-policy-{trainer.policy_version}.pt"
            if destination.exists():
                destination = directory / (
                    f"checkpoint-policy-{trainer.policy_version}-rollout-{trainer.rollouts_processed}.pt")
            checkpoint = trainer.save_checkpoint(
                destination, overwrite=False)
        # Update only after successful atomic publication. If identity readback
        # fails, retain the new counters with an explicitly absent hash.
        # A later write failure must not label the old file with new counters.
        state["durable_checkpoint"] = {
            "path": str(checkpoint.resolve()), "sha256": None,
            "learner_counters": {key: getattr(trainer, key) for key in initial_counters},
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        state["last_checkpoint"] = str(checkpoint.resolve())
        with checkpoint.open("rb") as stream:
            state["durable_checkpoint"]["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        if batch_config is not None:
            state["immutable_checkpoints"].append(dict(state["durable_checkpoint"]))
            # Keep the familiar filenames as aliases while durable evidence and
            # evaluation plans refer to exclusive policy-version paths. A failed
            # alias write cannot erase the newly published immutable checkpoint.
            alias = directory / name
            descriptor, temporary = tempfile.mkstemp(prefix=name + ".", suffix=".link", dir=directory)
            os.close(descriptor)
            Path(temporary).unlink()
            try:
                os.link(checkpoint, temporary)
                os.replace(temporary, alias)
                directory_fd = os.open(directory, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            finally:
                Path(temporary).unlink(missing_ok=True)
        return checkpoint

    def record_failed_collection(exc: BaseException, *, retry: bool = False,
                                 context: dict | None = None) -> dict:
        failure = sanitize_collection_failure(
            context if context is not None else getattr(exc, "collection_failure", None))
        # Every attempted collection goes through the collector wrapper. Missing
        # context from a third-party replacement remains explicitly unknown.
        failure = failure or {"prior_error": _collection_error_summary(exc), "phase": "unknown",
                              "completed_partial_steps": None, "termination_reason": None,
                              "halt_confirmed": False}
        state["failed_collection_attempts"] += 1
        state["discarded_rollouts"] += 1  # Compatibility: now includes all failure kinds.
        count = failure["completed_partial_steps"]
        if count is not None:
            state["discarded_completed_steps"] += count
        else:
            state["discarded_attempts_unknown_steps"] = state.get("discarded_attempts_unknown_steps", 0) + 1
        summary = _collection_error_summary(exc)
        discarded = {
            "rollout_index": state["updates_completed"], "policy_version": attempt_stamp[0],
            **summary, **failure, "discarded_steps": count,
            "failed_collection_attempts": state["failed_collection_attempts"],
            "discarded_rollouts": state["discarded_rollouts"],
            "collection_retries": state["collection_retries"], "retry_scheduled": retry,
            "diagnostics": getattr(exc, "collection_diagnostics", None),
        }
        state["last_failed_collection"] = discarded
        event("failed_collection", **discarded)
        event("collection_discarded", **discarded)  # Existing consumers keep working.
        publish("collection_discarded", last_discard=discarded)
        return discarded

    trainer.observer = observer
    error: BaseException | None = None
    final_status = "completed"
    try:
        publish("starting")
        save_checkpoint("checkpoint-initial.pt")
        event("run_started", initial_counters=initial_counters)
        while state["updates_completed"] < bound.max_updates:
            update_index = state["updates_completed"]
            if stop_event is not None and stop_event.is_set():
                final_status = "stopped"
                state["stop_reason"] = "cancelled"
                break
            remaining = bound.max_transitions - state["transitions_collected"]
            if remaining <= 0 or clock() >= started + bound.max_seconds:
                state["stop_reason"] = "transition_limit" if remaining <= 0 else "time_limit"
                break
            publish("collecting", rollout_index=update_index)
            attempt_stamp = _policy_stamp(trainer)
            try:
                if batch_config is None:
                    rollout = collect_rollout(
                        trainer, env, CollectorConfig(min(cfg.max_steps, remaining), cfg.max_episode_seconds),
                        deadline=started + bound.max_seconds, stop_event=stop_event, clock=clock,
                    )
                else:
                    effective_target = min(batch_config.target_steps, remaining)
                    effective_cap = (min(batch_config.finish_active_episode_max_steps, remaining)
                                     if batch_config.finish_active_episode_max_steps is not None else None)
                    rollout = collect_training_batch(
                        trainer, env, replace(batch_config, target_steps=effective_target,
                                              finish_active_episode_max_steps=effective_cap),
                        collector_config=cfg, deadline=started + bound.max_seconds,
                        stop_event=stop_event, clock=clock,
                    )
            except BaseException as exc:
                cancelled = stop_event is not None and stop_event.is_set()
                expired = clock() >= started + bound.max_seconds
                timing_retry_eligible = (isinstance(exc, LiveTimingError)
                                         and getattr(exc, "halt_confirmed", False) is True
                                         and _policy_stamp(trainer) == attempt_stamp)
                retry = (timing_retry_eligible and state["collection_retries"] < bound.max_collection_retries
                         and not cancelled and not expired)
                if retry:
                    state["collection_retries"] += 1
                record_failed_collection(exc, retry=retry)
                if not timing_retry_eligible:
                    raise
                if cancelled:
                    final_status = "stopped"
                    state["stop_reason"] = "cancelled"
                    break
                if expired:
                    state["stop_reason"] = "time_limit"
                    break
                if not retry:
                    state["stop_reason"] = "collection_retry_limit"
                    raise
                prepare_retry = getattr(env, "prepare_timing_retry", None)
                if callable(prepare_retry):
                    prepare_retry()
                continue  # Reset afresh using the SAME policy and update index.
            collection_metrics = rollout.metrics
            cancelled_before_update = stop_event is not None and stop_event.is_set()
            deadline_before_update = clock() >= started + bound.max_seconds
            if cancelled_before_update or deadline_before_update:
                record_failed_collection(CollectionCancelled("cancelled or deadline before update"), context={
                    "phase": "post_halt", "completed_partial_steps": rollout.batch.size,
                    "termination_reason": rollout.metrics.get("termination_reason"),
                    "halt_confirmed": True, "prior_error": {"error_type": "CollectionCancelled", "reason": "cancelled"},
                })
                final_status = "stopped"
                state["stop_reason"] = "cancelled_before_update" if cancelled_before_update else "deadline_before_update"
                break
            state["transitions_collected"] += rollout.batch.size
            for transition in rollout.transitions:
                event("transition", rollout_index=update_index, **transition)
            for episode_metrics in collection_metrics.get("episode_metrics", ()):
                event("episode_collected", rollout_index=update_index, **episode_metrics)
            event("rollout_collected", **collection_metrics)
            publish("updating", last_rollout=collection_metrics)
            behavior_checkpoint = dict(state["durable_checkpoint"])
            result = trainer.update(rollout.batch)
            if trainer.course_memory is not None and result['updated']:
                for completed in rollout.completed_histories:
                    trainer.course_memory = trainer.course_memory.with_episode(completed)
                result['memory_races_after_update'] = trainer.course_memory.races
            # Re-export updated weights to ONNX Runtime while gameplay is halted
            # so tick 0 of the next race never stalls on CoreML compilation.
            get_or_sync_onnx_runner(trainer, _policy_stamp(trainer))
            state["updates_completed"] += 1
            state["training_started"] = state["training_started"] or result["updated"]
            state["last_update"] = result
            # Atomic checkpoint publication is already guaranteed by PPOTrainer.
            save_checkpoint("checkpoint-latest.pt")
            if batch_config is not None:
                result["behavior_checkpoint"] = behavior_checkpoint
                result["completed_checkpoint"] = dict(state["durable_checkpoint"])
            event("update_completed", **result, **collection_metrics)
            publish("checkpointed")
            boundary = consume_reward_boundary(directory, state)
            if boundary and boundary.get("accepted") is True:
                state["reward_boundary_request_id"] = boundary["request_id"]
                state["reward_boundary_receipt"] = boundary
                state["stop_reason"] = "planned_reward_revision"
                event("reward_boundary_consumed", **boundary)
                final_status = "stopped"
                break
            if boundary:
                # Invalid/premature requests remain diagnostic, never a failed
                # collection and never permission to interrupt active driving.
                state["reward_boundary_request_check"] = boundary
        else:
            state["stop_reason"] = "update_limit"
    except CollectionCancelled:
        final_status = "stopped"
        state["stop_reason"] = "collection_cancelled_or_deadline"
    except BaseException as exc:
        error = exc
        final_status = "stopped" if isinstance(exc, KeyboardInterrupt) else "failed"
        state["error"] = {"type": type(exc).__name__, "phase": state["status"],
                          "message": "Run interrupted; inspect phase, learner counters and last checkpoint."}
    finally:
        trainer.observer = original_observer
        try:
            env.close()
            state["environment_closed"] = True
        except BaseException as exc:
            state["environment_closed"] = False
            state["cleanup_error"] = {"type": type(exc).__name__, "message": "Environment cleanup could not be confirmed."}
            final_status = "failed"
            if error is None:
                error = exc
        publish(final_status)
        event("run_finished", status=final_status, updates_completed=state["updates_completed"],
              stop_reason=state.get("stop_reason"),
              reward_boundary_request_id=state.get("reward_boundary_request_id"),
              transitions_collected=state["transitions_collected"], environment_closed=state["environment_closed"],
              discarded_rollouts=state["discarded_rollouts"], collection_retries=state["collection_retries"],
              failed_collection_attempts=state["failed_collection_attempts"],
              discarded_completed_steps=state["discarded_completed_steps"],
              durable_checkpoint=state["durable_checkpoint"])
    if error is not None:
        raise error
    return state


__all__ = ["RaceEnvironment", "CollectionError", "CollectionCancelled", "CollectorConfig",
           "BatchCollectionConfig", "TrainingLimits", "CollectedRollout", "collect_rollout",
           "collect_training_batch", "run_training", "FrozenEvaluation", "evaluate_balanced"]
