"""Immutable native-training episodes and action-conditioned survival targets."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

SCHEMA = "dawn_rl.subway.episode_experience"
SCHEMA_VERSION = 1
SURVIVAL_HORIZONS_SECONDS = (0.5, 1.0, 3.0, 5.0, 10.0, 20.0)
_ARRAY_FIELDS = (
    "screens", "telemetry", "requested_actions", "action_masks", "old_log_probs", "values",
    "rewards_before_crash_attribution", "observation_times_seconds", "final_next_screen",
    "on_roof", "ramp_visible", "roof_gap_depth",
)
_TEXT_FIELDS = ("schema", "source", "start_context", "termination_reason", "final_screen_state")
_INT_FIELDS = ("schema_version", "crash_backdate_steps", "policy_version")
_REQUIRED = set(_ARRAY_FIELDS + _TEXT_FIELDS + _INT_FIELDS) | {
    "final_elapsed_seconds", "control_hz", "failure_confirmed", "observation_metadata",
}
_SCREEN_STATES = {"gameplay", "results", "revive", "high_score", "title", "unknown"}
_METADATA_KEYS = {
    "control_hz", "crop_top_fraction", "crop_bottom_fraction", "mask_overlay_band",
    "obs_width", "obs_height", "frame_stack",
}


def _text(data: Mapping[str, Any], name: str) -> str:
    value = np.asarray(data[name])
    if value.shape != () or value.dtype.kind != "U":
        raise ValueError(f"{name} must be a Unicode scalar")
    result = str(value.item())
    if not result:
        raise ValueError(f"{name} must not be empty")
    return result


def _integer(data: Mapping[str, Any], name: str) -> int:
    value = np.asarray(data[name])
    if value.shape != () or value.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer scalar")
    return int(value.item())


def _number(data: Mapping[str, Any], name: str) -> float:
    value = np.asarray(data[name])
    if value.shape != () or value.dtype.kind not in "fiu" or not np.isfinite(value.item()):
        raise ValueError(f"{name} must be a finite numeric scalar")
    return float(value.item())


def _validate(data: Mapping[str, Any]) -> None:
    missing = _REQUIRED - set(data)
    if missing:
        raise ValueError(f"Missing episode fields: {sorted(missing)}")
    if _text(data, "schema") != SCHEMA or _integer(data, "schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported episode schema or version")
    if _text(data, "source") != "native_train":
        raise ValueError("Only native training episodes are supported")
    if _text(data, "start_context") not in {"from_results", "unverified"}:
        raise ValueError("Unknown episode start context")
    arrays = {name: np.asarray(data[name]) for name in _ARRAY_FIELDS}
    screens = arrays["screens"]
    if screens.dtype != np.uint8 or screens.ndim != 4 or screens.shape[1] != 12 or min(screens.shape) < 1:
        raise ValueError("screens must have shape (N, 12, H, W) and dtype uint8")
    n, _, height, width = screens.shape
    expected = {
        "telemetry": (n, 83), "requested_actions": (n,), "action_masks": (n, 5),
        "old_log_probs": (n,), "values": (n,), "rewards_before_crash_attribution": (n,),
        "observation_times_seconds": (n,), "final_next_screen": (12, height, width),
        "on_roof": (n,), "ramp_visible": (n, 3), "roof_gap_depth": (n,),
    }
    for name, shape in expected.items():
        if arrays[name].shape != shape:
            raise ValueError(f"{name} has shape {arrays[name].shape}, expected {shape}")
    if arrays["final_next_screen"].dtype != np.uint8:
        raise ValueError("final_next_screen must have dtype uint8")
    for name in ("action_masks", "on_roof", "ramp_visible"):
        if arrays[name].dtype != np.bool_:
            raise ValueError(f"{name} must have boolean dtype")
    if np.any(arrays["old_log_probs"] > 0):
        raise ValueError("old_log_probs cannot be positive")
    for name in ("telemetry", "old_log_probs", "values", "rewards_before_crash_attribution"):
        if arrays[name].dtype.kind != "f" or not np.isfinite(arrays[name]).all():
            raise ValueError(f"{name} must contain finite floats")
    actions = arrays["requested_actions"]
    if actions.dtype.kind not in "iu" or np.any((actions < 0) | (actions >= 5)):
        raise ValueError("requested_actions must contain integers in [0, 4]")
    if not arrays["action_masks"][np.arange(n), actions].all():
        raise ValueError("Every requested action must be allowed by its action mask")
    gaps = arrays["roof_gap_depth"]
    if gaps.dtype.kind not in "iu" or np.any((gaps < -1) | (gaps > 2)):
        raise ValueError("roof_gap_depth must contain -1 or a depth in [0, 2]")
    times = arrays["observation_times_seconds"]
    if times.dtype.kind != "f" or not np.isfinite(times).all() or np.any(times < 0) or np.any(np.diff(times) < 0):
        raise ValueError("observation_times_seconds must be finite and monotonic")
    end = _number(data, "final_elapsed_seconds")
    if end < float(times[-1]):
        raise ValueError("final_elapsed_seconds precedes a pre-action observation")
    if _number(data, "control_hz") <= 0:
        raise ValueError("control_hz must be positive")
    for name in ("crash_backdate_steps", "policy_version"):
        if _integer(data, name) < 0:
            raise ValueError(f"{name} must not be negative")
    confirmed = np.asarray(data["failure_confirmed"])
    if confirmed.shape != () or confirmed.dtype != np.bool_:
        raise ValueError("failure_confirmed must be a boolean scalar")
    state, reason = _text(data, "final_screen_state"), _text(data, "termination_reason")
    if state not in _SCREEN_STATES:
        raise ValueError(f"Unknown final_screen_state: {state}")
    if reason != ("safety_truncation" if state == "gameplay" else state):
        raise ValueError("Termination reason does not match the final screen")
    if bool(confirmed.item()) != (state in {"revive", "results"}):
        raise ValueError("failure_confirmed is inconsistent with terminal evidence")
    try:
        metadata = json.loads(_text(data, "observation_metadata"))
    except json.JSONDecodeError as error:
        raise ValueError("observation_metadata is not valid JSON") from error
    if not isinstance(metadata, dict) or not _METADATA_KEYS <= set(metadata):
        raise ValueError("observation_metadata lacks required observation settings")
    try:
        dimensions = tuple(metadata[name] for name in ("obs_width", "obs_height", "frame_stack"))
        if any(type(value) is not int for value in dimensions):
            raise ValueError("Observation dimensions must be integers")
        metadata_hz = float(metadata["control_hz"])
        crops = tuple(float(metadata[name]) for name in ("crop_top_fraction", "crop_bottom_fraction"))
        mask = metadata["mask_overlay_band"]
        if mask is not None and (not isinstance(mask, list) or len(mask) != 2):
            raise ValueError("mask_overlay_band must be null or a pair")
        mask_values = () if mask is None else tuple(float(value) for value in mask)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid observation_metadata values") from error
    if dimensions != (width, height, 4) or not np.isfinite(metadata_hz):
        raise ValueError("observation_metadata does not match screen shapes")
    if metadata_hz != _number(data, "control_hz"):
        raise ValueError("observation_metadata control_hz mismatch")
    if not np.isfinite(crops + mask_values).all() or any(not 0 <= value < 1 for value in crops) or sum(crops) >= 1:
        raise ValueError("Invalid observation crop fractions")
    if mask_values and not 0 <= mask_values[0] < mask_values[1] <= 1:
        raise ValueError("Invalid observation mask band")


def _episode_id(data: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for name in ("screens", "requested_actions"):
        value = np.ascontiguousarray(data[name])
        digest.update(f"{name}:{value.dtype}:{value.shape}".encode())
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def save_episode(
    directory: str | Path,
    *,
    screens: Any, telemetry: Any, requested_actions: Any, action_masks: Any,
    old_log_probs: Any, values: Any, rewards_before_crash_attribution: Any,
    observation_times_seconds: Any, final_elapsed_seconds: float, final_next_screen: Any,
    termination_reason: str, final_screen_state: str, crash_backdate_steps: int,
    control_hz: float, policy_version: int, observation_metadata: Mapping[str, Any],
    on_roof: Any, ramp_visible: Any, roof_gap_depth: Any, start_context: str = "unverified",
) -> Path:
    """Atomically save one episode without replacing an existing content ID."""
    data = {
        "schema": np.asarray(SCHEMA), "schema_version": np.asarray(SCHEMA_VERSION, dtype=np.int64),
        "source": np.asarray("native_train"), "screens": np.asarray(screens),
        "start_context": np.asarray(start_context),
        "telemetry": np.asarray(telemetry, dtype=np.float32),
        "requested_actions": np.asarray(requested_actions),
        "action_masks": np.asarray(action_masks),
        "old_log_probs": np.asarray(old_log_probs, dtype=np.float32),
        "values": np.asarray(values, dtype=np.float32),
        "rewards_before_crash_attribution": np.asarray(rewards_before_crash_attribution, dtype=np.float32),
        "observation_times_seconds": np.asarray(observation_times_seconds, dtype=np.float64),
        "final_elapsed_seconds": np.asarray(final_elapsed_seconds, dtype=np.float64),
        "final_next_screen": np.asarray(final_next_screen),
        "termination_reason": np.asarray(termination_reason),
        "final_screen_state": np.asarray(final_screen_state),
        "crash_backdate_steps": np.asarray(crash_backdate_steps),
        "control_hz": np.asarray(control_hz, dtype=np.float64),
        "policy_version": np.asarray(policy_version),
        "observation_metadata": np.asarray(json.dumps(dict(observation_metadata), sort_keys=True)),
        "failure_confirmed": np.asarray(final_screen_state in {"revive", "results"} and termination_reason == final_screen_state),
        "on_roof": np.asarray(on_roof), "ramp_visible": np.asarray(ramp_visible),
        "roof_gap_depth": np.asarray(roof_gap_depth),
    }
    _validate(data)
    data["requested_actions"] = data["requested_actions"].astype(np.int64, copy=False)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"episode-{_episode_id(data)}.npz"
    fd, temporary = tempfile.mkstemp(prefix=".episode-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o444)
        try:
            os.link(temporary, path)
        except FileExistsError:
            if not path.is_file() or path.is_symlink():
                raise
            with np.load(path, allow_pickle=False) as existing:
                if set(existing.files) != set(data) or any(
                    not np.array_equal(existing[key], value) for key, value in data.items()
                ):
                    raise FileExistsError(f"Conflicting episode evidence: {path}")
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return path


def load_episode(path: str | Path) -> dict[str, Any]:
    """Read and validate one archive with pickle disabled; arrays are read-only."""
    with np.load(Path(path), allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    _validate(data)
    if Path(path).stem.startswith("episode-") and Path(path).stem != f"episode-{_episode_id(data)}":
        raise ValueError("Episode identity does not match recorded frames and actions")
    result: dict[str, Any] = dict(data)
    for name in _ARRAY_FIELDS:
        result[name].setflags(write=False)
    for name in _TEXT_FIELDS:
        result[name] = _text(data, name)
    for name in _INT_FIELDS:
        result[name] = _integer(data, name)
    for name in ("final_elapsed_seconds", "control_hz"):
        result[name] = _number(data, name)
    result["failure_confirmed"] = bool(data["failure_confirmed"].item())
    result["observation_metadata"] = json.loads(_text(data, "observation_metadata"))
    return result


def survival_targets(
    observation_times_seconds: Any,
    final_elapsed_seconds: float,
    *,
    confirmed_failure: bool,
    horizons_seconds: Sequence[float] = SURVIVAL_HORIZONS_SECONDS,
) -> np.ndarray:
    """Return one (step, horizon) target matrix for the requested action at each step.

    A target is 1 only when the episode observed the full horizon. At or after a confirmed
    failure it is 0. At or after a censoring boundary it is -1. Thus exact boundaries are
    failures only with confirmed terminal evidence; they never count as demonstrated survival.
    """
    times = np.asarray(observation_times_seconds, dtype=np.float64)
    horizons = np.asarray(horizons_seconds, dtype=np.float64)
    end = float(final_elapsed_seconds)
    if times.ndim != 1 or not times.size or not np.isfinite(times).all() or np.any(times < 0):
        raise ValueError("observation_times_seconds must be a nonempty finite vector")
    if np.any(np.diff(times) < 0) or not np.isfinite(end) or end < float(times[-1]):
        raise ValueError("Invalid monotonic times or episode end")
    if horizons.ndim != 1 or not horizons.size or not np.isfinite(horizons).all() or np.any(horizons <= 0):
        raise ValueError("horizons_seconds must contain positive finite values")
    if not isinstance(confirmed_failure, (bool, np.bool_)):
        raise ValueError("confirmed_failure must be boolean")
    survived = times[:, None] + horizons[None, :] < end
    return np.where(survived, 1, 0 if confirmed_failure else -1).astype(np.int8)
