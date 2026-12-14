"""Fit an offline Objective A forecast of future weak-detector occupancy.

The target is not collision risk, time to impact, human truth, or an action. Five frozen
perception outputs through recorded row ``t`` predict each lane's blocked detector channel
in depth cells 0 and 1 at row ``t + 5``. Recorded actions affect the recording, but are
never predictor inputs.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .perception import (
    _load_perception_dataset,
    _PerceptionDataset,
    _save_new_checkpoint,
    load_perception_checkpoint,
)

MODEL_TYPE = "dawn_subway_hazard_forecast"
CHECKPOINT_VERSION = 1
HISTORY_STEPS = 5
FORECAST_STEPS = 5
# features.py orders depth 0 as immediate and depth 1 as close. Do not reverse these.
NEAR_DEPTHS = (0, 1)
FEATURE_DIM = 3 + 3 * 6 * 4 + 1 + 3
HIDDEN_DIM = 16
BATCH_SIZE = 64
EXPERIMENT = "objective_a_future_detector_occupancy"
LABEL_SOURCE = {
    "kind": "future_weak_detector_occupancy_not_verified_truth",
    "features": "frozen perception probabilities at recorded rows t-4 through t",
    "target": "any blocked channel in depth cells 0 and 1 at recorded row t+5, per lane",
    "not_predicted": ["actions", "collision_risk", "time_to_impact", "human_ground_truth"],
}


@dataclass(frozen=True)
class _Windows:
    sequences: np.ndarray
    targets: np.ndarray
    persistence: np.ndarray
    history_rows: np.ndarray
    target_rows: np.ndarray

    def __len__(self) -> int:
        return len(self.target_rows)


class HazardForecastGRU(nn.Module):
    """Map a frozen-output sequence to three blocked-occupancy logits."""

    def __init__(self) -> None:
        super().__init__()
        self.gru = nn.GRU(FEATURE_DIM, HIDDEN_DIM, batch_first=True)
        self.head = nn.Linear(HIDDEN_DIM, 3)

    def forward(self, sequence: Tensor) -> Tensor:
        output, _ = self.gru(sequence)
        return self.head(output[:, -1])


def _make_windows(
    features: np.ndarray,
    grid: np.ndarray,
    episodes: list[dict[str, Any]],
) -> _Windows:
    """Build only windows whose history and target stay inside one listed episode."""
    features = np.asarray(features, dtype=np.float32)
    grid = np.asarray(grid)
    if features.ndim != 2 or features.shape[1] != FEATURE_DIM:
        raise ValueError(f"Frozen features must have shape (N, {FEATURE_DIM})")
    if grid.shape != (len(features), 3, 6, 4) or grid.dtype != np.bool_:
        raise ValueError("Weak grid labels must be boolean with shape (N, 3, 6, 4)")
    histories: list[np.ndarray] = []
    targets: list[int] = []
    for episode in episodes:
        start = int(episode["row_start"])
        stop = int(episode["row_stop"])
        for anchor in range(start + HISTORY_STEPS - 1, stop - FORECAST_STEPS):
            histories.append(np.arange(anchor - HISTORY_STEPS + 1, anchor + 1, dtype=np.int64))
            targets.append(anchor + FORECAST_STEPS)
    if not histories:
        return _Windows(
            sequences=np.empty((0, HISTORY_STEPS, FEATURE_DIM), dtype=np.float32),
            targets=np.empty((0, 3), dtype=np.float32),
            persistence=np.empty((0, 3), dtype=np.float32),
            history_rows=np.empty((0, HISTORY_STEPS), dtype=np.int64),
            target_rows=np.empty(0, dtype=np.int64),
        )
    history_rows = np.stack(histories)
    target_rows = np.asarray(targets, dtype=np.int64)
    sequences = features[history_rows]
    target = grid[target_rows][:, :, NEAR_DEPTHS, 0].any(axis=2).astype(np.float32)
    current_grid = features[history_rows[:, -1], 3:75].reshape(-1, 3, 6, 4)
    persistence = current_grid[:, :, NEAR_DEPTHS, 0].max(axis=2)
    return _Windows(sequences, target, persistence, history_rows, target_rows)


def _brier_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, Any]:
    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    if targets.ndim != 2 or targets.shape[1] != 3 or predictions.shape != targets.shape:
        raise ValueError("Brier inputs must have matching shapes (N, 3)")
    if not len(targets):
        raise ValueError("Brier metrics require supported rows")
    if not np.isfinite(targets).all() or not np.isfinite(predictions).all():
        raise ValueError("Brier inputs must be finite")
    if np.any((targets < 0) | (targets > 1)) or np.any((predictions < 0) | (predictions > 1)):
        raise ValueError("Brier inputs must be probabilities in [0, 1]")
    errors = np.square(predictions - targets)
    return {
        "rows": len(targets),
        "per_lane_brier": errors.mean(axis=0).tolist(),
        "pooled_brier": float(errors.mean()),
        "per_lane_positives": targets.sum(axis=0, dtype=np.int64).tolist(),
    }


def _extract_features(model: nn.Module, screens: np.ndarray) -> np.ndarray:
    parts: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(screens), BATCH_SIZE):
            pixels = torch.as_tensor(screens[start:start + BATCH_SIZE], dtype=torch.uint8)
            output = model(pixels)
            features = torch.cat((
                torch.softmax(output["lane_logits"], dim=1),
                torch.sigmoid(output["grid_logits"]).reshape(len(pixels), -1),
                torch.sigmoid(output["roof_logits"]),
                torch.sigmoid(output["ramp_logits"]),
            ), dim=1)
            if not bool(torch.isfinite(features).all().item()):
                raise FloatingPointError("Frozen perception produced non-finite features")
            parts.append(features.cpu().numpy())
    result = np.concatenate(parts).astype(np.float32, copy=False)
    if result.shape != (len(screens), FEATURE_DIM):
        raise ValueError("Frozen perception output shape is incompatible")
    return result


def _episode_hashes(episodes: list[dict[str, Any]]) -> set[str]:
    hashes: set[str] = set()
    for episode in episodes:
        digest = episode.get("sha256") if isinstance(episode, dict) else None
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("Episode split lacks valid content hashes")
        if digest in hashes:
            raise ValueError("Duplicate episode content within a split")
        hashes.add(digest)
    return hashes


def _all_episodes(data: _PerceptionDataset) -> list[dict[str, Any]]:
    return sorted(
        [*data.split["train_episodes"], *data.split["validation_episodes"]],
        key=lambda episode: episode["row_start"],
    )


def _audit_original(data: _PerceptionDataset, metadata: dict[str, Any]) -> dict[str, Any]:
    if data.observation != metadata.get("observation"):
        raise ValueError("Observation metadata mismatch for frozen checkpoint")
    if data.split != metadata.get("split"):
        raise ValueError("Original training split mismatch for frozen checkpoint")
    train = data.split["train_episodes"]
    validation = data.split["validation_episodes"]
    train_hashes = _episode_hashes(train)
    validation_hashes = _episode_hashes(validation)
    if train_hashes & validation_hashes:
        raise ValueError("Original train and validation episode content overlap")
    cursor = 0
    for episode in _all_episodes(data):
        if episode["row_start"] != cursor or episode["row_stop"] <= cursor:
            raise ValueError("Original split has a row gap or overlap")
        cursor = episode["row_stop"]
    if cursor != len(data.screens):
        raise ValueError("Original split does not cover every dataset row")
    return {
        "observation_match": True,
        "original_split_match": True,
        "train_episodes": len(train),
        "validation_episodes": len(validation),
        "train_validation_content_overlap": 0,
        "train_validation_row_overlap": 0,
    }


def _audit_external(
    data: _PerceptionDataset,
    observation: dict[str, Any],
    original_split: dict[str, Any],
) -> dict[str, Any]:
    if data.observation != observation:
        raise ValueError("Observation metadata mismatch for external test")
    train_hashes = _episode_hashes(original_split["train_episodes"])
    validation_hashes = _episode_hashes(original_split["validation_episodes"])
    train_overlap: list[int | str] = []
    validation_overlap: list[int | str] = []
    for episode in _all_episodes(data):
        if episode["sha256"] in train_hashes:
            train_overlap.append(episode["id"])
        if episode["sha256"] in validation_hashes:
            validation_overlap.append(episode["id"])
    if train_overlap or validation_overlap:
        raise ValueError("External test episode content overlap with original train or validation")
    return {
        "observation_match": True,
        "episodes": len(_all_episodes(data)),
        "original_train_content_overlap": train_overlap,
        "original_validation_content_overlap": validation_overlap,
    }


def _fit(model: HazardForecastGRU, sequences: np.ndarray, targets: np.ndarray, *, epochs: int, seed: int) -> dict[str, Any]:
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    inputs = torch.as_tensor(sequences, dtype=torch.float32)
    truth = torch.as_tensor(targets, dtype=torch.float32)
    rng = np.random.default_rng(seed)
    optimizer_steps = 0
    final_loss = 0.0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(inputs))
        total_loss = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            selected = torch.as_tensor(order[start:start + BATCH_SIZE], dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(inputs[selected]), truth[selected])
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(f"Non-finite training loss in epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer_steps += 1
            total_loss += float(loss.item()) * len(selected)
        final_loss = total_loss / len(order)
    model.eval()
    return {
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "optimizer_steps": optimizer_steps,
        "final_train_loss": final_loss,
    }


def _probabilities(model: HazardForecastGRU, sequences: np.ndarray) -> np.ndarray:
    parts: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(sequences), BATCH_SIZE):
            batch = torch.as_tensor(sequences[start:start + BATCH_SIZE], dtype=torch.float32)
            parts.append(torch.sigmoid(model(batch)).numpy())
    return np.concatenate(parts)


def _latest_only(sequences: np.ndarray) -> np.ndarray:
    # A one-step GRU never trains the recurrent weights. Match the temporal model's unroll count.
    return np.repeat(sequences[:, -1:, :], HISTORY_STEPS, axis=1)


def _comparison(
    temporal: HazardForecastGRU,
    latest_only: HazardForecastGRU,
    windows: _Windows,
) -> dict[str, Any]:
    temporal_probabilities = _probabilities(temporal, windows.sequences)
    latest_probabilities = _probabilities(latest_only, _latest_only(windows.sequences))
    return {
        "supported_rows": len(windows),
        "models": {
            "temporal": _brier_metrics(windows.targets, temporal_probabilities),
            "latest_only": _brier_metrics(windows.targets, latest_probabilities),
            "persistence": _brier_metrics(windows.targets, windows.persistence),
        },
    }


def train_hazard_forecast(
    dataset: str | Path,
    checkpoint: str | Path,
    output_checkpoint: str | Path,
    *,
    test: str | Path | None = None,
    epochs: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit fixed-epoch predictors on original train windows and return strict JSON data."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    output = Path(output_checkpoint)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing model: {output}")
    started = time.perf_counter()
    data = _load_perception_dataset(Path(dataset))
    frozen, metadata = load_perception_checkpoint(checkpoint, device="cpu")
    frozen.requires_grad_(False)
    split_audit = _audit_original(data, metadata)
    features = _extract_features(frozen, data.screens)
    train_windows = _make_windows(features, data.grid, data.split["train_episodes"])
    validation_windows = _make_windows(features, data.grid, data.split["validation_episodes"])
    if not len(train_windows) or not len(validation_windows):
        raise ValueError("Original train and validation both require supported forecast windows")

    # The same initialization, parameters, targets, and shuffle isolate sequence history.
    torch.manual_seed(seed)
    temporal = HazardForecastGRU()
    temporal_training = _fit(temporal, train_windows.sequences, train_windows.targets, epochs=epochs, seed=seed)
    torch.manual_seed(seed)
    latest_only = HazardForecastGRU()
    latest_training = _fit(
        latest_only, _latest_only(train_windows.sequences), train_windows.targets, epochs=epochs, seed=seed
    )
    validation = _comparison(temporal, latest_only, validation_windows)

    test_report: dict[str, Any] | None = None
    if test is not None:
        test_data = _load_perception_dataset(Path(test))
        external_audit = _audit_external(test_data, data.observation, data.split)
        test_features = _extract_features(frozen, test_data.screens)
        test_windows = _make_windows(test_features, test_data.grid, _all_episodes(test_data))
        if not len(test_windows):
            raise ValueError("External test requires supported forecast windows")
        test_report = {
            "dataset": str(test),
            "split_audit": external_audit,
            **_comparison(temporal, latest_only, test_windows),
        }

    training = {
        "epochs": epochs,
        "seed": seed,
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam",
        "learning_rate": 1e-3,
        "gradient_clip_norm": 1.0,
        "train_supported_rows": len(train_windows),
        "temporal": temporal_training,
        "latest_only": latest_training,
        "latest_only_input": "repeat last frozen output for all five steps",
        "same_capacity": temporal_training["parameters"] == latest_training["parameters"],
    }
    report: dict[str, Any] = {
        "experiment": EXPERIMENT,
        "label_source": LABEL_SOURCE,
        "dataset": str(dataset),
        "perception_checkpoint": str(checkpoint),
        "saved_checkpoint": str(output),
        "device": "cpu",
        "history_steps": HISTORY_STEPS,
        "forecast_steps": FORECAST_STEPS,
        "near_depth_indices": list(NEAR_DEPTHS),
        "feature_layout": {
            "lane_probabilities": [0, 3],
            "grid_probabilities": [3, 75],
            "roof_probability": [75, 76],
            "ramp_probabilities": [76, 79],
        },
        "split": data.split,
        "split_audit": split_audit,
        "training": training,
        "validation": validation,
        "wall_seconds": time.perf_counter() - started,
    }
    if test_report is not None:
        report["test"] = test_report
    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "model_type": MODEL_TYPE,
        "temporal_state": {name: value.detach().cpu() for name, value in temporal.state_dict().items()},
        "latest_only_state": {name: value.detach().cpu() for name, value in latest_only.state_dict().items()},
        "metadata": {
            "experiment": EXPERIMENT,
            "label_source": LABEL_SOURCE,
            "observation": data.observation,
            "split": data.split,
            "perception_checkpoint": str(checkpoint),
            "history_steps": HISTORY_STEPS,
            "forecast_steps": FORECAST_STEPS,
            "near_depth_indices": list(NEAR_DEPTHS),
            "training": training,
            "validation": validation,
            "test": test_report,
        },
    }
    _save_new_checkpoint(output, payload)
    report["wall_seconds"] = time.perf_counter() - started
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--test")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    report = train_hazard_forecast(
        args.dataset,
        args.checkpoint,
        args.output,
        test=args.test,
        epochs=args.epochs,
        seed=args.seed,
    )
    print(json.dumps(report, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
