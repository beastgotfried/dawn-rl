"""Compare frozen perception checkpoints on new recordings without training.

Scores measure agreement with rule-detector labels. They do not measure human truth or
gameplay performance. Every new episode must have different raw screen content from every
training and validation episode in every checkpoint.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import torch

from dawn_rl.subway.perception import (
    METRIC_NAMES,
    SubwayPerceptionCNN,
    _binary_scores,
    _load_perception_dataset,
    _PerceptionDataset,
    load_perception_checkpoint,
)

BATCH_SIZE = 32
BARRIER_NAMES = METRIC_NAMES[:3]


def _episodes(data: _PerceptionDataset) -> list[dict[str, Any]]:
    return [*data.split["train_episodes"], *data.split["validation_episodes"]]


def _checkpoint_hashes(metadata: dict[str, Any], path: Path) -> set[str]:
    split = metadata.get("split")
    if not isinstance(split, dict):
        raise ValueError(f"Checkpoint split lacks episode content hashes: {path}")
    hashes: set[str] = set()
    for name in ("train_episodes", "validation_episodes"):
        episodes = split.get(name)
        if not isinstance(episodes, list) or not episodes:
            raise ValueError(f"Checkpoint split lacks episode content hashes: {path}")
        for episode in episodes:
            digest = episode.get("sha256") if isinstance(episode, dict) else None
            if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError(f"Checkpoint split lacks episode content hashes: {path}")
            hashes.add(digest)
    return hashes


def _grid_metrics(
    truth: np.ndarray, predictions: np.ndarray
) -> tuple[dict[str, dict[str, float | int | None]], dict[str, list[dict[str, float | int | None]]]]:
    cell_metrics = {
        name: _binary_scores(truth[:, :, :, channel], predictions[:, :, :, channel])
        for channel, name in enumerate(METRIC_NAMES[:4])
    }
    lane_metrics: dict[str, list[dict[str, float | int | None]]] = {}
    for channel, name in enumerate(METRIC_NAMES[1:3], start=1):
        lane_metrics[name] = [
            _binary_scores(
                truth[:, lane, :, channel].any(axis=1),
                predictions[:, lane, :, channel].any(axis=1),
            )
            for lane in range(3)
        ]
    return cell_metrics, lane_metrics


def _predict_all(
    model: SubwayPerceptionCNN, data: _PerceptionDataset, device: torch.device
) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {name: [] for name in ("lane", "grid", "roof", "ramp")}
    with torch.no_grad():
        for start in range(0, len(data.screens), BATCH_SIZE):
            screens = torch.as_tensor(data.screens[start : start + BATCH_SIZE], device=device)
            output = model(screens)
            for name in parts:
                logits = output[f"{name}_logits"].cpu().numpy()
                if not np.isfinite(logits).all():
                    raise ValueError(f"Nonfinite {name} predictions")
                parts[name].append(logits)
    return {name: np.concatenate(batches) for name, batches in parts.items()}


def _candidate_report(
    path: Path,
    model: SubwayPerceptionCNN,
    data: _PerceptionDataset,
    device: torch.device,
) -> dict[str, Any]:
    logits = _predict_all(model, data, device)
    grid_predictions = logits["grid"] >= 0
    metrics, lane_metrics = _grid_metrics(data.grid, grid_predictions)
    metrics["roof"] = _binary_scores(data.roof, logits["roof"][:, 0] >= 0)
    metrics["ramp"] = _binary_scores(data.ramp, logits["ramp"] >= 0)
    confident = data.confident
    predicted_lane = logits["lane"].argmax(axis=1)
    correct = int(((predicted_lane == data.lane) & confident).sum())
    confident_rows = int(confident.sum())
    return {
        "id": path.stem,
        "path": str(path),
        "lane_accuracy": correct / confident_rows if confident_rows else None,
        "lane_confident_rows": confident_rows,
        "lane_target_counts": np.bincount(data.lane[confident], minlength=3).tolist(),
        "lane_prediction_counts": np.bincount(predicted_lane[confident], minlength=3).tolist(),
        "metrics": metrics,
        "jump_roll_by_lane": lane_metrics,
    }


def evaluate(
    dataset: str | Path, checkpoints: list[str | Path], device: str = "cpu"
) -> dict[str, Any]:
    """Return a read-only evaluation over every dataset row."""
    paths = [Path(path) for path in checkpoints]
    if not paths:
        raise ValueError("At least one perception checkpoint is required")
    data = _load_perception_dataset(Path(dataset))
    episodes = _episodes(data)
    new_hashes = {episode["sha256"] for episode in episodes}
    dev = torch.device(device)
    loaded: list[tuple[Path, SubwayPerceptionCNN]] = []
    for path in paths:
        model, metadata = load_perception_checkpoint(path, device=dev)
        if metadata.get("observation") != data.observation:
            raise ValueError(f"Observation metadata mismatch for checkpoint: {path}")
        if new_hashes & _checkpoint_hashes(metadata, path):
            raise ValueError(f"Screen episode content overlap with checkpoint training or validation: {path}")
        loaded.append((path, model))

    barrier_episodes = {
        name: sum(
            bool(data.grid[episode["row_start"] : episode["row_stop"], :, :, channel].any())
            for episode in episodes
        )
        for channel, name in enumerate(BARRIER_NAMES)
    }
    return {
        "evaluation": "rule_detector_agreement_not_human_truth_or_gameplay",
        "dataset": {
            "path": str(dataset),
            "rows": len(data.screens),
            "episodes": len(episodes),
            "confident_rows": int(data.confident.sum()),
            "episodes_with_barrier_positive": barrier_episodes,
        },
        "device": str(dev),
        "candidates": [_candidate_report(path, model, data, dev) for path, model in loaded],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args(argv)
    report = evaluate(args.dataset, args.checkpoints, device=args.device)
    print(json.dumps(report, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
