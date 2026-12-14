"""Offline perception evaluation uses new episodes and preserves detector-label limits."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from dawn_rl.subway.perception import (
    CHECKPOINT_VERSION,
    MODEL_TYPE,
    OBSERVATION_SHAPE,
    SubwayPerceptionCNN,
)
from scripts.subway_perception_eval import _grid_metrics, evaluate

ROOT = Path(__file__).parents[1]
OBSERVATION = {
    "control_hz": 10.0,
    "crop_top_fraction": 0.0,
    "crop_bottom_fraction": 0.0,
    "mask_overlay_band": None,
    "obs_width": 84,
    "obs_height": 120,
    "frame_stack": 4,
}


def _dataset(path: Path) -> dict[str, np.ndarray]:
    steps = (7, 7, 7, 7, 7)
    count = sum(steps)
    screens = np.zeros((count, 12, 120, 84), dtype=np.uint8)
    for episode in range(5):
        screens[episode * 7 : (episode + 1) * 7] = episode + 1
    telemetry = np.zeros((count, 83), dtype=np.float32)
    telemetry[:, 0] = 1.0
    telemetry[-1, :3] = [0.0, 1.0, 0.0]
    grid = np.zeros((count, 3, 6, 4), dtype=np.float32)
    grid[0, 0, 0, 0] = 1.0
    grid[14, 2, 5, 0] = 1.0
    grid[1, 1, 2, 1] = 1.0
    telemetry[:, 6:78] = grid.reshape(count, 72)
    confident = np.ones(count, dtype=bool)
    confident[-1] = False
    arrays = {
        "screens": screens,
        "telemetry": telemetry,
        "actions": np.zeros(count, dtype=np.int64),
        "on_roof": np.zeros(count, dtype=bool),
        "ramp_visible": np.zeros((count, 3), dtype=bool),
        "roof_gap_depth": np.full(count, -1, dtype=np.int16),
        "visual_confident": confident,
        "observation_meta": np.asarray(json.dumps(OBSERVATION)),
    }
    np.savez(path, **arrays)
    path.with_suffix(".json").write_text(
        json.dumps({"episodes": [{"episode": f"new-{index}", "steps": length} for index, length in enumerate(steps, 1)]}),
        encoding="utf-8",
    )
    return arrays


def _checkpoint(
    path: Path,
    *,
    observation: dict | None = None,
    split: dict | None = None,
    roof_logit: float = -2.0,
) -> None:
    model = SubwayPerceptionCNN()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.lane_head.bias.copy_(torch.tensor([0.0, 1.0, 0.0]))
        model.grid_head.bias.fill_(-2.0)
        model.roof_head.bias.fill_(roof_logit)
        model.ramp_head.bias.fill_(-2.0)
    metadata = {
        "observation": OBSERVATION if observation is None else observation,
        "split": split if split is not None else {
            "train_episodes": [{"id": "old-train", "sha256": "1" * 64}],
            "validation_episodes": [{"id": "old-validation", "sha256": "2" * 64}],
        },
        "label_source": {"kind": "weak_detectors_not_verified_truth"},
    }
    torch.save({
        "checkpoint_version": CHECKPOINT_VERSION,
        "model_type": MODEL_TYPE,
        "observation_shape": list(OBSERVATION_SHAPE),
        "model_state": model.state_dict(),
        "metadata": metadata,
    }, path)


def test_cli_compares_all_rows_with_strict_json_and_read_only_inputs(tmp_path: Path) -> None:
    dataset = tmp_path / "new.npz"
    first = tmp_path / "a.pt"
    second = tmp_path / "b.pt"
    _dataset(dataset)
    _checkpoint(first)
    _checkpoint(second, roof_logit=2.0)
    inputs = [dataset, dataset.with_suffix(".json"), first, second]
    before = {path: path.read_bytes() for path in inputs}
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT / "src"),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    completed = subprocess.run(
        [
            sys.executable, str(ROOT / "scripts/subway_perception_eval.py"),
            "--dataset", str(dataset), "--checkpoints", str(first), str(second), "--device", "cpu",
        ],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert len(completed.stdout.strip().splitlines()) == 1
    report = json.loads(completed.stdout)
    assert report["evaluation"] == "rule_detector_agreement_not_human_truth_or_gameplay"
    assert report["dataset"] == {
        "path": str(dataset),
        "rows": 35,
        "episodes": 5,
        "confident_rows": 34,
        "episodes_with_barrier_positive": {"blocked": 2, "jump": 1, "roll": 0},
    }
    assert [candidate["id"] for candidate in report["candidates"]] == ["a", "b"]
    assert [candidate["path"] for candidate in report["candidates"]] == [str(first), str(second)]
    a, b = report["candidates"]
    assert a["lane_accuracy"] == 0.0
    assert a["lane_confident_rows"] == 34
    assert a["lane_target_counts"] == [34, 0, 0]
    assert a["lane_prediction_counts"] == [0, 34, 0]
    assert a["metrics"]["coin"] == {
        "precision": None, "recall": None, "f1": None, "positives": 0, "predictions": 0,
    }
    assert a["metrics"]["roof"]["predictions"] == 0
    assert b["metrics"]["roof"]["predictions"] == 35
    assert b["metrics"]["roof"]["recall"] is None
    assert len(a["jump_roll_by_lane"]["jump"]) == 3
    assert len(a["jump_roll_by_lane"]["roll"]) == 3
    assert all(path.read_bytes() == before[path] for path in inputs)


@pytest.mark.parametrize("split_name", ["train_episodes", "validation_episodes"])
def test_rejects_renamed_episode_content_in_either_checkpoint_split(
    tmp_path: Path, split_name: str,
) -> None:
    dataset = tmp_path / "new.npz"
    arrays = _dataset(dataset)
    good = tmp_path / "good.pt"
    bad = tmp_path / "bad.pt"
    _checkpoint(good)
    pixels = np.ascontiguousarray(arrays["screens"][:7])
    digest = hashlib.sha256(memoryview(pixels).cast("B")).hexdigest()
    split = {
        "train_episodes": [{"id": "old-train", "sha256": "1" * 64}],
        "validation_episodes": [{"id": "old-validation", "sha256": "2" * 64}],
    }
    split[split_name] = [{"id": "renamed", "sha256": digest}]
    _checkpoint(bad, split=split)
    with pytest.raises(ValueError, match="content overlap"):
        evaluate(dataset, [good, bad])


def test_rejects_incompatible_observation_metadata(tmp_path: Path) -> None:
    dataset = tmp_path / "new.npz"
    _dataset(dataset)
    checkpoint = tmp_path / "wrong-metadata.pt"
    _checkpoint(checkpoint, observation={**OBSERVATION, "control_hz": 5.0})
    with pytest.raises(ValueError, match="Observation metadata mismatch"):
        evaluate(dataset, [checkpoint])


def test_jump_lane_metrics_collapse_depth_without_merging_lanes() -> None:
    truth = np.zeros((2, 3, 6, 4), dtype=bool)
    predictions = np.zeros_like(truth)
    truth[0, 0, 0, 1] = True
    truth[0, 0, 1, 1] = True
    truth[1, 1, 0, 1] = True
    predictions[0, 0, 0, 1] = True
    cell_metrics, lane_metrics = _grid_metrics(truth, predictions)
    assert cell_metrics["jump"]["positives"] == 3
    assert cell_metrics["jump"]["predictions"] == 1
    assert cell_metrics["jump"]["recall"] == pytest.approx(1 / 3)
    assert lane_metrics["jump"][0]["precision"] == 1.0
    assert lane_metrics["jump"][0]["recall"] == 1.0
    assert lane_metrics["jump"][1]["precision"] is None
    assert lane_metrics["jump"][1]["recall"] == 0.0
