"""Offline hazard forecasts preserve temporal and episode boundaries."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from dawn_rl.subway.features import _DEPTH_BANDS_540x1200
from dawn_rl.subway.hazard_forecast import (
    CHECKPOINT_VERSION,
    FEATURE_DIM,
    MODEL_TYPE,
    _audit_external,
    _brier_metrics,
    _latest_only,
    _make_windows,
    train_hazard_forecast,
)
from dawn_rl.subway.perception import (
    CHECKPOINT_VERSION as PERCEPTION_VERSION,
    MODEL_TYPE as PERCEPTION_MODEL_TYPE,
    OBSERVATION_SHAPE,
    SubwayPerceptionCNN,
    _load_perception_dataset,
)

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


def _dataset(
    path: Path,
    steps: tuple[int, ...] = (12, 9, 11, 13, 12),
    *,
    episode_offset: int = 0,
) -> dict[str, np.ndarray]:
    count = sum(steps)
    screens = np.zeros((count, 12, 120, 84), dtype=np.uint8)
    telemetry = np.zeros((count, 83), dtype=np.float32)
    telemetry[:, 1] = 1.0
    row = 0
    for episode, length in enumerate(steps):
        for local in range(length):
            screens[row] = episode_offset + episode + 1
            screens[row, 0, 0, 0] = local
            telemetry[row, 6:78] = np.zeros((3, 6, 4), dtype=np.float32).reshape(-1)
            grid = telemetry[row, 6:78].reshape(3, 6, 4)
            grid[0, 0, 0] = float(local % 4 == 0)
            grid[1, 1, 0] = float(local % 5 == 0)
            grid[2, 5, 0] = 1.0
            row += 1
    arrays = {
        "screens": screens,
        "telemetry": telemetry,
        "actions": np.arange(count, dtype=np.int64) % 5,
        "on_roof": np.zeros(count, dtype=bool),
        "ramp_visible": np.zeros((count, 3), dtype=bool),
        "roof_gap_depth": np.full(count, -1, dtype=np.int16),
        "visual_confident": np.ones(count, dtype=bool),
        "observation_meta": np.asarray(json.dumps(OBSERVATION)),
    }
    np.savez(path, **arrays)
    path.with_suffix(".json").write_text(
        json.dumps({"episodes": [
            {"episode": f"{path.stem}-{index}", "steps": length}
            for index, length in enumerate(steps)
        ]}),
        encoding="utf-8",
    )
    return arrays


def _checkpoint(
    path: Path,
    dataset: Path,
    *,
    observation: dict | None = None,
    split: dict | None = None,
) -> None:
    data = _load_perception_dataset(dataset)
    model = SubwayPerceptionCNN()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.grid_head.bias.fill_(-2.0)
    torch.save({
        "checkpoint_version": PERCEPTION_VERSION,
        "model_type": PERCEPTION_MODEL_TYPE,
        "observation_shape": list(OBSERVATION_SHAPE),
        "model_state": model.state_dict(),
        "metadata": {
            "observation": data.observation if observation is None else observation,
            "split": data.split if split is None else split,
            "label_source": {"kind": "weak_detectors_not_verified_truth"},
        },
    }, path)


def _assert_finite_json(value) -> None:
    if isinstance(value, dict):
        for child in value.values():
            _assert_finite_json(child)
    elif isinstance(value, list):
        for child in value:
            _assert_finite_json(child)
    elif isinstance(value, float):
        assert math.isfinite(value)


def test_windows_use_only_past_rows_and_nearest_two_depths() -> None:
    assert _DEPTH_BANDS_540x1200[:2] == ((618, 670), (572, 618))
    features = np.broadcast_to(
        np.arange(32, dtype=np.float32)[:, None], (32, FEATURE_DIM)
    ).copy()
    current_grid = np.zeros((32, 3, 6, 4), dtype=np.float32)
    current_grid[:, 0, 0, 0] = 0.2
    current_grid[:, 0, 1, 0] = 0.7
    current_grid[:, 0, 5, 0] = 1.0
    features[:, 3:75] = current_grid.reshape(32, 72)
    grid = np.zeros((32, 3, 6, 4), dtype=bool)
    for target in (9, 10, 11, 30, 31):
        grid[target, 0, 0, 0] = True
        grid[target, 1, 1, 0] = True
        grid[target, 2, 2, 0] = True
    episodes = [
        {"row_start": 0, "row_stop": 12},
        {"row_start": 12, "row_stop": 21},
        {"row_start": 21, "row_stop": 32},
    ]

    windows = _make_windows(features, grid, episodes)

    assert windows.history_rows.tolist() == [
        [0, 1, 2, 3, 4],
        [1, 2, 3, 4, 5],
        [2, 3, 4, 5, 6],
        [21, 22, 23, 24, 25],
        [22, 23, 24, 25, 26],
    ]
    assert windows.target_rows.tolist() == [9, 10, 11, 30, 31]
    assert np.all(windows.history_rows[:, -1] + 5 == windows.target_rows)
    assert windows.targets.tolist() == [[1.0, 1.0, 0.0]] * 5
    assert windows.sequences.shape == (5, 5, FEATURE_DIM)
    np.testing.assert_array_equal(windows.sequences[:, -1], features[windows.history_rows[:, -1]])
    np.testing.assert_allclose(windows.persistence[:, 0], 0.7)


def test_latest_baseline_spends_the_same_steps_but_cannot_see_history() -> None:
    x = np.arange(2 * 5 * FEATURE_DIM, dtype=np.float32).reshape(2, 5, FEATURE_DIM)
    latest = _latest_only(x)
    assert latest.shape == x.shape
    for step in range(5):
        np.testing.assert_array_equal(latest[:, step], x[:, -1])


def test_brier_is_per_lane_and_pooled_over_identical_rows() -> None:
    targets = np.asarray([[0, 1, 0], [1, 0, 1]], dtype=np.float32)
    predictions = np.asarray([[0.0, 0.5, 1.0], [0.5, 0.0, 0.25]], dtype=np.float32)
    result = _brier_metrics(targets, predictions)
    assert result["rows"] == 2
    assert result["per_lane_brier"] == pytest.approx([0.125, 0.125, 0.78125])
    assert result["pooled_brier"] == pytest.approx((0.125 + 0.125 + 0.78125) / 3)
    assert result["per_lane_positives"] == [1, 1, 1]
    with pytest.raises(ValueError, match="finite"):
        _brier_metrics(targets, np.asarray([[np.nan, 0, 0], [0, 0, 0]]))


def test_real_cli_fits_original_train_and_evaluates_fresh_test(tmp_path: Path) -> None:
    dataset = tmp_path / "original.npz"
    test = tmp_path / "fresh.npz"
    checkpoint = tmp_path / "perception.pt"
    output = tmp_path / "forecast.pt"
    _dataset(dataset)
    _dataset(test, steps=(12, 12, 10, 9, 14), episode_offset=20)
    _checkpoint(checkpoint, dataset)
    before = {path: path.read_bytes() for path in (dataset, test, checkpoint)}
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT / "src"),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    completed = subprocess.run(
        [
            sys.executable, "-m", "dawn_rl.subway.hazard_forecast",
            "--dataset", str(dataset), "--checkpoint", str(checkpoint),
            "--output", str(output), "--test", str(test), "--epochs", "1", "--seed", "0",
        ],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    report = json.loads(completed.stdout)
    _assert_finite_json(report)

    assert report["device"] == "cpu"
    assert report["history_steps"] == 5
    assert report["forecast_steps"] == 5
    assert report["near_depth_indices"] == [0, 1]
    assert report["split_audit"]["original_split_match"] is True
    assert report["training"]["same_capacity"] is True
    assert report["training"]["train_supported_rows"] == 9
    assert report["training"]["temporal"]["parameters"] == report["training"]["latest_only"]["parameters"]
    assert report["training"]["temporal"]["optimizer_steps"] == 1
    assert report["training"]["latest_only"]["optimizer_steps"] == 1
    assert report["validation"]["supported_rows"] == 3
    assert report["test"]["supported_rows"] == 12
    assert report["test"]["split_audit"]["original_train_content_overlap"] == []
    assert report["test"]["split_audit"]["original_validation_content_overlap"] == []
    for evaluation in (report["validation"], report["test"]):
        assert set(evaluation["models"]) == {"temporal", "latest_only", "persistence"}
        for metrics in evaluation["models"].values():
            assert metrics["rows"] == evaluation["supported_rows"]
            assert len(metrics["per_lane_brier"]) == 3
            assert metrics["pooled_brier"] == pytest.approx(np.mean(metrics["per_lane_brier"]))
    assert all(path.read_bytes() == before[path] for path in before)

    raw = torch.load(output, map_location="cpu", weights_only=True)
    assert raw["checkpoint_version"] == CHECKPOINT_VERSION
    assert raw["model_type"] == MODEL_TYPE
    assert raw["metadata"]["observation"] == OBSERVATION
    assert raw["metadata"]["split"] == report["split"]
    assert "optimizer_state" not in raw
    assert "policy_config" not in raw


def test_original_observation_and_split_must_match_checkpoint(tmp_path: Path) -> None:
    dataset = tmp_path / "original.npz"
    _dataset(dataset)
    data = _load_perception_dataset(dataset)
    wrong_observation = tmp_path / "wrong-observation.pt"
    _checkpoint(wrong_observation, dataset, observation={**OBSERVATION, "control_hz": 5.0})
    with pytest.raises(ValueError, match="Observation metadata mismatch"):
        train_hazard_forecast(
            dataset, wrong_observation, tmp_path / "observation-forecast.pt", epochs=1
        )

    wrong_split = tmp_path / "wrong-split.pt"
    _checkpoint(wrong_split, dataset, split={**data.split, "method": "different"})
    with pytest.raises(ValueError, match="Original training split mismatch"):
        train_hazard_forecast(dataset, wrong_split, tmp_path / "split-forecast.pt", epochs=1)


@pytest.mark.parametrize("episode_index", [0, 4])
def test_external_test_rejects_renamed_train_or_validation_content(
    tmp_path: Path, episode_index: int
) -> None:
    original_path = tmp_path / "original.npz"
    external_path = tmp_path / "external.npz"
    original_arrays = _dataset(original_path)
    external_arrays = _dataset(external_path, episode_offset=20)
    original = _load_perception_dataset(original_path)
    episode = sorted(
        [*original.split["train_episodes"], *original.split["validation_episodes"]],
        key=lambda entry: entry["row_start"],
    )[episode_index]
    external_arrays["screens"][:12] = original_arrays["screens"][episode["row_start"]:episode["row_stop"]]
    np.savez(external_path, **external_arrays)
    external = _load_perception_dataset(external_path)

    with pytest.raises(ValueError, match="content overlap"):
        _audit_external(external, original.observation, original.split)
