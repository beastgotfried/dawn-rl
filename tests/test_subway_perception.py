"""Pixel-only perception training keeps weak labels behind an episode-safe boundary."""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from dawn_rl.subway.perception import (
    SubwayPerceptionCNN,
    _binary_scores,
    load_perception_checkpoint,
    predict_perception,
    train_perception,
)

OBSERVATION = {
    "control_hz": 10.0,
    "crop_top_fraction": 0.0,
    "crop_bottom_fraction": 0.0,
    "mask_overlay_band": None,
    "obs_width": 84,
    "obs_height": 120,
    "frame_stack": 4,
}


def _dataset(path: Path, steps: tuple[int, ...] = (8, 8, 8, 8, 8)) -> dict[str, np.ndarray]:
    count = sum(steps)
    screens = np.zeros((count, 12, 120, 84), dtype=np.uint8)
    telemetry = np.zeros((count, 83), dtype=np.float32)
    on_roof = np.zeros(count, dtype=bool)
    ramps = np.zeros((count, 3), dtype=bool)
    confident = np.ones(count, dtype=bool)
    row = 0
    for episode, length in enumerate(steps):
        for local in range(length):
            lane = (local + episode) % 3
            screens[row] = np.arange(12, dtype=np.uint8)[:, None, None] + np.uint8(8 * episode)
            x = (10, 36, 62)[lane]
            screens[row, :, 10:110, x : x + 8] = 220
            telemetry[row, lane] = 1.0

            flags = np.asarray([local % 2 == 0, local % 3 == 0, local % 4 == 0, local % 5 == 0])
            telemetry[row, 6:78] = np.broadcast_to(flags, (3, 6, 4)).reshape(-1)
            boxes = ((15, 35, 3, 20), (15, 35, 27, 44), (42, 62, 3, 20), (42, 62, 27, 44))
            for channel, (y0, y1, x0, x1) in enumerate(boxes):
                if flags[channel]:
                    screens[row, :, y0:y1, x0:x1] = 240

            on_roof[row] = local % 2 == 1
            if on_roof[row]:
                screens[row, :, 88:112, 54:80] = 230
            ramps[row] = [(local + lane_index) % 3 == 0 for lane_index in range(3)]
            for lane_index in range(3):
                if ramps[row, lane_index]:
                    screens[row, :, 2:8, 3 + 26 * lane_index : 18 + 26 * lane_index] = 250

            if local == 7:
                confident[row] = False
                telemetry[row, :3] = 0.0
                telemetry[row, (lane + 1) % 3] = 1.0
            row += 1
    arrays = {
        "screens": screens,
        "telemetry": telemetry,
        "actions": np.arange(count, dtype=np.int64) % 5,
        "on_roof": on_roof,
        "ramp_visible": ramps,
        "roof_gap_depth": np.full(count, -1, dtype=np.int16),
        "visual_confident": confident,
        "observation_meta": np.asarray(json.dumps(OBSERVATION)),
    }
    np.savez(path, **arrays)
    path.with_suffix(".json").write_text(
        json.dumps({"episodes": [{"episode": index + 1, "steps": length} for index, length in enumerate(steps)]}),
        encoding="utf-8",
    )
    return arrays


def test_real_cli_learns_on_independent_episodes_and_reloads(tmp_path: Path) -> None:
    dataset = tmp_path / "synthetic.npz"
    output = tmp_path / "perception.pt"
    progress = tmp_path / "progress.jsonl"
    _dataset(dataset)
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parents[1] / "src"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    command = [
        sys.executable, "-m", "dawn_rl.subway.perception",
        "--dataset", str(dataset), "--output", str(output), "--progress", str(progress),
        "--epochs", "20", "--device", "cpu", "--seed", "0",
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=120, env=env)
    report = json.loads(completed.stdout)

    assert report["split"]["validation_episodes"][0]["id"] == 5
    assert report["pre_fit"]["train_loss"] is None
    assert report["final"]["device"] == "cpu"
    assert report["final"]["optimizer_steps"] == 20
    assert report["pre_fit"]["optimizer_steps"] == 0
    assert report["final"]["val_loss"] < 0.75 * report["pre_fit"]["val_loss"]
    assert report["final"]["lane_accuracy"] == 1.0
    assert report["final"]["lane_accuracy"] > report["baseline"]["lane_accuracy"]
    assert set(report["final"]["metrics"]) == {"blocked", "jump", "roll", "coin", "roof", "ramp"}
    assert all(report["final"]["metrics"][name]["f1"] > 0.5 for name in report["final"]["metrics"])
    assert sum(report["baseline"]["train_confident_counts"]) == 28

    lines = [json.loads(line) for line in progress.read_text(encoding="utf-8").splitlines()]
    assert [line["epoch"] for line in lines] == list(range(21))
    required = {"epoch", "epochs", "train_loss", "val_loss", "lane_accuracy", "metrics", "wall_seconds"}
    assert all(required <= set(line) for line in lines)

    model, metadata = load_perception_checkpoint(output)
    assert metadata["observation"] == OBSERVATION
    assert metadata["label_source"]["kind"] == "weak_detectors_not_verified_truth"
    assert metadata["split"] == report["split"]
    with np.load(dataset, allow_pickle=False) as data:
        prediction = predict_perception(model, data["screens"][32])
    assert prediction["lane"] == 1
    assert prediction["lane_probabilities"].shape == (3,)
    assert prediction["grid"].shape == (3, 6, 4)
    assert prediction["ramp_visible"].shape == (3,)
    assert 0.0 <= prediction["on_roof"] <= 1.0
    raw = torch.load(output, map_location="cpu", weights_only=True)
    assert raw["model_type"] == "dawn_subway_perception_cnn"
    assert "optimizer_state" not in raw and "policy_config" not in raw


def test_model_has_no_telemetry_or_action_input() -> None:
    assert list(inspect.signature(SubwayPerceptionCNN.forward).parameters) == ["self", "screen"]
    model = SubwayPerceptionCNN()
    with pytest.raises(ValueError, match="12, 120, 84"):
        predict_perception(model, np.zeros((3, 120, 84), dtype=np.uint8))
    with pytest.raises(TypeError, match="uint8"):
        predict_perception(model, np.zeros((12, 120, 84), dtype=np.float32))


def test_split_requires_five_runs_and_rejects_duplicate_episode_pixels(tmp_path: Path) -> None:
    short = tmp_path / "short.npz"
    _dataset(short, steps=(4, 4, 4, 4))
    with pytest.raises(ValueError, match="at least five"):
        train_perception(short, output_checkpoint=tmp_path / "short.pt", epochs=1)

    duplicate = tmp_path / "duplicate.npz"
    arrays = _dataset(duplicate)
    arrays["screens"][-8:] = arrays["screens"][:8]
    np.savez(duplicate, **arrays)
    with pytest.raises(ValueError, match="Duplicate perception episode"):
        train_perception(duplicate, output_checkpoint=tmp_path / "duplicate.pt", epochs=1)


def test_dataset_rejects_incompatible_weak_labels_and_metadata(tmp_path: Path) -> None:
    path = tmp_path / "invalid.npz"
    arrays = _dataset(path)
    arrays["visual_confident"] = arrays["visual_confident"].astype(np.int8)
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="visual_confident"):
        train_perception(path, output_checkpoint=tmp_path / "invalid.pt", epochs=1)

    arrays = _dataset(path)
    arrays["telemetry"][0, :3] = 0.0
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="one-hot"):
        train_perception(path, output_checkpoint=tmp_path / "lane.pt", epochs=1)

    arrays = _dataset(path)
    arrays["observation_meta"] = np.asarray(json.dumps({**OBSERVATION, "frame_stack": 3}))
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="metadata"):
        train_perception(path, output_checkpoint=tmp_path / "metadata.pt", epochs=1)


def test_binary_metrics_do_not_invent_perfect_scores() -> None:
    scores = _binary_scores(np.zeros(4, dtype=bool), np.zeros(4, dtype=bool))
    assert scores == {"precision": None, "recall": None, "f1": None, "positives": 0, "predictions": 0}
    scores = _binary_scores(np.asarray([True, False]), np.asarray([False, True]))
    assert scores == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "positives": 1, "predictions": 1}
    scores = _binary_scores(np.asarray([True, False]), np.asarray([False, False]))
    assert scores["precision"] is None and scores["recall"] == scores["f1"] == 0.0


def test_unconfident_and_absent_classes_stay_out_of_lane_and_binary_scores(tmp_path: Path) -> None:
    dataset = tmp_path / "unsupported.npz"
    arrays = _dataset(dataset, steps=(2, 2, 2, 2, 2))
    arrays["visual_confident"][:] = False
    arrays["telemetry"][:, 6:78] = 0.0
    arrays["on_roof"][:] = False
    arrays["ramp_visible"][:] = False
    np.savez(dataset, **arrays)
    result = train_perception(dataset, output_checkpoint=tmp_path / "unsupported.pt", epochs=1)
    assert result["final"]["lane_accuracy"] is None
    assert result["baseline"]["lane_accuracy"] is None
    assert result["baseline"]["train_confident_counts"] == [0, 0, 0]
    assert all(metric["positives"] == 0 for metric in result["final"]["metrics"].values())
    assert all(metric["recall"] is None for metric in result["final"]["metrics"].values())


def test_checkpoint_load_and_output_overwrite_are_safe(tmp_path: Path) -> None:
    wrong = tmp_path / "actor.pt"
    torch.save({"model_type": "dawn_subway_impala_actor_critic"}, wrong)
    with pytest.raises(ValueError, match="model_type"):
        load_perception_checkpoint(wrong)

    dataset = tmp_path / "data.npz"
    _dataset(dataset)
    output = tmp_path / "existing.pt"
    output.write_bytes(b"keep")
    with pytest.raises(FileExistsError, match="overwrite"):
        train_perception(dataset, output_checkpoint=output, epochs=1)
    assert output.read_bytes() == b"keep"

    with pytest.raises(FileExistsError):
        train_perception(dataset, output_checkpoint=tmp_path / "new.pt", progress_path=output, epochs=1)
    assert output.read_bytes() == b"keep"
