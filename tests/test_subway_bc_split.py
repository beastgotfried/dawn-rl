"""Behavior-cloning validation must hold out complete, unaugmented recordings."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

from dawn_rl.subway import (
    SINGLE_STEP_FEATURE_DIM,
    SubwayImpalaActorCritic,
    SubwayPolicyConfig,
    train_dawn_bc,
)


def _policy_config() -> SubwayPolicyConfig:
    return SubwayPolicyConfig(
        frame_stack=1,
        image_height=8,
        image_width=8,
        depths=(2,),
        embedding_dim=4,
        hidden_dim=4,
        telemetry_hidden_dim=4,
    )


def _write_dataset(
    path: Path,
    steps: tuple[int, ...] = (4, 4, 4, 4),
    *,
    fill: int = 0,
    write_sidecar: bool = True,
    observation_meta: dict | None = None,
    embedded_steps: tuple[int, ...] | None = None,
    include_actions: bool = True,
    actions: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    count = sum(steps)
    screens = np.full((count, 3, 8, 8), fill, dtype=np.uint8)
    for index in range(count):
        screens[index, :, 0, 0] = index + 1
        screens[index, :, 0, -1] = 101 + index
    telemetry = np.zeros((count, SINGLE_STEP_FEATURE_DIM), dtype=np.float32)
    if actions is None:
        actions = np.arange(count, dtype=np.int64) % 5
    arrays: dict[str, np.ndarray] = {"screens": screens, "telemetry": telemetry}
    if include_actions:
        arrays["actions"] = actions
    if observation_meta is not None:
        arrays["observation_meta"] = np.asarray(json.dumps(observation_meta))
    if embedded_steps is not None:
        arrays["episode_steps"] = np.asarray(embedded_steps, dtype=np.int64)
    np.savez(path, **arrays)
    if write_sidecar:
        summary = {"episodes": [{"episode": index + 1, "steps": length} for index, length in enumerate(steps)]}
        path.with_suffix(".json").write_text(json.dumps(summary), encoding="utf-8")
    return {"screens": screens, "telemetry": telemetry, "actions": np.asarray(actions)}


def _train(paths: list[Path], output: Path, *, seed: int = 0) -> dict:
    return train_dawn_bc(
        paths,
        output_checkpoint=output,
        policy_config=_policy_config(),
        epochs=1,
        batch_size=8,
        seed=seed,
    )


def _row_hashes(rows: np.ndarray) -> Counter[str]:
    return Counter(hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest() for row in rows)


def _selected_rows(entries: list[dict], datasets: dict[str, dict[str, np.ndarray]], key: str) -> np.ndarray:
    return np.concatenate([
        datasets[entry["dataset"]][key][entry["row_start"]:entry["row_stop"]]
        for entry in entries
    ])


def test_bc_partition_excludes_held_episodes_and_their_mirrors_from_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_path = tmp_path / "first.npz"
    second_path = tmp_path / "second.npz"
    first = _write_dataset(first_path, steps=(4, 4, 4), fill=0)
    second = _write_dataset(second_path, steps=(4, 4, 4), fill=20)
    datasets = {str(first_path): first, str(second_path): second}

    seen: dict[str, list[np.ndarray]] = {"train": [], "validation": []}
    original_forward = SubwayImpalaActorCritic.forward

    def record_forward(self, screen, telemetry=None):
        target = seen["train"] if self.training else seen["validation"]
        target.append(screen.detach().cpu().numpy().copy())
        return original_forward(self, screen, telemetry)

    monkeypatch.setattr(SubwayImpalaActorCritic, "forward", record_forward)
    result = _train([first_path, second_path], tmp_path / "first-bc.pt", seed=11)

    split = result["split"]
    train_episodes = split["train_episodes"]
    validation_episodes = split["validation_episodes"]
    assert train_episodes and validation_episodes
    assert len(train_episodes) + len(validation_episodes) == 6
    assert {entry["id"] for entry in train_episodes}.isdisjoint(entry["id"] for entry in validation_episodes)
    assert split["train_raw_samples"] == result["num_train_samples"]
    assert split["validation_raw_samples"] == result["num_validation_samples"]
    assert result["num_train_samples"] + result["num_validation_samples"] == result["num_samples"] == 24
    assert result["num_augmented_samples"] == 2 * result["num_train_samples"]
    assert split["seed"] == 11
    assert split["method"] == "whole_episode"

    train_screens = _selected_rows(train_episodes, datasets, "screens")
    expected_train = np.concatenate([train_screens, train_screens[:, :, :, ::-1]])
    actual_train = np.concatenate(seen["train"])
    assert _row_hashes(actual_train) == _row_hashes(expected_train)

    expected_validation = _selected_rows(validation_episodes, datasets, "screens")
    actual_validation = np.concatenate(seen["validation"])
    assert _row_hashes(actual_validation) == _row_hashes(expected_validation)

    raw_checkpoint = torch.load(tmp_path / "first-bc.pt", map_location="cpu", weights_only=False)
    assert raw_checkpoint["metadata"]["split"] == split
    assert raw_checkpoint["metadata"]["num_train_samples"] == result["num_train_samples"]
    assert raw_checkpoint["metadata"]["num_validation_samples"] == result["num_validation_samples"]

    repeated = _train([first_path, second_path], tmp_path / "second-bc.pt", seed=11)
    assert repeated["split"] == split


def test_bc_legacy_files_are_indivisible_and_one_group_cannot_validate(tmp_path: Path) -> None:
    single_path = tmp_path / "single.npz"
    _write_dataset(single_path, write_sidecar=False)
    with pytest.raises(ValueError, match="at least two episode groups"):
        _train([single_path], tmp_path / "single-bc.pt")

    second_path = tmp_path / "second.npz"
    first = _write_dataset(single_path, write_sidecar=False)
    second = _write_dataset(second_path, write_sidecar=False, fill=20)
    result = _train([single_path, second_path], tmp_path / "legacy-bc.pt")
    entries = result["split"]["train_episodes"] + result["split"]["validation_episodes"]
    assert len(entries) == 2
    assert {entry["steps"] for entry in entries} == {len(first["actions"]), len(second["actions"])}
    assert {entry["episode"] for entry in entries} == {1}


@pytest.mark.parametrize("steps", [[0, 16], [-1, 17], [4.0, 4, 4, 4], [True, 5, 5, 5], [2, 2]])
def test_bc_rejects_malformed_episode_boundaries(tmp_path: Path, steps: list) -> None:
    path = tmp_path / "malformed.npz"
    _write_dataset(path)
    path.with_suffix(".json").write_text(
        json.dumps({"episodes": [{"episode": index + 1, "steps": length} for index, length in enumerate(steps)]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="[Ee]pisode"):
        _train([path], tmp_path / "malformed-bc.pt")


def test_bc_validates_embedded_episode_steps_against_sidecar(tmp_path: Path) -> None:
    valid_path = tmp_path / "embedded.npz"
    _write_dataset(valid_path, write_sidecar=False, embedded_steps=(4, 4, 4, 4))
    result = _train([valid_path], tmp_path / "embedded-bc.pt")
    assert len(result["split"]["train_episodes"]) + len(result["split"]["validation_episodes"]) == 4

    mismatch_path = tmp_path / "mismatch.npz"
    _write_dataset(mismatch_path, embedded_steps=(2, 2, 4, 4, 4))
    with pytest.raises(ValueError, match="do not match"):
        _train([mismatch_path], tmp_path / "mismatch-bc.pt")


def test_bc_rejects_duplicate_dataset_paths_and_identical_copies(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.npz"
    _write_dataset(path)
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        _train([path, path], tmp_path / "same-path-bc.pt")

    copied = tmp_path / "copied.npz"
    shutil.copyfile(path, copied)
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        _train([path, copied], tmp_path / "copied-bc.pt")

    reencoded = tmp_path / "reencoded.npz"
    with np.load(path, allow_pickle=False) as data:
        np.savez_compressed(reencoded, **{name: data[name] for name in data.files})
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        _train([path, reencoded], tmp_path / "reencoded-bc.pt")


def test_bc_rejects_an_episode_reused_in_a_different_dataset(tmp_path: Path) -> None:
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    _write_dataset(first)
    arrays = _write_dataset(second, fill=42)
    arrays["screens"][:4, :, :, :] = np.load(first)["screens"][:4]
    arrays["actions"][0] = 4  # new labels do not make a new recording
    np.savez(second, **arrays)
    with pytest.raises(ValueError, match="Duplicate BC episode"):
        _train([first, second], tmp_path / "model.pt")


def test_bc_rejects_duplicate_episode_names_within_a_recording(tmp_path: Path) -> None:
    path = tmp_path / "bad-ids.npz"
    _write_dataset(path)
    path.with_suffix(".json").write_text(json.dumps({"episodes": [{"episode": 1, "steps": 8}] * 2}))
    with pytest.raises(ValueError, match="episode ID"):
        _train([path], tmp_path / "model.pt")


def test_bc_reports_no_swipe_evidence_for_an_idle_holdout(tmp_path: Path) -> None:
    path = tmp_path / "idle.npz"
    _write_dataset(path, actions=np.zeros(16, dtype=np.int64))
    result = _train([path], tmp_path / "model.pt")
    assert result["val_non_noop_accuracy"] is None


def test_bc_rejects_missing_or_invalid_action_labels(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing-labels.npz"
    _write_dataset(missing_path, include_actions=False)
    with pytest.raises(ValueError, match="actions"):
        _train([missing_path], tmp_path / "missing-labels-bc.pt")

    invalid_path = tmp_path / "invalid-labels.npz"
    _write_dataset(invalid_path, actions=np.full(16, np.nan))
    with pytest.raises(ValueError, match="actions"):
        _train([invalid_path], tmp_path / "invalid-labels-bc.pt")


def test_bc_rejects_inconsistent_array_counts_shapes_and_metadata(tmp_path: Path) -> None:
    count_path = tmp_path / "count.npz"
    arrays = _write_dataset(count_path)
    np.savez(count_path, screens=arrays["screens"], telemetry=arrays["telemetry"], actions=arrays["actions"][:-1])
    with pytest.raises(ValueError, match="rows"):
        _train([count_path], tmp_path / "count-bc.pt")

    first_path = tmp_path / "shape-first.npz"
    second_path = tmp_path / "shape-second.npz"
    _write_dataset(first_path)
    second = _write_dataset(second_path)
    np.savez(
        second_path,
        screens=np.zeros((16, 3, 8, 10), dtype=np.uint8),
        telemetry=second["telemetry"],
        actions=second["actions"],
    )
    with pytest.raises(ValueError, match="screen shape"):
        _train([first_path, second_path], tmp_path / "shape-bc.pt")

    metadata_path = tmp_path / "metadata.npz"
    _write_dataset(first_path, observation_meta={"control_hz": 10.0})
    _write_dataset(metadata_path)
    with pytest.raises(ValueError, match="metadata"):
        _train([first_path, metadata_path], tmp_path / "metadata-bc.pt")
