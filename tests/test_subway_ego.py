from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dawn_rl.subway import ego


def _recording(path: Path, steps: tuple[int, ...] = (2, 2, 2, 2, 2, 2)) -> dict[str, np.ndarray]:
    count = sum(steps)
    actions = np.arange(count, dtype=np.int64) % 5
    screens = np.zeros((count, 3, 4, 4), dtype=np.uint8)
    telemetry = np.zeros((count, 83), dtype=np.float32)
    rng = np.random.default_rng(123)
    for row in range(count):
        screens[row, :, 0, 0] = row + 1
        telemetry[row, row % 3] = 1.0
        telemetry[row, 6:78] = rng.random((3, 6, 4), dtype=np.float32).reshape(-1)
        telemetry[row, 78 + actions[row]] = 1.0
    arrays = {
        "screens": screens,
        "telemetry": telemetry,
        "actions": actions,
        "on_roof": np.arange(count) % 2 == 0,
        "ramp_visible": np.arange(count)[:, None] % 3 == np.arange(3),
        "roof_gap_depth": np.full(count, -1, dtype=np.int16),
        "observation_meta": np.asarray(json.dumps({
            "control_hz": 10.0,
            "frame_stack": 1,
            "obs_height": 4,
            "obs_width": 4,
        })),
    }
    np.savez(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps({
        "episodes": [{"episode": index + 1, "steps": length} for index, length in enumerate(steps)]
    }), encoding="utf-8")
    return arrays


def _load_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def _pairs(features: torch.Tensor, actions: torch.Tensor) -> list[tuple[bytes, int]]:
    return sorted((row.numpy().tobytes(), int(action)) for row, action in zip(features, actions))


def test_history_preserves_the_36_feature_layout_and_action_timers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ego.ApproachTracker, "update", lambda self, grid, now: (0.2, 0.3, 0.4))
    history = ego._History()
    grid = np.zeros((3, 6, 4), dtype=np.float32)
    features = history.features(1, grid, True, [True, False, True], 1, 0.0)
    expected = np.asarray([
        1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1,
        1, 1, 0.3, 0, 0, 0, 0, 0,
        1, 1, 0.2, 1, 0, 0, 0, 0,
        1, 1, 0.4, 1, 0, 0, 0, 1,
    ], dtype=np.float32)
    np.testing.assert_allclose(features, expected)

    history.applied(1)
    after_left = history.features(1, grid, True, [True, False, True], 1, 0.1)
    np.testing.assert_allclose(after_left[:5], [1 / 8, 1 / 6, 0, 0, 0])
    history.applied(0)
    after_noop = history.features(1, grid, True, [True, False, True], 1, 0.2)
    np.testing.assert_allclose(after_noop[:5], [2 / 8, 2 / 6, 1, 0, 0])


def test_recording_features_use_10hz_episode_time_and_exclude_own_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "features.npz"
    arrays = _recording(path, (3, 2, 3))
    times: list[float] = []
    monkeypatch.setattr(
        ego.ApproachTracker,
        "update",
        lambda self, grid, now: times.append(now) or (float("inf"),) * 3,
    )
    features, labels, steps = ego._training_data(path)
    assert steps == [3, 2, 3]
    assert features.shape == (8, 36)
    assert features.dtype == torch.float32
    assert times == [0.0, 0.1, 0.2, 0.0, 0.1, 0.0, 0.1, 0.2]
    assert torch.equal(labels, torch.from_numpy(arrays["actions"]))

    arrays["telemetry"][:, 78:] = 42.0
    np.savez(path, **arrays)
    changed, _, _ = ego._training_data(path)
    assert torch.equal(changed, features)


def test_split_matches_seeded_whole_episode_selection() -> None:
    steps = [2] * 10
    train, validation = ego._split(steps)
    order = np.random.default_rng(0).permutation(len(steps))
    held_out = set(map(int, order[:2]))

    def expected(indices: list[int]) -> torch.Tensor:
        return torch.tensor([row for episode in indices for row in range(2 * episode, 2 * episode + 2)])

    assert torch.equal(train, expected([index for index in range(10) if index not in held_out]))
    assert torch.equal(validation, expected([index for index in range(10) if index in held_out]))
    assert not set(train.tolist()) & set(validation.tolist())


def test_training_mirrors_only_training_rows_and_preserves_action_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "mirror.npz"
    _recording(path)
    seen: dict[str, list[torch.Tensor]] = {"train": [], "validation": []}
    targets: dict[str, list[torch.Tensor]] = {"train": [], "validation": []}
    weights: list[torch.Tensor] = []
    mode: dict[str, str] = {}
    original_forward = ego.nn.Sequential.forward
    original_loss = ego.nn.functional.cross_entropy

    def forward(model, inputs):
        name = "train" if model.training else "validation"
        mode["name"] = name
        seen[name].append(inputs.detach().clone())
        return original_forward(model, inputs)

    def loss(inputs, target, **kwargs):
        targets[mode["name"]].append(target.detach().clone())
        weights.append(kwargs["weight"].detach().clone())
        return original_loss(inputs, target, **kwargs)

    monkeypatch.setattr(ego.nn.Sequential, "forward", forward)
    monkeypatch.setattr(ego.nn.functional, "cross_entropy", loss)
    ego.train(path, tmp_path / "mirror.pt", epochs=1, seed=4)

    features, labels, steps = ego._training_data(path)
    train, validation = ego._split(steps, seed=4)
    raw_features = features[train]
    raw_labels = labels[train]
    mirrored = torch.cat((raw_features[:, :20], raw_features[:, 28:], raw_features[:, 20:28]), dim=1)
    expected_features = torch.cat((raw_features, mirrored))
    expected_labels = torch.cat((raw_labels, torch.tensor([0, 2, 1, 3, 4])[raw_labels]))
    assert len(seen["train"]) == 1
    assert _pairs(seen["train"][0], targets["train"][0]) == _pairs(expected_features, expected_labels)
    assert torch.equal(seen["validation"][0], features[validation])
    assert torch.equal(targets["validation"][0], labels[validation])
    assert all(torch.equal(weight, torch.tensor([1.0, 3.0, 3.0, 3.0, 3.0])) for weight in weights)


def test_lowest_validation_loss_selects_the_saved_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "selection.npz"
    _recording(path)
    original_forward = ego.nn.Sequential.forward
    original_loss = ego.nn.functional.cross_entropy
    mode: dict[str, bool] = {}
    validation_losses = [0.4, 0.1, 0.3]
    validation_index = 0

    def forward(model, inputs):
        mode["training"] = model.training
        return original_forward(model, inputs)

    def loss(inputs, target, **kwargs):
        nonlocal validation_index
        if mode["training"]:
            return original_loss(inputs, target, **kwargs)
        value = validation_losses[validation_index]
        validation_index += 1
        return torch.tensor(value)

    monkeypatch.setattr(ego.nn.Sequential, "forward", forward)
    monkeypatch.setattr(ego.nn.functional, "cross_entropy", loss)
    full = ego.train(path, tmp_path / "full.pt", epochs=3, seed=9)
    assert full["epoch"] == 2
    assert full["validation_loss"] == pytest.approx(0.1)

    validation_index = 0
    ego.train(path, tmp_path / "two.pt", epochs=2, seed=9)
    first = _load_checkpoint(tmp_path / "full.pt")["model_state"]
    second = _load_checkpoint(tmp_path / "two.pt")["model_state"]
    assert all(torch.equal(first[name], second[name]) for name in first)


def test_real_cli_writes_a_labelled_cpu_checkpoint_and_rejects_overwrite(tmp_path: Path) -> None:
    dataset = tmp_path / "cli.npz"
    output = tmp_path / "cli.pt"
    _recording(dataset)
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parents[1] / "src"), PYTHONDONTWRITEBYTECODE="1")
    command = [
        sys.executable, "-m", "dawn_rl.subway.ego",
        "--dataset", str(dataset), "--output", str(output), "--epochs", "2", "--seed", "0",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=120, env=env)
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["source"] == str(dataset.resolve())
    assert report["output"] == str(output)
    assert report["epoch"] in (1, 2)
    assert np.isfinite(report["validation_loss"])

    checkpoint = _load_checkpoint(output)
    assert checkpoint["source"] == str(dataset.resolve())
    state = checkpoint["model_state"]
    assert {name: tuple(value.shape) for name, value in state.items()} == {
        "0.weight": (64, 36), "0.bias": (64,),
        "2.weight": (32, 64), "2.bias": (32,),
        "4.weight": (5, 32), "4.bias": (5,),
    }
    assert all(value.device.type == "cpu" and value.dtype == torch.float32 for value in state.values())
    policy = ego.EgoPolicy.load(output)
    assert not policy.model.training

    repeated = subprocess.run(command, capture_output=True, text=True, timeout=120, env=env)
    assert repeated.returncode != 0
    assert "overwrite" in repeated.stderr.lower() or "exists" in repeated.stderr.lower()


def test_loaded_actor_uses_one_model_action_masks_and_reset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "actor.pt"
    torch.manual_seed(0)
    torch.save({
        "format": ego._FORMAT,
        "source": "synthetic",
        "model_state": ego._model().state_dict(),
    }, path)
    policy = ego.EgoPolicy.load(path)

    class FixedModel:
        def __init__(self) -> None:
            self.logits = [0.0, 0.0, 10.0, 0.0, 0.0]
            self.inputs: list[torch.Tensor] = []

        def __call__(self, features):
            self.inputs.append(features.detach().clone())
            return torch.tensor(self.logits)

    model = FixedModel()
    policy.model = model
    summary = SimpleNamespace(
        grid=np.zeros((3, 6, 4), dtype=np.float32),
        on_roof=False,
        ramp_extents=(None, None, None),
        roof_gap_depth=None,
    )
    calls: list[tuple[int, bool]] = []

    def extract(rgb, *, fallback_lane, is_jumping):
        calls.append((fallback_lane, is_jumping))
        return summary

    monkeypatch.setattr(ego, "extract_lane_grid", extract)
    monkeypatch.setattr(ego.time, "monotonic", lambda: 10.0)
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    assert policy.act(rgb, is_jumping=True, lane=1) == 2
    assert calls == [(1, True)]
    assert policy.act(rgb, lane=1) == 2
    np.testing.assert_allclose(model.inputs[1][:2], [1 / 8, 1 / 6])
    policy.reset()
    policy.act(rgb, lane=1)
    np.testing.assert_allclose(model.inputs[2][:2], [1.0, 1.0])

    model.logits = [0.0, 10.0, 0.0, 0.0, 0.0]
    assert policy.act(rgb, lane=0) == 0
    model.logits = [0.0, 0.0, 10.0, 0.0, 0.0]
    assert policy.act(rgb, lane=2) == 0


@pytest.mark.parametrize("problem", ["action", "roof", "ramp", "gap", "telemetry", "missing", "episodes", "missing_rate"])
def test_invalid_recordings_are_rejected(tmp_path: Path, problem: str) -> None:
    path = tmp_path / f"{problem}.npz"
    arrays = _recording(path)
    if problem == "action":
        arrays["actions"][0] = 5
    elif problem == "roof":
        arrays["on_roof"] = arrays["on_roof"].astype(np.float32)
    elif problem == "ramp":
        arrays["ramp_visible"] = arrays["ramp_visible"][:, :2]
    elif problem == "gap":
        arrays["roof_gap_depth"][0] = 3
    elif problem == "telemetry":
        arrays["telemetry"] = arrays["telemetry"][:, :82]
    elif problem == "missing":
        del arrays["on_roof"]
    elif problem == "missing_rate":
        del arrays["observation_meta"]
    elif problem == "episodes":
        path.with_suffix(".json").write_text(json.dumps({"episodes": [{"episode": 1, "steps": 3}]}))
    np.savez(path, **arrays)
    with pytest.raises(ValueError):
        ego.train(path, tmp_path / f"{problem}.pt", epochs=1)


@pytest.mark.parametrize("extra", [
    [], ["--checkpoint", "unused", "--control-hz", "20"],
    ["--checkpoint", "unused", "--bot-lane", "own"],
    ["--checkpoint", "unused", "--refractory-steps", "2"],
])
def test_ablation_rejects_unscorable_ego_runs_before_device_access(tmp_path, monkeypatch, extra):
    from scripts import subway_ablate

    monkeypatch.setattr(subway_ablate, "SubwayLiveRuntime", lambda *a, **kw: pytest.fail("device access"))
    config = tmp_path / "config.json"
    config.write_text("{}")
    monkeypatch.setattr(sys, "argv", [
        "subway_ablate.py", "--policy", "ego", "--out", str(tmp_path), "--config", str(config), *extra,
    ])
    with pytest.raises(SystemExit) as exc:
        subway_ablate.main()
    assert exc.value.code == 2


def test_existing_output_is_not_modified(tmp_path: Path) -> None:
    dataset = tmp_path / "data.npz"
    _recording(dataset)
    output = tmp_path / "existing.pt"
    output.write_bytes(b"keep")
    with pytest.raises(FileExistsError, match="overwrite"):
        ego.train(dataset, output, epochs=1)
    assert output.read_bytes() == b"keep"
