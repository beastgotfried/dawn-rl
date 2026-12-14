"""Synthetic offline checks for the temporal survival baseline."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from dawn_rl.subway.experience import SURVIVAL_HORIZONS_SECONDS, load_episode, save_episode
from dawn_rl.subway.route_risk import (
    ROUTE_RISK_MODEL_TYPE,
    RouteRiskConfig,
    RouteRiskModel,
    load_route_risk_checkpoint,
    observed_survival_loss,
    save_route_risk_checkpoint,
    train_route_risk,
)


def _write_episode(
    directory: Path,
    identity: int,
    *,
    outcome: str = "failure",
    steps: int = 1,
    start_context: str = "from_results",
    crop_top: float = 0.0,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    survived = outcome == "survived"
    times = np.arange(steps, dtype=np.float64) * 0.25
    if outcome == "fully_censored":
        end = 0.0
    elif survived:
        end = 30.0
    else:
        end = 0.25 if steps == 1 else float(times[-1] + 0.25)
    screens = (
        np.arange(steps * 12 * 2 * 3, dtype=np.int32).reshape(steps, 12, 2, 3) + identity * 37
    ).astype(np.uint8)
    telemetry = np.zeros((steps, 83), dtype=np.float32)
    telemetry[:, 0] = float(survived)
    return save_episode(
        directory,
        screens=screens,
        telemetry=telemetry,
        requested_actions=np.arange(steps, dtype=np.int64) % 5,
        action_masks=np.ones((steps, 5), dtype=bool),
        old_log_probs=np.full(steps, -0.5, dtype=np.float32),
        values=np.zeros(steps, dtype=np.float32),
        rewards_before_crash_attribution=np.zeros(steps, dtype=np.float32),
        observation_times_seconds=times,
        final_elapsed_seconds=end,
        final_next_screen=np.full((12, 2, 3), identity % 256, dtype=np.uint8),
        termination_reason="title" if survived or outcome == "fully_censored" else "revive",
        final_screen_state="title" if survived or outcome == "fully_censored" else "revive",
        crash_backdate_steps=0,
        control_hz=10.0,
        policy_version=0,
        observation_metadata={
            "control_hz": 10.0,
            "crop_top_fraction": crop_top,
            "crop_bottom_fraction": 0.0,
            "mask_overlay_band": None,
            "obs_width": 3,
            "obs_height": 2,
            "frame_stack": 4,
        },
        on_roof=np.full(steps, survived, dtype=bool),
        ramp_visible=np.tile([True, False, True], (steps, 1)),
        roof_gap_depth=np.arange(steps, dtype=np.int64) % 4 - 1,
        start_context=start_context,
    )


def _inputs(batch: int = 2, steps: int = 4) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    return {
        "telemetry": torch.rand((batch, steps, 83), generator=generator),
        "on_roof": torch.rand((batch, steps), generator=generator) > 0.5,
        "ramp_visible": torch.rand((batch, steps, 3), generator=generator) > 0.5,
        "roof_gap_depth": torch.randint(-1, 3, (batch, steps), generator=generator),
        "observation_times_seconds": torch.arange(steps, dtype=torch.float32).repeat(batch, 1) * 0.2,
    }


def test_loss_uses_only_observed_targets_for_the_requested_action() -> None:
    survival = torch.full((1, 2, 5, 6), 0.5, requires_grad=True)
    with torch.no_grad():
        survival[0, 0, 2, :] = 0.8
        survival[0, 1, 4, 2] = 0.25
    actions = torch.tensor([[2, 4]])
    targets = torch.full((1, 2, 6), -1, dtype=torch.int8)
    targets[0, 0, :2] = torch.tensor([1, 0], dtype=torch.int8)
    targets[0, 1, 2] = 0

    loss = observed_survival_loss(survival, actions, targets)
    expected = -(np.log(0.8) + np.log(0.2) + np.log(0.75)) / 3
    assert loss.item() == pytest.approx(expected, rel=1e-6)
    loss.backward()
    gradient = survival.grad
    assert gradient is not None
    nonzero = {(int(i), int(j), int(k), int(h)) for i, j, k, h in torch.nonzero(gradient)}
    assert nonzero == {(0, 0, 2, 0), (0, 0, 2, 1), (0, 1, 4, 2)}


@pytest.mark.parametrize("invalid", [float("nan"), 0.5, -0.5])
def test_invalid_labels_are_not_silently_censored(invalid: float) -> None:
    labels = torch.ones(1, 1, 6)
    labels[0, 0, 1] = invalid
    with pytest.raises(ValueError, match="targets"):
        observed_survival_loss(torch.full((1, 1, 5, 6), 0.5), torch.zeros(1, 1, dtype=torch.long), labels)


def test_batched_and_incremental_inference_match_reset_and_stay_causal() -> None:
    torch.manual_seed(3)
    model = RouteRiskModel(RouteRiskConfig(hidden_dim=6)).eval()
    inputs = _inputs()
    with torch.no_grad():
        batched, final_hidden = model(**inputs)
        hidden = None
        pieces = []
        for index in range(inputs["telemetry"].shape[1]):
            delta = torch.zeros(2) if index == 0 else (
                inputs["observation_times_seconds"][:, index]
                - inputs["observation_times_seconds"][:, index - 1]
            )
            estimate, hidden = model.step(
                inputs["telemetry"][:, index],
                inputs["on_roof"][:, index],
                inputs["ramp_visible"][:, index],
                inputs["roof_gap_depth"][:, index],
                delta,
                hidden=hidden,
            )
            pieces.append(estimate)
        incremental = torch.stack(pieces, dim=1)
    assert batched.shape == (2, 4, 5, 6)
    torch.testing.assert_close(incremental, batched, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(hidden, final_hidden, rtol=1e-5, atol=1e-6)
    assert bool((torch.diff(batched, dim=-1) <= 0).all())

    changed = {name: value.clone() for name, value in inputs.items()}
    changed["telemetry"][:, 2:] = 100.0
    changed["on_roof"][:, 2:] = ~changed["on_roof"][:, 2:]
    changed["ramp_visible"][:, 2:] = ~changed["ramp_visible"][:, 2:]
    changed["roof_gap_depth"][:, 2:] = 2
    changed["observation_times_seconds"][:, 2:] += 9.0
    with torch.no_grad():
        changed_estimate, _ = model(**changed)
        reset, _ = model.step(
            inputs["telemetry"][1, :1],
            inputs["on_roof"][1, :1],
            inputs["ramp_visible"][1, :1],
            inputs["roof_gap_depth"][1, :1],
            torch.zeros(1),
            hidden=None,
        )
    torch.testing.assert_close(changed_estimate[:, :2], batched[:, :2], rtol=0, atol=0)
    torch.testing.assert_close(reset, batched[1, :1], rtol=1e-5, atol=1e-6)


def test_model_learns_when_an_earlier_cue_changes_which_action_survives() -> None:
    torch.manual_seed(19)
    model = RouteRiskModel(RouteRiskConfig(hidden_dim=12))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.025)

    def examples(count):
        rows = torch.arange(count)
        cues = rows % 2
        telemetry = torch.zeros(count, 4, 83)
        telemetry[:, 0, 5] = cues.float()
        telemetry[:, :, 6:10] = torch.rand(count, 4, 4) * 0.03
        inputs = (
            telemetry, torch.zeros(count, 4, dtype=torch.bool),
            torch.zeros(count, 4, 3, dtype=torch.bool), torch.full((count, 4), -1),
            torch.arange(4).expand(count, 4) * 0.1,
        )
        # Only the final request has an observed result. Its frame no longer contains the cue.
        actions = torch.zeros(count, 4, dtype=torch.long)
        actions[:, -1] = 1 + (rows // 2) % 2
        targets = torch.full((count, 4, 6), -1, dtype=torch.int8)
        targets[:, -1, :] = (actions[:, -1] == 1 + cues).to(torch.int8)[:, None]
        return inputs, actions, targets

    train, actions, targets = examples(64)
    test, held_actions, held_targets = examples(24)
    for _ in range(90):
        survival, _ = model(*train)
        loss = observed_survival_loss(survival, actions, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        estimates, _ = model(*test)
        requested = estimates[torch.arange(24), -1, held_actions[:, -1]]
        assert (requested - held_targets[:, -1]).square().mean() < 0.05


def test_checkpoint_round_trip_preserves_risk_only_model(tmp_path: Path) -> None:
    torch.manual_seed(11)
    model = RouteRiskModel(RouteRiskConfig(hidden_dim=5)).eval()
    inputs = _inputs(batch=1, steps=3)
    with torch.no_grad():
        expected, _ = model(**inputs)
    path = save_route_risk_checkpoint(tmp_path / "risk.pt", model, metadata={"seed": 11})
    loaded, raw = load_route_risk_checkpoint(path)
    with torch.no_grad():
        actual, _ = loaded(**inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert raw["model_type"] == ROUTE_RISK_MODEL_TYPE
    assert raw["horizons_seconds"] == list(SURVIVAL_HORIZONS_SECONDS)
    assert raw["metadata"] == {"seed": 11}
    assert "optimizer_state" not in raw
    assert "policy_config" not in raw


def test_risk_checkpoint_never_replaces_existing_evidence_or_models(tmp_path: Path) -> None:
    path = tmp_path / "existing.pt"
    path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        save_route_risk_checkpoint(path, RouteRiskModel(), metadata={})
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def test_unsupported_action_has_no_score(tmp_path: Path) -> None:
    train, held = tmp_path / "train", tmp_path / "held"
    _write_episode(train, 0, steps=1)
    _write_episode(held, 99, steps=2)
    result = train_route_risk(train, held, tmp_path / "risk.pt", epochs=1)
    # Only NOOP was requested in training. The held-out LEFT step is not validation of a trained head.
    left = result["held_out_by_action"]["LEFT"][0]
    assert left["samples"] == 1 and left["training_samples"] == 0
    assert left["brier"] is None and left["constant_brier"] is None
    assert left["status"] == "untested"
    assert result["held_out_by_action"]["NOOP"][0]["status"] == "single_outcome"
    assert result["held_out_metrics"][0]["unsupported_samples"] == 1
    assert result["held_out_metrics"][0]["brier"] is None


def test_real_cli_learns_synthetic_signal_and_reports_training_baseline(tmp_path: Path) -> None:
    train = tmp_path / "train"
    held_out = tmp_path / "held-out"
    for identity in range(8):
        _write_episode(train, identity, outcome="survived" if identity % 2 else "failure")
    for identity in range(100, 104):
        _write_episode(held_out, identity, outcome="survived" if identity % 2 else "failure")
    output = tmp_path / "risk.pt"
    root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONPATH"] = str(root / "src") + os.pathsep + environment.get("PYTHONPATH", "")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "dawn_rl.subway.route_risk",
            "--train-dir",
            str(train),
            "--held-out-dir",
            str(held_out),
            "--output",
            str(output),
            "--epochs",
            "80",
            "--hidden-dim",
            "8",
            "--learning-rate",
            "0.03",
            "--seed",
            "4",
        ],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert output.is_file()
    assert result["final_train_loss"] < result["initial_train_loss"] * 0.25
    assert result["train_unverified_starts"] == 0
    assert result["held_out_unverified_starts"] == 0
    for metric in result["held_out_metrics"]:
        assert metric["status"] == "measured"
        assert metric["samples"] == 4
        assert metric["positives"] == 2
        assert metric["negatives"] == 2
        assert metric["training_constant"] == pytest.approx(0.5)
        assert metric["constant_brier"] == pytest.approx(0.25)
        assert metric["brier"] < 0.1
    _, checkpoint = load_route_risk_checkpoint(output)
    assert checkpoint["metadata"]["held_out_metrics"] == result["held_out_metrics"]
    assert checkpoint["metadata"]["training"]["seed"] == 4
    assert len(checkpoint["metadata"]["train"]["episodes"]) == 8
    archived = checkpoint["metadata"]["train"]["episodes"][0]
    assert len(archived["archive_sha256"]) == 64
    assert len(archived["clip_sha256"]) == 64


def test_unverified_starts_are_counted_and_excluded(tmp_path: Path) -> None:
    train = tmp_path / "train"
    held_out = tmp_path / "held-out"
    _write_episode(train, 0, outcome="failure")
    _write_episode(train, 1, outcome="survived", start_context="unverified")
    _write_episode(held_out, 2, outcome="failure")
    result = train_route_risk(train, held_out, tmp_path / "risk.pt", epochs=1, hidden_dim=4)
    assert result["train_episodes"] == 2
    assert result["train_episodes_used"] == 1
    assert result["train_unverified_starts"] == 1
    assert all(metric["training_constant"] == 0.0 for metric in result["held_out_metrics"])


def test_no_held_out_support_has_no_scores_or_success_claim(tmp_path: Path) -> None:
    train = tmp_path / "train"
    held_out = tmp_path / "held-out"
    _write_episode(train, 0, outcome="failure")
    _write_episode(held_out, 1, outcome="fully_censored")
    result = train_route_risk(train, held_out, tmp_path / "risk.pt", epochs=1, hidden_dim=4)
    for metric in result["held_out_metrics"]:
        assert metric["samples"] == metric["positives"] == metric["negatives"] == 0
        assert metric["brier"] is None
        assert metric["constant_brier"] is None
        assert "success" not in metric


def test_rejects_renamed_duplicate_clips_across_splits(tmp_path: Path) -> None:
    train = tmp_path / "train"
    held_out = tmp_path / "held-out"
    original = _write_episode(train, 0)
    held_out.mkdir()
    shutil.copyfile(original, held_out / "renamed.npz")
    with pytest.raises(ValueError, match="Duplicate episode clip"):
        train_route_risk(train, held_out, tmp_path / "risk.pt", epochs=1)


def test_rejects_differing_observation_settings(tmp_path: Path) -> None:
    train = tmp_path / "train"
    held_out = tmp_path / "held-out"
    _write_episode(train, 0)
    _write_episode(held_out, 1, crop_top=0.1)
    with pytest.raises(ValueError, match="Differing observation settings"):
        train_route_risk(train, held_out, tmp_path / "risk.pt", epochs=1)


def test_rejects_missing_split_and_no_usable_training_targets(tmp_path: Path) -> None:
    train = tmp_path / "train"
    held_out = tmp_path / "held-out"
    _write_episode(train, 0, outcome="fully_censored")
    _write_episode(held_out, 1)
    with pytest.raises(ValueError, match="No usable training targets"):
        train_route_risk(train, held_out, tmp_path / "risk.pt", epochs=1)
    with pytest.raises(ValueError, match="Missing training directory"):
        train_route_risk(tmp_path / "missing", held_out, tmp_path / "risk.pt", epochs=1)


def test_rejects_unsupported_episode_sources(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    original = _write_episode(source_dir, 0)
    train = tmp_path / "train"
    train.mkdir()
    with np.load(original, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays["source"] = np.asarray("recorded_demo")
    np.savez_compressed(train / "unsupported.npz", **arrays)
    held_out = tmp_path / "held-out"
    _write_episode(held_out, 1)
    with pytest.raises(ValueError, match="Only native training episodes are supported"):
        train_route_risk(train, held_out, tmp_path / "risk.pt", epochs=1)


def test_model_reads_current_detector_features_not_episode_outcome(tmp_path: Path) -> None:
    path = _write_episode(tmp_path / "episodes", 0, steps=2)
    episode = load_episode(path)
    model = RouteRiskModel(RouteRiskConfig(hidden_dim=4)).eval()
    inputs = {
        "telemetry": torch.from_numpy(episode["telemetry"].copy()).unsqueeze(0),
        "on_roof": torch.from_numpy(episode["on_roof"].copy()).unsqueeze(0),
        "ramp_visible": torch.from_numpy(episode["ramp_visible"].copy()).unsqueeze(0),
        "roof_gap_depth": torch.from_numpy(episode["roof_gap_depth"].copy()).unsqueeze(0),
        "observation_times_seconds": torch.from_numpy(episode["observation_times_seconds"].copy()).unsqueeze(0),
    }
    with torch.no_grad():
        before, _ = model(**inputs)
        episode["final_elapsed_seconds"] = 999.0
        episode["requested_actions"] = np.full_like(episode["requested_actions"], 4)
        after, _ = model(**inputs)
    torch.testing.assert_close(before, after, rtol=0, atol=0)
