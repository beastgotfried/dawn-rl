"""Episode experience archives and censor-aware survival targets."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dawn_rl.subway.config import SubwayEnvConfig, SubwayObservationConfig
from dawn_rl.subway.experience import load_episode, save_episode, survival_targets
from dawn_rl.subway.features import LaneFeatureSummary
from dawn_rl.subway.runner import SubwayLiveRuntime as _SubwayLiveRuntime
from dawn_rl.subway.stream import StreamFrame
from dawn_rl.subway.vision import ScreenReading, SubwayScreenState


def _payload(steps: int = 4) -> dict[str, object]:
    screens = np.arange(steps * 12 * 2 * 3, dtype=np.int32).reshape(steps, 12, 2, 3)
    return {
        "screens": (screens % 256).astype(np.uint8),
        "telemetry": np.arange(steps * 83, dtype=np.float32).reshape(steps, 83) / 100,
        "requested_actions": np.arange(steps, dtype=np.int64) % 5,
        "action_masks": np.ones((steps, 5), dtype=bool),
        "old_log_probs": np.linspace(-1.0, -0.2, steps, dtype=np.float32),
        "values": np.linspace(0.1, 0.4, steps, dtype=np.float32),
        "rewards_before_crash_attribution": np.linspace(0.1, 0.2, steps, dtype=np.float32),
        "observation_times_seconds": np.array([0.0, 0.5, 1.0, 2.0], dtype=np.float64)[:steps],
        "final_elapsed_seconds": 2.5 if steps == 4 else 0.25,
        "final_next_screen": np.full((12, 2, 3), 255, dtype=np.uint8),
        "termination_reason": "revive",
        "final_screen_state": "revive",
        "crash_backdate_steps": 2,
        "control_hz": 10.0,
        "policy_version": 7,
        "observation_metadata": {
            "control_hz": 10.0,
            "crop_top_fraction": 0.0,
            "crop_bottom_fraction": 0.0,
            "mask_overlay_band": None,
            "obs_width": 3,
            "obs_height": 2,
            "frame_stack": 4,
        },
        "on_roof": np.array([False, True, False, True], dtype=bool)[:steps],
        "ramp_visible": np.ones((steps, 3), dtype=bool),
        "roof_gap_depth": np.array([-1, 0, 1, 2], dtype=np.int16)[:steps],
    }


def test_round_trip_preserves_inputs_and_returns_read_only_arrays(tmp_path: Path) -> None:
    payload = _payload()
    arrays_before = {key: value.copy() for key, value in payload.items() if isinstance(value, np.ndarray)}
    metadata_before = dict(payload["observation_metadata"])

    path = save_episode(tmp_path, **payload)

    assert path.parent == tmp_path
    assert path.suffix == ".npz"
    assert not path.stat().st_mode & 0o222
    for key, before in arrays_before.items():
        np.testing.assert_array_equal(payload[key], before)
    assert payload["observation_metadata"] == metadata_before

    episode = load_episode(path)
    assert episode["schema"] == "dawn_rl.subway.episode_experience"
    assert episode["schema_version"] == 1
    assert episode["source"] == "native_train"
    assert episode["start_context"] == "unverified"
    assert episode["failure_confirmed"] is True
    assert episode["observation_metadata"] == metadata_before
    assert episode["rewards_before_crash_attribution"].shape == (4,)
    for key in arrays_before:
        np.testing.assert_array_equal(episode[key], arrays_before[key])
        assert not episode[key].flags.writeable


def test_restart_write_does_not_overwrite_and_new_actions_get_a_new_id(tmp_path: Path) -> None:
    payload = _payload()
    first = save_episode(tmp_path, **payload)
    original_bytes = first.read_bytes()

    assert save_episode(tmp_path, **payload) == first
    assert first.read_bytes() == original_bytes
    assert list(tmp_path.iterdir()) == [first]

    payload["requested_actions"][0] = 4
    second = save_episode(tmp_path, **payload)
    assert second != first
    assert first.read_bytes() == original_bytes
    np.testing.assert_array_equal(load_episode(second)["requested_actions"], payload["requested_actions"])


def test_conflicting_outcomes_cannot_reuse_an_archive(tmp_path: Path) -> None:
    payload = _payload()
    original = save_episode(tmp_path, **payload)
    payload.update(final_screen_state="title", termination_reason="title")
    with pytest.raises(FileExistsError):
        save_episode(tmp_path, **payload)
    assert load_episode(original)["failure_confirmed"] is True
    assert list(tmp_path.iterdir()) == [original]


def test_save_does_not_coerce_bad_labels_to_valid_actions(tmp_path: Path) -> None:
    payload = _payload()
    payload["requested_actions"] = [0, 1, 1.6, 3]
    with pytest.raises(ValueError, match="requested_actions"):
        save_episode(tmp_path, **payload)


@pytest.mark.parametrize(
    "case",
    [
        "length",
        "action_range",
        "action_mask",
        "metadata_json",
        "metadata_missing",
        "metadata_shape",
        "time_order",
        "time_nonfinite",
        "bad_features",
        "bad_probability",
        "end_before_observation",
    ],
)
def test_reader_rejects_malformed_episode_files(tmp_path: Path, case: str) -> None:
    valid = save_episode(tmp_path / "valid", **_payload())
    with np.load(valid, allow_pickle=False) as source:
        raw = {key: source[key] for key in source.files}

    if case == "length":
        raw["screens"] = raw["screens"][:-1]
    elif case == "action_range":
        raw["requested_actions"][0] = 5
    elif case == "action_mask":
        raw["requested_actions"][0] = 1
        raw["action_masks"][0, 1] = False
    elif case == "metadata_json":
        raw["observation_metadata"] = np.asarray("not json")
    elif case == "metadata_missing":
        metadata = json.loads(str(raw["observation_metadata"]))
        del metadata["obs_width"]
        raw["observation_metadata"] = np.asarray(json.dumps(metadata))
    elif case == "metadata_shape":
        metadata = json.loads(str(raw["observation_metadata"]))
        metadata["obs_width"] = 99
        raw["observation_metadata"] = np.asarray(json.dumps(metadata))
    elif case == "time_order":
        raw["observation_times_seconds"][2] = 0.25
    elif case == "time_nonfinite":
        raw["observation_times_seconds"][1] = np.nan
    elif case == "bad_features":
        raw["telemetry"][1, 0] = np.inf
    elif case == "bad_probability":
        raw["old_log_probs"][0] = 0.1
    elif case == "end_before_observation":
        raw["final_elapsed_seconds"] = np.asarray(1.5)

    malformed = tmp_path / "malformed.npz"
    np.savez_compressed(malformed, **raw)
    with pytest.raises(ValueError):
        load_episode(malformed)


def test_renamed_archive_with_another_episode_id_cannot_be_replayed(tmp_path: Path) -> None:
    original = save_episode(tmp_path, **_payload(), start_context="from_results")
    assert load_episode(original)["start_context"] == "from_results"
    other = original.rename(tmp_path / "episode-wrong-id.npz")
    with pytest.raises(ValueError, match="identity"):
        load_episode(other)


def test_confirmed_crash_targets_include_exact_failure_boundaries() -> None:
    times = np.array([0.0, 0.5, 2.0, 5.5])
    before = times.copy()
    targets = survival_targets(times, 6.0, confirmed_failure=True)
    np.testing.assert_array_equal(
        targets,
        np.array(
            [
                [1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 0, 0],
                [1, 1, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ],
            dtype=np.int8,
        ),
    )
    np.testing.assert_array_equal(times, before)


def test_premature_cutoff_is_censored_not_a_crash() -> None:
    times = np.array([0.0, 0.5, 2.0, 5.5])
    targets = survival_targets(times, 6.0, confirmed_failure=False)
    np.testing.assert_array_equal(
        targets,
        np.array(
            [
                [1, 1, 1, 1, -1, -1],
                [1, 1, 1, 1, -1, -1],
                [1, 1, 1, -1, -1, -1],
                [-1, -1, -1, -1, -1, -1],
            ],
            dtype=np.int8,
        ),
    )

    short = survival_targets(np.array([0.0, 0.5, 1.0, 2.0]), 2.5, confirmed_failure=False)
    assert not np.any(short == 0)
    np.testing.assert_array_equal(short[-1], np.full(6, -1, dtype=np.int8))

    offline_label = survival_targets(np.array([0.0, 0.5, 1.0, 2.0]), 2.5, confirmed_failure=True)
    assert offline_label[-1, 0] == 0
    assert offline_label[0, 0] == 1


class _FakeStream:
    def __init__(self, final_state: SubwayScreenState = SubwayScreenState.REVIVE) -> None:
        self.frames = [
            StreamFrame(
                rgb=np.full((8, 10, 3), index, dtype=np.uint8),
                obs_chw=np.full((3, 16, 16), index, dtype=np.uint8),
                captured_at=100.0 + index / 10,
                sequence_id=index,
            )
            for index in range(3)
        ]
        self.index = 0
        self.final_state = final_state

    def start(self) -> None:
        pass

    def latest(self) -> tuple[StreamFrame, np.ndarray]:
        frame = self.frames[self.index]
        return frame, np.concatenate([frame.obs_chw] * 4, axis=0)

    def dispatch_action(self, action: int) -> None:
        self.index = min(self.index + 1, len(self.frames) - 1)

    def diagnostics(self) -> dict[str, float]:
        return {"observed_source_hz": 60.0}


class _FakeLearner:
    instances: list[_FakeLearner] = []

    def __init__(self, model: object, config: object, *, device: str) -> None:
        self.model = model
        self.device = torch.device(device)
        self.counters = {"policy_version": 7}
        self.observation_metadata = None
        self.batch = None
        self.__class__.instances.append(self)

    def update(self, batch: object, *, seed: int, critic_only: bool) -> dict[str, object]:
        self.batch = batch
        return {
            "policy_version": 7,
            "batch_size": len(batch.actions),
            "critic_only": critic_only,
            "epochs_completed": 0,
            "explained_variance_before": 0.0,
            "epoch_exact_kls": [0.0],
            "entropy": 0.0,
        }

    def save(self, path: Path) -> Path:
        path.write_text("fake", encoding="utf-8")
        return path


def _run_native_train(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    experience: bool,
    final_state: SubwayScreenState = SubwayScreenState.REVIVE,
    max_episode_steps: int = 10,
) -> tuple[_FakeLearner, Path]:
    import dawn_rl.subway.runner as runner

    config = SubwayEnvConfig(observation=SubwayObservationConfig(obs_width=16, obs_height=16))
    stream = _FakeStream(final_state)
    runtime = _SubwayLiveRuntime(config, stream=stream, vision_path=None)
    runtime.hud_step = lambda _rgb: (0, 0)
    runtime.wait_for_game_over = lambda **_kwargs: None

    def classify(rgb: np.ndarray) -> ScreenReading:
        state = stream.final_state if int(rgb[0, 0, 0]) == 2 else SubwayScreenState.GAMEPLAY
        return ScreenReading(state, 0.0, 0.0, 0.0, 0.0, 0.0)

    runtime.detector = SimpleNamespace(classify=classify)

    def features(rgb: np.ndarray, **kwargs: object) -> LaneFeatureSummary:
        index = int(rgb[0, 0, 0])
        return LaneFeatureSummary(
            lane_probs=(0.0, 1.0, 0.0),
            estimated_lane=1,
            visual_confident=True,
            guard_close=0.0,
            grid=np.zeros((3, 6, 4), dtype=np.float32),
            on_roof=index == 1,
            ramp_extents=((1, 2), None, (3, 4)) if index == 0 else (None, None, None),
            roof_gap_depth=index if index < 2 else None,
        )

    class FakeModel:
        def eval(self) -> FakeModel:
            return self

    actions = iter([3, 4])
    monkeypatch.setattr(runner, "_load_cfg", lambda _path: config)
    monkeypatch.setattr(runner, "SubwayLiveRuntime", lambda *args, **kwargs: runtime)
    monkeypatch.setattr(runner, "SubwayImpalaActorCritic", lambda _config: FakeModel())
    monkeypatch.setattr(runner, "SubwayPPOLearner", _FakeLearner)
    monkeypatch.setattr(runner, "extract_lane_grid", features)
    monkeypatch.setattr(runner, "_bootstrap_value", lambda *args, **kwargs: 0.0)
    monkeypatch.setattr(
        runner,
        "_policy_decision",
        lambda *args, **kwargs: (next(actions), -0.25, 0.5, [1.0, 0.0, 0.0, 0.0, 0.0]),
    )
    monkeypatch.setattr(runner.time, "sleep", lambda _seconds: None)

    experience_dir = tmp_path / ("enabled" if experience else "disabled")
    argv = [
        "train",
        "--run-dir",
        str(tmp_path / ("run-enabled" if experience else "run-disabled")),
        "--max-updates",
        "1",
        "--rollout-steps",
        "1",
        "--crash-backdate-steps",
        "1",
        "--max-episode-steps",
        str(max_episode_steps),
        "--no-overlay",
        "--vision-path",
        "",
    ]
    if experience:
        argv.extend(["--experience-dir", str(experience_dir)])
    args = runner.build_parser().parse_args(argv)
    assert runner._cmd_train(args) == 0
    return _FakeLearner.instances[-1], experience_dir


def test_episode_duration_does_not_include_archive_write_time(tmp_path, monkeypatch):
    import dawn_rl.subway.runner as runner

    now = [0.0]

    def slow_archive(*args, **kwargs):
        now[0] += 15
        return save_episode(*args, **kwargs)

    monkeypatch.setattr(runner, "save_episode", slow_archive)
    monkeypatch.setattr(runner.time, "monotonic", lambda: now[0])
    _run_native_train(tmp_path, monkeypatch, experience=True)
    first = (tmp_path / "run-enabled" / "events.jsonl").read_text().splitlines()[0]
    assert json.loads(first)["survival_seconds"] == 0.0


def test_native_train_saves_terminal_evidence_before_ppo_backdating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    learner, experience_dir = _run_native_train(tmp_path, monkeypatch, experience=True)
    paths = list(experience_dir.glob("*.npz"))
    assert len(paths) == 1
    episode = load_episode(paths[0])

    assert episode["start_context"] == "unverified"  # attached to gameplay without a results transition
    assert episode["screens"].shape[0] == 2
    np.testing.assert_array_equal(episode["requested_actions"], [3, 4])
    np.testing.assert_allclose(episode["observation_times_seconds"], [0.0, 0.1])
    assert episode["final_elapsed_seconds"] == pytest.approx(0.2)
    np.testing.assert_array_equal(episode["final_next_screen"], np.full((12, 16, 16), 2, dtype=np.uint8))
    assert episode["final_screen_state"] == "revive"
    assert episode["termination_reason"] == "revive"
    assert episode["failure_confirmed"] is True
    assert episode["crash_backdate_steps"] == 1
    assert episode["policy_version"] == 7
    np.testing.assert_array_equal(episode["on_roof"], [False, True])
    np.testing.assert_array_equal(episode["ramp_visible"], [[True, False, True], [False, False, False]])
    np.testing.assert_array_equal(episode["roof_gap_depth"], [0, 1])
    assert np.all(episode["rewards_before_crash_attribution"] >= 0.0)

    assert len(learner.batch.actions) == 1
    assert learner.batch.rewards[0].item() == pytest.approx(-10.0)
    assert learner.batch.terminated.tolist() == [True]


def test_native_train_censors_missing_pause_icon_and_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_native_train(tmp_path, monkeypatch, experience=True, final_state=SubwayScreenState.TITLE)
    ambiguous_path = next((tmp_path / "enabled").glob("*.npz"))
    ambiguous = load_episode(ambiguous_path)
    assert ambiguous["final_screen_state"] == "title"
    assert ambiguous["termination_reason"] == "title"
    assert ambiguous["failure_confirmed"] is False
    assert ambiguous["screens"].shape[0] == 2
    assert not np.any(survival_targets(
        ambiguous["observation_times_seconds"],
        ambiguous["final_elapsed_seconds"],
        confirmed_failure=ambiguous["failure_confirmed"],
    ) == 0)

    monkeypatch.undo()
    learner, experience_dir = _run_native_train(
        tmp_path / "truncated", monkeypatch, experience=True, max_episode_steps=1
    )
    truncated = load_episode(next(experience_dir.glob("*.npz")))
    assert truncated["final_screen_state"] == "gameplay"
    assert truncated["termination_reason"] == "safety_truncation"
    assert truncated["failure_confirmed"] is False
    assert truncated["screens"].shape[0] == 1
    assert np.all(survival_targets(
        truncated["observation_times_seconds"],
        truncated["final_elapsed_seconds"],
        confirmed_failure=truncated["failure_confirmed"],
    ) == -1)
    assert learner.batch.truncated.tolist() == [True]
    assert learner.batch.terminated.tolist() == [False]


def test_experience_option_is_native_train_only() -> None:
    from dawn_rl.subway.runner import build_parser

    parser = build_parser()
    assert parser.parse_args(["train"]).experience_dir is None
    for argv in (["record", "--experience-dir", "x"], ["eval", "--checkpoint", "x", "--experience-dir", "x"]):
        with pytest.raises(SystemExit):
            parser.parse_args(argv)


def test_native_train_opt_out_preserves_ppo_batch_and_writes_no_experience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enabled, enabled_dir = _run_native_train(tmp_path, monkeypatch, experience=True)
    disabled, disabled_dir = _run_native_train(tmp_path, monkeypatch, experience=False)

    assert not disabled_dir.exists()
    for field in (
        "screens",
        "telemetry",
        "actions",
        "old_log_probs",
        "values",
        "rewards",
        "terminated",
        "truncated",
        "next_values",
        "action_masks",
    ):
        assert torch.equal(getattr(enabled.batch, field), getattr(disabled.batch, field)), field
