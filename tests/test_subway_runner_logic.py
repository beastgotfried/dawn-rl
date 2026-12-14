"""Offline tests for pure Subway live-runner logic."""
from __future__ import annotations

from collections import deque
from pathlib import Path
import queue

import cv2
import numpy as np
import pytest
import torch

from dawn_rl.subway.config import (
    SubwayControlConfig,
    SubwayEnvConfig,
    SubwayObservationConfig,
    SubwayRewardConfig,
    SubwayUIConfig,
)
from dawn_rl.subway.env import SubwayAction
from dawn_rl.subway.features import SINGLE_STEP_FEATURE_DIM
from dawn_rl.subway.learner import SubwayPPOConfig, SubwayPPOLearner, SubwayRolloutBatch
from dawn_rl.subway.policy import SubwayImpalaActorCritic, SubwayPolicyConfig
from dawn_rl.subway.runner import (
    LaneTracker,
    SubwayLiveRuntime,
    _validate_checkpoint_observation,
    backdate_crash,
    build_parser,
    compute_coin_reward,
    compute_step_reward,
    observation_metadata,
    observation_metadata_mismatches,
)
from dawn_rl.subway.stream import SubwayStreamClient


FIXTURE_DIR = Path(__file__).with_name("fixtures") / "subway_hud"
CROP_X = 394
CROP_Y = 87
CROP_WIDTH = 134
CROP_HEIGHT = 90


def _load_fixture(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert bgr is not None, path
    assert bgr.shape == (CROP_HEIGHT, CROP_WIDTH, 3)
    frame = np.zeros((1200, 540, 3), dtype=np.uint8)
    frame[
        CROP_Y : CROP_Y + CROP_HEIGHT,
        CROP_X : CROP_X + CROP_WIDTH,
    ] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return frame


def test_lane_tracker_lock_reconcile_and_clamping() -> None:
    tracker = LaneTracker(lane=1)
    assert tracker.dispatch(SubwayAction.LEFT, now=10.0) == 0
    assert tracker.reconcile(2, True, now=10.17) == 0
    assert tracker.reconcile(2, False, now=10.18) == 0
    assert tracker.reconcile(2, True, now=10.18) == 2

    # Lateral dispatch clamps at track walls and starts a fresh lock.
    assert tracker.dispatch(SubwayAction.RIGHT, now=11.0) == 2
    assert tracker.reconcile(0, True, now=11.10) == 2
    assert tracker.reconcile(-8, True, now=11.18) == 0
    assert tracker.dispatch(SubwayAction.LEFT, now=12.0) == 0
    assert tracker.reconcile(99, True, now=12.18) == 2


def test_reward_uses_per_step_values_action_cost_and_crash_penalty() -> None:
    config = SubwayRewardConfig(
        alive_reward_base=0.10,
        alive_reward_growth_per_step=0.0002,
        alive_reward_cap=0.25,
        crash_penalty=-3.0,
        action_cost=-0.01,
        flapping_penalty=-0.05,
        flapping_window_steps=3,
    )
    history: deque[tuple[int, int]] = deque()
    assert compute_step_reward(config, SubwayAction.NOOP, 0, False, history) == pytest.approx(0.10)
    assert compute_step_reward(config, SubwayAction.NOOP, 1, False, history) == pytest.approx(0.1002)
    assert compute_step_reward(config, SubwayAction.JUMP, 2, False, history) == pytest.approx(0.0904)
    assert compute_step_reward(config, SubwayAction.NOOP, 1000, False, history) == pytest.approx(0.25)
    assert compute_step_reward(config, SubwayAction.LEFT, 3, True, history) == pytest.approx(-3.0)


def test_reward_flapping_uses_configured_step_window() -> None:
    config = SubwayRewardConfig(
        alive_reward_base=0.10,
        alive_reward_growth_per_step=0.0002,
        alive_reward_cap=0.25,
        crash_penalty=-3.0,
        action_cost=-0.01,
        flapping_penalty=-0.05,
        flapping_window_steps=3,
    )
    history: deque[tuple[int, int]] = deque()
    first = compute_step_reward(config, SubwayAction.LEFT, 1, False, history)
    second = compute_step_reward(config, SubwayAction.RIGHT, 2, False, history)
    third = compute_step_reward(config, SubwayAction.LEFT, 3, False, history)
    assert first == pytest.approx(0.0902)
    assert second == pytest.approx(0.0904)
    assert third == pytest.approx(0.1006 - 0.01 - 0.05)


def test_crash_backdate_drops_two_steps_and_marks_new_terminal() -> None:
    rewards = [0.10, 0.11, 0.12, 0.13, 0.14]
    terminated = [False] * 5
    truncated = [False, False, False, False, True]
    keep = backdate_crash(
        rewards,
        terminated,
        truncated,
        backdate_steps=2,
        crash_penalty=-3.0,
    )
    assert keep == 3
    assert rewards == pytest.approx([0.10, 0.11, -3.0])
    assert terminated == [False, False, True]
    assert truncated == [False, False, False]


def test_crash_backdate_always_keeps_one_transition() -> None:
    rewards = [0.10, 0.11]
    terminated = [False, False]
    truncated = [False, False]
    keep = backdate_crash(
        rewards,
        terminated,
        truncated,
        backdate_steps=2,
        crash_penalty=-3.0,
    )
    assert keep == 1
    assert rewards == [-3.0]
    assert terminated == [True]
    assert truncated == [False]


def test_observation_metadata_detects_mismatch_and_warns_for_old_checkpoint(
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = SubwayEnvConfig(
        observation=SubwayObservationConfig(
            crop_top_fraction=0.04,
            crop_bottom_fraction=0.03,
            mask_overlay_band=(0.80, 0.90),
            obs_width=96,
            obs_height=128,
            frame_stack=3,
        )
    )
    live = observation_metadata(config, 10.0)
    stored = dict(live)
    assert observation_metadata_mismatches(stored, live) == []
    _validate_checkpoint_observation(stored, live)
    assert capsys.readouterr().out == ""

    stored["control_hz"] = 20.0
    stored["mask_overlay_band"] = [0.81, 0.92]
    mismatches = observation_metadata_mismatches(stored, live)
    assert len(mismatches) == 2
    assert any(item.startswith("control_hz:") for item in mismatches)
    assert any(item.startswith("mask_overlay_band:") for item in mismatches)
    with pytest.raises(ValueError, match="Checkpoint observation metadata mismatch"):
        _validate_checkpoint_observation(stored, live)

    _validate_checkpoint_observation(None, live)
    warning_lines = capsys.readouterr().out.splitlines()
    assert len(warning_lines) == 1
    assert "no observation metadata" in warning_lines[0]


def test_critic_only_update_preserves_every_non_critic_parameter() -> None:
    torch.manual_seed(4)
    model = SubwayImpalaActorCritic(
        SubwayPolicyConfig(
            frame_stack=1,
            image_height=30,
            image_width=24,
            depths=(4, 4, 4),
            embedding_dim=16,
            hidden_dim=12,
            telemetry_hidden_dim=8,
        )
    )
    learner = SubwayPPOLearner(
        model,
        SubwayPPOConfig(
            learning_rate=1e-3,
            critic_learning_rate=1e-3,
            epochs=2,
            minibatch_size=4,
            target_kl=None,
        ),
    )
    count = 8
    screens = torch.randint(0, 256, (count, 3, 30, 24), dtype=torch.uint8)
    telemetry = torch.rand(count, SINGLE_STEP_FEATURE_DIM)
    with torch.no_grad():
        actions, old_log_probs, _, values, _ = learner.model.act_and_evaluate(screens, telemetry)
    batch = SubwayRolloutBatch(
        screens=screens,
        telemetry=telemetry,
        actions=actions,
        old_log_probs=old_log_probs,
        values=values,
        rewards=torch.linspace(-1.0, 1.0, count),
        terminated=torch.tensor([False] * (count - 1) + [True]),
        truncated=torch.zeros(count, dtype=torch.bool),
        next_values=torch.zeros(count),
        action_masks=torch.ones(count, 5, dtype=torch.bool),
    )
    before = {name: value.detach().clone() for name, value in learner.model.state_dict().items()}

    stats = learner.update(batch, seed=3, critic_only=True)

    assert stats["critic_only"] is True
    after = learner.model.state_dict()
    critic_names = {
        name
        for name in before
        if name.startswith("critic_trunk.") or name.startswith("value_head.")
    }
    assert critic_names
    for name in before.keys() - critic_names:
        assert torch.equal(before[name], after[name]), name
    assert any(not torch.equal(before[name], after[name]) for name in critic_names)


def test_noop_dispatch_drains_queued_swipes_without_grpc() -> None:
    client = SubwayStreamClient.__new__(SubwayStreamClient)
    client.ui = SubwayUIConfig()
    client._gesture_q = queue.Queue(maxsize=2)
    client._gesture_q.put(("swipe", client.ui.swipe_left))
    client._gesture_q.put(("swipe", client.ui.swipe_right))

    client.dispatch_action(SubwayAction.NOOP)

    assert client._gesture_q.empty()


def test_runtime_passes_configured_swipe_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class FakeStream:
        def __init__(self, *args: object, **kwargs: object) -> None:
            captured["args"] = args
            captured.update(kwargs)

        def close(self) -> None:
            pass

    monkeypatch.setattr("dawn_rl.subway.runner.SubwayStreamClient", FakeStream)
    config = SubwayEnvConfig(
        control=SubwayControlConfig(swipe_steps=5, swipe_duration_seconds=0.021)
    )
    runtime = SubwayLiveRuntime(config)
    assert captured["swipe_steps"] == 5
    assert captured["swipe_duration_seconds"] == pytest.approx(0.021)
    runtime.close()


def test_control_and_ppo_cli_defaults() -> None:
    parser = build_parser()
    for argv in (
        ["check"],
        ["record"],
        ["train"],
        ["eval", "--checkpoint", "model.pt"],
    ):
        args = parser.parse_args(argv)
        assert args.control_hz == pytest.approx(10.0)

    args = parser.parse_args(["train"])
    assert args.max_episode_steps == 3000
    assert args.crash_backdate_steps == 2
    assert args.critic_warmup_updates == 3
    assert args.critic_learning_rate == pytest.approx(2e-3)
    assert args.gamma == pytest.approx(0.90)
    assert args.entropy_coef == pytest.approx(0.001)


def test_compute_coin_reward_zero_when_disabled() -> None:
    config = SubwayRewardConfig(coin_reward=0.0, coin_reward_max_per_step=0.10)
    assert compute_coin_reward(config, 5) == pytest.approx(0.0)


def test_compute_coin_reward_linear_region() -> None:
    config = SubwayRewardConfig(coin_reward=0.02, coin_reward_max_per_step=0.10)
    assert compute_coin_reward(config, 3) == pytest.approx(0.06)
    assert compute_coin_reward(config, 5) == pytest.approx(0.10)


def test_compute_coin_reward_caps_at_max() -> None:
    config = SubwayRewardConfig(coin_reward=0.02, coin_reward_max_per_step=0.10)
    assert compute_coin_reward(config, 10) == pytest.approx(0.10)


def test_compute_coin_reward_negative_delta_gives_zero() -> None:
    config = SubwayRewardConfig(coin_reward=0.02, coin_reward_max_per_step=0.10)
    assert compute_coin_reward(config, -3) == pytest.approx(0.0)


def test_hud_step_reports_exact_coin_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeStream:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr("dawn_rl.subway.runner.SubwayStreamClient", FakeStream)
    config = SubwayEnvConfig()
    rt = SubwayLiveRuntime(config)

    frame0 = _load_fixture(FIXTURE_DIR / "run01_001_s000000_c0.png")
    frame1 = _load_fixture(FIXTURE_DIR / "run01_030_s000035_c2.png")

    assert rt.hud_step(frame0) == (0, 0)
    assert rt.hud_step(frame1) == (35, 2)
    assert rt.hud_tracker.last_score == 35
    assert rt.hud_tracker.last_coins == 2

    rt.close()


def test_shipped_config_parses_coin_reward() -> None:
    config = SubwayEnvConfig.from_file("configs/subway/subway-surfers-android-v1.json")
    assert config.reward.coin_reward == pytest.approx(0.02)
    assert config.reward.coin_reward_max_per_step == pytest.approx(0.10)


def test_overlay_line_carries_the_real_action_distribution() -> None:
    from dawn_rl.subway.overlay import format_overlay_line

    line = format_overlay_line(
        action_probs=[0.90, 0.0, 0.06, 0.03, 0.01],
        current_lane=0,
        chosen_action=2,
        value_estimate=-0.531,
        tag="PPO v0021",
        action_mask=[True, False, True, True, True],
    )
    assert line == "v2,0.9000,0.0000,0.0600,0.0300,0.0100,-0.531,0,2,10111,PPO v0021\n"


def test_overlay_line_for_a_scripted_choice_has_no_value_and_a_safe_tag() -> None:
    from dawn_rl.subway.overlay import format_overlay_line

    line = format_overlay_line(
        action_probs=[0.0, 0.0, 0.0, 1.0, 0.0],
        current_lane=7,
        chosen_action=3,
        value_estimate=None,
        tag="BOT,rules\n",
    )
    assert line == "v2,0.0000,0.0000,0.0000,1.0000,0.0000,NaN,2,3,11111,BOTrules\n"
    with pytest.raises(ValueError):
        format_overlay_line(action_probs=[1.0], current_lane=1, chosen_action=0, value_estimate=0.0, tag="x")


def test_vision_picture_marks_a_jump_barrier_and_open_cells() -> None:
    from dawn_rl.subway.features import LaneFeatureSummary
    from dawn_rl.subway.vision_debug import render_vision

    grid = np.zeros((3, 6, 4), dtype=np.float32)
    grid[1, 2, 1] = 1.0  # jump barrier, centre lane
    grid[0, :, 0] = 1.0  # train along the left lane
    summary = LaneFeatureSummary((0.0, 1.0, 0.0), 1, True, 0.0, grid)
    frame = np.zeros((1200, 540, 3), dtype=np.uint8)
    view = render_vision(frame, summary, 1, model_input=np.full((120, 84, 3), 90, dtype=np.uint8))

    assert view.shape == (750, 540, 3)
    colours = {tuple(int(c) for c in pixel) for pixel in view.reshape(-1, 3)[::7]}
    flat = view.reshape(-1, 3)
    assert (flat == (255, 215, 0)).all(axis=1).any()  # jump node
    assert (flat == (255, 70, 70)).all(axis=1).any()  # train nodes
    assert (flat == (60, 220, 120)).all(axis=1).any()  # open nodes
    assert (90, 90, 90) in colours  # network input inset


def test_dashboard_state_reads_run_files(tmp_path) -> None:
    import json as _json

    from dawn_rl.subway.dashboard import collect_state

    run = tmp_path / "run"
    run.mkdir()
    (run / "events.jsonl").write_text(
        _json.dumps({"event": "episode", "episode": 1, "steps": 50, "survival_seconds": 5.0}) + "\n"
        + _json.dumps({"event": "ppo_update", "policy_version": 2, "entropy": 0.1}) + "\n"
        + '{"event": "episode", "epis',  # a line still being written
        encoding="utf-8",
    )
    base = tmp_path / "noop"
    base.mkdir()
    (base / "summary.json").write_text(_json.dumps({"median_survival_seconds": 4.61, "episodes": 15}), encoding="utf-8")
    log = tmp_path / "pipe.log"
    log.write_text("[23:00:00] BC start\n[23:20:00] gate passed; PPO loop start\n", encoding="utf-8")
    state = collect_state(
        run_dir=run, bc_progress=tmp_path / "none.jsonl", pipeline_log=log, test_dir=tmp_path / "none",
        baselines=[("do nothing", base), ("missing", tmp_path / "missing")], vision_path=tmp_path / "v.jpg", now=100.0,
    )
    assert [e["episode"] for e in state["ppo"]["episodes"]] == [1]
    assert state["ppo"]["updates"][0]["policy_version"] == 2
    assert state["baselines"] == [{"label": "do nothing", "median": 4.61, "episodes": 15}]
    assert state["phase"].startswith("gate passed")
    assert state["bc"] == [] and state["vision_age_seconds"] is None


def test_bc_checkpoint_gets_a_fresh_critic_that_reads_the_grid(tmp_path) -> None:
    from dawn_rl.subway.policy import load_subway_checkpoint, save_subway_checkpoint

    small = dict(frame_stack=1, image_height=30, image_width=24, depths=(4, 4, 4), embedding_dim=16, hidden_dim=12, telemetry_hidden_dim=8)
    legacy = SubwayImpalaActorCritic(SubwayPolicyConfig(**small, critic_reads_telemetry=False))
    optimizer = torch.optim.Adam(legacy.parameters(), lr=1e-3)
    path = tmp_path / "bc.pt"
    save_subway_checkpoint(path, model=legacy, optimizer=optimizer, counters={"policy_version": 1}, metadata={"source": "dawn_bc"})
    raw = torch.load(path, weights_only=False)
    raw["policy_config"].pop("critic_reads_telemetry")  # a checkpoint from before the field existed
    torch.save(raw, path)

    same, _ = load_subway_checkpoint(path)
    assert same.critic_trunk[0].in_features == 12  # plain load keeps the stored shape

    learner = SubwayPPOLearner.from_checkpoint(path, config=SubwayPPOConfig())
    assert learner.model.critic_trunk[0].in_features == 12 + SINGLE_STEP_FEATURE_DIM
    assert learner.model.critic_encoder is not None  # the new critic has its own picture encoder
    for name, value in legacy.state_dict().items():
        if not name.startswith(("critic_trunk.", "value_head.")):
            assert torch.equal(value, learner.model.state_dict()[name]), name

    screen = torch.randint(0, 256, (2, 3, 30, 24), dtype=torch.uint8)
    grid_a = torch.zeros(2, SINGLE_STEP_FEATURE_DIM)
    grid_b = torch.ones(2, SINGLE_STEP_FEATURE_DIM)
    with torch.no_grad():
        learner.model.telemetry_encoder[0].weight.zero_()  # the actor path now ignores the grid
        learner.model.telemetry_encoder[0].bias.zero_()
        logits_a, value_a = learner.model(screen, grid_a)
        logits_b, value_b = learner.model(screen, grid_b)
    assert torch.equal(logits_a, logits_b)
    assert not torch.equal(value_a, value_b)  # the critic reads the grid directly

    resumed = SubwayPPOLearner.from_checkpoint(learner.save(tmp_path / "ppo.pt"), config=SubwayPPOConfig())
    assert resumed.model.critic_trunk[0].in_features == 12 + SINGLE_STEP_FEATURE_DIM
    assert torch.equal(resumed.model.value_head.weight, learner.model.value_head.weight)


def test_stumble_detector_ignores_the_run_start_and_flicker() -> None:
    from dawn_rl.subway.runner import StumbleDetector

    detector = StumbleDetector(away_steps=8)
    start = [1.0] * 20  # the guard is close when a run starts: no stumble
    away = [0.0] * 10
    stumble = [1.0, 0.0, 1.0, 0.1, 1.0, 1.0]  # one stumble with a flickering reading
    fired = [detector.update(v) for v in start + away + stumble + [0.0] * 5 + [0.9] + [0.0] * 8 + [0.6]]
    assert [i for i, f in enumerate(fired) if f] == [30, 50]

    detector.reset()
    assert detector.update(1.0) is False


def test_shipped_config_has_a_stumble_penalty() -> None:
    config = SubwayEnvConfig.from_file("configs/subway/subway-surfers-android-v1.json")
    assert config.reward.stumble_penalty == pytest.approx(-0.5)
    with pytest.raises(ValueError):
        SubwayRewardConfig(stumble_penalty=0.1)


def _menu_frame(name: str, top: int, left: int = 0) -> np.ndarray:
    from PIL import Image

    crop = np.asarray(Image.open(Path(__file__).with_name("fixtures") / "subway_menu" / name).convert("RGB"), dtype=np.uint8)
    frame = np.zeros((1200, 540, 3), dtype=np.uint8)
    frame[top : top + crop.shape[0], left : left + crop.shape[1]] = crop
    return frame


def test_close_button_is_found_on_a_menu_and_not_on_the_home_screen() -> None:
    from dawn_rl.subway.vision import find_close_button

    found = find_close_button(_menu_frame("characters_menu_rows1080.png", 1080))
    assert found is not None
    assert abs(found[0] - 270) <= 4 and abs(found[1] - 1165) <= 6
    # The home screen has red notification badges in the same window; none is a close button.
    assert find_close_button(_menu_frame("home_right_edge_rows150_cols400.png", 150, 400)) is None
    assert find_close_button(np.zeros((1200, 540, 3), dtype=np.uint8)) is None


def test_unknown_screen_is_left_only_through_a_seen_close_button_or_tap_to_play() -> None:
    from types import SimpleNamespace

    import dawn_rl.subway.runner as runner_module
    from dawn_rl.subway.vision import ScreenReading, SubwayScreenState

    taps: list[tuple[int, int]] = []
    frames = iter([
        _menu_frame("characters_menu_rows1080.png", 1080),          # a menu: close it
        _menu_frame("home_right_edge_rows150_cols400.png", 150, 400),  # home: tap to play
        np.zeros((1200, 540, 3), dtype=np.uint8),
        np.zeros((1200, 540, 3), dtype=np.uint8),
    ])
    current = {"rgb": None}

    class FakeStream:
        def latest(self):
            return SimpleNamespace(rgb=current["rgb"]), np.zeros((12, 120, 84), dtype=np.uint8)

        def tap_sync(self, x: int, y: int) -> None:
            taps.append((x, y))

        def reset_history(self) -> None:
            pass

        def close(self) -> None:
            pass

    states = iter([SubwayScreenState.TITLE, SubwayScreenState.TITLE, SubwayScreenState.GAMEPLAY])

    def classify(_rgb):
        state = next(states)
        return ScreenReading(
            state=state,
            pause_blue_fraction=0.4 if state == SubwayScreenState.GAMEPLAY else 0.0,
            pause_white_fraction=0.2, play_green_fraction=0.0, revive_white_fraction=0.0, high_score_orange_fraction=0.0,
        )

    config = SubwayEnvConfig(control=SubwayControlConfig(intro_settle_seconds=0.0))
    runtime = SubwayLiveRuntime(config, stream=FakeStream(), vision_path=None)
    runtime.detector = SimpleNamespace(classify=classify)
    original_latest = FakeStream.latest

    def latest_and_advance(self):
        if current["rgb"] is None or len(taps) != latest_and_advance.seen:
            current["rgb"] = next(frames)
            latest_and_advance.seen = len(taps)
        return original_latest(self)

    latest_and_advance.seen = -1
    FakeStream.latest = latest_and_advance
    original_sleep = runner_module.time.sleep
    runner_module.time.sleep = lambda _seconds: None
    try:
        runtime.wait_for_gameplay()
    finally:
        runner_module.time.sleep = original_sleep
    assert len(taps) == 2
    assert abs(taps[0][0] - 540) <= 8 and abs(taps[0][1] - 2330) <= 12  # the seen close button
    assert taps[1] == tuple(config.ui.title_play_tap)                    # no blind tap elsewhere


def test_keyboard_server_sends_keys_at_once_and_queues_their_labels() -> None:
    import json as _json
    import socket
    import urllib.request

    from dawn_rl.subway.imitation import KeyboardActionServer

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    sent: list[int] = []
    picture = np.zeros((96, 54, 3), dtype=np.uint8)
    server = KeyboardActionServer(port=port, on_action=sent.append, frame_source=lambda: picture)
    server.start()
    try:
        base = f"http://127.0.0.1:{port}"

        def key(action: int) -> None:
            urllib.request.urlopen(urllib.request.Request(f"{base}/key?a={action}", method="POST")).close()

        assert not server.armed.is_set()
        key(1)  # no run is live: not sent, not queued, but the player is now at the page
        assert sent == [] and server.pop_recent_action() == 0
        assert server.armed.is_set()
        server.begin_run()
        for action in (1, 1, 3, 9):  # 9 is not an action and must be ignored
            key(action)
        assert sent == [1, 1, 3]  # sent to the game at once, in order
        assert [server.pop_recent_action() for _ in range(4)] == [1, 1, 3, 0]
        status = _json.loads(urllib.request.urlopen(f"{base}/status").read())
        assert status["state"] == "PLAY" and status["keys_this_run"] == 3
        server.end_run()
        key(2)
        assert sent == [1, 1, 3]
        page = urllib.request.urlopen(base).read()
        assert b"KeyW" in page and b"KeyA" in page and b"Stop and save" in page
        stream = urllib.request.urlopen(f"{base}/stream.mjpg")
        assert b"image/jpeg" in stream.read(200)
        stream.close()
        urllib.request.urlopen(urllib.request.Request(f"{base}/stop", method="POST")).close()
        assert server.stop_requested.is_set()
    finally:
        server.stop()


def test_key_label_goes_to_the_picture_the_player_saw() -> None:
    from dawn_rl.subway.runner import place_key_label

    free = [True] * 5
    actions = [0, 0]
    assert place_key_label(actions, SubwayAction.JUMP, free) == 0
    assert actions == [0, 3]  # the step before the key gets the label
    assert place_key_label(actions, SubwayAction.LEFT, free) == 1
    assert actions == [0, 3]  # that step has a label already: the new one stays on the current step
    assert place_key_label([], SubwayAction.ROLL, free) == 4
    wall = [True, False, True, True, True]
    quiet = [0]
    assert place_key_label(quiet, SubwayAction.LEFT, wall) == 0 and quiet == [0]  # swipe into the wall: no label
    assert place_key_label(quiet, SubwayAction.NOOP, free) == 0 and quiet == [0]


def test_tap_to_continue_line_is_seen_only_on_the_reward_screen() -> None:
    from dawn_rl.subway.vision import find_close_button, sees_tap_to_continue

    reward = _menu_frame("tap_to_continue_rows1120.png", 1120)
    assert sees_tap_to_continue(reward) is True
    assert find_close_button(reward) is None
    assert sees_tap_to_continue(_menu_frame("characters_menu_rows1080.png", 1080)) is False
    assert sees_tap_to_continue(np.zeros((1200, 540, 3), dtype=np.uint8)) is False


def test_exploration_adds_random_legal_actions_only_on_quiet_steps() -> None:
    from dawn_rl.subway.runner import exploration_action

    rng = np.random.default_rng(0)
    left_lane_mask = [True, False, True, True, True]
    # The bot's own action always wins, and a recent action blocks a random one.
    assert exploration_action(SubwayAction.JUMP, left_lane_mask, 99, rng, rate=1.0) == SubwayAction.JUMP
    assert exploration_action(SubwayAction.NOOP, left_lane_mask, 2, rng, rate=1.0) == SubwayAction.NOOP
    assert exploration_action(SubwayAction.NOOP, left_lane_mask, 99, rng, rate=0.0) == SubwayAction.NOOP
    drawn = {exploration_action(SubwayAction.NOOP, left_lane_mask, 99, rng, rate=1.0) for _ in range(200)}
    assert drawn == {int(SubwayAction.RIGHT), int(SubwayAction.JUMP), int(SubwayAction.ROLL)}  # never the masked LEFT


def test_critic_pretraining_learns_recorded_returns_and_leaves_the_actor_alone(tmp_path) -> None:
    import json as _json

    from dawn_rl.subway.runner import pretrain_critic

    # 20 recorded episodes of 30 steps; the picture gets brighter over the last 8 steps before the crash.
    rng = np.random.default_rng(0)
    episodes, steps = 20, 30
    screens = rng.integers(0, 30, size=(episodes * steps, 3, 30, 24), dtype=np.uint8)
    for episode in range(episodes):
        for k in range(8):
            screens[episode * steps + steps - 8 + k] += np.uint8(25 * (k + 1))
    path = tmp_path / "bot.npz"
    np.savez_compressed(
        path, screens=screens, actions=np.zeros(episodes * steps, dtype=np.int64),
        telemetry=np.zeros((episodes * steps, SINGLE_STEP_FEATURE_DIM), dtype=np.float32),
    )
    path.with_suffix(".json").write_text(_json.dumps({"episodes": [{"steps": steps}] * episodes}), encoding="utf-8")

    torch.manual_seed(0)
    model = SubwayImpalaActorCritic(SubwayPolicyConfig(
        frame_stack=1, image_height=30, image_width=24, depths=(4, 4, 4), embedding_dim=16, hidden_dim=16,
        telemetry_hidden_dim=8, critic_own_encoder=True,
    ))
    learner = SubwayPPOLearner(model, SubwayPPOConfig(gamma=0.9))
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    reward = SubwayRewardConfig(alive_reward_base=0.1, alive_reward_growth_per_step=0.0, alive_reward_cap=0.25, crash_penalty=-3.0, action_cost=-0.01)
    result = pretrain_critic(learner, [str(path)], reward, epochs=30, batch_size=32, learning_rate=2e-3)

    assert result["episodes"] == 20 and result["held_out_steps"] == 4 * steps
    assert result["kept_ev"] >= 0.6, result
    after = model.state_dict()
    critic = ("critic_trunk.", "value_head.", "critic_encoder.", "critic_visual_head.")
    for name, value in before.items():
        if not name.startswith(critic):
            assert torch.equal(value, after[name]), name
    assert any(not torch.equal(before[k], after[k]) for k in before if k.startswith("critic_encoder."))


def test_roof_tracker_filters_flicker_and_reward_is_optional() -> None:
    from dawn_rl.subway.runner import RoofTracker, compute_roof_reward

    tracker = RoofTracker(entry_after_off_steps=3)
    assert tracker.update(True) == 1  # the first entry after a long ground segment
    assert tracker.update(True) == 0
    assert tracker.update(False) == 0
    assert tracker.update(True) == 0  # one off-roof frame is not a new entry
    assert tracker.update(False) == 0 and tracker.update(False) == 0 and tracker.update(False) == 0
    assert tracker.update(True) == 1
    assert tracker.entries == 2 and tracker.steps == 4 and tracker.pending_entries == 2
    assert tracker.take_pending_entries() == 2
    assert tracker.take_pending_entries() == 0

    plain = SubwayRewardConfig()
    assert compute_roof_reward(plain, True, 1) == 0.0
    shaped = SubwayRewardConfig(roof_step_reward=0.01, ramp_entry_reward=0.25)
    assert compute_roof_reward(shaped, True, 1) == pytest.approx(0.26)
    assert compute_roof_reward(shaped, False, 0) == 0.0
    with pytest.raises(ValueError):
        SubwayRewardConfig(roof_step_reward=-0.01)


def test_exploration_mixture_uses_the_behaviour_probability_and_lane_mask() -> None:
    from dawn_rl.subway.runner import mix_action_with_exploration

    rng = np.random.default_rng(0)
    mask = [True, False, True, True, True]
    action, logp = mix_action_with_exploration(0, np.log(0.90), [0.90, 0.0, 0.06, 0.03, 0.01], mask, rng, 0.10)
    assert action in (0, 2, 3, 4)  # LEFT is masked in the left lane
    assert logp == pytest.approx(np.log(0.9 * 0.90 + 0.10 / 4))
    forced = mix_action_with_exploration(0, np.log(0.90), [0.90, 0.0, 0.06, 0.03, 0.01], mask, rng, 1.0)
    assert forced[0] in (0, 2, 3, 4)
    assert forced[1] == pytest.approx(np.log(0.25))
    unchanged = mix_action_with_exploration(2, -1.0, [0.0, 0.0, 1.0, 0.0, 0.0], mask, rng, 0.0)
    assert unchanged == (2, -1.0)


def test_exploration_records_the_probability_of_the_actual_request() -> None:
    from dawn_rl.subway.runner import mix_action_with_exploration

    rng = np.random.default_rng(42)
    mask = [True, False, True, True, True]
    probs = [0.85, 0.0, 0.10, 0.03, 0.02]
    seen = set()
    for _ in range(50):
        chosen, logp = mix_action_with_exploration(0, np.log(probs[0]), probs, mask, rng, 0.5)
        seen.add(chosen)
        assert np.exp(logp) == pytest.approx(0.5 * probs[chosen] + 0.5 / 4)
    assert seen == {0, 2, 3, 4}


def test_exploration_is_blocked_near_any_obstacle() -> None:
    from dawn_rl.subway.runner import exploration_is_safe

    telemetry = np.zeros(83, dtype=np.float32)
    assert exploration_is_safe(telemetry)
    telemetry[6 + 0 * 6 * 4 + 1 * 4 + 0] = 0.8  # a train in the left lane at depth 1
    assert not exploration_is_safe(telemetry)
    telemetry[:] = 0.0
    telemetry[6 + 2 * 6 * 4 + 3 * 4 + 2] = 0.8  # a roll barrier in the right lane at depth 3
    assert not exploration_is_safe(telemetry)
    telemetry[:] = 0.0
    telemetry[6 + 1 * 6 * 4 + 5 * 4 + 3] = 1.0  # coins alone do not block exploration
    assert exploration_is_safe(telemetry)
