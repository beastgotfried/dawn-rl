"""Unit and integration tests for the Subway Surfers Gymnasium environment."""
from __future__ import annotations

from pathlib import Path
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from dawn_rl.subway import (
    SINGLE_STEP_FEATURE_DIM,
    FakeSubwayBackend,
    SubwayAction,
    SubwayControlConfig,
    SubwayEnvConfig,
    SubwayObservationConfig,
    SubwayRewardConfig,
    SubwayScreenDetector,
    SubwayScreenState,
    SubwaySimConfig,
    SubwaySimEnv,
    SubwaySurfersEnv,
    register_subway_env,
    register_subway_sim_env,
)


def _fast_config(
    *,
    grayscale: bool = False,
    enable_hoverboard: bool = False,
    freeze_frame_limit: int = 18,
) -> SubwayEnvConfig:
    return SubwayEnvConfig(
        observation=SubwayObservationConfig(grayscale=grayscale),
        control=SubwayControlConfig(
            step_interval_seconds=0.0,
            post_action_delay_seconds=0.0,
            swipe_duration_seconds=0.01,
            swipe_steps=2,
            enable_hoverboard=enable_hoverboard,
            max_step_gap_seconds=2.0,
            reset_timeout_seconds=5.0,
            freeze_frame_limit=freeze_frame_limit,
        ),
    )


def test_config_loads_from_v1_json() -> None:
    cfg = SubwayEnvConfig.from_file("configs/subway/subway-surfers-android-v1.json")
    assert cfg.transport.endpoint == "127.0.0.1:8554"
    assert cfg.observation.observation_shape == (12, 120, 84)
    assert cfg.control.enable_hoverboard is False


def test_gymnasium_check_env_passes_rgb_and_grayscale() -> None:
    register_subway_env()
    for grayscale in (False, True):
        for hoverboard in (False, True):
            env = gym.make(
                "DawnSubwaySurfers-v0",
                config=_fast_config(grayscale=grayscale, enable_hoverboard=hoverboard),
                backend=FakeSubwayBackend(crash_after_steps=6),
                sleep_fn=lambda _s: None,
            )
            check_env(env.unwrapped, skip_render_check=True)
            env.close()


def test_gymnasium_register_and_make() -> None:
    register_subway_env()
    env = gym.make(
        "DawnSubwaySurfers-v0",
        config=_fast_config(),
        backend=FakeSubwayBackend(crash_after_steps=5),
        sleep_fn=lambda _s: None,
    )
    obs, info = env.reset(seed=42)
    assert obs.shape == (12, 120, 84)
    assert obs.dtype == np.uint8
    assert info["screen_state"] == "gameplay"
    env.close()


def test_screen_detector_classifies_all_states() -> None:
    det = SubwayScreenDetector()
    backend = FakeSubwayBackend(crash_after_steps=10)
    for target, expected in (
        ("gameplay", SubwayScreenState.GAMEPLAY),
        ("revive", SubwayScreenState.REVIVE),
        ("high_score", SubwayScreenState.HIGH_SCORE),
        ("results", SubwayScreenState.RESULTS),
        ("title", SubwayScreenState.TITLE),
    ):
        backend._state = target
        reading = det.classify(backend._make_frame())
        assert reading.state == expected


def test_reward_alive_ramp_anti_flapping_and_crash_penalty() -> None:
    cfg = _fast_config()
    backend = FakeSubwayBackend(crash_after_steps=10)
    env = SubwaySurfersEnv(config=cfg, backend=backend, sleep_fn=lambda _s: None)
    env.reset()

    # Single reversal (LEFT -> RIGHT) is a legitimate dodge-and-return: no flapping penalty.
    _, r1, term1, _, i1 = env.step(SubwayAction.LEFT)
    _, r2, term2, _, i2 = env.step(SubwayAction.RIGHT)
    assert not term1 and not term2
    assert i1["flapping_penalty"] == 0.0
    assert i2["flapping_penalty"] == 0.0
    assert r2 > r1 > 0.0

    # Immediate double reversal (LEFT -> RIGHT -> LEFT) triggers flapping penalty.
    _, r3, term3, _, i3 = env.step(SubwayAction.LEFT)
    assert not term3
    assert i3["flapping_penalty"] == pytest.approx(cfg.reward.flapping_penalty)
    assert r3 == pytest.approx(0.10 + 0.0001 * 3 + cfg.reward.action_cost + cfg.reward.flapping_penalty)

    # Advance to crash and verify terminal penalty.
    terminated = False
    last_reward = 0.0
    last_info: dict = {}
    for _ in range(12):
        _, last_reward, terminated, truncated, last_info = env.step(SubwayAction.NOOP)
        if terminated or truncated:
            break
    assert terminated is True
    assert last_reward == pytest.approx(cfg.reward.crash_penalty)
    assert str(last_info["termination_reason"]).startswith("crash_")
    env.close()


def test_parent_stall_truncates_without_crash_penalty() -> None:
    now = [100.0]

    def fake_clock() -> float:
        return now[0]

    env = SubwaySurfersEnv(
        config=_fast_config(),
        backend=FakeSubwayBackend(crash_after_steps=20),
        clock_fn=fake_clock,
        sleep_fn=lambda _s: None,
    )
    env.reset()
    now[0] += 0.1
    _, r1, term1, trunc1, _ = env.step(SubwayAction.NOOP)
    assert r1 > 0.0 and not term1 and not trunc1

    # Simulate a 3.5s PPO update stall between step() calls (> 2.0s threshold)
    now[0] += 3.5
    _, r2, term2, trunc2, info2 = env.step(SubwayAction.NOOP)
    assert r2 == 0.0
    assert term2 is False
    assert trunc2 is True
    assert info2["termination_reason"] == "parent_stall_truncation"
    env.close()


def test_reset_navigates_revive_to_results_to_gameplay_without_spending_keys() -> None:
    backend = FakeSubwayBackend(crash_after_steps=5)
    backend._state = "revive"
    env = SubwaySurfersEnv(config=_fast_config(), backend=backend, sleep_fn=lambda _s: None)
    obs, info = env.reset()
    assert obs.shape == (12, 120, 84)
    assert info["screen_state"] == "gameplay"
    # Confirm first tap used revive_skip_tap (540, 260), second tap used play_button_tap (855, 2285)
    taps = [coords for kind, coords in backend.actions_log if kind == "tap"]
    assert taps[0] == env.config.ui.revive_skip_tap
    assert taps[1] == env.config.ui.play_button_tap
    env.close()


def test_sb3_ppo_and_dqn_smoke_train_on_subway_env(tmp_path: Path) -> None:
    from stable_baselines3 import DQN, PPO

    cfg = _fast_config(grayscale=True)
    env = SubwaySurfersEnv(
        config=cfg,
        backend=FakeSubwayBackend(crash_after_steps=6),
        sleep_fn=lambda _s: None,
    )
    ppo = PPO("CnnPolicy", env, n_steps=16, batch_size=8, n_epochs=1, verbose=0, device="cpu")
    ppo.learn(total_timesteps=16, progress_bar=False)
    ppo_path = tmp_path / "ppo_subway"
    ppo.save(str(ppo_path))
    reloaded = PPO.load(str(ppo_path), device="cpu")
    obs, _ = env.reset()
    action, _ = reloaded.predict(obs, deterministic=True)
    assert env.action_space.contains(int(action))

    dqn = DQN(
        "CnnPolicy",
        env,
        buffer_size=64,
        learning_starts=8,
        batch_size=8,
        train_freq=4,
        verbose=0,
        device="cpu",
    )
    dqn.learn(total_timesteps=16, progress_bar=False)
    env.close()


def test_sim_env_check_env_and_sim_to_real_dqn_transfer(tmp_path: Path) -> None:
    from stable_baselines3 import DQN
    from stable_baselines3.common.type_aliases import TrainFreq, TrainFrequencyUnit

    register_subway_sim_env()
    sim_env = SubwaySimEnv(SubwaySimConfig(frame_stack=3, domain_randomization=False))
    check_env(sim_env, skip_render_check=True)
    assert sim_env.observation_space.shape == (3 * SINGLE_STEP_FEATURE_DIM,)

    # Pretrain DQN on SubwaySimEnv and load directly into live feature-mode SubwaySurfersEnv
    model = DQN(
        "MlpPolicy",
        sim_env,
        policy_kwargs={"net_arch": [64, 64]},
        buffer_size=128,
        learning_starts=16,
        batch_size=16,
        train_freq=4,
        verbose=0,
        device="cpu",
    )
    model.learn(total_timesteps=32, progress_bar=False)
    ckpt = tmp_path / "sim_dqn"
    model.save(str(ckpt))
    sim_env.close()

    live_cfg = SubwayEnvConfig.from_file("configs/subway/subway-surfers-android-features-v1.json")
    live_cfg = SubwayEnvConfig(
        transport=live_cfg.transport,
        observation=live_cfg.observation,
        control=SubwayControlConfig(
            step_interval_seconds=0.0,
            post_action_delay_seconds=0.0,
            swipe_duration_seconds=0.01,
            swipe_steps=2,
            intro_settle_seconds=0.0,
        ),
        reward=live_cfg.reward,
        ui=live_cfg.ui,
        detection=live_cfg.detection,
    )
    live_env = SubwaySurfersEnv(
        config=live_cfg,
        backend=FakeSubwayBackend(crash_after_steps=6),
        sleep_fn=lambda _s: None,
    )
    assert live_env.observation_space.shape == (3 * SINGLE_STEP_FEATURE_DIM,)
    loaded = DQN.load(str(ckpt), env=live_env, device="cpu")
    loaded.learning_starts = 4
    loaded.train_freq = TrainFreq(1, TrainFrequencyUnit.EPISODE)
    loaded.gradient_steps = 2
    loaded.learn(total_timesteps=12, progress_bar=False)
    obs, _ = live_env.reset()
    act, _ = loaded.predict(obs, deterministic=True)
    assert live_env.action_space.contains(int(act))
    live_env.close()


def test_option_b_record_bot_and_bc_pretrain_ppo_and_dqn(tmp_path: Path) -> None:
    from stable_baselines3 import DQN, PPO
    from dawn_rl.subway import record_demonstrations, train_behavior_cloning

    cfg = _fast_config(grayscale=False)
    env = SubwaySurfersEnv(
        config=cfg,
        backend=FakeSubwayBackend(crash_after_steps=8),
        sleep_fn=lambda _s: None,
    )
    demo_path = tmp_path / "demos.npz"
    rec = record_demonstrations(
        cfg,
        output_path=demo_path,
        source="bot",
        episodes=3,
        min_survival_seconds=0.0,
        env=env,
    )
    assert rec["kept_episodes"] == 3
    assert rec["total_transitions"] >= 12
    assert demo_path.is_file()

    # BC into PPO CnnPolicy with horizontal-flip augmentation
    ppo_out = tmp_path / "bc_ppo.zip"
    res_ppo = train_behavior_cloning(
        [demo_path],
        cfg,
        output_model_path=ppo_out,
        algo="ppo",
        epochs=3,
        batch_size=8,
        device="cpu",
    )
    assert Path(res_ppo.saved_model).is_file()
    assert res_ppo.num_augmented_samples == 2 * res_ppo.num_samples
    reloaded_ppo = PPO.load(res_ppo.saved_model, device="cpu")
    obs, _ = env.reset()
    a_ppo, _ = reloaded_ppo.predict(obs, deterministic=True)
    assert env.action_space.contains(int(a_ppo))

    # BC into DQN CnnPolicy
    dqn_out = tmp_path / "bc_dqn.zip"
    res_dqn = train_behavior_cloning(
        [demo_path],
        cfg,
        output_model_path=dqn_out,
        algo="dqn",
        epochs=3,
        batch_size=8,
        device="cpu",
    )
    assert Path(res_dqn.saved_model).is_file()
    reloaded_dqn = DQN.load(res_dqn.saved_model, device="cpu")
    a_dqn, _ = reloaded_dqn.predict(obs, deterministic=True)
    assert env.action_space.contains(int(a_dqn))
    env.close()
