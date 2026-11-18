import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from dawn_rl.hcr import HCRAction, HCRLevel, HillClimbEnv, MockHillClimbEnv


def test_level_validation_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        HCRLevel("")
    with pytest.raises(ValueError):
        HCRLevel("bad-distance", target_distance=0)
    with pytest.raises(ValueError):
        HCRLevel("bad-steps", max_steps=0)
    with pytest.raises(ValueError):
        HCRLevel("bad-fuel", fuel_capacity=-1)


def test_reset_is_seeded_and_observation_matches_spaces():
    env = MockHillClimbEnv(action_repeat=2)
    first, info = env.reset(seed=11, options={"level_id": "countryside"})
    second, second_info = env.reset(seed=11, options={"level_id": "countryside"})

    assert info == second_info == {"level_id": "countryside"}
    assert np.array_equal(first["telemetry"], second["telemetry"])
    assert env.observation_space.contains(first)
    assert first["telemetry"].shape == (9,)


def test_acceleration_produces_progress_and_dense_reward():
    env = MockHillClimbEnv(action_repeat=4)
    env.reset(seed=3, options={"level_id": "countryside"})
    observation, reward, terminated, truncated, info = env.step(HCRAction.ACCELERATE)

    assert info["progress_delta"] > 0.0
    assert observation["telemetry"][0] > 0.0
    assert reward > 0.0
    assert not terminated
    assert not truncated


def test_action_repeat_is_reported_and_invalid_actions_are_rejected():
    env = HillClimbEnv(action_repeat=3)
    env.reset(seed=1, options={"level_id": "countryside"})
    _, _, _, _, info = env.step(HCRAction.COAST)
    assert info["action_repeat"] == 3
    with pytest.raises(ValueError):
        env.step(99)


def test_episode_can_reach_a_short_goal():
    env = MockHillClimbEnv(
        levels=(HCRLevel("tiny", target_distance=0.05, max_steps=20),),
        action_repeat=2,
    )
    env.reset(seed=0)
    for _ in range(20):
        _, reward, terminated, truncated, info = env.step(HCRAction.ACCELERATE)
        if terminated or truncated:
            break

    assert terminated
    assert info["reached_goal"] is True
    assert reward >= 10.0


def test_gymnasium_checker_accepts_mock_contract():
    # ``check_env`` emits warnings for the intentionally blank render method,
    # but should not find a contract violation.
    check_env(MockHillClimbEnv(action_repeat=1), skip_render_check=True)
