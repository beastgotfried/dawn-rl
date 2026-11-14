import numpy as np
import pytest

from dawn_rl.env import MockAngryBirdsEnv, MockLevel, MockTarget


@pytest.mark.parametrize(
    "kwargs",
    [
        {"x": -0.1},
        {"ideal_angle_degrees": 91.0},
        {"ideal_power": 1.1},
        {"object_type": 4},
        {"material": 4},
        {"priority": -0.1},
    ],
)
def test_target_validation_rejects_values_outside_observation_space(kwargs):
    with pytest.raises(ValueError):
        params = {
            "target_id": "bad",
            "x": 0.5,
            "y": 0.5,
            "ideal_angle_degrees": 45.0,
            "ideal_power": 0.5,
            **kwargs,
        }
        MockTarget(**params)


def test_level_validation_rejects_empty_targets_and_nonpositive_shots():
    with pytest.raises(ValueError):
        MockLevel("empty", ())
    target = MockTarget("pig", 0.5, 0.5, 45.0, 0.5)
    with pytest.raises(ValueError):
        MockLevel("zero-shots", (target,), max_shots=0)


def test_reset_is_valid_and_observation_matches_spaces():
    env = MockAngryBirdsEnv()
    observation, info = env.reset(seed=7, options={"level_id": "mock-001"})

    assert info["level_id"] == "mock-001"
    assert env.observation_space.contains(observation)
    assert observation["remaining_birds"][0] == 5


def test_perfect_astra_proposal_can_solve_target():
    env = MockAngryBirdsEnv()
    observation, _ = env.reset(seed=1, options={"level_id": "mock-001"})

    action = {
        "target_index": 0,
        "delta_angle": np.float32(0.0),
        "delta_power": np.float32(0.0),
    }
    next_observation, reward, terminated, truncated, info = env.step(action)

    assert info["hit"] is True
    assert info["pigs_destroyed"] == 1
    assert reward > 1.0
    assert not terminated
    assert not truncated
    assert env.observation_space.contains(next_observation)


def test_invalid_target_is_safe_and_episode_terminates_after_birds():
    env = MockAngryBirdsEnv()
    env.reset(seed=2, options={"level_id": "mock-001"})

    terminated = truncated = False
    for _ in range(5):
        _, _, terminated, truncated, info = env.step(
            {"target_index": 7, "delta_angle": 1.0, "delta_power": -1.0}
        )
        if terminated or truncated:
            break

    assert terminated or truncated
    assert info["remaining_birds"] <= 0
