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


@pytest.mark.parametrize("action", [1.0, 1.2, float("nan"), float("inf"), True, "1", [1]])
def test_noninteger_actions_do_not_advance_the_episode(action):
    env = MockHillClimbEnv()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(action)
    assert env.step_count == 0
    assert env.progress == 0.0


@pytest.mark.parametrize("repeat", [0, -1, 1.5, float("nan"), True])
def test_action_repeat_requires_a_positive_integer(repeat):
    with pytest.raises(ValueError):
        MockHillClimbEnv(action_repeat=repeat)


def test_empty_level_list_is_not_replaced_by_defaults():
    with pytest.raises(ValueError, match="at least one"):
        MockHillClimbEnv(levels=[])


@pytest.mark.parametrize("level_id", ["countryside", "desert"])
def test_default_smoke_stages_are_reachable_within_fuel_and_time_limits(level_id):
    env = MockHillClimbEnv()
    env.reset(seed=0, options={"level_id": level_id})
    for _ in range(env.level.max_steps):
        observation, _, terminated, truncated, info = env.step(HCRAction.ACCELERATE)
        assert env.observation_space.contains(observation)
        if terminated or truncated:
            break
    assert info["reached_goal"]
    assert info["fuel"] > 0.0
    assert not truncated
    with pytest.raises(RuntimeError, match="finished episode"):
        env.step(HCRAction.ACCELERATE)
    env.reset(seed=0)
    env.step(HCRAction.COAST)


def test_timeout_is_final_until_reset():
    env = MockHillClimbEnv(levels=[HCRLevel("timeout", max_steps=1)])
    env.reset()
    _, _, terminated, truncated, _ = env.step(HCRAction.COAST)
    assert truncated and not terminated
    with pytest.raises(RuntimeError, match="finished episode"):
        env.step(HCRAction.COAST)


def test_fuel_exhaustion_stops_action_repeat_and_terminates():
    env = MockHillClimbEnv(levels=[HCRLevel("empty", fuel_capacity=0.001)], action_repeat=4)
    env.reset()
    _, _, terminated, truncated, info = env.step(HCRAction.ACCELERATE)
    assert terminated and not truncated
    assert info["fuel_empty"]
    assert info["fuel"] == 0.0
    assert info["ticks_executed"] == 1
    with pytest.raises(RuntimeError, match="finished episode"):
        env.step(HCRAction.ACCELERATE)


def test_fuel_depletion_is_identical_for_coast_acceleration_and_braking():
    remaining = []
    for action in HCRAction:
        env = MockHillClimbEnv(
            levels=[HCRLevel("fuel-timing", target_distance=1000, terrain_amplitude=0)],
            action_repeat=4,
        )
        env.reset(seed=0)
        elapsed_ticks = 0
        for _ in range(5):
            _, _, terminated, truncated, info = env.step(action)
            assert not terminated and not truncated
            elapsed_ticks += info["ticks_executed"]
        assert elapsed_ticks == 20
        remaining.append(info["fuel"])
    assert remaining[0] == remaining[1] == remaining[2]
    assert remaining[0] == pytest.approx(1 - 20 * 0.0018)


def test_coasting_alone_exhausts_fuel_and_stops_the_remaining_repeat_ticks():
    env = MockHillClimbEnv(
        levels=[HCRLevel("coast-empty", fuel_capacity=0.0045, terrain_amplitude=0)],
        action_repeat=8,
    )
    env.reset(seed=0)
    _, reward, terminated, truncated, info = env.step(HCRAction.COAST)
    assert terminated and not truncated
    assert info["fuel_empty"] and info["fuel"] == 0.0
    assert info["ticks_executed"] == 3
    assert info["progress"] == 0.0 and reward == -1.0
    with pytest.raises(RuntimeError, match="finished episode"):
        env.step(HCRAction.COAST)


@pytest.mark.parametrize("repeat", [1, 4, 8])
def test_fuel_consumption_tracks_executed_ticks_instead_of_policy_step_count(repeat):
    env = MockHillClimbEnv(
        levels=[HCRLevel("repeat-fuel", target_distance=1000, terrain_amplitude=0)],
        action_repeat=repeat,
    )
    env.reset(seed=0)
    _, _, terminated, truncated, info = env.step(HCRAction.COAST)
    assert not terminated and not truncated
    assert info["ticks_executed"] == repeat
    assert info["fuel"] == pytest.approx(1 - repeat * 0.0018)
    for _ in range(16 // repeat - 1):
        _, _, terminated, truncated, info = env.step(HCRAction.COAST)
        assert not terminated and not truncated
    assert env.step_count == 16 // repeat
    assert info["fuel"] == pytest.approx(1 - 16 * 0.0018)


def test_reverse_reduces_progress_and_cannot_collect_a_coin_twice():
    env = MockHillClimbEnv(levels=[HCRLevel("flat", terrain_amplitude=0.0)])
    env.reset()
    while env.progress < 1.1:
        env.step(HCRAction.ACCELERATE)
    coins_before = env.coins
    while env.speed >= 0.0 or env.progress >= 0.9:
        _, reward, _, _, info = env.step(HCRAction.BRAKE_REVERSE)
    assert info["progress_delta"] < 0.0
    assert reward < 0.0
    assert env.coins == coins_before
    while env.progress < 1.1:
        env.step(HCRAction.ACCELERATE)
    assert env.coins == coins_before


def test_extreme_mock_terrain_can_crash_and_stops_the_episode():
    env = MockHillClimbEnv(
        levels=[HCRLevel("extreme", terrain_amplitude=2.0, terrain_phase=1.0)]
    )
    env.reset()
    for _ in range(50):
        _, reward, terminated, truncated, info = env.step(HCRAction.ACCELERATE)
        if terminated or truncated:
            break
    assert terminated and info["crashed"]
    assert reward < 0.0
    with pytest.raises(RuntimeError, match="finished episode"):
        env.step(HCRAction.COAST)
