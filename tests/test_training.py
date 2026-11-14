from dawn_rl.env import MockAngryBirdsEnv
from dawn_rl.training import (
    TabularResidualAgent,
    evaluate_policy,
    evaluate_zero_shot,
    make_action_grid,
    train_q_learning,
)


def test_q_learning_improves_over_biased_astra_baseline():
    env = MockAngryBirdsEnv(astra_angle_bias_degrees=8.0, astra_power_bias=0.12)
    agent = TabularResidualAgent(
        make_action_grid(env.max_objects, target_indices=range(2))
    )
    baseline = evaluate_zero_shot(env, episodes=20, seed=100)

    train_q_learning(env, agent, episodes=300, seed=7)
    trained = evaluate_policy(env, agent, episodes=20, seed=100)

    assert baseline["hit_rate_per_shot"] == 0.0
    assert trained["hit_rate_per_shot"] >= 0.8
    assert trained["mean_reward"] > baseline["mean_reward"]
