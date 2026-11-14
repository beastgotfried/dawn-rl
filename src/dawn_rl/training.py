"""A small, dependency-light residual Q-learning policy.

The policy learns corrections around Astra proposals. It does not update Astra
weights. This keeps local training cheap while preserving the real shot-level
control contract.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .env import MockAngryBirdsEnv


@dataclass(frozen=True)
class ResidualAction:
    """One discretized target selection and residual correction."""

    target_index: int
    delta_angle: float
    delta_power: float

    def to_env_action(self) -> dict[str, Any]:
        return {
            "target_index": self.target_index,
            "delta_angle": np.float32(self.delta_angle),
            "delta_power": np.float32(self.delta_power),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_index": self.target_index,
            "delta_angle": self.delta_angle,
            "delta_power": self.delta_power,
        }


def make_action_grid(
    max_objects: int,
    *,
    target_indices: Iterable[int] | None = None,
    residual_values: Iterable[float] = (-1.0, -0.5, 0.0, 0.5, 1.0),
) -> tuple[ResidualAction, ...]:
    """Build a finite action set for tabular training."""

    targets = tuple(range(max_objects) if target_indices is None else target_indices)
    residuals = tuple(float(value) for value in residual_values)
    if not targets or not residuals:
        raise ValueError("the action grid must contain targets and residual values")
    if any(index < 0 or index >= max_objects for index in targets):
        raise ValueError("target index is outside max_objects")
    if any(not math.isfinite(value) or not -1.0 <= value <= 1.0 for value in residuals):
        raise ValueError("residual values must be finite and in [-1, 1]")
    return tuple(
        ResidualAction(index, delta_angle, delta_power)
        for index in targets
        for delta_angle in residuals
        for delta_power in residuals
    )


def observation_key(observation: dict[str, np.ndarray]) -> tuple[float | int, ...]:
    """Convert an observation into a stable tabular state key."""

    scene = np.asarray(observation["scene"], dtype=np.float32).reshape(-1)
    proposal = np.asarray(observation["astra_proposal"], dtype=np.float32).reshape(-1)
    previous = np.asarray(observation["previous_outcome"], dtype=np.float32).reshape(-1)
    values: list[float | int] = [int(observation["current_bird"])]
    values.extend(float(round(value, 3)) for value in scene)
    values.extend(float(round(value, 3)) for value in proposal)
    values.extend(float(round(value, 3)) for value in previous)
    values.extend(float(round(value, 3)) for value in np.asarray(observation["remaining_birds"]).reshape(-1))
    return tuple(values)


class TabularResidualAgent:
    """Q-learning agent over the finite residual action grid."""

    def __init__(
        self,
        actions: tuple[ResidualAction, ...],
        *,
        learning_rate: float = 0.25,
        discount: float = 0.95,
    ) -> None:
        if not actions:
            raise ValueError("at least one action is required")
        if not math.isfinite(learning_rate) or not math.isfinite(discount):
            raise ValueError("learning_rate and discount must be finite")
        if not 0.0 < learning_rate <= 1.0 or not 0.0 <= discount <= 1.0:
            raise ValueError("learning_rate must be in (0, 1] and discount in [0, 1]")
        self.actions = actions
        self.learning_rate = float(learning_rate)
        self.discount = float(discount)
        self.q_values: dict[tuple[float | int, ...], np.ndarray] = {}

    def _values(self, state: tuple[float | int, ...]) -> np.ndarray:
        return self.q_values.setdefault(state, np.zeros(len(self.actions), dtype=np.float64))

    def choose_action(
        self,
        observation: dict[str, np.ndarray],
        rng: np.random.Generator,
        *,
        epsilon: float = 0.0,
    ) -> int:
        state = observation_key(observation)
        if rng.random() < epsilon:
            return int(rng.integers(len(self.actions)))
        values = self._values(state)
        best = np.flatnonzero(values == values.max())
        return int(best[int(rng.integers(len(best)))])

    def update(
        self,
        observation: dict[str, np.ndarray],
        action_index: int,
        reward: float,
        next_observation: dict[str, np.ndarray],
        done: bool,
    ) -> None:
        state = observation_key(observation)
        if not 0 <= action_index < len(self.actions):
            raise IndexError("action_index is outside the action grid")
        values = self._values(state)
        next_values = self._values(observation_key(next_observation))
        target = float(reward) if done else float(reward) + self.discount * float(next_values.max())
        values[action_index] += self.learning_rate * (target - values[action_index])

    def greedy_action(self, observation: dict[str, np.ndarray]) -> ResidualAction:
        values = self._values(observation_key(observation))
        return self.actions[int(np.argmax(values))]

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "actions": [action.to_dict() for action in self.actions],
            "learning_rate": self.learning_rate,
            "discount": self.discount,
            "q_values": {json.dumps(list(state)): values.tolist() for state, values in self.q_values.items()},
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path


def train_q_learning(
    env: MockAngryBirdsEnv,
    agent: TabularResidualAgent,
    *,
    episodes: int = 3000,
    seed: int = 7,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
) -> list[float]:
    """Train the residual policy and return one total reward per episode."""

    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if not 0.0 <= epsilon_end <= epsilon_start <= 1.0:
        raise ValueError("epsilon values must satisfy 0 <= epsilon_end <= epsilon_start <= 1")
    rng = np.random.default_rng(seed)
    rewards: list[float] = []
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        fraction = episode / max(1, episodes - 1)
        epsilon = epsilon_start + fraction * (epsilon_end - epsilon_start)
        total = 0.0
        while True:
            action_index = agent.choose_action(observation, rng, epsilon=epsilon)
            next_observation, reward, terminated, truncated, _ = env.step(
                agent.actions[action_index].to_env_action()
            )
            done = terminated or truncated
            agent.update(observation, action_index, reward, next_observation, done)
            total += reward
            observation = next_observation
            if done:
                break
        rewards.append(float(total))
    return rewards


def evaluate_policy(
    env: MockAngryBirdsEnv,
    agent: TabularResidualAgent,
    *,
    episodes: int = 100,
    seed: int = 10000,
) -> dict[str, float]:
    """Evaluate a greedy policy and report reward and level completion rates."""

    if episodes <= 0:
        raise ValueError("episodes must be positive")
    totals: list[float] = []
    completed = 0
    hits = 0
    shots = 0
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        total = 0.0
        while True:
            action = agent.greedy_action(observation)
            observation, reward, terminated, truncated, info = env.step(action.to_env_action())
            total += reward
            shots += 1
            hits += int(info["hit"])
            if terminated or truncated:
                completed += int(terminated and not truncated)
                break
        totals.append(total)
    return {
        "mean_reward": float(np.mean(totals)),
        "hit_rate_per_shot": float(hits / max(1, shots)),
        "completion_rate": float(completed / max(1, episodes)),
    }


def evaluate_zero_shot(env: MockAngryBirdsEnv, *, episodes: int = 100, seed: int = 10000) -> dict[str, float]:
    """Evaluate Astra with no residual correction and the first alive target."""

    agent = TabularResidualAgent((ResidualAction(0, 0.0, 0.0),))
    return evaluate_policy(env, agent, episodes=episodes, seed=seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("artifacts/residual_q_policy.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    env = MockAngryBirdsEnv(astra_angle_bias_degrees=8.0, astra_power_bias=0.12)
    target_count = max(len(level.targets) for level in env.levels)
    actions = make_action_grid(env.max_objects, target_indices=range(target_count))
    agent = TabularResidualAgent(actions)
    baseline = evaluate_zero_shot(env, episodes=args.eval_episodes, seed=args.seed + 10000)
    rewards = train_q_learning(env, agent, episodes=args.episodes, seed=args.seed)
    trained = evaluate_policy(env, agent, episodes=args.eval_episodes, seed=args.seed + 10000)
    agent.save(args.output)
    summary = {
        "episodes": args.episodes,
        "action_count": len(actions),
        "baseline": baseline,
        "trained": trained,
        "last_100_mean_reward": float(np.mean(rewards[-100:])),
        "policy_path": str(args.output),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
