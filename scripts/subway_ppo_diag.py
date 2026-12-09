"""Does our PPO learner learn at all? Run SubwayPPOLearner on the fast feature simulator.

The simulator gives the same 83 features as the live runtime; the screen input is zeros.
The loop copies the live loop: collect at least `--rollout-steps`, finish the episode, update.
Start points: `scratch`, or `bc` (a copy of a scripted rule bot, like the live start).
Output: one line per block of updates with the survival of the training episodes.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F

from dawn_rl.subway.config import SubwayEnvConfig
from dawn_rl.subway.env import SubwayAction
from dawn_rl.subway.learner import SubwayPPOConfig, SubwayPPOLearner, SubwayRolloutBatch
from dawn_rl.subway.policy import SubwayImpalaActorCritic, SubwayPolicyConfig, lane_action_mask
from dawn_rl.subway.sim_env import SubwaySimConfig, SubwaySimEnv

SCREEN = (3, 30, 24)


def rule_bot(obs: np.ndarray, *, skill: float, rng: np.random.Generator) -> int:
    """Simple rule player on the feature grid. `skill` is the chance that it reacts at all."""
    lane = int(np.argmax(obs[:3]))
    grid = obs[6:78].reshape(3, 6, 4)
    if rng.random() > skill:
        return int(SubwayAction.NOOP)
    if grid[lane, :3, 1].max() >= 0.5:
        return int(SubwayAction.JUMP)
    if grid[lane, :3, 2].max() >= 0.5:
        return int(SubwayAction.ROLL)
    if grid[lane, :3, 0].max() >= 0.42:
        options = [(float(grid[l, :4, 0].max()), a) for l, a in ((lane - 1, SubwayAction.LEFT), (lane + 1, SubwayAction.RIGHT)) if 0 <= l <= 2]
        best = min(options)
        if best[0] < 0.42:
            return int(best[1])
    return int(SubwayAction.NOOP)


def make_model() -> SubwayImpalaActorCritic:
    return SubwayImpalaActorCritic(
        SubwayPolicyConfig(
            frame_stack=1, image_height=SCREEN[1], image_width=SCREEN[2], depths=(4, 4, 4),
            embedding_dim=32, hidden_dim=128, telemetry_hidden_dim=128,
        )
    )


def clone_bot(model: SubwayImpalaActorCritic, env: SubwaySimEnv, *, skill: float, steps: int, seed: int) -> float:
    """Behaviour cloning of the rule bot into the actor; returns the bot's mean survival seconds."""
    rng = np.random.default_rng(seed)
    obs_list: list[np.ndarray] = []
    act_list: list[int] = []
    lengths: list[int] = []
    obs, _ = env.reset(seed=seed)
    length = 0
    while len(act_list) < steps:
        action = rule_bot(obs, skill=skill, rng=rng)
        obs_list.append(obs)
        act_list.append(action)
        obs, _, terminated, truncated, _ = env.step(action)
        length += 1
        if terminated or truncated:
            lengths.append(length)
            length = 0
            obs, _ = env.reset()
    x = torch.as_tensor(np.stack(obs_list), dtype=torch.float32)
    y = torch.as_tensor(act_list, dtype=torch.long)
    counts = torch.bincount(y, minlength=5).float()
    weights = (counts.max() / counts.clamp(min=1.0)).clamp(max=12.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    zeros = torch.zeros((256, *SCREEN), dtype=torch.uint8)
    for _ in range(12):
        order = torch.randperm(len(y))
        for s in range(0, len(y), 256):
            idx = order[s : s + 256]
            logits, _ = model(zeros[: len(idx)], x[idx])
            loss = F.cross_entropy(logits, y[idx], weight=weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return float(np.mean(lengths)) * env.config.dt_seconds if lengths else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", choices=["scratch", "bc"], default="scratch")
    parser.add_argument("--bot-skill", type=float, default=0.6)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--rollout-steps", type=int, default=1024)
    parser.add_argument("--critic-warmup-updates", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--critic-learning-rate", type=float, default=2e-3)
    parser.add_argument("--entropy-coef", type=float, default=0.001)
    parser.add_argument("--gamma", type=float, default=0.90)
    parser.add_argument("--target-kl", type=float, default=0.02)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--min-explore", type=float, default=0.0, help="mix this share of a uniform policy into the action choice")
    parser.add_argument("--report-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    live = SubwayEnvConfig.from_file("configs/subway/subway-surfers-android-916-v1.json")
    env = SubwaySimEnv(SubwaySimConfig(
        frame_stack=1, dt_seconds=0.10, domain_randomization=False, reward=live.reward,
        coin_bonus=live.reward.coin_reward, action_cost=live.reward.action_cost, stumble_penalty=live.reward.stumble_penalty,
    ))
    model = make_model()
    bot_seconds = None
    if args.init == "bc":
        bot_seconds = clone_bot(model, env, skill=args.bot_skill, steps=8000, seed=args.seed + 100)
    learner = SubwayPPOLearner(model, config=SubwayPPOConfig(
        learning_rate=args.learning_rate, critic_learning_rate=args.critic_learning_rate, gamma=args.gamma,
        entropy_coef=args.entropy_coef, target_kl=args.target_kl, epochs=args.epochs,
    ))
    rng = np.random.default_rng(args.seed)
    zero_screen = np.zeros(SCREEN, dtype=np.uint8)
    obs, _ = env.reset(seed=args.seed)
    started = time.perf_counter()
    block_lengths: list[int] = []
    block_stats: list[dict] = []
    block_nongreedy = block_steps = 0
    total_steps = 0
    for update in range(1, args.updates + 1):
        buf: dict[str, list] = {k: [] for k in ("tel", "act", "logp", "val", "rew", "term", "trunc", "next", "mask")}
        learner.model.eval()
        length = 0
        while True:
            mask = lane_action_mask(int(np.argmax(obs[:3])))
            with torch.no_grad():
                action, log_prob, _, value, probs = learner.model.act_and_evaluate(
                    torch.as_tensor(zero_screen).unsqueeze(0), torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0),
                    action_mask=torch.tensor([mask]),
                )
            chosen = int(action.item())
            logp = float(log_prob.item())
            if args.min_explore > 0.0:
                allowed = np.asarray(mask, dtype=np.float64)
                mixed = (1.0 - args.min_explore) * probs[0].numpy().astype(np.float64) + args.min_explore * allowed / allowed.sum()
                mixed /= mixed.sum()
                chosen = int(rng.choice(5, p=mixed))
                logp = float(np.log(mixed[chosen]))
            block_nongreedy += int(chosen != int(probs[0].argmax()))
            block_steps += 1
            next_obs, reward, terminated, truncated, _ = env.step(chosen)
            length += 1
            next_value = 0.0
            if truncated and not terminated:
                with torch.no_grad():
                    _, v = learner.model(torch.as_tensor(zero_screen).unsqueeze(0), torch.as_tensor(next_obs, dtype=torch.float32).unsqueeze(0))
                next_value = float(v.item())
            for key, item in zip(buf, (obs, chosen, logp, float(value.item()), reward, terminated, truncated, next_value, mask)):
                buf[key].append(item)
            obs = next_obs
            if terminated or truncated:
                block_lengths.append(length)
                length = 0
                obs, _ = env.reset()
                if len(buf["act"]) >= args.rollout_steps:
                    break
        count = len(buf["act"])
        total_steps += count
        batch = SubwayRolloutBatch(
            screens=torch.zeros((count, *SCREEN), dtype=torch.uint8),
            telemetry=torch.as_tensor(np.stack(buf["tel"]), dtype=torch.float32),
            actions=torch.as_tensor(buf["act"], dtype=torch.long),
            old_log_probs=torch.as_tensor(buf["logp"], dtype=torch.float32),
            values=torch.as_tensor(buf["val"], dtype=torch.float32),
            rewards=torch.as_tensor(buf["rew"], dtype=torch.float32),
            terminated=torch.as_tensor(buf["term"], dtype=torch.bool),
            truncated=torch.as_tensor(buf["trunc"], dtype=torch.bool),
            next_values=torch.as_tensor(buf["next"], dtype=torch.float32),
            action_masks=torch.tensor(buf["mask"], dtype=torch.bool),
        )
        block_stats.append(learner.update(batch, seed=args.seed, critic_only=update <= args.critic_warmup_updates))
        if update % args.report_every == 0 or update == args.updates:
            seconds = [n * env.config.dt_seconds for n in block_lengths]
            print(json.dumps({
                "tag": args.tag, "update": update, "env_steps": total_steps, "episodes": len(seconds),
                "median_s": round(statistics.median(seconds), 2), "mean_s": round(statistics.mean(seconds), 2),
                "ev": round(float(np.mean([s["explained_variance_before"] for s in block_stats])), 3),
                "entropy": round(float(np.mean([s["entropy"] for s in block_stats])), 3),
                "kl": round(float(np.mean([s["epoch_exact_kls"][-1] for s in block_stats])), 5),
                "non_greedy_share": round(block_nongreedy / max(1, block_steps), 4),
                "bot_mean_s": None if bot_seconds is None else round(bot_seconds, 2),
                "wall_s": round(time.perf_counter() - started, 0),
            }), flush=True)
            block_lengths, block_stats, block_nongreedy, block_steps = [], [], 0, 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
