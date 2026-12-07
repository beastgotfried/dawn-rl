"""CLI for verifying, smoke-testing, training (SB3 PPO/DQN), and evaluating Subway Surfers RL."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time
from typing import Any

from .backend import FakeSubwayBackend, SubwayGrpcBackend
from .config import SubwayEnvConfig
from .env import SubwaySurfersEnv, register_subway_env


def _load_config(path: str | None) -> SubwayEnvConfig:
    if path:
        return SubwayEnvConfig.from_file(path)
    default_path = Path("configs/subway/subway-surfers-android-v1.json")
    if default_path.is_file():
        return SubwayEnvConfig.from_file(default_path)
    return SubwayEnvConfig()


def _cmd_check(args: argparse.Namespace) -> int:
    import gymnasium as gym
    from gymnasium.utils.env_checker import check_env

    cfg = _load_config(args.config)
    register_subway_env()

    # 1. Verify strict Gymnasium API compliance on deterministic offline backend
    fake_env = gym.make(
        "DawnSubwaySurfers-v0",
        config=cfg,
        backend=FakeSubwayBackend(crash_after_steps=6),
        sleep_fn=lambda _s: None,
    )
    check_env(fake_env.unwrapped, skip_render_check=True)
    fake_env.close()

    result: dict[str, Any] = {
        "gymnasium_check_env": "passed",
        "observation_shape": list(cfg.observation.observation_shape),
        "action_space_n": 6 if cfg.control.enable_hoverboard else 5,
        "live_checked": False,
    }

    if not args.offline:
        backend = SubwayGrpcBackend(cfg.transport)
        try:
            t0 = time.perf_counter()
            rgb, _ = backend.capture_frame()
            capture_ms = (time.perf_counter() - t0) * 1000.0
            from .vision import SubwayScreenDetector

            det = SubwayScreenDetector(
                cfg.detection,
                ref_width=cfg.transport.capture_width,
                ref_height=cfg.transport.capture_height,
            )
            reading = det.classify(rgb)
            result.update(
                live_checked=True,
                frame_shape=list(rgb.shape),
                capture_ms=round(capture_ms, 2),
                screen_state=reading.state.value,
                pause_blue_fraction=round(reading.pause_blue_fraction, 3),
                play_green_fraction=round(reading.play_green_fraction, 3),
                revive_white_fraction=round(reading.revive_white_fraction, 3),
            )
        finally:
            backend.close()

    print(json.dumps(result, indent=2))
    return 0


def _cmd_smoke(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config)
    env = SubwaySurfersEnv(config=cfg)
    summaries: list[dict[str, Any]] = []
    try:
        for ep in range(args.episodes):
            obs, info = env.reset(seed=args.seed + ep)
            done = False
            steps = 0
            ret = 0.0
            while not done and steps < args.max_steps:
                action = int(env.action_space.sample())
                obs, reward, terminated, truncated, info = env.step(action)
                ret += float(reward)
                steps += 1
                done = terminated or truncated
            summaries.append({
                "episode": ep + 1,
                "steps": steps,
                "survival_seconds": round(float(info.get("survival_seconds", 0.0)), 2),
                "episode_return": round(ret, 3),
                "termination_reason": info.get("termination_reason"),
                "obs_shape": list(obs.shape),
                "action_counts": info.get("action_counts"),
            })
    finally:
        env.close()

    print(json.dumps({"episodes": summaries}, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
    from stable_baselines3.common.monitor import Monitor

    cfg = _load_config(args.config)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")

    base_env = SubwaySurfersEnv(config=cfg)
    env = Monitor(base_env, filename=str(run_dir / "monitor.csv"))

    class PauseOnRolloutEndCallback(BaseCallback):
        """Pause Android gameplay cleanly during PPO gradient updates, then resume."""

        def _on_rollout_end(self) -> None:
            base_env.pause_game()

        def _on_rollout_start(self) -> None:
            base_env.resume_game()

        def _on_step(self) -> bool:
            return True

    class EpisodeProgressCallback(BaseCallback):
        """Log concise rate-invariant survival metrics at the end of every episode."""

        def __init__(self) -> None:
            super().__init__()
            self._survivals: list[float] = []
            self._returns: list[float] = []
            self._ep_num: int = 0

        def _on_step(self) -> bool:
            infos = self.locals.get("infos") or []
            dones = self.locals.get("dones") or []
            for done, info in zip(dones, infos):
                if not done:
                    continue
                self._ep_num += 1
                surv = float(info.get("survival_seconds", 0.0))
                ret = float(info.get("episode_return", 0.0))
                steps = int(info.get("episode_steps", 0))
                reason = info.get("termination_reason")
                self._survivals.append(surv)
                self._returns.append(ret)
                recent = self._survivals[-10:]
                med10 = statistics.median(recent)
                best = max(self._survivals)
                eps = getattr(self.model, "exploration_rate", None)
                eps_str = f" eps={eps:.3f}" if eps is not None else ""
                print(
                    f"[ep {self._ep_num:4d} | t={self.num_timesteps:6d}] "
                    f"steps={steps:4d} surv={surv:5.2f}s ret={ret:6.2f} "
                    f"med10={med10:5.2f}s best={best:5.2f}s{eps_str} reason={reason}",
                    flush=True,
                )
            return True

    algo = args.algo.lower()
    if args.resume:
        model_cls = PPO if algo == "ppo" else DQN
        model = model_cls.load(args.resume, env=env, device=args.device)
    elif algo == "ppo":
        model = PPO(
            "CnnPolicy",
            env,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            tensorboard_log=str(run_dir / "tb"),
            verbose=1,
            device=args.device,
        )
    else:
        # Train only at episode end (train_freq=(1, "episode")) so live Android runs suffer
        # zero mid-episode gradient lag while still extracting full off-policy replay updates.
        model = DQN(
            "CnnPolicy",
            env,
            learning_rate=args.learning_rate,
            buffer_size=args.buffer_size,
            learning_starts=args.learning_starts,
            batch_size=args.batch_size,
            gamma=0.99,
            train_freq=(1, "episode"),
            gradient_steps=args.gradient_steps,
            target_update_interval=args.target_update_interval,
            exploration_fraction=args.exploration_fraction,
            exploration_final_eps=args.exploration_final_eps,
            tensorboard_log=str(run_dir / "tb"),
            verbose=1,
            device=args.device,
        )

    callbacks: list[BaseCallback] = [
        EpisodeProgressCallback(),
        CheckpointCallback(
            save_freq=max(1, args.save_freq),
            save_path=str(run_dir / "checkpoints"),
            name_prefix=f"subway_{algo}",
        ),
    ]
    if algo == "ppo":
        callbacks.append(PauseOnRolloutEndCallback())

    try:
        model.learn(total_timesteps=args.total_timesteps, callback=callbacks, progress_bar=False)
        final_path = run_dir / f"subway_{algo}_final"
        model.save(str(final_path))
        print(json.dumps({"status": "completed", "saved_model": str(final_path) + ".zip"}, indent=2))
    finally:
        env.close()
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from stable_baselines3 import DQN, PPO

    cfg = _load_config(args.config)
    env = SubwaySurfersEnv(config=cfg)
    model_cls = PPO if args.algo.lower() == "ppo" else DQN
    model = model_cls.load(args.model, device=args.device)

    survivals: list[float] = []
    returns: list[float] = []
    episodes_out: list[dict[str, Any]] = []
    try:
        for ep in range(args.episodes):
            obs, info = env.reset(seed=args.seed + ep)
            done = False
            ret = 0.0
            steps = 0
            while not done:
                action, _ = model.predict(obs, deterministic=args.deterministic)
                obs, reward, terminated, truncated, info = env.step(int(action))
                ret += float(reward)
                steps += 1
                done = terminated or truncated
            surv = float(info.get("survival_seconds", 0.0))
            survivals.append(surv)
            returns.append(ret)
            episodes_out.append({
                "episode": ep + 1,
                "steps": steps,
                "survival_seconds": round(surv, 2),
                "episode_return": round(ret, 3),
                "termination_reason": info.get("termination_reason"),
            })
    finally:
        env.close()

    summary = {
        "episodes": episodes_out,
        "median_survival_seconds": round(statistics.median(survivals), 2) if survivals else 0.0,
        "mean_survival_seconds": round(statistics.mean(survivals), 2) if survivals else 0.0,
        "max_survival_seconds": round(max(survivals), 2) if survivals else 0.0,
    }
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Subway Surfers Gymnasium RL CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Run Gymnasium check_env and verify live gRPC transport.")
    p_check.add_argument("--config", default=None)
    p_check.add_argument("--offline", action="store_true")
    p_check.set_defaults(func=_cmd_check)

    p_smoke = sub.add_parser("smoke", help="Run live random-action episodes to verify reset/step/crash.")
    p_smoke.add_argument("--config", default=None)
    p_smoke.add_argument("--episodes", type=int, default=2)
    p_smoke.add_argument("--max-steps", type=int, default=200)
    p_smoke.add_argument("--seed", type=int, default=0)
    p_smoke.set_defaults(func=_cmd_smoke)

    p_train = sub.add_parser("train", help="Train a Stable-Baselines3 PPO or DQN agent.")
    p_train.add_argument("--config", default=None)
    p_train.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    p_train.add_argument("--run-dir", default="artifacts/subway-train-001")
    p_train.add_argument("--resume", default=None)
    p_train.add_argument("--total-timesteps", type=int, default=50_000)
    p_train.add_argument("--learning-rate", type=float, default=2.5e-4)
    p_train.add_argument("--n-steps", type=int, default=256)
    p_train.add_argument("--batch-size", type=int, default=64)
    p_train.add_argument("--n-epochs", type=int, default=4)
    p_train.add_argument("--buffer-size", type=int, default=25_000)
    p_train.add_argument("--learning-starts", type=int, default=500)
    p_train.add_argument("--gradient-steps", type=int, default=-1)
    p_train.add_argument("--target-update-interval", type=int, default=500)
    p_train.add_argument("--exploration-fraction", type=float, default=0.35)
    p_train.add_argument("--exploration-final-eps", type=float, default=0.05)
    p_train.add_argument("--save-freq", type=int, default=2_000)
    p_train.add_argument("--device", default="cpu")
    p_train.set_defaults(func=_cmd_train)

    p_eval = sub.add_parser("eval", help="Evaluate a saved Stable-Baselines3 checkpoint.")
    p_eval.add_argument("--config", default=None)
    p_eval.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    p_eval.add_argument("--model", required=True)
    p_eval.add_argument("--episodes", type=int, default=5)
    p_eval.add_argument("--deterministic", action="store_true")
    p_eval.add_argument("--device", default="cpu")
    p_eval.add_argument("--seed", type=int, default=0)
    p_eval.set_defaults(func=_cmd_eval)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
