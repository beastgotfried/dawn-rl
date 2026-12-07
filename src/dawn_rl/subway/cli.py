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
from .imitation import record_demonstrations, train_behavior_cloning
from .sim_env import SubwaySimConfig, SubwaySimEnv, register_subway_sim_env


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


def _cmd_record(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config)
    summary = record_demonstrations(
        cfg,
        output_path=args.output,
        source=args.source,
        episodes=args.episodes,
        min_survival_seconds=args.min_survival,
        max_steps_per_episode=args.max_steps,
        serial=args.serial,
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_bc_pretrain(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    cfg = _load_config(args.config)
    res = train_behavior_cloning(
        args.datasets,
        cfg,
        output_model_path=args.output,
        algo=args.algo,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        horizontal_flip_aug=not args.no_hflip,
        device=args.device,
        seed=args.seed,
    )
    print(json.dumps(asdict(res), indent=2))
    return 0


def _cmd_pretrain(args: argparse.Namespace) -> int:
    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    sim_cfg = SubwaySimConfig(
        frame_stack=args.frame_stack,
        domain_randomization=not args.no_domain_randomization,
    )

    algo = args.algo.lower()
    t0 = time.perf_counter()
    if algo == "ppo":
        vec_env = DummyVecEnv([
            (lambda i=i: Monitor(SubwaySimEnv(sim_cfg))) for i in range(max(1, args.n_envs))
        ])
        model = PPO(
            "MlpPolicy",
            vec_env,
            policy_kwargs={"net_arch": [256, 256]},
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
        vec_env = Monitor(SubwaySimEnv(sim_cfg))
        model = DQN(
            "MlpPolicy",
            vec_env,
            policy_kwargs={"net_arch": [256, 256]},
            learning_rate=args.learning_rate,
            buffer_size=args.buffer_size,
            learning_starts=min(5_000, max(500, args.total_timesteps // 20)),
            batch_size=args.batch_size,
            gamma=0.99,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=1_000,
            exploration_fraction=args.exploration_fraction,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.03,
            tensorboard_log=str(run_dir / "tb"),
            verbose=1,
            device=args.device,
        )

    model.learn(total_timesteps=args.total_timesteps, progress_bar=False)
    train_s = time.perf_counter() - t0
    final_path = run_dir / f"subway_sim_{algo}_final"
    model.save(str(final_path))
    vec_env.close()

    # Deterministic evaluation in randomized sim to verify pretraining quality before live transfer
    eval_env = SubwaySimEnv(sim_cfg)
    survivals: list[float] = []
    coins: list[int] = []
    returns: list[float] = []
    reasons: dict[str, int] = {}
    for ep in range(args.eval_episodes):
        obs, _ = eval_env.reset(seed=10_000 + ep)
        done = False
        ret = 0.0
        info: dict[str, Any] = {}
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = eval_env.step(int(act))
            ret += float(r)
            done = term or trunc
        survivals.append(float(info.get("survival_seconds", 0.0)))
        coins.append(int(info.get("coins", 0)))
        returns.append(ret)
        reason = str(info.get("termination_reason") or "none")
        reasons[reason] = reasons.get(reason, 0) + 1
    eval_env.close()

    summary = {
        "status": "completed",
        "algo": algo,
        "total_timesteps": args.total_timesteps,
        "train_wall_seconds": round(train_s, 1),
        "saved_model": str(final_path) + ".zip",
        "eval_episodes": args.eval_episodes,
        "median_survival_seconds": round(statistics.median(survivals), 2),
        "mean_survival_seconds": round(statistics.mean(survivals), 2),
        "max_survival_seconds": round(max(survivals), 2),
        "mean_coins": round(statistics.mean(coins), 2),
        "mean_return": round(statistics.mean(returns), 2),
        "termination_reasons": reasons,
    }
    (run_dir / "pretrain_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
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
    policy_name = "MlpPolicy" if cfg.observation.obs_mode == "features" else "CnnPolicy"
    policy_kwargs = {"net_arch": [256, 256]} if policy_name == "MlpPolicy" else None
    if args.resume:
        model_cls = PPO if algo == "ppo" else DQN
        custom_objs: dict[str, Any] = {}
        if algo == "dqn":
            custom_objs["learning_rate"] = args.learning_rate
            custom_objs["exploration_initial_eps"] = args.exploration_initial_eps
            custom_objs["exploration_final_eps"] = args.exploration_final_eps
            custom_objs["exploration_fraction"] = args.exploration_fraction
        model = model_cls.load(args.resume, env=env, device=args.device, custom_objects=custom_objs or None)
        if algo == "dqn":
            from stable_baselines3.common.type_aliases import TrainFreq, TrainFrequencyUnit
            model.learning_starts = args.learning_starts
            model.train_freq = TrainFreq(1, TrainFrequencyUnit.EPISODE)
            model.gradient_steps = args.gradient_steps
            model.exploration_initial_eps = args.exploration_initial_eps
            model.exploration_final_eps = args.exploration_final_eps
            model.exploration_fraction = args.exploration_fraction
            model.exploration_rate = args.exploration_initial_eps
    elif algo == "ppo":
        model = PPO(
            policy_name,
            env,
            policy_kwargs=policy_kwargs,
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
            policy_name,
            env,
            policy_kwargs=policy_kwargs,
            learning_rate=args.learning_rate,
            buffer_size=args.buffer_size,
            learning_starts=args.learning_starts,
            batch_size=args.batch_size,
            gamma=0.99,
            train_freq=(1, "episode"),
            gradient_steps=args.gradient_steps,
            target_update_interval=args.target_update_interval,
            exploration_fraction=args.exploration_fraction,
            exploration_initial_eps=args.exploration_initial_eps,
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

    p_rec = sub.add_parser("record", help="Record live bot or human demonstrations for Option B BC warm-start.")
    p_rec.add_argument("--config", default=None)
    p_rec.add_argument("--source", choices=["bot", "human"], default="bot")
    p_rec.add_argument("--output", default="artifacts/subway-demos/demos.npz")
    p_rec.add_argument("--episodes", type=int, default=12)
    p_rec.add_argument("--min-survival", type=float, default=0.0)
    p_rec.add_argument("--max-steps", type=int, default=600)
    p_rec.add_argument("--serial", default="emulator-5554")
    p_rec.set_defaults(func=_cmd_record)

    p_bc = sub.add_parser("bc-pretrain", help="Behavior-clone a Stable-Baselines3 PPO or DQN policy from .npz demos.")
    p_bc.add_argument("--config", default=None)
    p_bc.add_argument("--datasets", nargs="+", required=True)
    p_bc.add_argument("--algo", choices=["ppo", "dqn"], default="ppo")
    p_bc.add_argument("--output", default="artifacts/subway-bc/subway_bc_ppo.zip")
    p_bc.add_argument("--epochs", type=int, default=30)
    p_bc.add_argument("--batch-size", type=int, default=64)
    p_bc.add_argument("--learning-rate", type=float, default=3e-4)
    p_bc.add_argument("--no-hflip", action="store_true")
    p_bc.add_argument("--device", default="cpu")
    p_bc.add_argument("--seed", type=int, default=0)
    p_bc.set_defaults(func=_cmd_bc_pretrain)

    p_pre = sub.add_parser("pretrain", help="Pretrain PPO or DQN rapidly in the 3-lane SubwaySimEnv.")
    p_pre.add_argument("--algo", choices=["ppo", "dqn"], default="dqn")
    p_pre.add_argument("--run-dir", default="artifacts/subway-sim-pretrain-dqn")
    p_pre.add_argument("--total-timesteps", type=int, default=300_000)
    p_pre.add_argument("--frame-stack", type=int, default=3)
    p_pre.add_argument("--n-envs", type=int, default=8)
    p_pre.add_argument("--learning-rate", type=float, default=3e-4)
    p_pre.add_argument("--n-steps", type=int, default=512)
    p_pre.add_argument("--batch-size", type=int, default=128)
    p_pre.add_argument("--n-epochs", type=int, default=4)
    p_pre.add_argument("--buffer-size", type=int, default=100_000)
    p_pre.add_argument("--exploration-fraction", type=float, default=0.35)
    p_pre.add_argument("--eval-episodes", type=int, default=20)
    p_pre.add_argument("--no-domain-randomization", action="store_true")
    p_pre.add_argument("--device", default="cpu")
    p_pre.set_defaults(func=_cmd_pretrain)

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
    p_train.add_argument("--exploration-initial-eps", type=float, default=1.0)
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
