#!/usr/bin/env python3
"""Run bounded frozen evaluation races on the live HCR1 emulator for any checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

from dawn_rl.emulator_stream import EmulatorStreamConfig, EmulatorStreamTransport
from dawn_rl.hud_observations import HudCalibration
from dawn_rl.hud_policy import VISUAL_BACKBONE_MODULES
from dawn_rl.live_env import LiveEnvConfig, LiveRaceEnv, RaceControls
from dawn_rl.live_training import CollectorConfig, collect_rollout
from dawn_rl.menu_controls import BoundDeviceMenus
from dawn_rl.ppo import PPOTrainer
from dawn_rl.race_vision import ProgressReward, RaceCalibration, RaceVision
from dawn_rl.realtime import TimingConfig
from dawn_rl.visual_reward import VisualRewardConfig, VisualRewardShaper


def _visual_sha256(model) -> str:
    h = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state.keys()):
        if any(name.startswith(f"{mod}.") for mod in VISUAL_BACKBONE_MODULES):
            h.update(name.encode("utf-8"))
            h.update(state[name].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/hcr-live-10hz-visual-v8-balance.json")
    parser.add_argument("--authorization-file", default="artifacts/hcr-v8-launch/eval_auth.txt")
    parser.add_argument("--menu-command", required=True)
    parser.add_argument("--output-dir", default="artifacts/hcr-10hz-038-sim-transfer-eval")
    parser.add_argument("--stochastic-races", type=int, default=3)
    parser.add_argument("--deterministic-races", type=int, default=2)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    torch.set_num_threads(1)

    payload = json.loads(Path(args.config).read_text())
    auth = Path(args.authorization_file).read_text().strip()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trainer = PPOTrainer.load_checkpoint(args.checkpoint, device=args.device)
    trainer.model.eval()
    vsha = _visual_sha256(trainer.model)[:16]
    print(
        f"Loaded {args.checkpoint} | policy_version={trainer.policy_version} | "
        f"visual_sha256={vsha} | transitions={trainer.transitions_processed:,}",
        flush=True,
    )

    with torch.inference_mode():
        dtypes = trainer.model.config.observation_dtypes
        warmup = {
            k: torch.zeros((1, *s), dtype=dtypes.get(k, torch.uint8), device=trainer.device)
            for k, s in trainer.model.config.observation_shapes.items()
        }
        for _ in range(10):
            trainer.model.get_action_and_value(warmup, deterministic=False)

    def make_transport():
        native = EmulatorStreamTransport(EmulatorStreamConfig(**payload["transport"], authorization=auth))
        return BoundDeviceMenus(native, args.menu_command)

    vr = VisualRewardShaper(VisualRewardConfig(**payload["visual_reward"]))

    def make_env() -> LiveRaceEnv:
        transport = make_transport()
        return LiveRaceEnv(
            transport,
            RaceVision(RaceCalibration.load(payload["race_calibration"])),
            ProgressReward(**payload["reward"]),
            HudCalibration(**payload["hud_calibration"]),
            timing=TimingConfig(**payload["timing"]),
            config=LiveEnvConfig(**payload["environment"]),
            controls=RaceControls(**payload["controls"]),
            transport_factory=make_transport,
            visual_reward=vr,
        )

    env = make_env()

    plan = (
        [("stochastic", False)] * args.stochastic_races
        + [("deterministic", True)] * args.deterministic_races
    )
    races = []
    try:
        for idx, (label, det) in enumerate(plan, 1):
            rollout = None
            t0 = time.monotonic()
            for attempt in range(1, 4):
                try:
                    t0 = time.monotonic()
                    rollout = collect_rollout(
                        trainer, env,
                        CollectorConfig(max_steps=1800, max_episode_seconds=180.0),
                        deterministic=det,
                    )
                    break
                except Exception as race_exc:
                    print(f"[RACE {idx}/{len(plan)} attempt {attempt} failed: {type(race_exc).__name__}: {race_exc}]", flush=True)
                    if attempt == 3:
                        raise
                    try:
                        env.close()
                    except Exception:
                        pass
                    time.sleep(2.0)
                    env = make_env()
            assert rollout is not None
            m = dict(rollout.metrics)
            dists = [tr.get("distance_m") for tr in rollout.transitions if tr.get("distance_m") is not None]
            max_dist = max(dists) if dists else 0.0
            last_fuel = None
            for tr in rollout.transitions:
                if tr.get("terminated") is True:
                    break
                if tr.get("fuel_fraction") is not None:
                    last_fuel = tr.get("fuel_fraction")
            cause = (
                "fuel_out" if (last_fuel is not None and last_fuel <= 0.05)
                else ("flip" if m.get("episode_complete") else "truncated")
            )
            td_ev = int(m.get("air_touchdown_events", 0))
            td_pen = int(m.get("air_touchdown_penalties", 0))
            rec = {
                "race_index": idx,
                "mode": label,
                "complete": bool(m.get("episode_complete")),
                "steps": int(m.get("collected_steps", 0)),
                "distance_m": round(float(max_dist), 1),
                "episode_return": round(float(m.get("episode_return", 0.0)), 2),
                "cause": cause,
                "last_fuel": round(float(last_fuel), 3) if last_fuel is not None else None,
                "refuels": int(m.get("refuel_events_detected", 0)),
                "air_touchdown_events": td_ev,
                "air_touchdown_penalties": td_pen,
                "bad_landing_ratio": round(td_pen / max(1, td_ev), 3),
                "reward_air_balance": round(float(m.get("reward_air_balance", 0.0)), 2),
                "reward_topple_risk": round(float(m.get("reward_topple_risk", 0.0)), 2),
                "action_coast_frac": round(float(m.get("action_coast_fraction", 0.0)), 3),
                "action_accel_frac": round(float(m.get("action_accelerate_fraction", 0.0)), 3),
                "action_brake_frac": round(float(m.get("action_brake_reverse_fraction", 0.0)), 3),
                "wall_s": round(time.monotonic() - t0, 1),
            }
            races.append(rec)
            print(
                f"[RACE {idx}/{len(plan)} {label:13s}] dist={rec['distance_m']:6.1f}m steps={rec['steps']:4d} "
                f"cause={rec['cause']:9s} fuel={rec['last_fuel']} refuels={rec['refuels']} "
                f"td={td_pen}/{td_ev} ({rec['bad_landing_ratio']*100:4.1f}%) "
                f"act(C/G/B)={rec['action_coast_frac']*100:.0f}/{rec['action_accel_frac']*100:.0f}/{rec['action_brake_frac']*100:.0f}% "
                f"ret={rec['episode_return']:6.2f}",
                flush=True,
            )
    except BaseException as exc:
        import traceback
        traceback.print_exc()
        raise
    finally:
        try:
            env.close()
        except Exception as close_exc:
            print(f"env.close warning: {close_exc}", flush=True)

    dists = [r["distance_m"] for r in races]
    tot_td_ev = sum(r["air_touchdown_events"] for r in races)
    tot_td_pen = sum(r["air_touchdown_penalties"] for r in races)
    summary = {
        "checkpoint": args.checkpoint,
        "policy_version": trainer.policy_version,
        "visual_sha256": vsha,
        "completed_races": len(races),
        "median_distance_m": round(statistics.median(dists), 1) if dists else 0.0,
        "mean_distance_m": round(statistics.mean(dists), 1) if dists else 0.0,
        "max_distance_m": round(max(dists), 1) if dists else 0.0,
        "flips": sum(1 for r in races if r["cause"] == "flip"),
        "fuel_outs": sum(1 for r in races if r["cause"] == "fuel_out"),
        "bad_landing_ratio": round(tot_td_pen / max(1, tot_td_ev), 3),
        "mean_reward_air_balance": round(statistics.mean(r["reward_air_balance"] for r in races), 2) if races else 0.0,
        "mean_reward_topple_risk": round(statistics.mean(r["reward_topple_risk"] for r in races), 2) if races else 0.0,
        "races": races,
    }
    out_file = out_dir / f"live_eval_v{trainer.policy_version}.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSUMMARY: med={summary['median_distance_m']}m mean={summary['mean_distance_m']}m "
          f"max={summary['max_distance_m']}m flips={summary['flips']}/{len(races)} "
          f"fuel_outs={summary['fuel_outs']}/{len(races)} bad_td={summary['bad_landing_ratio']*100:.1f}%",
          flush=True)
    print(f"Saved: {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
