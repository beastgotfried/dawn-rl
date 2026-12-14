"""Live A/B harness for Subway Surfers policies: one variant per run, same loop for all.

Measures survival seconds per episode and saves the last frames before each death.
Variants: `noop`, `bot` (scripted), `ckpt` (Dawn-RL actor-critic), and `ego` (lane-relative actor).
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import json
from pathlib import Path
import statistics
import time

import numpy as np
from PIL import Image

from dawn_rl.subway.config import SubwayEnvConfig
from dawn_rl.subway.env import ACTION_NAMES, SubwayAction
from dawn_rl.subway import features
from dawn_rl.subway.features import extract_lane_grid, runner_on_station
from dawn_rl.subway.imitation import SubwayVisionBot
from dawn_rl.subway.overlay import SubwayOverlayClient
from dawn_rl.subway.policy import load_subway_checkpoint
from dawn_rl.subway.runner import DEFAULT_VISION_PATH, SubwayLiveRuntime, _policy_decision
from dawn_rl.subway.vision import SubwayScreenState


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=["noop", "bot", "ckpt", "ego"], required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--bot-lane", choices=["own", "runtime"], default="runtime",
                        help="own: the bot keeps a private lane estimate; runtime: it uses the runtime LaneTracker")
    parser.add_argument("--episodes", type=int, default=15)
    parser.add_argument("--refractory-steps", type=int, default=0,
                        help="ckpt policy: after a swipe, do nothing for this many steps")
    parser.add_argument("--control-hz", type=float, default=10.0)
    parser.add_argument("--bot-hold-on-roof", action="store_true")
    parser.add_argument("--lane-geometry", choices=["rails", "legacy"], default="rails")
    parser.add_argument("--bot-seek-ramps", action="store_true")
    parser.add_argument("--bot-approach", action="store_true", help="Use recent depth history to leave approaching-train lanes earlier")
    parser.add_argument("--bot-station", action="store_true", help="Try station-lane entry by jump plus air lane change")
    parser.add_argument("--bot-lookahead", type=int, default=2)
    parser.add_argument("--ring", type=int, default=12, help="frames kept before each death")
    parser.add_argument("--out", required=True)
    parser.add_argument("--vision-path", default=DEFAULT_VISION_PATH, help="debug picture; empty to disable")
    parser.add_argument("--no-overlay", action="store_true")
    parser.add_argument("--config", default="configs/subway/subway-surfers-android-v1.json")
    args = parser.parse_args()

    features.LANE_GEOMETRY = args.lane_geometry
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = SubwayEnvConfig.from_file(args.config)
    ego = None
    if args.policy == "ego":
        from dawn_rl.subway.ego import EgoPolicy

        if not args.checkpoint or args.control_hz != 10 or args.lane_geometry != "rails":
            parser.error("ego requires --checkpoint, --control-hz 10 and --lane-geometry rails")
        if args.bot_lane != "runtime" or args.refractory_steps:
            parser.error("ego uses runtime lanes and its own action history")
        ego = EgoPolicy.load(args.checkpoint)
    overlay = SubwayOverlayClient(enabled=not args.no_overlay)
    rt = SubwayLiveRuntime(
        cfg,
        control_hz=args.control_hz,
        vision_path=args.vision_path,
        overlay=overlay,
    )
    bot = (
        SubwayVisionBot(
            action_cooldown_steps=max(2, int(round(args.control_hz * 0.22))),
            hold_on_roof=args.bot_hold_on_roof,
            seek_ramps=args.bot_seek_ramps,
            use_approach=args.bot_approach,
            use_station=args.bot_station,
            lookahead_depth=args.bot_lookahead,
        )
        if args.policy == "bot"
        else None
    )
    model = None
    if args.policy == "ckpt":
        if not args.checkpoint:
            parser.error("--checkpoint is required with --policy ckpt")
        model, _ = load_subway_checkpoint(args.checkpoint, device="cpu")
        model.eval()

    hud_tag = {
        "ego": "EGO learned",
        "noop": "NO-OP test",
        "bot": "BOT rules",
        "ckpt": f"CKPT {Path(args.checkpoint or '').stem.replace('checkpoint-', '')[:18]}",
    }[args.policy]
    rt.start()
    episodes: list[dict] = []
    try:
        for episode in range(1, args.episodes + 1):
            if ego is not None:
                ego.reset()
            if bot is not None:
                bot.reset()
            screen, telemetry, rgb = rt.wait_for_gameplay()
            ring: deque[dict] = deque(maxlen=args.ring)
            counts: Counter[str] = Counter()
            masked = 0
            late_ticks = 0
            start = time.monotonic()
            next_tick = start
            steps = 0
            quiet_steps = 0
            score = coins = None
            roof_steps = roof_entries = roof_swipes = 0
            station_steps = 0
            off_roof_run = 99
            while True:
                next_tick += rt.control_period
                lane = rt._tracked_lane
                mask = rt.current_action_mask()
                if ego is not None:
                    action = ego.act(rgb, is_jumping=rt._jump_timer > 0.0, lane=lane)
                elif bot is not None:
                    action = bot.act(
                        rgb,
                        is_jumping=rt._jump_timer > 0.0,
                        lane=lane if args.bot_lane == "runtime" else None,
                    )
                    if not mask[action]:
                        action = int(SubwayAction.NOOP)
                        masked += 1
                elif model is not None:
                    action, _, value, probs = _policy_decision(
                        model, screen, telemetry, mask, device="cpu", deterministic=args.deterministic
                    )
                else:
                    action = int(SubwayAction.NOOP)
                if model is not None and quiet_steps > 0:
                    action = int(SubwayAction.NOOP)
                quiet_steps = args.refractory_steps if action != SubwayAction.NOOP else max(0, quiet_steps - 1)
                if model is not None:
                    rt.publish_overlay(
                        action_probs=probs, current_lane=lane, chosen_action=action,
                        value_estimate=value, tag=hud_tag, action_mask=mask,
                    )
                else:
                    rt.publish_scripted_overlay(chosen_action=action, current_lane=lane, tag=hud_tag, action_mask=mask)

                summary = extract_lane_grid(rgb, fallback_lane=lane, is_jumping=rt._jump_timer > 0.0)
                hud = rt.read_hud(rgb)
                station_steps += int(runner_on_station(rgb, lane, float(lane - 1)))
                score = hud.score if hud.score is not None else score
                coins = hud.coins if hud.coins is not None else coins
                if summary.on_roof:
                    roof_steps += 1
                    roof_entries += int(off_roof_run >= 5)
                    roof_swipes += int(action in (SubwayAction.LEFT, SubwayAction.RIGHT))
                    off_roof_run = 0
                else:
                    off_roof_run += 1
                ring.append({
                    "step": steps,
                    "t": round(time.monotonic() - start, 3),
                    "action": ACTION_NAMES[action],
                    "tracked_lane": lane,
                    "estimated_lane": int(summary.estimated_lane),
                    "visual_confident": bool(summary.visual_confident),
                    "jumping": rt._jump_timer > 0.0,
                    "grid_train": np.round(summary.grid[:, :, 0], 2).tolist(),
                    "grid_low": np.round(summary.grid[:, :, 1], 2).tolist(),
                    "grid_high": np.round(summary.grid[:, :, 2], 2).tolist(),
                    "rgb": rgb,
                })
                rt.stream.dispatch_action(action)
                rt._apply_local_timers(action, rt.control_period)
                counts[ACTION_NAMES[action]] += 1

                sleep_seconds = next_tick - time.monotonic()
                if sleep_seconds > 0.0:
                    time.sleep(sleep_seconds)
                else:
                    late_ticks += 1
                frame, screen = rt.stream.latest()
                rgb = frame.rgb
                steps += 1
                if rt.detector.classify(rgb).state != SubwayScreenState.GAMEPLAY:
                    break
                telemetry = rt._encode_telemetry(rgb, screen_stack=screen)

            survival = time.monotonic() - start
            death_dir = out_dir / f"ep_{episode:02d}"
            death_dir.mkdir(exist_ok=True)
            sidecar = []
            for index, item in enumerate(ring):
                Image.fromarray(item["rgb"]).save(death_dir / f"f{index:02d}.jpg", quality=85)
                sidecar.append({key: value for key, value in item.items() if key != "rgb"})
            (death_dir / "sidecar.json").write_text(json.dumps(sidecar) + "\n", encoding="utf-8")
            record = {
                "episode": episode,
                "survival_seconds": round(survival, 2),
                "steps": steps,
                "score": score,
                "coins": coins,
                "roof_entries": roof_entries,
                "roof_seconds": round(roof_steps * rt.control_period, 1),
                "roof_swipes": roof_swipes,
                "station_seconds": round(station_steps * rt.control_period, 1),
                "actions": dict(counts),
                "masked_actions": masked,
                "late_ticks": late_ticks,
            }
            episodes.append(record)
            print(json.dumps(record), flush=True)
    finally:
        rt.close()

    survivals = [item["survival_seconds"] for item in episodes]
    total_actions: Counter[str] = Counter()
    for item in episodes:
        total_actions.update(item["actions"])
    summary_out = {
        "policy": args.policy,
        "checkpoint": args.checkpoint,
        "deterministic": args.deterministic or ego is not None,
        "refractory_steps": args.refractory_steps,
        "bot_lane": args.bot_lane if args.policy == "bot" else None,
        "control_hz": args.control_hz,
        "episodes": len(episodes),
        "median_survival_seconds": round(statistics.median(survivals), 2) if survivals else None,
        "mean_survival_seconds": round(statistics.mean(survivals), 2) if survivals else None,
        "min_survival_seconds": min(survivals) if survivals else None,
        "max_survival_seconds": max(survivals) if survivals else None,
        "survivals": survivals,
        "scores": [item["score"] for item in episodes],
        "coins": [item["coins"] for item in episodes],
        "roof_entries": sum(item["roof_entries"] for item in episodes),
        "roof_seconds": round(sum(item["roof_seconds"] for item in episodes), 1),
        "roof_swipes": sum(item["roof_swipes"] for item in episodes),
        "station_seconds": round(sum(item["station_seconds"] for item in episodes), 1),
        "actions": dict(total_actions),
        "late_ticks": sum(item["late_ticks"] for item in episodes),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY " + json.dumps(summary_out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
