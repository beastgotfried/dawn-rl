"""Native 60 Hz / 20 Hz Dawn-RL runtime for Subway Surfers (zero SB3 dependency)."""
from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import statistics
import time
from typing import Any

import numpy as np
import torch

from .config import SubwayEnvConfig
from .env import ACTION_NAMES, SubwayAction
from .features import extract_lane_grid, pack_feature_vector
from .imitation import HumanSwipeListener, SubwayVisionBot
from .learner import SubwayPPOConfig, SubwayPPOLearner, SubwayRolloutBatch, train_dawn_bc
from .overlay import SubwayOverlayClient
from .policy import SubwayImpalaActorCritic, SubwayPolicyConfig, lane_action_mask, load_subway_checkpoint
from .stream import SubwayStreamClient
from .vision import SubwayScreenDetector, SubwayScreenState


class SubwayLiveRuntime:
    """20 Hz real-time controller backed by continuous 60 Hz gRPC streaming."""

    def __init__(
        self,
        config: SubwayEnvConfig,
        *,
        control_hz: float = 20.0,
        stream: SubwayStreamClient | None = None,
    ) -> None:
        self.config = config
        self.control_hz = float(control_hz)
        self.control_period = 1.0 / self.control_hz
        self._owns_stream = stream is None
        self.stream = stream or SubwayStreamClient(
            config.transport,
            config.observation,
            config.ui,
            swipe_steps=6,
            swipe_duration_seconds=0.045,
        )
        self.detector = SubwayScreenDetector(
            config.detection,
            ref_width=config.transport.capture_width,
            ref_height=config.transport.capture_height,
        )
        self._tracked_lane = 1
        self._jump_timer = 0.0
        self._roll_timer = 0.0
        self._prev_action = int(SubwayAction.NOOP)
        self._lateral_hist: deque[tuple[int, int]] = deque(maxlen=12)

    def start(self) -> None:
        self.stream.start()

    def close(self) -> None:
        if self._owns_stream:
            self.stream.close()

    def _encode_telemetry(self, rgb: np.ndarray) -> np.ndarray:
        summary = extract_lane_grid(rgb, fallback_lane=self._tracked_lane)
        # Reconcile tracked lane with visual white-hoodie detection only when confident
        # so fast lateral moves stay exact and never drift into false boundary collisions.
        if max(summary.lane_probs) >= 0.72:
            self._tracked_lane = summary.estimated_lane
        lane_probs = (
            1.0 if self._tracked_lane == 0 else 0.0,
            1.0 if self._tracked_lane == 1 else 0.0,
            1.0 if self._tracked_lane == 2 else 0.0,
        )
        return pack_feature_vector(
            lane_probs,
            is_jumping=1.0 if self._jump_timer > 0.0 else 0.0,
            is_rolling=1.0 if self._roll_timer > 0.0 else 0.0,
            guard_close=summary.guard_close,
            grid=summary.grid,
            prev_action=self._prev_action,
        )

    def current_action_mask(self) -> list[bool]:
        return lane_action_mask(self._tracked_lane, num_actions=5)

    def wait_for_gameplay(self, *, timeout_seconds: float = 25.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Navigate results/revive/high-score/title menus into active gameplay and settle intro."""
        ui = self.config.ui
        deadline = time.monotonic() + timeout_seconds
        fallback = 0
        while True:
            frame, _ = self.stream.latest()
            reading = self.detector.classify(frame.rgb)
            if reading.state == SubwayScreenState.GAMEPLAY:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Timed out waiting for Subway gameplay (last={reading.state.value}, "
                    f"pause_b={reading.pause_blue_fraction:.3f}, play_g={reading.play_green_fraction:.3f})"
                )
            if reading.state == SubwayScreenState.RESULTS:
                self.stream.tap_sync(*ui.play_button_tap)
                time.sleep(0.50)
            elif reading.state == SubwayScreenState.HIGH_SCORE:
                self.stream.tap_sync(*ui.high_score_continue_tap)
                time.sleep(0.50)
            elif reading.state == SubwayScreenState.REVIVE:
                self.stream.tap_sync(*ui.revive_skip_tap)
                time.sleep(0.40)
            else:
                step_m = fallback % 3
                if step_m == 0:
                    # Bottom red X (Season Hunt / Missions / Shop)
                    self.stream.tap_sync(540, 2320)
                elif step_m == 1:
                    # Directly on "Tap to Play" text (avoids top-right CLAIM REWARD & ADD FRIENDS)
                    self.stream.tap_sync(320, 1980)
                else:
                    # Modal top-right red X (Play with Friends / Daily Rewards)
                    self.stream.tap_sync(*ui.modal_close_tap)
                fallback += 1
                time.sleep(0.55)

        # Wait past the 1.05s side-angle intro swoop so step 0 starts behind Jake on the 3-lane track
        if self.config.control.intro_settle_seconds > 0.0:
            time.sleep(self.config.control.intro_settle_seconds)
        self.stream.reset_history()
        self._tracked_lane = 1
        self._jump_timer = 0.0
        self._roll_timer = 0.0
        self._prev_action = int(SubwayAction.NOOP)
        self._lateral_hist.clear()
        frame, screen_stack = self.stream.latest()
        tel = self._encode_telemetry(frame.rgb)
        return screen_stack, tel, frame.rgb

    def pause_if_gameplay(self) -> bool:
        frame, _ = self.stream.latest()
        if self.detector.classify(frame.rgb).state == SubwayScreenState.GAMEPLAY:
            self.stream.tap_sync(*self.config.ui.pause_button_tap)
            time.sleep(0.20)
            return True
        return False

    def resume_if_paused(self) -> None:
        self.stream.tap_sync(*self.config.ui.resume_button_tap)
        time.sleep(0.35)

    def _apply_local_timers(self, act: int, dt: float) -> None:
        if act == SubwayAction.LEFT:
            self._tracked_lane = max(0, self._tracked_lane - 1)
        elif act == SubwayAction.RIGHT:
            self._tracked_lane = min(2, self._tracked_lane + 1)
        elif act == SubwayAction.JUMP:
            self._roll_timer = 0.0
            if self._jump_timer <= 0.0:
                self._jump_timer = 0.56
        elif act == SubwayAction.ROLL:
            self._jump_timer = 0.0
            self._roll_timer = 0.56
        self._prev_action = act
        self._jump_timer = max(0.0, self._jump_timer - dt)
        self._roll_timer = max(0.0, self._roll_timer - dt)

    def _step_reward(self, act: int, step_idx: int, crashed: bool) -> float:
        rcfg = self.config.reward
        if crashed:
            return float(rcfg.crash_penalty)
        # Scale alive reward to 20 Hz step cadence (~+1.0/s alive, ramping gently)
        scale = self.control_period / 0.14
        alive = min(rcfg.alive_reward_cap, rcfg.alive_reward_base + rcfg.alive_reward_growth_per_step * step_idx) * scale
        act_cost = float(rcfg.action_cost) if act != SubwayAction.NOOP else 0.0
        flap = 0.0
        if act in (SubwayAction.LEFT, SubwayAction.RIGHT):
            win = max(4, int(round(rcfg.flapping_window_steps / max(scale, 0.2))))
            recent = [a for s, a in self._lateral_hist if (step_idx - s) <= win]
            self._lateral_hist.append((step_idx, act))
            if len(recent) >= 2 and recent[-1] != act and recent[-2] == act:
                flap = float(rcfg.flapping_penalty)
        return float(alive + act_cost + flap)


def _load_cfg(path: str | None) -> SubwayEnvConfig:
    if path:
        return SubwayEnvConfig.from_file(path)
    p = Path("configs/subway/subway-surfers-android-v1.json")
    return SubwayEnvConfig.from_file(p) if p.is_file() else SubwayEnvConfig()


def _cmd_check(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args.config)
    rt = SubwayLiveRuntime(cfg, control_hz=args.control_hz)
    rt.start()
    try:
        time.sleep(1.0)
        diag = rt.stream.diagnostics()
        frame, stack = rt.stream.latest()
        reading = rt.detector.classify(frame.rgb)
        t0 = time.perf_counter()
        tel = rt._encode_telemetry(frame.rgb)
        feat_ms = (time.perf_counter() - t0) * 1000.0

        model = SubwayImpalaActorCritic(SubwayPolicyConfig(telemetry_dim=int(tel.shape[0]))).to(args.device)
        model.eval()
        x_scr = torch.as_tensor(stack, dtype=torch.uint8, device=args.device).unsqueeze(0)
        x_tel = torch.as_tensor(tel, dtype=torch.float32, device=args.device).unsqueeze(0)
        with torch.no_grad():
            model.get_action_and_value(x_scr, x_tel)
            t1 = time.perf_counter()
            for _ in range(20):
                model.get_action_and_value(x_scr, x_tel)
            inf_ms = (time.perf_counter() - t1) * 1000.0 / 20.0

        print(json.dumps({
            "engine": "dawn_rl_native_60hz_20hz",
            "control_hz": args.control_hz,
            "stream": diag,
            "screen_state": reading.state.value,
            "stack_shape": list(stack.shape),
            "telemetry_dim": int(tel.shape[0]),
            "feature_extract_ms": round(feat_ms, 2),
            "policy_infer_ms": round(inf_ms, 2),
            "device": args.device,
        }, indent=2))
    finally:
        rt.close()
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args.config)
    rt = SubwayLiveRuntime(cfg, control_hz=args.control_hz)
    rt.start()
    listener = HumanSwipeListener(serial=args.serial) if args.source == "human" else None
    bot = SubwayVisionBot(action_cooldown_steps=max(2, int(round(args.control_hz * 0.22)))) if args.source == "bot" else None
    if listener is not None:
        listener.start()

    all_scr: list[np.ndarray] = []
    all_tel: list[np.ndarray] = []
    all_act: list[int] = []
    ep_summaries: list[dict[str, Any]] = []
    dropped = 0
    try:
        ep = 0
        attempts = 0
        max_attempts = max(args.episodes * 3, args.episodes + 6)
        while ep < args.episodes and attempts < max_attempts:
            attempts += 1
            if bot is not None:
                bot.reset()
            scr, tel, rgb = rt.wait_for_gameplay()
            ep_scr: list[np.ndarray] = []
            ep_tel: list[np.ndarray] = []
            ep_act: list[int] = []
            t_start = time.monotonic()
            next_tick = t_start
            steps = 0

            while steps < args.max_steps:
                next_tick += rt.control_period
                if args.source == "bot":
                    assert bot is not None
                    act = bot.act(rgb)
                    rt.stream.dispatch_action(act)
                else:
                    assert listener is not None
                    act = listener.pop_recent_action(max_age_seconds=max(0.18, rt.control_period * 3.0))

                ep_scr.append(scr.copy())
                ep_tel.append(tel.copy())
                ep_act.append(act)
                rt._apply_local_timers(act, rt.control_period)

                sleep_s = next_tick - time.monotonic()
                if sleep_s > 0.0:
                    time.sleep(sleep_s)

                frame, scr = rt.stream.latest()
                rgb = frame.rgb
                if rt.detector.classify(rgb).state != SubwayScreenState.GAMEPLAY:
                    break
                tel = rt._encode_telemetry(rgb)
                steps += 1

            surv = time.monotonic() - t_start
            trim = max(2, int(round(0.25 * args.control_hz)))
            if len(ep_scr) > trim + 4:
                ep_scr = ep_scr[:-trim]
                ep_tel = ep_tel[:-trim]
                ep_act = ep_act[:-trim]

            if surv < args.min_survival or not ep_scr:
                dropped += 1
                print(f"[20Hz record attempt {attempts}] DROPPED surv={surv:.2f}s (< {args.min_survival:.2f}s)", flush=True)
                continue

            ep += 1
            all_scr.extend(ep_scr)
            all_tel.extend(ep_tel)
            all_act.extend(ep_act)
            counts = {ACTION_NAMES[a]: int(sum(1 for x in ep_act if x == a)) for a in range(5)}
            ep_summaries.append({"episode": ep, "steps": len(ep_act), "survival_seconds": round(surv, 2), "actions": counts})
            print(f"[20Hz record ep {ep:2d}/{args.episodes}] steps={len(ep_act):4d} surv={surv:5.2f}s actions={counts}", flush=True)
    finally:
        if listener is not None:
            listener.stop()
        rt.close()

    if not all_scr:
        raise RuntimeError("No demonstrations recorded.")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scr_arr = np.stack(all_scr, axis=0)
    tel_arr = np.stack(all_tel, axis=0)
    act_arr = np.asarray(all_act, dtype=np.int64)
    np.savez_compressed(out_path, screens=scr_arr, telemetry=tel_arr, actions=act_arr)
    summary = {
        "dataset_path": str(out_path),
        "engine": "dawn_rl_native_60hz_20hz",
        "control_hz": args.control_hz,
        "source": args.source,
        "kept_episodes": len(ep_summaries),
        "dropped_episodes": dropped,
        "total_transitions": int(len(act_arr)),
        "action_counts": {ACTION_NAMES[a]: int((act_arr == a).sum()) for a in range(5)},
        "episodes": ep_summaries,
    }
    out_path.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_bc(args: argparse.Namespace) -> int:
    res = train_dawn_bc(
        args.datasets,
        output_checkpoint=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        horizontal_flip_aug=not args.no_hflip,
        device=args.device,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args.config)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    ppo_cfg = SubwayPPOConfig(
        learning_rate=args.learning_rate,
        entropy_coef=args.entropy_coef,
        epochs=args.epochs,
        minibatch_size=args.minibatch_size,
        target_kl=args.target_kl,
    )
    if args.resume:
        learner = SubwayPPOLearner.from_checkpoint(args.resume, config=ppo_cfg, device=args.device)
    else:
        learner = SubwayPPOLearner(SubwayImpalaActorCritic(SubwayPolicyConfig()), config=ppo_cfg, device=args.device)

    rt = SubwayLiveRuntime(cfg, control_hz=args.control_hz)
    rt.start()
    overlay = SubwayOverlayClient(enabled=not args.no_overlay)
    events_path = run_dir / "events.jsonl"
    survivals: list[float] = []
    ep_num = 0

    try:
        for upd in range(1, args.max_updates + 1):
            buf_scr: list[np.ndarray] = []
            buf_tel: list[np.ndarray] = []
            buf_act: list[int] = []
            buf_lp: list[float] = []
            buf_val: list[float] = []
            buf_rew: list[float] = []
            buf_term: list[bool] = []
            buf_trunc: list[bool] = []
            buf_nval: list[float] = []
            buf_mask: list[list[bool]] = []

            learner.model.eval()
            while len(buf_act) < args.rollout_steps:
                scr, tel, _ = rt.wait_for_gameplay()
                ep_start = time.monotonic()
                next_tick = ep_start
                ep_steps = 0
                ep_ret = 0.0
                ep_counts = {ACTION_NAMES[a]: 0 for a in range(5)}

                while True:
                    next_tick += rt.control_period
                    cur_lane = rt._tracked_lane
                    mask_list = rt.current_action_mask()
                    with torch.no_grad():
                        x_scr = torch.as_tensor(scr, dtype=torch.uint8, device=learner.device).unsqueeze(0)
                        x_tel = torch.as_tensor(tel, dtype=torch.float32, device=learner.device).unsqueeze(0)
                        x_mask = torch.tensor([mask_list], dtype=torch.bool, device=learner.device)
                        _, probs_t, _ = learner.model.get_action_probs(x_scr, x_tel, action_mask=x_mask)
                        a_t, lp_t, _, v_t = learner.model.get_action_and_value(
                            x_scr, x_tel, action_mask=x_mask
                        )
                    act = int(a_t.item())
                    lp = float(lp_t.item())
                    val = float(v_t.item())
                    probs_list = probs_t[0].detach().cpu().tolist()
                    overlay.publish(
                        action_probs=probs_list,
                        current_lane=cur_lane,
                        chosen_action=act,
                        value_estimate=val,
                        tag=f"v{learner.counters['policy_version']:04d}",
                    )

                    rt.stream.dispatch_action(act)
                    rt._apply_local_timers(act, rt.control_period)

                    sleep_s = next_tick - time.monotonic()
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)

                    frame, next_scr = rt.stream.latest()
                    reading = rt.detector.classify(frame.rgb)
                    crashed = reading.state != SubwayScreenState.GAMEPLAY
                    next_tel = rt._encode_telemetry(frame.rgb)
                    ep_steps += 1
                    ep_counts[ACTION_NAMES[act]] += 1
                    rew = rt._step_reward(act, ep_steps, crashed)
                    ep_ret += rew
                    trunc = (not crashed) and (len(buf_act) + 1 >= args.rollout_steps)

                    with torch.no_grad():
                        nx_scr = torch.as_tensor(next_scr, dtype=torch.uint8, device=learner.device).unsqueeze(0)
                        nx_tel = torch.as_tensor(next_tel, dtype=torch.float32, device=learner.device).unsqueeze(0)
                        _, nv_t = learner.model(nx_scr, nx_tel)
                    nval = 0.0 if crashed else float(nv_t.item())

                    buf_scr.append(scr.copy())
                    buf_tel.append(tel.copy())
                    buf_act.append(act)
                    buf_lp.append(lp)
                    buf_val.append(val)
                    buf_rew.append(rew)
                    buf_term.append(crashed)
                    buf_trunc.append(trunc)
                    buf_nval.append(nval)
                    buf_mask.append(mask_list)

                    scr, tel = next_scr, next_tel
                    if crashed or trunc:
                        if crashed:
                            ep_num += 1
                            surv = time.monotonic() - ep_start
                            survivals.append(surv)
                            med10 = statistics.median(survivals[-10:])
                            best = max(survivals)
                            rec = {
                                "event": "episode",
                                "episode": ep_num,
                                "steps": ep_steps,
                                "survival_seconds": round(surv, 2),
                                "return": round(ep_ret, 3),
                                "med10_survival": round(med10, 2),
                                "best_survival": round(best, 2),
                                "actions": ep_counts,
                            }
                            with events_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps(rec) + "\n")
                            print(
                                f"[ep {ep_num:4d} | upd {upd:2d}] steps={ep_steps:4d} surv={surv:5.2f}s "
                                f"ret={ep_ret:6.2f} med10={med10:5.2f}s best={best:5.2f}s actions={ep_counts}",
                                flush=True,
                            )
                        break

            # Pause active gameplay cleanly before running PPO gradient epochs
            paused = rt.pause_if_gameplay()
            batch = SubwayRolloutBatch(
                screens=torch.as_tensor(np.stack(buf_scr, axis=0), dtype=torch.uint8),
                telemetry=torch.as_tensor(np.stack(buf_tel, axis=0), dtype=torch.float32),
                actions=torch.as_tensor(buf_act, dtype=torch.long),
                old_log_probs=torch.as_tensor(buf_lp, dtype=torch.float32),
                values=torch.as_tensor(buf_val, dtype=torch.float32),
                rewards=torch.as_tensor(buf_rew, dtype=torch.float32),
                terminated=torch.as_tensor(buf_term, dtype=torch.bool),
                truncated=torch.as_tensor(buf_trunc, dtype=torch.bool),
                next_values=torch.as_tensor(buf_nval, dtype=torch.float32),
                action_masks=torch.tensor(buf_mask, dtype=torch.bool),
            )
            stats = learner.update(batch, seed=args.seed)
            ckpt = learner.save(run_dir / f"checkpoint-policy-{stats['policy_version']:04d}.pt")
            stats["event"] = "ppo_update"
            stats["checkpoint"] = str(ckpt)
            stats["stream"] = rt.stream.diagnostics()
            with events_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(stats) + "\n")
            print(
                f"[PPO v{stats['policy_version']:04d}] n={stats['batch_size']} epochs={stats['epochs_completed']} "
                f"ev={stats['explained_variance_before']:.3f} kl={stats['epoch_exact_kls'][-1]:.5f} "
                f"ent={stats['entropy']:.3f} hz={stats['stream']['observed_source_hz']}",
                flush=True,
            )
            if paused:
                rt.resume_if_paused()
    finally:
        overlay.close()
        rt.close()
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args.config)
    model, raw = load_subway_checkpoint(args.checkpoint, device=args.device)
    model.eval()
    pver = int((raw.get("counters") or {}).get("policy_version", 0))
    rt = SubwayLiveRuntime(cfg, control_hz=args.control_hz)
    rt.start()
    overlay = SubwayOverlayClient(enabled=not args.no_overlay)
    survivals: list[float] = []
    episodes_out: list[dict[str, Any]] = []
    try:
        for ep in range(1, args.episodes + 1):
            scr, tel, _ = rt.wait_for_gameplay()
            t0 = time.monotonic()
            next_tick = t0
            steps = 0
            counts = {ACTION_NAMES[a]: 0 for a in range(5)}
            while True:
                next_tick += rt.control_period
                cur_lane = rt._tracked_lane
                mask_list = rt.current_action_mask()
                with torch.no_grad():
                    x_scr = torch.as_tensor(scr, dtype=torch.uint8, device=args.device).unsqueeze(0)
                    x_tel = torch.as_tensor(tel, dtype=torch.float32, device=args.device).unsqueeze(0)
                    x_mask = torch.tensor([mask_list], dtype=torch.bool, device=args.device)
                    _, probs_t, v_t = model.get_action_probs(x_scr, x_tel, action_mask=x_mask)
                    a_t, _, _, _ = model.get_action_and_value(
                        x_scr, x_tel, action_mask=x_mask, deterministic=args.deterministic
                    )
                act = int(a_t.item())
                overlay.publish(
                    action_probs=probs_t[0].detach().cpu().tolist(),
                    current_lane=cur_lane,
                    chosen_action=act,
                    value_estimate=float(v_t.item()),
                    tag=f"v{pver:04d}",
                )
                rt.stream.dispatch_action(act)
                rt._apply_local_timers(act, rt.control_period)
                counts[ACTION_NAMES[act]] += 1
                sleep_s = next_tick - time.monotonic()
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
                frame, scr = rt.stream.latest()
                if rt.detector.classify(frame.rgb).state != SubwayScreenState.GAMEPLAY:
                    break
                tel = rt._encode_telemetry(frame.rgb)
                steps += 1
            surv = time.monotonic() - t0
            survivals.append(surv)
            episodes_out.append({"episode": ep, "steps": steps, "survival_seconds": round(surv, 2), "actions": counts})
            print(f"[eval ep {ep}/{args.episodes}] steps={steps:4d} surv={surv:5.2f}s actions={counts}", flush=True)
    finally:
        overlay.close()
        rt.close()

    print(json.dumps({
        "episodes": episodes_out,
        "median_survival_seconds": round(statistics.median(survivals), 2) if survivals else 0.0,
        "mean_survival_seconds": round(statistics.mean(survivals), 2) if survivals else 0.0,
        "max_survival_seconds": round(max(survivals), 2) if survivals else 0.0,
    }, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Native 60 Hz / 20 Hz Dawn-RL Subway Surfers Engine")
    sub = parser.add_subparsers(dest="command", required=True)

    p_chk = sub.add_parser("check", help="Verify 60 Hz gRPC stream, feature extraction, and IMPALA inference latency.")
    p_chk.add_argument("--config", default=None)
    p_chk.add_argument("--control-hz", type=float, default=20.0)
    p_chk.add_argument("--device", default="cpu")
    p_chk.set_defaults(func=_cmd_check)

    p_rec = sub.add_parser("record", help="Record 20 Hz live demos (screens + telemetry + actions) from human or bot.")
    p_rec.add_argument("--config", default=None)
    p_rec.add_argument("--source", choices=["human", "bot"], default="bot")
    p_rec.add_argument("--output", default="artifacts/subway-dawn-demos/demos_20hz.npz")
    p_rec.add_argument("--episodes", type=int, default=15)
    p_rec.add_argument("--min-survival", type=float, default=5.0)
    p_rec.add_argument("--max-steps", type=int, default=2400)
    p_rec.add_argument("--control-hz", type=float, default=20.0)
    p_rec.add_argument("--serial", default="emulator-5554")
    p_rec.set_defaults(func=_cmd_record)

    p_bc = sub.add_parser("bc", help="Behavior-clone native Dawn-RL SubwayImpalaActorCritic from 20 Hz .npz demos.")
    p_bc.add_argument("--datasets", nargs="+", required=True)
    p_bc.add_argument("--output", default="artifacts/subway-dawn-bc/checkpoint-bc.pt")
    p_bc.add_argument("--epochs", type=int, default=35)
    p_bc.add_argument("--batch-size", type=int, default=64)
    p_bc.add_argument("--learning-rate", type=float, default=3e-4)
    p_bc.add_argument("--no-hflip", action="store_true")
    p_bc.add_argument("--device", default="cpu")
    p_bc.add_argument("--seed", type=int, default=0)
    p_bc.set_defaults(func=_cmd_bc)

    p_tr = sub.add_parser("train", help="Run native 60 Hz / 20 Hz Dawn-RL live PPO post-training on Android.")
    p_tr.add_argument("--config", default=None)
    p_tr.add_argument("--run-dir", default="artifacts/subway-dawn-ppo-001")
    p_tr.add_argument("--resume", default=None)
    p_tr.add_argument("--max-updates", type=int, default=20)
    p_tr.add_argument("--rollout-steps", type=int, default=512)
    p_tr.add_argument("--control-hz", type=float, default=20.0)
    p_tr.add_argument("--learning-rate", type=float, default=1e-4)
    p_tr.add_argument("--entropy-coef", type=float, default=0.008)
    p_tr.add_argument("--epochs", type=int, default=4)
    p_tr.add_argument("--minibatch-size", type=int, default=64)
    p_tr.add_argument("--target-kl", type=float, default=0.02)
    p_tr.add_argument("--no-overlay", action="store_true")
    p_tr.add_argument("--device", default="cpu")
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.set_defaults(func=_cmd_train)

    p_ev = sub.add_parser("eval", help="Evaluate a native Dawn-RL .pt checkpoint live at 20 Hz.")
    p_ev.add_argument("--config", default=None)
    p_ev.add_argument("--checkpoint", required=True)
    p_ev.add_argument("--episodes", type=int, default=5)
    p_ev.add_argument("--control-hz", type=float, default=20.0)
    p_ev.add_argument("--deterministic", action="store_true")
    p_ev.add_argument("--no-overlay", action="store_true")
    p_ev.add_argument("--device", default="cpu")
    p_ev.set_defaults(func=_cmd_eval)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
