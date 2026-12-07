#!/usr/bin/env python3
"""Self-improving Real-to-Sim-to-Real loop orchestrator for HCR1 Blue Garage Car.

Alternates between:
  1. 5-race live Android ablation (exact 5 completed races + 1 live PPO update)
  2. End-to-end physics, failure-mode, and per-slot attribution breakdown +
     scipy.optimize Box2D calibration + real Blue visual bank refresh
  3. 400-update Hybrid Box2D synthetic PPO train + 7 executable safety gates
  4. Next 5-race live Android ablation
  5. Cycle-over-cycle comparison + monotonic best-checkpoint ratchet
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

from dawn_rl.sim.loop import (
    analyze_live_run,
    calibrate_physics_with_scipy,
    compare_live_runs,
    verify_sim_checkpoint_gates,
)
from dawn_rl.sim.trainer import FrozenVisualSyntheticTrainer, SyntheticTrainConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_BIN = REPO_ROOT / "artifacts" / "evaluation-hardening-20261202" / "venv" / "bin" / "python"
LOOP_ROOT = REPO_ROOT / "artifacts" / "sim2real-loop"
STATE_PATH = LOOP_ROOT / "state.json"
DEFAULT_PHYSICS_PATH = REPO_ROOT / "configs" / "sim" / "hcr1-garage-blue-physics.json"
DEFAULT_HISTORY_PATH = REPO_ROOT / "configs" / "sim" / "sim2real-loop-history.json"
DEFAULT_REWARD_PATH = REPO_ROOT / "configs" / "hcr-live-20hz-visual-v9-garage-blue-scratch.json"
DEFAULT_ABLATION5_CONFIG = REPO_ROOT / "configs" / "hcr-live-20hz-visual-v9-garage-blue-ablation5.json"
DEFAULT_VISUAL_BANK_DIR = REPO_ROOT / "artifacts" / "hcr-sim-blue-visual-bank" / "frames"
DEFAULT_AUTH_FILE = REPO_ROOT / "artifacts" / "hcr-v8-launch" / "eval_auth.txt"
DEFAULT_MENU_CMD = "/Users/beastgotfried/.t3/userdata/device/targets/t3-332a038ef26089b5316fef9a/agent-device"
BASELINE_RUN_047 = REPO_ROOT / "artifacts" / "hcr-20hz-047-garage-blue-wheelgate-t27"
INITIAL_ABLATION_048 = REPO_ROOT / "artifacts" / "hcr-20hz-048-garage-blue-postsim-hybrid"


def _load_state() -> dict[str, Any]:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {
        "schema_version": 1,
        "baseline_run_dir": str(BASELINE_RUN_047),
        "baseline_checkpoint": str(BASELINE_RUN_047 / "checkpoint-policy-30.pt"),
        "best_checkpoint": str(BASELINE_RUN_047 / "checkpoint-policy-30.pt"),
        "best_live_run_dir": str(BASELINE_RUN_047),
        "latest_live_run_dir": str(INITIAL_ABLATION_048),
        "live_run_dirs": [
            str(REPO_ROOT / "artifacts" / "hcr-20hz-045-garage-blue-scratch-120u"),
            str(REPO_ROOT / "artifacts" / "hcr-20hz-046-garage-blue-posefix-b4096"),
            str(BASELINE_RUN_047),
            str(INITIAL_ABLATION_048),
        ],
        "cycles": [],
    }


def _save_state(state: dict[str, Any]) -> None:
    LOOP_ROOT.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n")


def _write_tracked_history(state: dict[str, Any]) -> None:
    """Write a compact, git-tracked ledger of loop cycles (no binaries or secrets)."""
    rows = []
    for c in state.get("cycles", []):
        la = c.get("live_analysis") or {}
        dist = la.get("distances") or {}
        out = la.get("outcomes") or {}
        qual = la.get("quality") or {}
        hill = la.get("hill_behavior") or {}
        cal = c.get("calibration") or {}
        gates = c.get("gates") or {}
        rows.append({
            "cycle": c.get("cycle"),
            "timestamp_utc": c.get("timestamp_utc"),
            "sim_updates": c.get("sim_updates"),
            "sim_steps_per_update": c.get("sim_steps_per_update"),
            "calibration_before_loss": cal.get("before_loss"),
            "calibration_after_loss": cal.get("after_loss"),
            "gates_all_passed": gates.get("all_passed"),
            "completed_races": la.get("completed_races"),
            "median_m": dist.get("median_m"),
            "mean_m": dist.get("mean_m"),
            "max_m": dist.get("max_m"),
            "flip_rate": out.get("flip_rate"),
            "fuel_out_rate": out.get("fuel_out_rate"),
            "stagnation_episodes": out.get("stagnation_episodes"),
            "wheel_lift_nonzero_rate": qual.get("wheel_lift_nonzero_rate"),
            "bad_landing_ratio": qual.get("bad_landing_ratio"),
            "planted_uphill_c_g_b": hill.get("planted_uphill_low_speed_action_fracs"),
            "ratchet_accepted": c.get("ratchet_accepted"),
            "policy_version": la.get("policy_version"),
        })
    payload = {
        "schema_version": 1,
        "target_distance_m": state.get("target_distance_m", 10000.0),
        "best_max_distance_m": state.get("best_max_distance_m", 0.0),
        "goal_reached": bool(state.get("goal_reached", False)),
        "cycles": rows,
    }
    DEFAULT_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_HISTORY_PATH.write_text(json.dumps(payload, indent=2) + "\n")


def _commit_and_push_cycle(cycle_num: int, result: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Commit and push scoped loop config and cycle ledger after a successful cycle."""
    _write_tracked_history(state)
    la = result.get("live_analysis") or {}
    dist = la.get("distances") or {}
    out = la.get("outcomes") or {}
    msg = (
        f"Cycle {cycle_num:03d}: live5 med={dist.get('median_m')}m "
        f"mean={dist.get('mean_m')}m max={dist.get('max_m')}m "
        f"flip={round(float(out.get('flip_rate', 0.0))*100, 1)}% "
        f"ratchet={'accepted' if result.get('ratchet_accepted') else 'kept'}"
    )
    tracked_files = [
        str(DEFAULT_PHYSICS_PATH.relative_to(REPO_ROOT)),
        str(DEFAULT_HISTORY_PATH.relative_to(REPO_ROOT)),
    ]
    git_info: dict[str, Any] = {"pushed": False, "commit": None, "error": None}
    try:
        subprocess.run(["git", "add", "--", *tracked_files], cwd=str(REPO_ROOT), check=True)
        diff_rc = subprocess.run(
            ["git", "diff", "--cached", "--quiet", "--", *tracked_files],
            cwd=str(REPO_ROOT),
        ).returncode
        if diff_rc != 0:
            subprocess.run(
                ["git", "commit", "-m", msg, "--", *tracked_files],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            sha = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True
            ).strip()
            git_info["commit"] = sha
            subprocess.run(
                ["git", "push", "origin", "HEAD"],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            git_info["pushed"] = True
            print(f"GIT PUSHED Cycle {cycle_num:03d}: commit={sha} -> origin/main", flush=True)
        else:
            print(f"GIT: no tracked config/history changes for Cycle {cycle_num:03d}", flush=True)
    except Exception as exc:
        git_info["error"] = str(exc)
        print(f"GIT PUSH WARNING Cycle {cycle_num:03d}: {exc}", flush=True)
    return git_info


def _rebuild_visual_bank(live_run_dirs: list[str]) -> None:
    cmd = [str(PYTHON_BIN), str(REPO_ROOT / "scripts" / "build_blue_visual_bank.py"), "--output-dir", str(DEFAULT_VISUAL_BANK_DIR)]
    for rdir in live_run_dirs:
        cdir = Path(rdir) / "clips"
        if cdir.exists():
            cmd.extend(["--source-dir", str(cdir)])
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))


def _aggregate_live_physics_targets(live_run_dirs: list[str]) -> dict[str, float]:
    """Combine high-pose live runs (046+) to compute stable real physics calibration targets."""
    air_g, air_b, pr_g, pr_b, vmax, vflat, vup, fburn = [], [], [], [], [], [], [], []
    for rdir in live_run_dirs[-4:]:
        if not (Path(rdir) / "events.jsonl").exists():
            continue
        an = analyze_live_run(rdir, checkpoint_path=None)
        pm = an["physics_measured"]
        if pm["air_ang_accel_g_b"][0] is not None:
            air_g.append(pm["air_ang_accel_g_b"][0])
        if pm["air_ang_accel_g_b"][1] is not None:
            air_b.append(pm["air_ang_accel_g_b"][1])
        if pm["flat_pitch_rate_c_g_b"][1] is not None:
            pr_g.append(pm["flat_pitch_rate_c_g_b"][1])
        if pm["flat_pitch_rate_c_g_b"][2] is not None:
            pr_b.append(pm["flat_pitch_rate_c_g_b"][2])
        if pm["speed_flat_p50_p90_max"][0] is not None:
            vflat.append(pm["speed_flat_p50_p90_max"][0])
        if pm["speed_flat_p50_p90_max"][2] is not None:
            vmax.append(pm["speed_flat_p50_p90_max"][2])
        if pm["speed_uphill_p50_p90_max"][0] is not None:
            vup.append(pm["speed_uphill_p50_p90_max"][0])
        if pm["fuel_burn_per_second"] is not None:
            fburn.append(pm["fuel_burn_per_second"])
    return {
        "air_gas_ang_accel_deg_s2": round(sum(air_g) / len(air_g), 2) if air_g else 81.5,
        "air_brake_ang_accel_deg_s2": round(sum(air_b) / len(air_b), 2) if air_b else -184.7,
        "flat_pitch_gas_deg_s": round(sum(pr_g) / len(pr_g), 2) if pr_g else 11.2,
        "flat_pitch_brake_deg_s": round(sum(pr_b) / len(pr_b), 2) if pr_b else -24.4,
        "flat_v_p50_mps": round(sum(vflat) / len(vflat), 2) if vflat else 10.0,
        "flat_v_max_mps": round(max(vmax), 2) if vmax else 16.0,
        "uphill_v_p50_mps": round(sum(vup) / len(vup), 2) if vup else 7.5,
        "fuel_burn_per_second": round(sum(fburn) / len(fburn), 5) if fburn else 0.0415,
    }


def _run_live_5_ablation(
    checkpoint_path: Path,
    run_dir: Path,
    cycle_dir: Path,
    *,
    validation_steps: int = 200,
) -> Path:
    cycle_dir.mkdir(parents=True, exist_ok=True)
    log_path = cycle_dir / "live_ablation.log"
    clip_log_path = cycle_dir / "clip_recorder.log"
    pid_file = cycle_dir / "trainer.pid"
    env = dict(os.environ)
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    env["KMP_BLOCKTIME"] = "0"
    env["DAWN_RL_INFERENCE_ENGINE"] = "bnns"

    cmd = [
        "caffeinate", "-i",
        str(PYTHON_BIN), "-m", "dawn_rl.live_cli", "train",
        "--config", str(DEFAULT_ABLATION5_CONFIG),
        "--resume", str(checkpoint_path),
        "--run-dir", str(run_dir),
        "--device", "mps",
        "--torch-threads", "1",
        "--validation-steps", str(validation_steps),
        "--max-updates", "1",
        "--max-transitions", "20000",
        "--max-seconds", "1200",
        "--max-collection-retries", "15",
        "--authorization-file", str(DEFAULT_AUTH_FILE),
        "--menu-command", DEFAULT_MENU_CMD,
        "--dashboard-dir", str(REPO_ROOT / "artifacts" / "network-dashboard"),
    ]
    with log_path.open("w") as lf:
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    pid_file.write_text(f"{proc.pid}\n")

    clip_proc = subprocess.Popen(
        [
            str(PYTHON_BIN), str(REPO_ROOT / "scripts" / "clip_recorder_045.py"),
            str(run_dir), str(pid_file), str(DEFAULT_AUTH_FILE),
        ],
        cwd=str(REPO_ROOT),
        stdout=clip_log_path.open("w"),
        stderr=subprocess.STDOUT,
    )
    rc = proc.wait()
    try:
        clip_proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        clip_proc.terminate()
    if rc != 0:
        raise RuntimeError(f"live 5-race ablation failed with exit code {rc}; see {log_path}")
    return run_dir


def run_cycle(
    cycle_num: int,
    *,
    sim_updates: int = 400,
    sim_steps_per_update: int = 2048,
    skip_live: bool = False,
    auto_push: bool = True,
    seed: int | None = None,
) -> dict[str, Any]:
    state = _load_state()
    cycle_dir = LOOP_ROOT / f"cycle_{cycle_num:03d}"
    cycle_dir.mkdir(parents=True, exist_ok=True)
    prev_live_dir = Path(state["latest_live_run_dir"])
    base_ckpt = Path(state["best_checkpoint"])

    print(f"\n=== CYCLE {cycle_num:03d} | Step 2: Analyze {prev_live_dir.name} & Calibrate Box2D ===", flush=True)
    prev_analysis = analyze_live_run(prev_live_dir)
    (cycle_dir / "prev_live_analysis.json").write_text(json.dumps(prev_analysis, indent=2) + "\n")
    print(
        f"Prev live ({prev_analysis['completed_races']} races): "
        f"med={prev_analysis['distances']['median_m']}m mean={prev_analysis['distances']['mean_m']}m "
        f"max={prev_analysis['distances']['max_m']}m flip={prev_analysis['outcomes']['flip_rate']*100:.1f}% "
        f"stag_eps={prev_analysis['outcomes']['stagnation_episodes']} "
        f"planted_uphill_C/G/B={prev_analysis['hill_behavior']['planted_uphill_low_speed_action_fracs']}",
        flush=True,
    )

    live_targets = _aggregate_live_physics_targets(state["live_run_dirs"])
    cal_physics_path = cycle_dir / "physics_calibrated.json"
    cal_report = calibrate_physics_with_scipy(
        live_targets,
        DEFAULT_PHYSICS_PATH,
        cal_physics_path,
        live_analysis=prev_analysis,
        maxiter=35,
    )
    # Mirror calibrated config to canonical path so future cycles build monotonically
    DEFAULT_PHYSICS_PATH.write_text(cal_physics_path.read_text())
    print(
        f"Scipy Powell calibration: loss {cal_report['before_loss']:.3f} -> {cal_report['after_loss']:.3f} "
        f"(nfev={cal_report['nfev']}) | after_probe={cal_report['after_probe']}",
        flush=True,
    )

    _rebuild_visual_bank(state["live_run_dirs"])

    print(f"\n=== CYCLE {cycle_num:03d} | Step 3: Hybrid Box2D Train ({sim_updates} updates x {sim_steps_per_update} steps) ===", flush=True)
    sim_out_dir = cycle_dir / f"sim_{sim_updates}u"
    raw_phys = json.loads(cal_physics_path.read_text())
    shaping = raw_phys.get("sim_shaping", {})
    anchor_events = ",".join(
        str(Path(d) / "events.jsonl")
        for d in [state["baseline_run_dir"], str(prev_live_dir)]
        if (Path(d) / "events.jsonl").exists()
    )
    cfg = SyntheticTrainConfig(
        checkpoint_path=str(base_ckpt),
        output_dir=str(sim_out_dir),
        physics_config_path=str(cal_physics_path),
        reward_config_path=str(DEFAULT_REWARD_PATH),
        real_frames_dir=str(DEFAULT_VISUAL_BANK_DIR),
        max_real_bank_frames=360,
        real_events_path=anchor_events,
        engine="box2d",
        mode="garage_blue_all_envs",
        updates=sim_updates,
        steps_per_update=sim_steps_per_update,
        max_episode_seconds=75.0,
        difficulty_scale=1.0,
        domain_randomization=True,
        domain_randomization_strength=0.16,
        learning_rate=1.5e-4,
        gamma=0.996,
        entropy_coef=0.0048,
        beta_anchor_kl=0.005,
        beta_tel_l2=2.5e-4,
        max_telemetry_norm=15.0,
        visual_prior_scale=1.0,
        visual_bank_sample_blend=0.5,
        visual_feature_noise_std=0.06,
        monotone_odometer=bool(shaping.get("monotone_odometer", True)),
        grounded_low_speed_brake_cost_per_second=float(shaping.get("grounded_low_speed_brake_cost_per_second", 0.35)),
        planted_uphill_coast_cost_per_second=float(shaping.get("planted_uphill_coast_cost_per_second", 0.95)),
        nosedive_non_gas_cost_per_second=float(shaping.get("nosedive_non_gas_cost_per_second", 0.95)),
        backflip_non_brake_cost_per_second=float(shaping.get("backflip_non_brake_cost_per_second", 1.15)),
        low_progress_stall_cost_per_second=float(shaping.get("low_progress_stall_cost_per_second", 0.55)),
        detach_value_from_telemetry=True,
        freeze_policy_head=True,
        policy_head_lr_scale=0.15,
        seed=seed if seed is not None else 100 + cycle_num,
    )
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    trainer = FrozenVisualSyntheticTrainer(cfg)
    print(
        f"Base ckpt: {base_ckpt.name} | frozen={trainer.param_counts['frozen_parameters']:,} "
        f"trainable={trainer.param_counts['trainable_parameters']:,} "
        f"init_prior={trainer.initial_action_prior} shaping={shaping}",
        flush=True,
    )

    def _log(row: dict[str, Any]) -> None:
        if row["update_index"] == 1 or row["update_index"] % 40 == 0 or row["update_index"] == sim_updates:
            print(
                f"  [upd {row['update_index']:03d} v{row['policy_version']}] "
                f"med={row['median_distance_m']:6.1f}m max={row['max_distance_m']:6.1f}m "
                f"flip={row['flip_rate']*100:4.0f}% wl={row['wheel_lift_nonzero_frac']*100:4.1f}% "
                f"lsb={row['low_speed_brake_frac']*100:4.1f}% stag={row['stagnation_frac']*100:4.1f}% "
                f"akl={row['anchor_kl_vs_base']:.4f} ({row['steps_per_sec']:.0f} step/s)",
                flush=True,
            )

    sim_report = trainer.train(on_update=_log)
    sim_ckpt = Path(sim_report["final_checkpoint"])

    print(f"\n=== CYCLE {cycle_num:03d} | Step 3b: Executable 18-Gate Pre-Deployment Verification ===", flush=True)
    gate_events = [Path(p) for p in anchor_events.split(",") if p]
    gate_report = verify_sim_checkpoint_gates(
        sim_ckpt,
        base_ckpt,
        cal_physics_path,
        DEFAULT_REWARD_PATH,
        DEFAULT_VISUAL_BANK_DIR,
        gate_events,
        max_real_kl=0.45,
        min_entropy=0.45,
    )
    (cycle_dir / "gate_report.json").write_text(json.dumps(gate_report, indent=2) + "\n")
    for gname, gval in gate_report["gates"].items():
        print(f"  GATE {gname:30s}: {'PASS' if gval['passed'] else 'FAIL'} | {gval}", flush=True)

    result: dict[str, Any] = {
        "cycle": cycle_num,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_checkpoint": str(base_ckpt),
        "sim_checkpoint": str(sim_ckpt),
        "sim_updates": sim_updates,
        "sim_steps_per_update": sim_steps_per_update,
        "calibration": cal_report,
        "gates": gate_report,
        "live_run_dir": None,
        "live_analysis": None,
        "comparison": None,
        "ratchet_accepted": False,
    }

    if not gate_report["all_passed"]:
        print(f"CYCLE {cycle_num:03d} BLOCKED AT PRE-DEPLOYMENT GATES — skipping Android deploy!", flush=True)
        (cycle_dir / "cycle_report.json").write_text(json.dumps(result, indent=2) + "\n")
        state["cycles"].append(result)
        _save_state(state)
        return result

    if skip_live:
        (cycle_dir / "cycle_report.json").write_text(json.dumps(result, indent=2) + "\n")
        state["cycles"].append(result)
        _save_state(state)
        return result

    print(f"\n=== CYCLE {cycle_num:03d} | Step 4: Run 5 Live Android Races ===", flush=True)
    live_dir = REPO_ROOT / "artifacts" / f"hcr-20hz-loop-c{cycle_num:03d}-live5"
    if live_dir.exists():
        suffix = time.strftime("%H%M%S", time.gmtime())
        live_dir = REPO_ROOT / "artifacts" / f"hcr-20hz-loop-c{cycle_num:03d}-live5-{suffix}"
    _run_live_5_ablation(sim_ckpt, live_dir, cycle_dir)

    print(f"\n=== CYCLE {cycle_num:03d} | Step 5: Full End-to-End Comparison & Ratchet ===", flush=True)
    curr_analysis = analyze_live_run(live_dir)
    baseline_analysis = analyze_live_run(state["baseline_run_dir"])
    comparison = compare_live_runs(prev_analysis, curr_analysis, baseline=baseline_analysis)
    (cycle_dir / "curr_live_analysis.json").write_text(json.dumps(curr_analysis, indent=2) + "\n")
    (cycle_dir / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")

    # Monotonic ratchet: compare curr against current best_live_run_dir
    best_analysis = analyze_live_run(state["best_live_run_dir"])
    best_cmp = compare_live_runs(best_analysis, curr_analysis)
    accepted = bool(best_cmp["improved_over_prev"])
    if accepted and curr_analysis.get("durable_checkpoint"):
        state["best_checkpoint"] = curr_analysis["durable_checkpoint"]
        state["best_live_run_dir"] = str(live_dir)
    prev_pb = float(state.get("best_max_distance_m", 443.0))
    curr_max = float(curr_analysis["distances"]["max_m"])
    state["best_max_distance_m"] = max(prev_pb, curr_max)
    state["target_distance_m"] = 10000.0
    state["goal_reached"] = bool(state["best_max_distance_m"] >= 10000.0)
    state["latest_live_run_dir"] = str(live_dir)
    if str(live_dir) not in state["live_run_dirs"]:
        state["live_run_dirs"].append(str(live_dir))

    result["live_run_dir"] = str(live_dir)
    result["live_analysis"] = curr_analysis
    result["comparison"] = comparison
    result["best_comparison"] = best_cmp
    result["ratchet_accepted"] = accepted
    state["cycles"].append(result)
    _save_state(state)
    if auto_push and gate_report["all_passed"] and curr_analysis.get("completed_races", 0) >= 4:
        result["git_delivery"] = _commit_and_push_cycle(cycle_num, result, state)
    (cycle_dir / "cycle_report.json").write_text(json.dumps(result, indent=2) + "\n")
    _save_state(state)

    print(
        f"CYCLE {cycle_num:03d} DONE | live5: med={curr_analysis['distances']['median_m']}m "
        f"mean={curr_analysis['distances']['mean_m']}m max={curr_analysis['distances']['max_m']}m "
        f"flip={curr_analysis['outcomes']['flip_rate']*100:.1f}% "
        f"stag_eps={curr_analysis['outcomes']['stagnation_episodes']} "
        f"planted_uphill_C/G/B={curr_analysis['hill_behavior']['planted_uphill_low_speed_action_fracs']} "
        f"| ratchet_accepted={accepted}",
        flush=True,
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Self-improving Real-to-Sim-to-Real loop driver.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze")
    p_an.add_argument("--run-dir", required=True)
    p_an.add_argument("--checkpoint", default=None)

    p_cy = sub.add_parser("run-cycle")
    p_cy.add_argument("--cycle", type=int, default=None)
    p_cy.add_argument("--sim-updates", type=int, default=400)
    p_cy.add_argument("--sim-steps-per-update", type=int, default=2048)
    p_cy.add_argument("--skip-live", action="store_true")
    p_cy.add_argument("--seed", type=int, default=None)

    p_l5 = sub.add_parser("finish-live-5")
    p_l5.add_argument("--cycle", type=int, required=True)
    p_l5.add_argument("--sim-checkpoint", required=True)

    p_cont = sub.add_parser("run-continuous")
    p_cont.add_argument("--target-distance-m", type=float, default=10000.0)
    p_cont.add_argument("--sim-updates", type=int, default=400)
    p_cont.add_argument("--sim-steps-per-update", type=int, default=2048)
    p_cont.add_argument("--max-consecutive-gate-fails", type=int, default=3)
    p_cont.add_argument("--no-auto-push", action="store_true")
    p_cont.add_argument("--max-cycles", type=int, default=0, help="0 means unlimited until target reached.")

    args = parser.parse_args()
    if args.cmd == "run-continuous":
        LOOP_ROOT.mkdir(parents=True, exist_ok=True)
        runner_pid_path = LOOP_ROOT / "runner.pid"
        runner_pid_path.write_text(f"{os.getpid()}\n")
        stop_requested = {"flag": False}

        def _handle_stop(_signum: int, _frame: Any) -> None:
            stop_requested["flag"] = True
            print("Received stop signal; will exit cleanly after active cycle.", flush=True)

        signal.signal(signal.SIGTERM, _handle_stop)
        signal.signal(signal.SIGINT, _handle_stop)

        consecutive_gate_fails = 0
        cycles_run = 0
        try:
            while not stop_requested["flag"]:
                state = _load_state()
                best_d = float(state.get("best_max_distance_m", 0.0))
                if best_d >= float(args.target_distance_m):
                    print(
                        f"TARGET REACHED: best_max_distance_m={best_d:.1f}m >= {args.target_distance_m:.1f}m",
                        flush=True,
                    )
                    return 0
                if args.max_cycles > 0 and cycles_run >= args.max_cycles:
                    print(f"Reached max_cycles={args.max_cycles}; exiting cleanly.", flush=True)
                    return 0
                next_cycle = len(state["cycles"]) + 1
                print(
                    f"\n>>> CONTINUOUS LOOP: Starting Cycle {next_cycle:03d} "
                    f"(best_max={best_d:.1f}m / target={args.target_distance_m:.0f}m) <<<",
                    flush=True,
                )
                res = run_cycle(
                    next_cycle,
                    sim_updates=args.sim_updates,
                    sim_steps_per_update=args.sim_steps_per_update,
                    auto_push=not args.no_auto_push,
                )
                cycles_run += 1
                gates_ok = bool((res.get("gates") or {}).get("all_passed"))
                if gates_ok:
                    consecutive_gate_fails = 0
                else:
                    consecutive_gate_fails += 1
                    print(
                        f"Gate failure streak: {consecutive_gate_fails}/{args.max_consecutive_gate_fails}",
                        flush=True,
                    )
                    if consecutive_gate_fails >= args.max_consecutive_gate_fails:
                        print("Circuit breaker triggered after repeated gate failures; stopping loop.", flush=True)
                        return 2
        finally:
            if runner_pid_path.exists() and runner_pid_path.read_text().strip() == str(os.getpid()):
                runner_pid_path.unlink(missing_ok=True)
        return 0
    if args.cmd == "analyze":
        rep = analyze_live_run(args.run_dir, checkpoint_path=args.checkpoint)
        print(json.dumps(rep, indent=2))
        return 0
    if args.cmd == "finish-live-5":
        state = _load_state()
        cycle_num = args.cycle
        cycle_dir = LOOP_ROOT / f"cycle_{cycle_num:03d}"
        sim_ckpt = Path(args.sim_checkpoint)
        prev_live_dir = Path(state["latest_live_run_dir"])
        prev_analysis = analyze_live_run(prev_live_dir)
        live_dir = REPO_ROOT / "artifacts" / f"hcr-20hz-loop-c{cycle_num:03d}-live5"
        if live_dir.exists():
            live_dir = REPO_ROOT / "artifacts" / f"hcr-20hz-loop-c{cycle_num:03d}-live5-{time.strftime('%H%M%S', time.gmtime())}"
        print(f"=== CYCLE {cycle_num:03d} | Step 4: Run 5 Live Android Races ({live_dir.name}) ===", flush=True)
        _run_live_5_ablation(sim_ckpt, live_dir, cycle_dir)
        curr_analysis = analyze_live_run(live_dir)
        baseline_analysis = analyze_live_run(state["baseline_run_dir"])
        comparison = compare_live_runs(prev_analysis, curr_analysis, baseline=baseline_analysis)
        best_analysis = analyze_live_run(state["best_live_run_dir"])
        best_cmp = compare_live_runs(best_analysis, curr_analysis)
        accepted = bool(best_cmp["improved_over_prev"])
        if accepted and curr_analysis.get("durable_checkpoint"):
            state["best_checkpoint"] = curr_analysis["durable_checkpoint"]
            state["best_live_run_dir"] = str(live_dir)
        state["latest_live_run_dir"] = str(live_dir)
        if str(live_dir) not in state["live_run_dirs"]:
            state["live_run_dirs"].append(str(live_dir))
        gate_path = cycle_dir / "gate_report.json"
        gate_report = json.loads(gate_path.read_text()) if gate_path.exists() else None
        cal_path = cycle_dir / "physics_calibrated.json"
        cal_report = json.loads(cal_path.read_text()).get("scipy_calibration") if cal_path.exists() else None
        result = {
            "cycle": cycle_num,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "base_checkpoint": state["baseline_checkpoint"],
            "sim_checkpoint": str(sim_ckpt),
            "sim_updates": 400,
            "sim_steps_per_update": 2048,
            "calibration": cal_report,
            "gates": gate_report,
            "live_run_dir": str(live_dir),
            "live_analysis": curr_analysis,
            "comparison": comparison,
            "best_comparison": best_cmp,
            "ratchet_accepted": accepted,
        }
        (cycle_dir / "curr_live_analysis.json").write_text(json.dumps(curr_analysis, indent=2) + "\n")
        (cycle_dir / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
        (cycle_dir / "cycle_report.json").write_text(json.dumps(result, indent=2) + "\n")
        state["cycles"].append(result)
        _save_state(state)
        print(
            f"CYCLE {cycle_num:03d} DONE | live5: med={curr_analysis['distances']['median_m']}m "
            f"mean={curr_analysis['distances']['mean_m']}m max={curr_analysis['distances']['max_m']}m "
            f"flip={curr_analysis['outcomes']['flip_rate']*100:.1f}% "
            f"stag_eps={curr_analysis['outcomes']['stagnation_episodes']} "
            f"planted_uphill_C/G/B={curr_analysis['hill_behavior']['planted_uphill_low_speed_action_fracs']} "
            f"| ratchet_accepted={accepted}",
            flush=True,
        )
        return 0
    if args.cmd == "run-cycle":
        state = _load_state()
        cnum = args.cycle if args.cycle is not None else len(state["cycles"]) + 1
        run_cycle(
            cnum,
            sim_updates=args.sim_updates,
            sim_steps_per_update=args.sim_steps_per_update,
            skip_live=args.skip_live,
            seed=args.seed,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
