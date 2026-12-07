"""Closed-loop Real-to-Sim-to-Real analysis, scipy calibration, and safety gates.

Implements the self-improving cycle:
  1. Analyze a 5-race live Android run end-to-end (race metrics, real physics,
     hill/stagnation failure modes, and per-slot telemetry_encoder attribution).
  2. Calibrate Box2D physics and anti-stagnation shaping with scipy.optimize
     against real live telemetry measurements.
  3. Gate every 400-update synthetic checkpoint with executable behavioral and
     integrity checks before touching Android.
  4. Compare consecutive 5-race live ablations with a monotonic best-checkpoint
     ratchet.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
from typing import Any

import numpy as np
from scipy.optimize import minimize
import torch

from ..hud_policy import VISUAL_BACKBONE_MODULES
from ..ppo import PPOTrainer
from ..telemetry import (
    DrivingTelemetryTracker,
    TELEMETRY_V9_DIM,
    TELEMETRY_V9_FEATURE_NAMES,
)
from .box2d_physics import Box2DHcrVehicleSim
from .env import SyntheticHcrEnv
from .physics import HcrPhysicsConfig, load_physics_config
from .terrain import TerrainSegment, generate_terrain
from .trainer import (
    _modules_sha256,
    build_real_visual_feature_bank,
    load_real_telemetry_anchor_buffer,
)


def _pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return float(s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (idx - lo))


def _r(v: float | None, n: int = 3) -> float | None:
    return None if v is None else round(float(v), n)


def _flat_terrain() -> TerrainSegment:
    return TerrainSegment(
        mode="flat",
        seed=0,
        dx=0.5,
        x_min=-20.0,
        heights=[0.0 for _ in range(640)],
        fuel_cans=[{"x": 90.0, "y": 0.8}, {"x": 180.0, "y": 0.8}, {"x": 270.0, "y": 0.8}],
    )


def _step_ctrl(sim: Box2DHcrVehicleSim, action: int):
    substeps = max(1, int(round(sim.config.physics_hz / sim.config.control_hz)))
    dt = 1.0 / sim.config.physics_hz
    for _ in range(substeps):
        sim.step_physics(action, dt)
        if sim.state.terminated:
            break
    return sim.state


def analyze_live_run(
    run_dir: str | Path,
    *,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """End-to-end breakdown of a live Android HCR1 run (races, physics, failures, attribution)."""
    rdir = Path(run_dir)
    events_path = rdir / "events.jsonl"
    status_path = rdir / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}

    eps: list[dict[str, Any]] = []
    trans: list[dict[str, Any]] = []
    upds: list[dict[str, Any]] = []
    if events_path.exists():
        with events_path.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                et = ev.get("event")
                if et == "episode_collected":
                    eps.append(ev)
                elif et == "transition":
                    trans.append(ev)
                elif et == "update_completed":
                    upds.append(ev)

    ep_map: dict[tuple[Any, Any], list[dict[str, Any]]] = {}
    for t in trans:
        ep_map.setdefault((t.get("rollout_index"), t.get("batch_episode_index")), []).append(t)

    # 1. Per-race metrics
    dists: list[float] = []
    max_angles: list[float] = []
    flips = 0
    fuel_outs = 0
    stagnation_episodes = 0
    stagnation_seconds_total = 0.0
    race_rows: list[dict[str, Any]] = []

    # 2. Physics & behavior accumulators
    sp_flat: list[float] = []
    sp_up: list[float] = []
    sp_dn: list[float] = []
    flat_pr: dict[int, list[float]] = {0: [], 1: [], 2: []}
    air_alpha: dict[int, list[float]] = {0: [], 1: [], 2: []}
    fuel_rates: list[float] = []

    uphill_ls_acts = [0, 0, 0]
    planted_uphill_ls_acts = [0, 0, 0]
    wheel_lift_acts = [0, 0, 0]
    flat_grounded_acts = [0, 0, 0]

    # Reconstruct 27-dim telemetry vectors + segment masks for attribution
    tracker = DrivingTelemetryTracker(dim=TELEMETRY_V9_DIM)
    all_tels: list[np.ndarray] = []
    fast_indices: list[int] = []
    planted_uphill_ls_indices: list[int] = []
    stagnation_indices: list[int] = []
    wheel_lift_indices: list[int] = []

    for ep in eps:
        key = (ep.get("rollout_index"), ep.get("batch_episode_index"))
        ts = ep_map.get(key, [])
        ep_dists = [float(x["distance_m"]) for x in ts if x.get("distance_m") is not None]
        max_d = max(ep_dists) if ep_dists else 0.0
        dists.append(max_d)
        angs = [abs(float(x["body_angle_deg"])) for x in ts if x.get("body_angle_deg") is not None]
        max_ang = max(angs) if angs else 0.0
        tail_angs = [abs(float(x["body_angle_deg"])) for x in ts[-140:] if x.get("body_angle_deg") is not None]
        max_tail_ang = max(tail_angs) if tail_angs else max_ang
        max_angles.append(max_ang)
        fuels = [float(x["fuel_fraction"]) for x in ts if x.get("fuel_fraction") is not None]
        last_f = fuels[-1] if fuels else 1.0
        # A car that backflips at 15% fuel and lies inverted for 4s drains fuel to 0.00;
        # classify >=115 deg in the final 7s as a flip, never fuel_out.
        if ep.get("episode_complete") is False:
            cause = "truncated"
        elif max_tail_ang >= 115.0:
            cause = "flip"
        elif last_f <= 0.04:
            cause = "fuel_out"
        else:
            cause = "flip"
        if cause == "fuel_out":
            fuel_outs += 1
        elif cause == "flip":
            flips += 1

        # Track stagnation (>4s with zero distance increase while |angle| < 60 deg)
        max_seen_d = -1.0
        no_prog_s = 0.0
        ep_stag_s = 0.0
        prev_t_ts: float | None = None
        seg_start_t: float | None = None
        seg_start_f: float | None = None
        prev_f: float | None = None
        rates: list[tuple[float, float, int, dict[str, Any], dict[str, Any]] | None] = []

        for i, t in enumerate(ts):
            if i == 0:
                tracker.reset({
                    "distance_m": t.get("distance_m", 0.0),
                    "outcome_observation_captured_at": t.get("outcome_observation_captured_at", 0.0),
                    "reward_deferred": False,
                })
            act = t.get("action")
            tel_idx = len(all_tels)
            if act in (0, 1, 2):
                all_tels.append(tracker.update(int(act), t))
            else:
                all_tels.append(tracker.vector())

            tt = t.get("decision_observation_captured_at")
            dd = t.get("distance_m")
            ff = t.get("fuel_fraction")
            ang = t.get("body_angle_deg")
            sl = t.get("terrain_slope_under_deg")
            fc = t.get("front_clearance_radii")
            pvt = t.get("pitch_vs_terrain_deg")

            # Stagnation timer
            if tt is not None and prev_t_ts is not None:
                dt_s = float(tt) - prev_t_ts
                if 0.0 < dt_s <= 0.5:
                    if dd is not None and float(dd) > max_seen_d + 0.1:
                        max_seen_d = float(dd)
                        no_prog_s = 0.0
                    else:
                        no_prog_s += dt_s
                        if no_prog_s >= 4.0 and (ang is None or abs(float(ang)) < 60.0):
                            ep_stag_s += dt_s
                            stagnation_indices.append(tel_idx)
            elif dd is not None:
                max_seen_d = float(dd)
            if tt is not None:
                prev_t_ts = float(tt)

            # Fuel burn rate
            if tt is not None and ff is not None:
                tf, ffv = float(tt), float(ff)
                if prev_f is not None and ffv > prev_f + 0.05:
                    seg_start_t, seg_start_f = tf, ffv
                elif seg_start_t is None:
                    seg_start_t, seg_start_f = tf, ffv
                elif tf - seg_start_t >= 5.0 and ffv > 0.05 and seg_start_f > ffv + 0.05:
                    rate = (seg_start_f - ffv) / (tf - seg_start_t)
                    if 0.01 <= rate <= 0.08:
                        fuel_rates.append(rate)
                    seg_start_t, seg_start_f = tf, ffv
                prev_f = ffv

            # 0.5s windowed speed + behavior buckets
            v_win: float | None = None
            if i >= 10:
                a = ts[i - 10]
                ta, tb = a.get("decision_observation_captured_at"), tt
                da, db = a.get("distance_m"), dd
                if None not in (ta, tb, da, db):
                    dt10 = float(tb) - float(ta)
                    if 0.35 <= dt10 <= 0.75:
                        v_cand = (float(db) - float(da)) / dt10
                        if -10.0 <= v_cand <= 35.0:
                            v_win = v_cand
                            if sl is not None:
                                slf = float(sl)
                                if abs(slf) <= 6.0:
                                    sp_flat.append(v_cand)
                                elif slf > 6.0:
                                    sp_up.append(v_cand)
                                else:
                                    sp_dn.append(v_cand)

            if act in (0, 1, 2):
                ai = int(act)
                if fc is not None and float(fc) > 1.15:
                    wheel_lift_acts[ai] += 1
                    wheel_lift_indices.append(tel_idx)
                if (
                    sl is not None and abs(float(sl)) <= 6.0
                    and not t.get("airborne")
                    and (fc is None or float(fc) < 0.8)
                ):
                    flat_grounded_acts[ai] += 1
                    if v_win is not None and v_win >= 6.0:
                        fast_indices.append(tel_idx)
                if sl is not None and float(sl) > 8.0 and v_win is not None and v_win < 3.0:
                    uphill_ls_acts[ai] += 1
                    if (
                        not t.get("airborne")
                        and (fc is None or float(fc) < 0.85)
                        and (pvt is None or float(pvt) < 15.0)
                        and (ang is None or abs(float(ang)) < 45.0)
                    ):
                        planted_uphill_ls_acts[ai] += 1
                        planted_uphill_ls_indices.append(tel_idx)

            # Pitch rate & airborne angular acceleration
            if i >= 1:
                p = ts[i - 1]
                tp, ap = p.get("decision_observation_captured_at"), p.get("body_angle_deg")
                if (
                    None not in (tp, tt, ap, ang)
                    and p.get("topple_pose_accepted")
                    and t.get("topple_pose_accepted")
                ):
                    dt1 = float(tt) - float(tp)
                    if 0.025 <= dt1 <= 0.12:
                        da = float(ang) - float(ap)
                        if da > 180.0:
                            da -= 360.0
                        elif da < -180.0:
                            da += 360.0
                        w = da / dt1
                        if abs(w) <= 400.0 and p.get("action") in (0, 1, 2):
                            pa_int = int(p["action"])
                            rates.append((w, dt1, pa_int, p, t))
                            psl = p.get("terrain_slope_under_deg")
                            if (
                                not p.get("airborne") and not t.get("airborne")
                                and p.get("ground_valid") and t.get("ground_valid")
                                and psl is not None and abs(float(psl)) <= 6.0
                            ):
                                flat_pr[pa_int].append(w)
                        else:
                            rates.append(None)
                    else:
                        rates.append(None)
                else:
                    rates.append(None)

        for j in range(1, len(rates)):
            if rates[j] is None or rates[j - 1] is None:
                continue
            w1, dt1, a1, p1, c1 = rates[j]  # type: ignore[misc]
            w0, _dt0, a0, p0, c0 = rates[j - 1]  # type: ignore[misc]
            if a1 != a0:
                continue
            alpha = (w1 - w0) / dt1
            if abs(alpha) <= 3000.0 and p0.get("airborne") and c0.get("airborne") and p1.get("airborne") and c1.get("airborne"):
                air_alpha[a1].append(alpha)

        if ep_stag_s >= 4.0:
            stagnation_episodes += 1
        stagnation_seconds_total += ep_stag_s
        race_rows.append({
            "episode": f"r{key[0]}e{key[1]}",
            "max_distance_m": round(max_d, 1),
            "steps": int(ep.get("collected_steps", len(ts))),
            "cause": cause,
            "max_abs_angle_deg": round(max_ang, 1),
            "stagnation_s": round(ep_stag_s, 1),
            "action_fracs": [
                round(float(ep.get("action_coast_fraction", 0.0)), 3),
                round(float(ep.get("action_accelerate_fraction", 0.0)), 3),
                round(float(ep.get("action_brake_reverse_fraction", 0.0)), 3),
            ],
        })

    n_races = len(eps)
    n_trans = max(1, len(trans))
    pose_acc = sum(1 for t in trans if t.get("topple_pose_accepted")) / n_trans
    ground_val = sum(1 for t in trans if t.get("ground_valid")) / n_trans
    wl_vals = [float(t["wheel_lift_throttle_penalty"]) for t in trans if t.get("wheel_lift_throttle_penalty") is not None]
    wl_nz = sum(1 for x in wl_vals if x > 0.0) / max(1, len(wl_vals))
    tot_touch = sum(int(e.get("air_touchdown_events", 0)) for e in eps)
    tot_bad = sum(int(e.get("air_touchdown_penalties", 0)) for e in eps)
    tot_steps = max(1, sum(int(e.get("collected_steps", 0)) for e in eps))
    tot_c = sum(int(e.get("action_coast_count", 0)) for e in eps)
    tot_a = sum(int(e.get("action_accelerate_count", 0)) for e in eps)
    tot_b = sum(int(e.get("action_brake_reverse_count", 0)) for e in eps)

    def _fracs(counts: list[int]) -> list[float]:
        s = max(1, sum(counts))
        return [round(c / s, 4) for c in counts]

    # 3. Optional per-slot telemetry_encoder attribution
    attribution: dict[str, Any] = {}
    ckpt_target = checkpoint_path
    if ckpt_target is None and status.get("durable_checkpoint", {}).get("path"):
        ckpt_target = status["durable_checkpoint"]["path"]
    if ckpt_target is not None and Path(ckpt_target).exists() and all_tels and fast_indices:
        tel_arr = np.stack(all_tels, axis=0).astype(np.float32)
        tr = PPOTrainer.load_checkpoint(ckpt_target, device="cpu")
        model = tr.model
        model.eval()
        if model.telemetry_encoder is not None and model.config.telemetry_dim == TELEMETRY_V9_DIM:
            w_ph = model.policy_head.weight.detach()  # [3, 128]
            t_fast = torch.from_numpy(tel_arr[fast_indices])
            fast_mean = t_fast.mean(dim=0)

            def _attrib(indices: list[int], label: str) -> dict[str, Any]:
                if len(indices) < 5:
                    return {"count": len(indices), "top_brake_drivers": []}
                x = torch.from_numpy(tel_arr[indices])
                with torch.inference_mode():
                    base_l = model.telemetry_encoder(x) @ w_ph.T
                    base_bg = float((base_l[:, 2] - base_l[:, 1]).mean().item())
                    base_cg = float((base_l[:, 0] - base_l[:, 1]).mean().item())
                    drivers = []
                    for j in range(TELEMETRY_V9_DIM):
                        xm = x.clone()
                        xm[:, j] = fast_mean[j]
                        ml = model.telemetry_encoder(xm) @ w_ph.T
                        dbg = base_bg - float((ml[:, 2] - ml[:, 1]).mean().item())
                        dcg = base_cg - float((ml[:, 0] - ml[:, 1]).mean().item())
                        drivers.append({
                            "slot": j,
                            "name": TELEMETRY_V9_FEATURE_NAMES[j],
                            "fast_mean": round(float(fast_mean[j].item()), 4),
                            "segment_mean": round(float(x[:, j].mean().item()), 4),
                            "push_brake_minus_gas": round(dbg, 4),
                            "push_coast_minus_gas": round(dcg, 4),
                        })
                    drivers.sort(key=lambda r: abs(r["push_brake_minus_gas"]), reverse=True)
                return {
                    "count": len(indices),
                    "mean_brake_minus_gas": round(base_bg, 4),
                    "mean_coast_minus_gas": round(base_cg, 4),
                    "top_brake_drivers": drivers[:6],
                }

            attribution = {
                "checkpoint": str(ckpt_target),
                "planted_uphill_low_speed": _attrib(planted_uphill_ls_indices, "planted_uphill_low_speed"),
                "stagnation": _attrib(stagnation_indices, "stagnation"),
                "wheel_lift": _attrib(wheel_lift_indices, "wheel_lift"),
            }

    med_fuel = statistics.median(fuel_rates) if fuel_rates else None
    return {
        "run_dir": str(rdir),
        "status": status.get("status"),
        "policy_version": status.get("learner_counters", {}).get("policy_version"),
        "updates_completed": len(upds),
        "completed_races": n_races,
        "transitions_collected": len(trans),
        "durable_checkpoint": status.get("durable_checkpoint", {}).get("path"),
        "distances": {
            "median_m": _r(statistics.median(dists), 1) if dists else 0.0,
            "mean_m": _r(statistics.mean(dists), 1) if dists else 0.0,
            "max_m": _r(max(dists), 1) if dists else 0.0,
            "ge_250m": sum(d >= 250.0 for d in dists),
            "ge_400m": sum(d >= 400.0 for d in dists),
            "ge_500m": sum(d >= 500.0 for d in dists),
        },
        "outcomes": {
            "flip_count": flips,
            "fuel_out_count": fuel_outs,
            "flip_rate": round(flips / max(1, n_races), 4),
            "fuel_out_rate": round(fuel_outs / max(1, n_races), 4),
            "ge_80deg_rate": round(sum(a >= 80.0 for a in max_angles) / max(1, n_races), 4),
            "ge_101deg_rate": round(sum(a >= 101.0 for a in max_angles) / max(1, n_races), 4),
            "stagnation_episodes": stagnation_episodes,
            "stagnation_seconds_total": round(stagnation_seconds_total, 1),
        },
        "quality": {
            "pose_accepted_rate": round(pose_acc, 4),
            "ground_valid_rate": round(ground_val, 4),
            "wheel_lift_penalty_mean": round(statistics.mean(wl_vals), 6) if wl_vals else 0.0,
            "wheel_lift_nonzero_rate": round(wl_nz, 4),
            "bad_landing_ratio": round(tot_bad / max(1, tot_touch), 4),
            "touchdowns": tot_touch,
            "touchdown_penalties": tot_bad,
            "action_fracs": [round(tot_c / tot_steps, 4), round(tot_a / tot_steps, 4), round(tot_b / tot_steps, 4)],
        },
        "hill_behavior": {
            "flat_grounded_count": sum(flat_grounded_acts),
            "flat_grounded_action_fracs": _fracs(flat_grounded_acts),
            "uphill_low_speed_count": sum(uphill_ls_acts),
            "uphill_low_speed_action_fracs": _fracs(uphill_ls_acts),
            "planted_uphill_low_speed_count": sum(planted_uphill_ls_acts),
            "planted_uphill_low_speed_action_fracs": _fracs(planted_uphill_ls_acts),
            "wheel_lift_count": sum(wheel_lift_acts),
            "wheel_lift_action_fracs": _fracs(wheel_lift_acts),
        },
        "physics_measured": {
            "speed_flat_p50_p90_max": [_r(_pct(sp_flat, 0.5), 2), _r(_pct(sp_flat, 0.9), 2), _r(max(sp_flat) if sp_flat else None, 2)],
            "speed_uphill_p50_p90_max": [_r(_pct(sp_up, 0.5), 2), _r(_pct(sp_up, 0.9), 2), _r(max(sp_up) if sp_up else None, 2)],
            "speed_downhill_p50_p90_max": [_r(_pct(sp_dn, 0.5), 2), _r(_pct(sp_dn, 0.9), 2), _r(max(sp_dn) if sp_dn else None, 2)],
            "flat_pitch_rate_c_g_b": [
                _r(statistics.mean(flat_pr[0]), 2) if flat_pr[0] else None,
                _r(statistics.mean(flat_pr[1]), 2) if flat_pr[1] else None,
                _r(statistics.mean(flat_pr[2]), 2) if flat_pr[2] else None,
            ],
            "air_ang_accel_g_b": [
                _r(statistics.mean(air_alpha[1]), 1) if len(air_alpha[1]) >= 10 else None,
                _r(statistics.mean(air_alpha[2]), 1) if len(air_alpha[2]) >= 10 else None,
            ],
            "fuel_burn_per_second": _r(med_fuel, 5),
            "fuel_tank_seconds": _r(1.0 / med_fuel, 2) if med_fuel else None,
        },
        "races": race_rows,
        "attribution": attribution,
    }


def probe_box2d_physics(cfg: HcrPhysicsConfig) -> dict[str, Any]:
    """Run deterministic Box2D physics benchmarks (~0.3s CPU) for scipy calibration."""
    # 1. Flat full-GAS launch (wheel-lift time, flip time)
    sim = Box2DHcrVehicleSim(_flat_terrain(), cfg)
    sim.reset()
    lift_s: float | None = None
    flip_s: float | None = None
    max_ang = 0.0
    for k in range(1, int(4.0 * cfg.control_hz) + 1):
        s = _step_ctrl(sim, 1)
        t = k / cfg.control_hz
        max_ang = max(max_ang, math.degrees(s.theta))
        if lift_s is None and s.front_clearance_radii > 1.15:
            lift_s = t
        if s.terminated:
            flip_s = t
            break

    # 2. Flat COAST recovery at 70 deg and 101 deg
    rec_ok = {}
    for deg in (70, 101):
        sim_r = Box2DHcrVehicleSim(_flat_terrain(), cfg)
        sim_r.reset()
        sim_r.chassis.angle = math.radians(deg)
        for _ in range(int(2.5 * cfg.control_hz)):
            s = _step_ctrl(sim_r, 0)
            if s.terminated:
                break
        rec_ok[deg] = not sim_r.state.terminated

    # 3. Airborne angular acceleration under GAS and BRAKE
    air_a: dict[int, float] = {}
    for act in (1, 2):
        sim_a = Box2DHcrVehicleSim(_flat_terrain(), cfg)
        sim_a.reset()
        sim_a.chassis.position = (0.0, 20.0)
        sim_a.chassis.linearVelocity = (8.0, 0.0)
        sim_a.chassis.angularVelocity = 0.0
        sim_a.rear_wheel.position = (cfg.rear_wheel_x_m, 20.0 + cfg.wheel_mount_y_m)
        sim_a.front_wheel.position = (cfg.front_wheel_x_m, 20.0 + cfg.wheel_mount_y_m)
        ws = [math.degrees(_step_ctrl(sim_a, act).omega) for _ in range(8)]
        air_a[act] = statistics.mean([(ws[i] - ws[i - 1]) * cfg.control_hz for i in range(1, len(ws))])

    # 4. 4-seed countryside + hard hills speed and flat pitch rates
    v_flat: list[float] = []
    v_up: list[float] = []
    pr: dict[int, list[float]] = {0: [], 1: [], 2: []}
    for seed in range(4):
        terr = generate_terrain("countryside_full" if seed < 2 else "hard_hills_500m", seed=500 + seed, difficulty_scale=1.0)
        sc = Box2DHcrVehicleSim(terr, cfg)
        sc.reset()
        for step_i in range(400):
            st = sc.state
            ang = math.degrees(st.theta)
            if ang > 40.0 or (st.front_clearance_radii > 1.7 and ang > 20.0):
                act = 2
            elif ang > 20.0 or st.front_clearance_radii > 1.2:
                act = 0
            elif ang < -30.0:
                act = 1
            else:
                m = step_i % 20
                act = 1 if m in (0, 1, 2, 4, 5, 6, 8, 9, 11, 12, 14, 15, 17) else (0 if m in (3, 7, 13, 18) else 2)
            pa = ang
            g0 = st.rear_grounded or st.front_grounded
            s2 = _step_ctrl(sc, act)
            if s2.terminated:
                break
            slope = math.degrees(terr.slope_rad(s2.x))
            if abs(slope) <= 6.0:
                v_flat.append(s2.vx)
                if g0 and (s2.rear_grounded or s2.front_grounded):
                    pr[act].append((math.degrees(s2.theta) - pa) * cfg.control_hz)
            elif slope > 6.0:
                v_up.append(s2.vx)

    # 5. Uphill +18 deg planted full-GAS climb test (must climb without immediate backflip!)
    up_slope = math.tan(math.radians(18.0))
    up_terr = TerrainSegment(
        mode="uphill_test",
        seed=0,
        dx=0.5,
        x_min=-20.0,
        heights=[0.0 if (i * 0.5 - 20.0) < 8.0 else ((i * 0.5 - 20.0) - 8.0) * up_slope for i in range(400)],
        fuel_cans=[{"x": 90.0, "y": 82.0 * up_slope + 0.8}],
    )
    sim_u = Box2DHcrVehicleSim(up_terr, cfg)
    sim_u.reset()
    uphill_flipped = False
    for _ in range(int(4.0 * cfg.control_hz)):
        su = _step_ctrl(sim_u, 1)
        if su.terminated and su.termination_cause == "flip":
            uphill_flipped = True
            break
    uphill_dist_4s = float(sim_u.state.max_x)

    return {
        "full_gas_lift_s": _r(lift_s, 2),
        "full_gas_flip_s": _r(flip_s, 2),
        "full_gas_max_ang_deg": round(max_ang, 1),
        "coast_70_recovers": bool(rec_ok[70]),
        "coast_101_flips": bool(not rec_ok[101]),
        "air_gas_ang_accel_deg_s2": round(air_a[1], 1),
        "air_brake_ang_accel_deg_s2": round(air_a[2], 1),
        "flat_v_p50_mps": round(statistics.median(v_flat), 2) if v_flat else 0.0,
        "flat_v_max_mps": round(max(v_flat), 2) if v_flat else 0.0,
        "uphill_v_p50_mps": round(statistics.median(v_up), 2) if v_up else 0.0,
        "flat_pitch_coast_deg_s": round(statistics.mean(pr[0]), 2) if pr[0] else 0.0,
        "flat_pitch_gas_deg_s": round(statistics.mean(pr[1]), 2) if pr[1] else 0.0,
        "flat_pitch_brake_deg_s": round(statistics.mean(pr[2]), 2) if pr[2] else 0.0,
        "uphill_18deg_full_gas_flipped": uphill_flipped,
        "uphill_18deg_dist_4s_m": round(uphill_dist_4s, 1),
        "fuel_tank_s": round(1.0 / max(1e-5, cfg.fuel_burn_per_second), 2),
    }


def calibrate_physics_with_scipy(
    live_targets: dict[str, float],
    base_physics_path: str | Path,
    out_physics_path: str | Path,
    *,
    live_analysis: dict[str, Any] | None = None,
    maxiter: int = 35,
) -> dict[str, Any]:
    """Optimize Box2D parameters via scipy.optimize.minimize (Powell) against real live metrics."""
    raw = json.loads(Path(base_physics_path).read_text())
    base_cfg = load_physics_config(base_physics_path)
    before_probe = probe_box2d_physics(base_cfg)

    # Clamp live calibration targets to physically plausible Garage Blue ranges so
    # bounce spikes or stall-heavy runs cannot distort Box2D torque / wheelie physics.
    tgt_air_g = float(np.clip(live_targets.get("air_gas_ang_accel_deg_s2", 81.5), 80.0, 165.0))
    tgt_air_b = float(np.clip(live_targets.get("air_brake_ang_accel_deg_s2", -184.7), -240.0, -130.0))
    tgt_flat_g = float(np.clip(live_targets.get("flat_pitch_gas_deg_s", 11.2), 8.0, 18.0))
    tgt_flat_b = float(np.clip(live_targets.get("flat_pitch_brake_deg_s", -24.4), -44.0, -18.0))
    tgt_v_max = float(live_targets.get("flat_v_max_mps", 16.0))
    tgt_v_flat_p50 = float(max(11.5, live_targets.get("flat_v_p50_mps", 11.5)))
    tgt_v_up_p50 = float(max(7.5, live_targets.get("uphill_v_p50_mps", 7.5)))
    tgt_fuel_burn = float(live_targets.get("fuel_burn_per_second", 0.0415))

    # Parameters to optimize:
    # [air_accel_pitch_torque, air_brake_pitch_torque, ground_drive_pitch_scale,
    #  ground_brake_pitch_scale, base_max_wheel_speed_mps, motor_torque_scale, rolling_resistance]
    bounds = [
        (1.8, 4.4),     # air_accel_pitch_torque
        (7.5, 13.0),    # air_brake_pitch_torque
        (1.4, 2.3),     # ground_drive_pitch_scale
        (0.25, 0.85),   # ground_brake_pitch_scale
        (8.6, 10.6),    # base_max_wheel_speed_mps
        (0.36, 0.55),   # motor_torque_scale
        (0.50, 1.15),   # rolling_resistance
    ]
    x0 = np.array([
        min(4.4, max(1.8, base_cfg.air_accel_pitch_torque)),
        min(13.0, max(7.5, base_cfg.air_brake_pitch_torque)),
        min(2.3, max(1.4, base_cfg.ground_drive_pitch_scale)),
        min(0.85, max(0.25, base_cfg.ground_brake_pitch_scale)),
        min(10.6, max(8.6, base_cfg.base_max_wheel_speed_mps)),
        min(0.55, max(0.36, base_cfg.motor_torque_scale)),
        min(1.15, max(0.50, base_cfg.rolling_resistance)),
    ], dtype=np.float64)

    def _cfg_from_x(x: np.ndarray) -> HcrPhysicsConfig:
        d = base_cfg.to_dict()
        d["air_accel_pitch_torque"] = float(np.clip(x[0], bounds[0][0], bounds[0][1]))
        d["air_brake_pitch_torque"] = float(np.clip(x[1], bounds[1][0], bounds[1][1]))
        d["ground_drive_pitch_scale"] = float(np.clip(x[2], bounds[2][0], bounds[2][1]))
        d["ground_brake_pitch_scale"] = float(np.clip(x[3], bounds[3][0], bounds[3][1]))
        d["base_max_wheel_speed_mps"] = float(np.clip(x[4], bounds[4][0], bounds[4][1]))
        d["motor_torque_scale"] = float(np.clip(x[5], bounds[5][0], bounds[5][1]))
        d["rolling_resistance"] = float(np.clip(x[6], bounds[6][0], bounds[6][1]))
        d["fuel_burn_per_second"] = float(np.clip(tgt_fuel_burn, 0.032, 0.050))
        return HcrPhysicsConfig(**d)

    best_state: dict[str, Any] = {"loss": float("inf"), "x": x0.copy()}

    def _loss(x: np.ndarray) -> float:
        p = probe_box2d_physics(_cfg_from_x(x))
        loss = (
            1.5 * ((p["air_gas_ang_accel_deg_s2"] - tgt_air_g) / 25.0) ** 2
            + 1.5 * ((p["air_brake_ang_accel_deg_s2"] - tgt_air_b) / 35.0) ** 2
            + 1.2 * ((p["flat_pitch_gas_deg_s"] - tgt_flat_g) / 5.0) ** 2
            + 1.2 * ((p["flat_pitch_brake_deg_s"] - tgt_flat_b) / 8.0) ** 2
            + 2.0 * ((p["flat_v_max_mps"] - tgt_v_max) / 1.5) ** 2
            + 1.0 * ((p["flat_v_p50_mps"] - tgt_v_flat_p50) / 2.5) ** 2
            + 1.0 * ((p["uphill_v_p50_mps"] - tgt_v_up_p50) / 2.5) ** 2
        )
        # Hard physical constraints: flat full-GAS must still lift front wheel within 1.5s,
        # 101 deg must flip, 70 deg must recover, and 18 deg uphill full-GAS should climb safely!
        if p["full_gas_lift_s"] is None or p["full_gas_lift_s"] > 1.6:
            loss += 25.0
        if p["flat_v_max_mps"] < 15.2:
            loss += 15.0
        if not p["coast_70_recovers"] or not p["coast_101_flips"]:
            loss += 20.0
        if p["uphill_18deg_full_gas_flipped"]:
            loss += 12.0
        val = float(loss)
        if val < best_state["loss"]:
            best_state["loss"] = val
            best_state["x"] = np.array(x, dtype=np.float64).copy()
        return val

    before_loss = _loss(x0)
    res = minimize(_loss, x0, method="Powell", bounds=bounds, options={"maxiter": maxiter, "ftol": 1e-2, "xtol": 2e-2})
    best_cfg = _cfg_from_x(best_state["x"])
    after_probe = probe_box2d_physics(best_cfg)
    after_loss = float(best_state["loss"])

    # Keep anti-stagnation shaping gentle so BRAKE stays free for steep 500m+ wheelies
    lsb_cost = 0.35
    stag_cost = 0.25
    if live_analysis is not None:
        hill_b = live_analysis.get("hill_behavior", {})
        planted_fracs = hill_b.get("planted_uphill_low_speed_action_fracs", [0.0, 1.0, 0.0])
        planted_brake = float(planted_fracs[2]) if len(planted_fracs) == 3 else 0.0
        if planted_brake > 0.25:
            lsb_cost = 0.50
            stag_cost = 0.35
        elif planted_brake < 0.16:
            lsb_cost = 0.30
            stag_cost = 0.25

    updated = json.loads(json.dumps(raw))
    updated["physics"]["air_accel_pitch_torque"] = round(best_cfg.air_accel_pitch_torque, 3)
    updated["physics"]["air_brake_pitch_torque"] = round(best_cfg.air_brake_pitch_torque, 3)
    updated["physics"]["ground_drive_pitch_scale"] = round(best_cfg.ground_drive_pitch_scale, 3)
    updated["physics"]["ground_brake_pitch_scale"] = round(best_cfg.ground_brake_pitch_scale, 3)
    updated["physics"]["base_max_wheel_speed_mps"] = round(best_cfg.base_max_wheel_speed_mps, 3)
    updated["physics"]["motor_torque_scale"] = round(best_cfg.motor_torque_scale, 3)
    updated["physics"]["rolling_resistance"] = round(best_cfg.rolling_resistance, 3)
    updated["physics"]["fuel_burn_per_second"] = round(best_cfg.fuel_burn_per_second, 5)
    updated["curriculum_weights"] = {
        "steep_crest_and_trough": 0.18,
        "steep_hill_climb_drills": 0.18,
        "steep_bowl_escape": 0.18,
        "countryside_full": 0.12,
        "hard_hills_500m": 0.10,
        "air_balance_jumps": 0.08,
        "double_crest_traps": 0.08,
        "low_fuel_climbs": 0.04,
        "real_hcr1_757m_hills": 0.04,
    }
    updated["sim_shaping"] = {
        "monotone_odometer": True,
        "grounded_low_speed_brake_cost_per_second": lsb_cost,
        "planted_uphill_coast_cost_per_second": 1.05,
        "nosedive_non_gas_cost_per_second": 1.15,
        "backflip_non_brake_cost_per_second": 1.20,
        "low_progress_stall_cost_per_second": max(stag_cost, 0.55),
    }
    updated["scipy_calibration"] = {
        "method": "Powell",
        "before_loss": round(before_loss, 4),
        "after_loss": round(after_loss, 4),
        "nfev": int(res.nfev),
        "targets": {
            "air_gas_ang_accel_deg_s2": tgt_air_g,
            "air_brake_ang_accel_deg_s2": tgt_air_b,
            "flat_pitch_gas_deg_s": tgt_flat_g,
            "flat_pitch_brake_deg_s": tgt_flat_b,
            "flat_v_max_mps": tgt_v_max,
            "fuel_burn_per_second": tgt_fuel_burn,
        },
        "before_probe": before_probe,
        "after_probe": after_probe,
    }

    out_path = Path(out_physics_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(updated, indent=2) + "\n")
    return updated["scipy_calibration"]


def verify_sim_checkpoint_gates(
    sim_ckpt_path: str | Path,
    base_ckpt_path: str | Path,
    physics_path: str | Path,
    reward_config_path: str | Path,
    frames_dir: str | Path,
    live_events_paths: list[str | Path],
    *,
    eval_episodes: int = 40,
    max_real_kl: float = 0.25,
    min_entropy: float = 0.60,
    max_planted_uphill_brake: float = 0.26,
) -> dict[str, Any]:
    """Executable pre-deployment safety gates converting past failures into hard checks."""
    t_base = PPOTrainer.load_checkpoint(base_ckpt_path, device="cpu")
    t_sim = PPOTrainer.load_checkpoint(sim_ckpt_path, device="cpu")

    cnn_exact = _modules_sha256(t_base.model, VISUAL_BACKBONE_MODULES) == _modules_sha256(t_sim.model, VISUAL_BACKBONE_MODULES)
    adam_count = len(t_sim.optimizer.state)
    param_count = len(list(t_sim.model.parameters()))
    adam_ok = adam_count == param_count

    bank, _ = build_real_visual_feature_bank(t_sim.model, frames_dir=frames_dir, max_frames=160, device="cpu")
    vmean = bank.mean(dim=0, keepdim=True)

    # Collect real live transitions + targeted real failure-mode slices
    tracker = DrivingTelemetryTracker(dim=TELEMETRY_V9_DIM)
    all_tels: list[np.ndarray] = []
    planted_uphill_idx: list[int] = []
    planted_steep_uphill_idx: list[int] = []
    planted_steep_crest_lip_idx: list[int] = []
    wheel_lift_idx: list[int] = []
    nosedive_idx: list[int] = []
    crest_pitchdown_idx: list[int] = []
    crest_lip_overhang_idx: list[int] = []
    steep_drop_crest_idx: list[int] = []
    high_angle_nose_slam_idx: list[int] = []
    critical_backflip_idx: list[int] = []
    steep_uphill_wheelie_idx: list[int] = []
    explosive_pitch_up_idx: list[int] = []
    flat_grounded_idx: list[int] = []
    stagnation_idx: list[int] = []

    for ep_path in live_events_paths:
        p = Path(ep_path)
        if not p.exists():
            continue
        ep_map: dict[tuple[Any, Any], list[dict[str, Any]]] = {}
        with p.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if ev.get("event") == "transition":
                    ep_map.setdefault((ev.get("rollout_index"), ev.get("batch_episode_index")), []).append(ev)
        for ts in ep_map.values():
            max_d = -1.0
            no_prog_s = 0.0
            prev_t: float | None = None
            prev_ang_gate: float | None = None
            for i, t in enumerate(ts):
                if i == 0:
                    tracker.reset({
                        "distance_m": t.get("distance_m", 0.0),
                        "outcome_observation_captured_at": t.get("outcome_observation_captured_at", 0.0),
                        "reward_deferred": False,
                    })
                act = t.get("action")
                if act not in (0, 1, 2):
                    continue
                idx = len(all_tels)
                vec = tracker.update(int(act), t)
                all_tels.append(vec)
                tt = t.get("decision_observation_captured_at")
                dd = t.get("distance_m")
                sl = t.get("terrain_slope_under_deg")
                sl_a = t.get("terrain_slope_ahead_deg")
                fc = t.get("front_clearance_radii")
                pvt = t.get("pitch_vs_terrain_deg")
                ang = t.get("body_angle_deg")
                dang_gate: float | None = None
                if (
                    ang is not None
                    and prev_ang_gate is not None
                    and tt is not None
                    and prev_t is not None
                    and 0.02 <= float(tt) - prev_t <= 0.12
                ):
                    da_gate = (float(ang) - prev_ang_gate + 180.0) % 360.0 - 180.0
                    dang_gate = da_gate / (float(tt) - prev_t)
                if tt is not None and prev_t is not None and 0.0 < float(tt) - prev_t <= 0.5:
                    if dd is not None and float(dd) > max_d + 0.1:
                        max_d = float(dd)
                        no_prog_s = 0.0
                    else:
                        no_prog_s += float(tt) - prev_t
                        if no_prog_s >= 4.0 and (ang is None or abs(float(ang)) < 60.0):
                            stagnation_idx.append(idx)
                elif dd is not None:
                    max_d = float(dd)
                if tt is not None:
                    prev_t = float(tt)
                prev_ang_gate = float(ang) if ang is not None else None
                if (
                    ang is not None
                    and 55.0 <= float(ang) <= 105.0
                    and (
                        (dang_gate is not None and dang_gate > 20.0)
                        or (float(ang) >= 62.0 and (dang_gate is None or dang_gate >= -5.0))
                        or (float(ang) >= 72.0 and (dang_gate is None or dang_gate >= -40.0))
                    )
                ):
                    critical_backflip_idx.append(idx)
                if (
                    ang is not None
                    and 52.0 <= float(ang) <= 85.0
                    and fc is not None and float(fc) >= 1.5
                    and sl_a is not None and float(sl_a) >= 22.0
                    and (pvt is None or float(pvt) >= 22.0)
                    and (dang_gate is None or dang_gate >= -100.0)
                ):
                    steep_uphill_wheelie_idx.append(idx)
                if (
                    ang is not None
                    and dang_gate is not None
                    and 18.0 <= float(ang) <= 55.0
                    and dang_gate >= 160.0
                    and (float(ang) + 0.12 * dang_gate) >= 58.0
                ):
                    explosive_pitch_up_idx.append(idx)
                if (
                    ang is not None
                    and dang_gate is not None
                    and (
                        (
                            -25.0 <= float(ang) <= 35.0
                            and dang_gate <= -100.0
                        )
                        or (
                            (
                                (-22.0 < float(ang) <= 26.0 and dang_gate <= -30.0)
                                or (26.0 < float(ang) <= 42.0 and dang_gate <= -45.0)
                            )
                            and (
                                (sl_a is not None and float(sl_a) <= -12.0)
                                or (sl is not None and float(sl) <= -10.0)
                            )
                        )
                    )
                ):
                    crest_pitchdown_idx.append(idx)
                downhill_crest = (
                    ang is not None and float(ang) < 36.0
                    and (dang_gate is None or dang_gate < 45.0)
                    and (
                        (sl is not None and float(sl) <= -8.0)
                        or (sl_a is not None and float(sl_a) <= -18.0)
                    )
                )
                if (
                    (bool(t.get("single_wheel_contact")) or bool(t.get("airborne")))
                    and ang is not None and -22.0 <= float(ang) <= 36.0
                    and fc is not None and float(fc) >= 1.5
                    and pvt is not None and float(pvt) >= 15.0
                    and (dang_gate is None or dang_gate < 100.0)
                    and (
                        (sl is not None and float(sl) <= -8.0)
                        or (sl_a is not None and float(sl_a) <= -18.0)
                    )
                ):
                    crest_lip_overhang_idx.append(idx)
                if (
                    (bool(t.get("single_wheel_contact")) or bool(t.get("airborne")))
                    and ang is not None and -15.0 <= float(ang) <= 35.0
                    and fc is not None and float(fc) >= 1.5
                    and (dang_gate is None or dang_gate < 115.0)
                    and sl_a is not None and float(sl_a) <= -25.0
                ):
                    steep_drop_crest_idx.append(idx)
                if fc is not None and float(fc) > 1.15 and not downhill_crest:
                    wheel_lift_idx.append(idx)
                rc = t.get("rear_clearance_radii")
                if (
                    (ang is not None and -85.0 <= float(ang) <= -20.0)
                    or (rc is not None and float(rc) > 1.5 and (fc is None or float(fc) < 1.0) and (ang is None or float(ang) < 5.0))
                ):
                    nosedive_idx.append(idx)
                if sl is not None and abs(float(sl)) <= 6.0 and not t.get("airborne") and (fc is None or float(fc) < 0.8):
                    flat_grounded_idx.append(idx)
                if (
                    ang is not None
                    and dang_gate is not None
                    and 35.0 <= float(ang) <= 68.0
                    and dang_gate <= -135.0
                ):
                    high_angle_nose_slam_idx.append(idx)
                if (
                    sl is not None and float(sl) >= 20.0
                    and sl_a is not None and float(sl_a) <= -5.0
                    and not t.get("airborne")
                    and (fc is None or float(fc) < 0.90)
                    and (pvt is None or abs(float(pvt)) < 15.0)
                    and (ang is None or abs(float(ang)) < 48.0)
                ):
                    planted_steep_crest_lip_idx.append(idx)
                if (
                    sl is not None and float(sl) >= 18.0
                    and not t.get("airborne")
                    and (fc is None or float(fc) < 0.85)
                    and (pvt is None or abs(float(pvt)) < 12.0)
                    and (ang is None or abs(float(ang)) < 48.0)
                ):
                    planted_steep_uphill_idx.append(idx)
                if i >= 10 and sl is not None and float(sl) > 8.0:
                    a = ts[i - 10]
                    ta, tb = a.get("decision_observation_captured_at"), tt
                    da, db = a.get("distance_m"), dd
                    if None not in (ta, tb, da, db) and 0.35 <= float(tb) - float(ta) <= 0.75:
                        v = (float(db) - float(da)) / (float(tb) - float(ta))
                        if (
                            v < 3.0
                            and not t.get("airborne")
                            and (fc is None or float(fc) < 0.85)
                            and (pvt is None or float(pvt) < 15.0)
                            and (ang is None or abs(float(ang)) < 45.0)
                        ):
                            planted_uphill_idx.append(idx)

    tel_all = torch.from_numpy(np.stack(all_tels, axis=0).astype(np.float32))
    stride = max(1, tel_all.shape[0] // 2048)
    tel_sample = tel_all[::stride][:2048]

    def _eval_slice(model, indices: list[int]) -> list[float]:
        if not indices:
            return [0.0, 0.0, 0.0]
        sub = tel_all[indices[:1024]]
        v = bank[torch.arange(sub.shape[0]) % bank.shape[0]]
        with torch.inference_mode():
            logits, _ = model.forward_from_visual_features(v, sub)
            return [round(float(x), 4) for x in torch.softmax(logits, dim=-1).mean(dim=0).tolist()]

    with torch.inference_mode():
        v_s = bank[torch.arange(tel_sample.shape[0]) % bank.shape[0]]
        lb, _ = t_base.model.forward_from_visual_features(v_s, tel_sample)
        ls, _ = t_sim.model.forward_from_visual_features(v_s, tel_sample)
        pb = torch.softmax(lb, dim=-1)
        ps = torch.softmax(ls, dim=-1)
        real_kl = float((pb * (torch.log_softmax(lb, -1) - torch.log_softmax(ls, -1))).sum(-1).mean().item())
        real_ent = float(torch.distributions.Categorical(logits=ls).entropy().mean().item())
        overall_probs = [round(float(x), 4) for x in ps.mean(dim=0).tolist()]

    planted_probs = _eval_slice(t_sim.model, planted_uphill_idx)
    steep_planted_probs = _eval_slice(t_sim.model, planted_steep_uphill_idx)
    steep_crest_lip_probs = _eval_slice(t_sim.model, planted_steep_crest_lip_idx)
    stag_probs = _eval_slice(t_sim.model, stagnation_idx)
    wl_probs = _eval_slice(t_sim.model, wheel_lift_idx)
    nd_probs = _eval_slice(t_sim.model, nosedive_idx)
    cpd_probs = _eval_slice(t_sim.model, crest_pitchdown_idx)
    clo_probs = _eval_slice(t_sim.model, crest_lip_overhang_idx)
    sdc_probs = _eval_slice(t_sim.model, steep_drop_crest_idx)
    hns_probs = _eval_slice(t_sim.model, high_angle_nose_slam_idx)
    bf_probs = _eval_slice(t_sim.model, critical_backflip_idx)
    suw_probs = _eval_slice(t_sim.model, steep_uphill_wheelie_idx)
    epu_probs = _eval_slice(t_sim.model, explosive_pitch_up_idx)
    flat_probs = _eval_slice(t_sim.model, flat_grounded_idx)

    # 40-episode matched-seed STOCHASTIC (T=1.0) Box2D eval matching live Android sampling
    phys = load_physics_config(physics_path)
    raw_phys = json.loads(Path(physics_path).read_text())
    shaping = raw_phys.get("sim_shaping", {})
    dists: list[float] = []
    flips = fuels = wl_steps = lsb_steps = stag_steps = tot_steps = td_ev = td_pen = 0
    ac = [0, 0, 0]
    t_sim.model.eval()
    eval_gen = torch.Generator(device="cpu")
    eval_gen.manual_seed(2026)
    for seed in range(eval_episodes):
        env = SyntheticHcrEnv(
            physics_config=phys,
            reward_config_path=reward_config_path,
            telemetry_dim=TELEMETRY_V9_DIM,
            engine="box2d",
            mode="garage_blue_all_envs",
            max_episode_seconds=120.0,
            difficulty_scale=1.0,
            domain_randomization=False,
            action_delay=True,
            telemetry_noise=True,
            monotone_odometer=bool(shaping.get("monotone_odometer", True)),
            grounded_low_speed_brake_cost_per_second=float(shaping.get("grounded_low_speed_brake_cost_per_second", 0.45)),
            planted_uphill_coast_cost_per_second=float(shaping.get("planted_uphill_coast_cost_per_second", 0.0)),
            nosedive_non_gas_cost_per_second=float(shaping.get("nosedive_non_gas_cost_per_second", 0.0)),
            backflip_non_brake_cost_per_second=float(shaping.get("backflip_non_brake_cost_per_second", 0.0)),
            low_progress_stall_cost_per_second=float(shaping.get("low_progress_stall_cost_per_second", 0.30)),
            seed=2000 + seed,
        )
        tel, _ = env.reset()
        done = False
        while not done:
            with torch.inference_mode():
                logits, _ = t_sim.model.forward_from_visual_features(vmean, torch.from_numpy(tel).unsqueeze(0))
                probs = torch.softmax(logits, dim=-1)
                act = int(torch.multinomial(probs, num_samples=1, generator=eval_gen).item())
            tel, _, term, trunc, info = env.step(act)
            done = term or trunc
        em = info["episode_summary"]
        dists.append(float(em["max_distance_m"]))
        if em["termination_cause"] == "flip":
            flips += 1
        elif em["termination_cause"] == "fuel_out":
            fuels += 1
        wl_steps += int(em.get("wheel_lift_throttle_steps", 0))
        lsb_steps += int(em.get("low_speed_brake_steps", 0))
        stag_steps += int(em.get("stagnation_steps", 0))
        tot_steps += int(em.get("steps", 0))
        td_ev += int(em.get("air_touchdown_events", 0))
        td_pen += int(em.get("air_touchdown_penalties", 0))
        for i in range(3):
            ac[i] += int(em["action_counts"][i])

    sim_med = statistics.median(dists) if dists else 0.0
    sim_flip_rate = flips / max(1, eval_episodes)
    sim_lsb_rate = lsb_steps / max(1, tot_steps)
    ac_s = max(1, sum(ac))

    gates = {
        "visual_cnn_bit_exact": {"passed": bool(cnn_exact), "value": bool(cnn_exact)},
        "adam_moments_preserved": {"passed": bool(adam_ok), "value": f"{adam_count}/{param_count}"},
        "real_frame_kl_bounded": {"passed": bool(real_kl <= max_real_kl and real_ent >= min_entropy), "kl": round(real_kl, 4), "entropy": round(real_ent, 4)},
        "planted_uphill_gas_gt_brake": {
            "passed": bool(planted_probs[1] > planted_probs[2] and planted_probs[2] <= max_planted_uphill_brake),
            "count": len(planted_uphill_idx),
            "probs_c_g_b": planted_probs,
        },
        "planted_steep_uphill_strong_gas": {
            "passed": bool(
                (not planted_steep_uphill_idx)
                or (steep_planted_probs[1] >= 0.78 and steep_planted_probs[0] <= 0.20 and steep_planted_probs[2] <= 0.08)
            ),
            "count": len(planted_steep_uphill_idx),
            "probs_c_g_b": steep_planted_probs,
        },
        "planted_steep_crest_lip_strong_gas": {
            "passed": bool(
                (not planted_steep_crest_lip_idx)
                or (steep_crest_lip_probs[1] >= 0.66 and steep_crest_lip_probs[0] <= 0.28 and steep_crest_lip_probs[2] <= 0.08)
            ),
            "count": len(planted_steep_crest_lip_idx),
            "probs_c_g_b": steep_crest_lip_probs,
        },
        "stagnation_gas_gt_brake": {
            "passed": bool((not stagnation_idx) or (stag_probs[1] >= 0.58 and stag_probs[1] > stag_probs[2])),
            "count": len(stagnation_idx),
            "probs_c_g_b": stag_probs,
        },
        "wheel_lift_reduces_gas": {
            "passed": bool(wl_probs[1] < flat_probs[1]),
            "flat_gas": flat_probs[1],
            "wheel_lift_gas": wl_probs[1],
            "wheel_lift_probs_c_g_b": wl_probs,
        },
        "nosedive_gas_gt_brake": {
            "passed": bool(
                (not nosedive_idx)
                or (nd_probs[1] >= 0.65 and nd_probs[1] > nd_probs[2] and nd_probs[2] <= 0.12)
            ),
            "count": len(nosedive_idx),
            "probs_c_g_b": nd_probs,
        },
        "crest_drop_pitchdown_gas_gt_brake": {
            "passed": bool(
                (not crest_pitchdown_idx)
                or (cpd_probs[1] > cpd_probs[2] and cpd_probs[1] >= 0.42 and cpd_probs[2] <= 0.22)
            ),
            "count": len(crest_pitchdown_idx),
            "probs_c_g_b": cpd_probs,
        },
        "crest_lip_overhang_no_brake": {
            "passed": bool(
                (not crest_lip_overhang_idx)
                or (
                    clo_probs[1] > clo_probs[2]
                    and (clo_probs[0] + clo_probs[1]) >= 0.82
                    and clo_probs[2] <= 0.18
                )
            ),
            "count": len(crest_lip_overhang_idx),
            "probs_c_g_b": clo_probs,
        },
        "steep_drop_crest_no_brake": {
            "passed": bool(
                (not steep_drop_crest_idx)
                or (
                    sdc_probs[1] > sdc_probs[2]
                    and (sdc_probs[0] + sdc_probs[1]) >= 0.84
                    and sdc_probs[2] <= 0.16
                )
            ),
            "count": len(steep_drop_crest_idx),
            "probs_c_g_b": sdc_probs,
        },
        "high_angle_nose_slam_gas": {
            "passed": bool(
                (not high_angle_nose_slam_idx)
                or (
                    hns_probs[1] >= 0.65
                    and hns_probs[1] > hns_probs[2]
                    and hns_probs[2] <= 0.10
                )
            ),
            "count": len(high_angle_nose_slam_idx),
            "probs_c_g_b": hns_probs,
        },
        "uphill_coast_available": {
            "passed": bool((not wheel_lift_idx) or (wl_probs[0] >= 0.20)),
            "wheel_lift_coast": wl_probs[0],
        },
        "backflip_onset_brake_authority": {
            "passed": bool(
                (not critical_backflip_idx)
                or (bf_probs[2] >= 0.68 and bf_probs[2] > bf_probs[0] and bf_probs[1] <= 0.08)
            ),
            "count": len(critical_backflip_idx),
            "probs_c_g_b": bf_probs,
        },
        "steep_uphill_wheelie_safe": {
            "passed": bool(
                (not steep_uphill_wheelie_idx)
                or (suw_probs[2] >= 0.42 and suw_probs[2] > suw_probs[1] and suw_probs[1] <= 0.18)
            ),
            "count": len(steep_uphill_wheelie_idx),
            "probs_c_g_b": suw_probs,
        },
        "explosive_pitch_up_no_gas": {
            "passed": bool(
                (not explosive_pitch_up_idx)
                or (epu_probs[2] > epu_probs[1] and epu_probs[1] <= 0.22)
            ),
            "count": len(explosive_pitch_up_idx),
            "probs_c_g_b": epu_probs,
        },
        "sim_40ep_quality": {
            "passed": bool(sim_med >= 150.0 and sim_flip_rate <= 0.35 and sim_lsb_rate <= 0.08),
            "median_distance_m": round(sim_med, 1),
            "mean_distance_m": round(statistics.mean(dists), 1) if dists else 0.0,
            "max_distance_m": round(max(dists), 1) if dists else 0.0,
            "flip_rate": round(sim_flip_rate, 4),
            "fuel_out_rate": round(fuels / max(1, eval_episodes), 4),
            "wheel_lift_gas_rate": round(wl_steps / max(1, tot_steps), 4),
            "low_speed_brake_rate": round(sim_lsb_rate, 4),
            "stagnation_rate": round(stag_steps / max(1, tot_steps), 4),
            "bad_landing_ratio": round(td_pen / max(1, td_ev), 4),
            "action_fracs": [round(x / ac_s, 4) for x in ac],
        },
    }
    all_passed = all(g["passed"] for g in gates.values())
    return {
        "all_passed": all_passed,
        "overall_real_probs_c_g_b": overall_probs,
        "gates": gates,
    }


def compare_live_runs(
    prev: dict[str, Any],
    curr: dict[str, Any],
    *,
    baseline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare consecutive live ablations and compute monotonic ratchet verdict."""
    def _score(a: dict[str, Any]) -> float:
        d_med = float(a["distances"]["median_m"])
        d_mean = float(a["distances"]["mean_m"])
        flip = float(a["outcomes"]["flip_rate"])
        stag = int(a["outcomes"]["stagnation_episodes"]) / max(1, int(a["completed_races"]))
        planted_b = float(a["hill_behavior"]["planted_uphill_low_speed_action_fracs"][2])
        return d_med + 0.5 * d_mean - 120.0 * flip - 100.0 * stag - 150.0 * max(0.0, planted_b - 0.18)

    prev_s = _score(prev)
    curr_s = _score(curr)
    improved = curr_s > prev_s
    return {
        "prev_run": prev["run_dir"],
        "curr_run": curr["run_dir"],
        "prev_score": round(prev_s, 2),
        "curr_score": round(curr_s, 2),
        "improved_over_prev": improved,
        "delta_median_m": round(float(curr["distances"]["median_m"]) - float(prev["distances"]["median_m"]), 1),
        "delta_mean_m": round(float(curr["distances"]["mean_m"]) - float(prev["distances"]["mean_m"]), 1),
        "delta_max_m": round(float(curr["distances"]["max_m"]) - float(prev["distances"]["max_m"]), 1),
        "delta_flip_rate": round(float(curr["outcomes"]["flip_rate"]) - float(prev["outcomes"]["flip_rate"]), 4),
        "delta_stagnation_episodes": int(curr["outcomes"]["stagnation_episodes"]) - int(prev["outcomes"]["stagnation_episodes"]),
        "delta_planted_uphill_brake": round(
            float(curr["hill_behavior"]["planted_uphill_low_speed_action_fracs"][2])
            - float(prev["hill_behavior"]["planted_uphill_low_speed_action_fracs"][2]),
            4,
        ),
        "baseline_comparison": (
            {
                "baseline_run": baseline["run_dir"],
                "delta_median_m": round(float(curr["distances"]["median_m"]) - float(baseline["distances"]["median_m"]), 1),
                "delta_flip_rate": round(float(curr["outcomes"]["flip_rate"]) - float(baseline["outcomes"]["flip_rate"]), 4),
            }
            if baseline is not None else None
        ),
    }
