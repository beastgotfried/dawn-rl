"""Gym-style synthetic HCR1 environment with exact v8 telemetry and reward shaping."""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np

from ..telemetry import DrivingTelemetryTracker, TELEMETRY_V8_DIM, TELEMETRY_V9_DIM
from ..visual_reward import AirBalanceTracker, ToppleRiskTracker, VisualRewardConfig
from .box2d_physics import Box2DHcrVehicleSim
from .physics import HcrPhysicsConfig, HcrVehicleSim, load_physics_config
from .terrain import CURRICULUM_MODES, TerrainSegment, generate_terrain


DEFAULT_V8_CONFIG_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "hcr-live-10hz-visual-v8-balance.json"
)


def load_v8_reward_settings(path: str | Path | None = None) -> tuple[dict[str, float], VisualRewardConfig]:
    """Load exact v8 reward and visual_reward settings from the live config."""
    target = Path(path) if path is not None else DEFAULT_V8_CONFIG_PATH
    if not target.exists():
        return (
            {"distance_scale": 0.1, "terminal_penalty": -20.0},
            VisualRewardConfig(
                refuel_bonus=1.0,
                stall_cost_per_second=0.05,
                stall_grace_seconds=3.0,
                stall_episode_cap=2.0,
                near_vertical_degrees=80.0,
                topple_cost_per_second=1.0,
                topple_tilt_degrees=55.0,
                topple_sustain_seconds=0.15,
                topple_min_rotation_degrees=12.0,
                topple_incident_cap=2.5,
                topple_episode_cap=5.0,
                topple_detector_version=3,
                topple_eligibility_version=2,
                air_balance_cost_per_second=0.45,
                air_balance_deadband_deg=25.0,
                air_balance_scale_deg=55.0,
                air_balance_episode_cap=14.0,
                landing_impact_cost_scale=0.8,
                landing_deadband_deg=28.0,
                landing_scale_deg=45.0,
                landing_min_air_seconds=0.3,
            ),
        )
    raw = json.loads(target.read_text())
    reward_cfg = dict(raw.get("reward", {}))
    vr_raw = dict(raw.get("visual_reward", {}))
    vr_cfg = VisualRewardConfig(**{
        k: v for k, v in vr_raw.items() if k in VisualRewardConfig.__dataclass_fields__
    })
    return reward_cfg, vr_cfg


class SyntheticHcrEnv:
    """10 Hz synthetic HCR1 environment emitting exact 24-dim v8 telemetry and v8 rewards."""

    def __init__(
        self,
        *,
        physics_config: HcrPhysicsConfig | None = None,
        reward_config_path: str | Path | None = None,
        telemetry_dim: int = TELEMETRY_V8_DIM,
        engine: str = "box2d",
        mode: str = "real_700_840_curriculum",
        max_episode_seconds: float = 90.0,
        difficulty_scale: float = 1.0,
        domain_randomization: bool = True,
        domain_randomization_strength: float = 0.12,
        action_delay: bool = True,
        telemetry_noise: bool = True,
        monotone_odometer: bool = False,
        grounded_low_speed_brake_cost_per_second: float = 0.0,
        planted_uphill_coast_cost_per_second: float = 0.0,
        nosedive_non_gas_cost_per_second: float = 0.0,
        backflip_non_brake_cost_per_second: float = 0.0,
        low_progress_stall_cost_per_second: float = 0.0,
        low_progress_stall_grace_seconds: float = 1.2,
        low_progress_stall_episode_cap: float = 3.0,
        seed: int = 42,
    ) -> None:
        if mode not in CURRICULUM_MODES:
            raise ValueError(f"mode must be one of {CURRICULUM_MODES}")
        if engine not in ("box2d", "spring"):
            raise ValueError("engine must be 'box2d' or 'spring'")
        self.engine = engine
        self.telemetry_dim = int(telemetry_dim)
        self.base_physics = physics_config if physics_config is not None else load_physics_config()
        self.reward_cfg, self.vr_cfg = load_v8_reward_settings(reward_config_path)
        self.distance_scale = float(self.reward_cfg.get("distance_scale", 0.1))
        self.terminal_penalty = float(self.reward_cfg.get("terminal_penalty", -20.0))
        self.mode = mode
        self.max_episode_seconds = float(max_episode_seconds)
        self.difficulty_scale = float(difficulty_scale)
        self.domain_randomization = bool(domain_randomization)
        self.domain_randomization_strength = float(domain_randomization_strength)
        self.action_delay = bool(action_delay)
        self.telemetry_noise = bool(telemetry_noise)
        self.monotone_odometer = bool(monotone_odometer)
        self.grounded_low_speed_brake_cost_per_second = max(0.0, float(grounded_low_speed_brake_cost_per_second))
        self.planted_uphill_coast_cost_per_second = max(0.0, float(planted_uphill_coast_cost_per_second))
        self.nosedive_non_gas_cost_per_second = max(0.0, float(nosedive_non_gas_cost_per_second))
        self.backflip_non_brake_cost_per_second = max(0.0, float(backflip_non_brake_cost_per_second))
        self.low_progress_stall_cost_per_second = max(0.0, float(low_progress_stall_cost_per_second))
        self.low_progress_stall_grace_seconds = max(0.5, float(low_progress_stall_grace_seconds))
        self.low_progress_stall_episode_cap = max(0.0, float(low_progress_stall_episode_cap))
        self._rng = random.Random(seed)

        self.telemetry_tracker = DrivingTelemetryTracker(dim=self.telemetry_dim)
        self.topple_tracker = ToppleRiskTracker(self.vr_cfg)
        self.air_tracker = AirBalanceTracker(self.vr_cfg)

        self.terrain: TerrainSegment | None = None
        self.sim: Box2DHcrVehicleSim | HcrVehicleSim | None = None
        self._prev_distance_m = 0.0
        self._max_hud_distance_m = 0.0
        self._step_count = 0
        self._stall_seconds = 0.0
        self._stall_paid = 0.0
        self._no_progress_seconds = 0.0
        self._low_progress_paid = 0.0
        self._prev_action = 0
        self._delay_substeps = 0
        self._pending_refuel_ticks: list[int] = []
        self._episode_time_limit_s = self.max_episode_seconds
        self._episode_metrics: dict[str, Any] = {}
        self.last_telemetry: np.ndarray = np.zeros(self.telemetry_dim, dtype=np.float32)
        self.last_info: dict[str, Any] = {}

    def reset(
        self,
        *,
        mode: str | None = None,
        seed: int | None = None,
        physics_override: HcrPhysicsConfig | None = None,
        difficulty_scale: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        use_mode = mode if mode is not None else self.mode
        use_seed = seed if seed is not None else self._rng.randint(1, 2**31 - 1)
        use_diff = self.difficulty_scale if difficulty_scale is None else float(difficulty_scale)
        if difficulty_scale is None and self.domain_randomization:
            use_diff = use_diff * self._rng.uniform(0.75, 1.35)

        if physics_override is not None:
            active_physics = physics_override
        elif self.domain_randomization:
            active_physics = self.base_physics.randomized(self._rng, self.domain_randomization_strength)
        else:
            active_physics = HcrPhysicsConfig(**self.base_physics.to_dict())

        self.terrain = generate_terrain(
            mode=use_mode,
            seed=use_seed,
            length_m=3000.0,
            difficulty_scale=use_diff,
        )
        wheelie_spawn_meta: tuple[float, float, float] | None = None
        self._episode_time_limit_s = self.max_episode_seconds
        if self.engine == "box2d":
            self.sim = Box2DHcrVehicleSim(self.terrain, active_physics)
            if self.terrain.mode in ("real_hcr1_700_840", "real_hcr1_harder"):
                entry_spd = self._rng.uniform(5.0, 11.5)
                self.sim.reset(initial_speed_mps=entry_spd)
            elif self.terrain.mode == "real_hcr1_757m_hills":
                # 30% low-speed trough recovery starts + 70% normal approach speeds
                entry_spd = (
                    self._rng.uniform(0.5, 3.5)
                    if self._rng.random() < 0.30
                    else self._rng.uniform(4.5, 11.5)
                )
                self.sim.reset(initial_speed_mps=entry_spd)
            if (
                self.domain_randomization
                and self.terrain.mode in (
                    "steep_hill_climb_drills",
                    "steep_crest_and_trough",
                    "double_crest_traps",
                    "real_hcr1_757m_hills",
                )
            ):
                drill_roll = self._rng.random()
                if (
                    drill_roll < 0.36
                    and self.terrain.mode in ("steep_hill_climb_drills", "steep_crest_and_trough", "real_hcr1_757m_hills")
                ):
                    # Short 2.5s steep-uphill wheelie & explosive valley-kick recovery drills
                    # (cleanly truncated with bootstrapping so critical frames get dense step share).
                    cand_xs: list[float] = []
                    n_pts = len(self.terrain.heights)
                    for idx_h in range(40, min(n_pts - 40, 1600), 6):
                        xh = self.terrain.x_min + idx_h * self.terrain.dx
                        if xh < 18.0:
                            continue
                        su_h = self.terrain.slope_fit_deg(xh - 1.5, xh + 1.5)
                        sa_h = self.terrain.slope_fit_deg(xh + 1.4, xh + 5.2)
                        if su_h >= 20.0 and sa_h >= 18.0:
                            cand_xs.append(xh)
                            if len(cand_xs) >= 24:
                                break
                    if cand_xs:
                        x_pick = self._rng.choice(cand_xs)
                        if self._rng.random() < 0.68:
                            ang_pick = self._rng.uniform(52.0, 85.0)
                            om_pick = self._rng.uniform(15.0, 120.0)
                            spd_pick = self._rng.uniform(0.8, 4.5)
                        else:
                            ang_pick = self._rng.uniform(24.0, 48.0)
                            om_pick = self._rng.uniform(175.0, 300.0)
                            spd_pick = self._rng.uniform(4.0, 8.5)
                        self.sim.set_wheelie_pose(
                            x_hill=x_pick,
                            angle_deg=ang_pick,
                            omega_deg_s=om_pick,
                            speed_mps=spd_pick,
                        )
                        wheelie_spawn_meta = (ang_pick, om_pick, spd_pick)
                        self._episode_time_limit_s = min(self.max_episode_seconds, 2.5)
                elif drill_roll < 0.60:
                    # Short 1.5s planted steep-uphill crest-lip slow drills (sU>=18, sA<=-5)
                    # spawned right on the lip so PPO gets dense crest-lip exposure and moves
                    # uphill GAS weight from slot 21 (slope_ahead) to slot 20 (slope_under).
                    lip_xs: list[float] = []
                    n_pts = len(self.terrain.heights)
                    for idx_h in range(40, min(n_pts - 40, 1600), 2):
                        xh = self.terrain.x_min + idx_h * self.terrain.dx
                        if xh < 18.0:
                            continue
                        su_h = self.terrain.slope_fit_deg(xh - 1.5, xh + 1.5)
                        sa_h = self.terrain.slope_fit_deg(xh + 1.4, xh + 5.2)
                        if su_h >= 18.0 and sa_h <= -5.0:
                            lip_xs.append(xh)
                            if len(lip_xs) >= 32:
                                break
                    if lip_xs:
                        # Prefer ultra-steep crest lips (sU >= 38 deg) half the time so PPO learns
                        # planted GAS on +45..+55 deg walls (body_abs up to 62 deg, |pvt| < 16 deg).
                        ultra_lips = [
                            x for x in lip_xs
                            if self.terrain.slope_fit_deg(x - 1.5, x + 1.5) >= 38.0
                        ]
                        pool = ultra_lips if (ultra_lips and self._rng.random() < 0.55) else lip_xs
                        x_pick = max(18.0, self._rng.choice(pool) - self._rng.uniform(0.0, 0.4))
                        spd_pick = self._rng.uniform(0.4, 3.2)
                        self.sim.set_planted_pose(x_hill=x_pick, speed_mps=spd_pick)
                        ang_pick = math.degrees(float(self.sim.state.theta))
                        wheelie_spawn_meta = (ang_pick, 0.0, spd_pick)
                        self._episode_time_limit_s = min(self.max_episode_seconds, 1.5)
                elif (
                    drill_roll < 0.70
                    and self.terrain.mode in ("steep_crest_and_trough", "double_crest_traps")
                ):
                    # Short 2.5s high-speed steep-drop crest approach drills (sA <= -22 deg) so
                    # PPO practices zero-brake crest overhang and nose-slam GAS recovery.
                    drop_xs: list[float] = []
                    n_pts = len(self.terrain.heights)
                    for idx_h in range(40, min(n_pts - 40, 1600), 2):
                        xh = self.terrain.x_min + idx_h * self.terrain.dx
                        if xh < 22.0:
                            continue
                        sa_h = self.terrain.slope_fit_deg(xh + 1.4, xh + 5.2)
                        if sa_h <= -22.0:
                            drop_xs.append(xh)
                            if len(drop_xs) >= 32:
                                break
                    if drop_xs:
                        x_pick = max(18.0, self._rng.choice(drop_xs) - self._rng.uniform(1.5, 4.0))
                        spd_pick = self._rng.uniform(7.5, 11.5)
                        self.sim.set_planted_pose(x_hill=x_pick, speed_mps=spd_pick)
                        ang_pick = math.degrees(float(self.sim.state.theta))
                        wheelie_spawn_meta = (ang_pick, 0.0, spd_pick)
                        self._episode_time_limit_s = min(self.max_episode_seconds, 2.5)
                elif (
                    drill_roll < 0.78
                    and self.terrain.mode in ("steep_crest_and_trough", "double_crest_traps")
                ):
                    # Short 2.0s high-angle rapid nose-slam recovery drills right before a
                    # <= -20 deg drop crest so PPO practices instant GAS arrest and zero BRAKE.
                    slam_xs: list[float] = []
                    n_pts = len(self.terrain.heights)
                    for idx_h in range(40, min(n_pts - 40, 1600), 2):
                        xh = self.terrain.x_min + idx_h * self.terrain.dx
                        if xh < 22.0:
                            continue
                        sa_h = self.terrain.slope_fit_deg(xh + 1.4, xh + 5.2)
                        if sa_h <= -20.0:
                            slam_xs.append(xh)
                            if len(slam_xs) >= 32:
                                break
                    if slam_xs:
                        x_pick = max(18.0, self._rng.choice(slam_xs) - self._rng.uniform(0.0, 1.5))
                        ang_pick = self._rng.uniform(42.0, 62.0)
                        om_pick = self._rng.uniform(-340.0, -180.0)
                        spd_pick = self._rng.uniform(8.0, 11.5)
                        self.sim.set_wheelie_pose(
                            x_hill=x_pick,
                            angle_deg=ang_pick,
                            omega_deg_s=om_pick,
                            speed_mps=spd_pick,
                        )
                        wheelie_spawn_meta = (ang_pick, om_pick, spd_pick)
                        self._episode_time_limit_s = min(self.max_episode_seconds, 2.0)
            elif (
                self.domain_randomization
                and self.terrain.mode == "steep_bowl_escape"
                and self._rng.random() < 0.45
            ):
                # Randomized stalled-on-wall escape drill: spawn at 0 m/s on the steep +34..+52 deg
                # exit wall of a bowl with no_progress already elapsed so PPO practices reversing
                # into the valley and launching over the wall with high initial velocity.
                wall_xs: list[float] = []
                n_pts = len(self.terrain.heights)
                for idx_h in range(40, min(n_pts - 40, 800), 2):
                    xh = self.terrain.x_min + idx_h * self.terrain.dx
                    if xh < 2.0:
                        continue
                    su_h = self.terrain.slope_fit_deg(xh - 1.5, xh + 1.5)
                    if 32.0 <= su_h <= 52.0:
                        wall_xs.append(xh)
                        if len(wall_xs) >= 16:
                            break
                if wall_xs:
                    x_pick = self._rng.choice(wall_xs)
                    self.sim.set_planted_pose(x_hill=x_pick, speed_mps=0.0)
                    ang_pick = math.degrees(float(self.sim.state.theta))
                    wheelie_spawn_meta = (ang_pick, 0.0, 0.0)
                    self._episode_time_limit_s = min(self.max_episode_seconds, 12.0)
        else:
            self.sim = HcrVehicleSim(self.terrain, active_physics)
        self._prev_distance_m = 0.0
        self._max_hud_distance_m = 0.0
        self._step_count = 0
        self._stall_seconds = 0.0
        self._stall_paid = 0.0
        self._no_progress_seconds = (
            2.5
            if (
                self.domain_randomization
                and self.terrain.mode == "steep_bowl_escape"
                and wheelie_spawn_meta is not None
                and wheelie_spawn_meta[2] == 0.0
            )
            else 0.0
        )
        self._low_progress_paid = 0.0
        self._prev_action = 1 if wheelie_spawn_meta is not None else 0
        # Real HCR1 observation-to-physics latency is ~33-83ms (2-5 substeps at 60Hz)
        self._delay_substeps = self._rng.choice((2, 3, 4, 5)) if self.action_delay else 0
        self._pending_refuel_ticks = []

        self.topple_tracker.reset()
        self.air_tracker.reset()

        meas = self.sim.measurement_dict(refuel_detected=False)
        air_info = self.air_tracker.observe(
            meas["body_angle_deg"], meas["ground"], meas["outcome_observation_captured_at"],
            contiguous=True, eligible=True,
        )
        init_info = {
            **meas,
            **air_info,
            "reward_deferred": False,
        }
        if wheelie_spawn_meta is not None:
            ang_p, om_p, spd_p = wheelie_spawn_meta
            dt_p = 1.0 / max(1.0, float(active_physics.control_hz))
            # Prime tracker so tick-0 observation carries exact wheelie angle, omega, speed, and ground
            prime_t0 = 0.0
            prime_t1 = self._no_progress_seconds if self._no_progress_seconds > 0.0 else dt_p
            self.telemetry_tracker.reset({
                "distance_m": float(meas["distance_m"]) - spd_p * dt_p,
                "body_angle_deg": float(ang_p - om_p * dt_p),
                "fuel_fraction": float(meas["fuel_fraction"]),
                "outcome_observation_captured_at": prime_t0,
                "reward_deferred": False,
            })
            curr_tel_info = dict(init_info)
            curr_tel_info["outcome_observation_captured_at"] = prime_t1
            self.last_telemetry = self.telemetry_tracker.update(1, curr_tel_info)
            self.sim.state.time_s = dt_p
        else:
            # Match LiveRaceEnv.reset (P2-2): tick-0 reset provides distance/time before visual shaper
            self.last_telemetry = self.telemetry_tracker.reset({
                "distance_m": 0.0,
                "outcome_observation_captured_at": 0.0,
                "reward_deferred": False,
            })
        self._episode_metrics = {
            "mode": self.terrain.mode,
            "seed": use_seed,
            "steps": 0,
            "episode_return": 0.0,
            "reward_progress": 0.0,
            "reward_terminal": 0.0,
            "reward_refuel": 0.0,
            "reward_stall": 0.0,
            "reward_topple_risk": 0.0,
            "reward_air_balance": 0.0,
            "wheel_lift_throttle_penalty_sum": 0.0,
            "wheel_lift_throttle_steps": 0,
            "low_speed_brake_steps": 0,
            "stagnation_steps": 0,
            "air_touchdown_events": 0,
            "air_touchdown_penalties": 0,
            "refuels": 0,
            "action_counts": [0, 0, 0],
            "max_distance_m": 0.0,
            "termination_cause": None,
        }
        self.last_info = {**init_info, "snapshot": self.sim.render_snapshot()}
        return self.last_telemetry.copy(), self.last_info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.sim is None or self.terrain is None:
            raise RuntimeError("call reset() before step()")
        action_int = int(action)
        if action_int not in (0, 1, 2):
            raise ValueError("action must be 0 (coast), 1 (accelerate), or 2 (brake_reverse)")

        cfg = self.sim.config
        substeps = max(1, round(cfg.physics_hz / cfg.control_hz))
        dt_sub = 1.0 / cfg.physics_hz
        control_dt = substeps * dt_sub

        # Apply realistic live control delay (first delay_substeps execute prev_action)
        delay_k = min(substeps, self._delay_substeps)
        refuel_raw = False
        meas: dict[str, Any] = {}
        for sub_i in range(substeps):
            eff_act = self._prev_action if sub_i < delay_k else action_int
            meas = self.sim.step_physics(eff_act, dt_sub)
            if meas["refuel_detected"]:
                refuel_raw = True
            if meas["terminated"]:
                break
        self._prev_action = action_int

        self._step_count += 1
        raw_dist_m = float(meas["distance_m"])
        if raw_dist_m > self._max_hud_distance_m:
            self._max_hud_distance_m = raw_dist_m
            self._no_progress_seconds = 0.0
        else:
            self._no_progress_seconds += control_dt
        dist_m = self._max_hud_distance_m if self.monotone_odometer else raw_dist_m
        delta_m = dist_m - self._prev_distance_m
        self._prev_distance_m = dist_m

        # 1) Distance progress reward (exact live v8 scale: 0.1 per meter)
        r_progress = self.distance_scale * delta_m

        # 2) Refuel bonus (+1.0 per fuel can, with 2-tick confirmation lag matching RefuelTracker)
        if refuel_raw:
            self._pending_refuel_ticks.append(2 if self.action_delay else 0)
        refuel_confirmed = False
        remaining_pending = []
        for ticks_left in self._pending_refuel_ticks:
            if ticks_left <= 0:
                refuel_confirmed = True
            else:
                remaining_pending.append(ticks_left - 1)
        self._pending_refuel_ticks = remaining_pending
        r_refuel = self.vr_cfg.refuel_bonus if refuel_confirmed else 0.0

        # 3) Stall cost (exact live VisualRewardShaper rule: near vertical >=80 deg for >3s, capped at 2.0)
        r_stall = 0.0
        if abs(meas["body_angle_deg"]) >= self.vr_cfg.near_vertical_degrees and delta_m < 0.05:
            self._stall_seconds += control_dt
            if self._stall_seconds > self.vr_cfg.stall_grace_seconds:
                remaining_cap = max(0.0, self.vr_cfg.stall_episode_cap - self._stall_paid)
                cost = min(remaining_cap, self.vr_cfg.stall_cost_per_second * control_dt)
                self._stall_paid += cost
                r_stall = -cost
        else:
            self._stall_seconds = 0.0

        # 4) Exact v8 ToppleRiskTracker (detector v3, eligibility v2)
        t_info = self.topple_tracker.observe(
            meas["body_angle_deg"],
            meas["outcome_observation_captured_at"],
            contiguous=True,
            eligible=not meas["terminated"],
        )
        r_topple = float(t_info.get("reward_topple_risk", 0.0))

        # 5) Exact v8/v9 AirBalanceTracker (mid-air pitch vs terrain + touchdown + wheel-lift throttle gate).
        # Suppress wheel-lift GAS penalty when GAS is actively arresting a rapid
        # nose-down pitch-over, stabilizing a downhill crest drop, or escaping a
        # low-pitch stalled crest bridge. Also suppress single-wheel continuous
        # pitch-vs-terrain cost on low-pitch downhill crest overhangs so the
        # tracker never rewards BRAKE for pitching nose-down over a drop cliff.
        g_pre = meas.get("ground") or {}
        body_deg_pre = float(meas["body_angle_deg"])
        omega_pre = float(meas.get("omega_deg_s", 0.0))
        sl_u_pre = g_pre.get("terrain_slope_under_deg")
        sl_a_pre = g_pre.get("terrain_slope_ahead_deg")
        fc_pre = g_pre.get("front_clearance_radii")
        rc_pre = g_pre.get("rear_clearance_radii")
        downhill_crest_pre = (
            (sl_u_pre is not None and float(sl_u_pre) <= -8.0)
            or (sl_a_pre is not None and float(sl_a_pre) <= -16.0)
        )
        steep_drop_pre = (
            (sl_u_pre is not None and float(sl_u_pre) <= -12.0)
            or (sl_a_pre is not None and float(sl_a_pre) <= -22.0)
        )
        low_alt_crest_launch = (
            (not bool(g_pre.get("airborne")))
            or (rc_pre is None or float(rc_pre) < 2.2)
        )
        crest_omega_ok_pre = (
            (omega_pre < 100.0 and -18.0 <= body_deg_pre <= 36.0)
            or (steep_drop_pre and omega_pre < 115.0 and -18.0 <= body_deg_pre <= 36.0)
        )
        crest_lip_level_overhang = (
            low_alt_crest_launch
            and crest_omega_ok_pre
            and fc_pre is not None
            and float(fc_pre) >= 0.85
            and downhill_crest_pre
        )
        low_pitch_stalled_bridge = (
            (not bool(g_pre.get("airborne")))
            and self._no_progress_seconds > self.low_progress_stall_grace_seconds
            and (-20.0 <= body_deg_pre <= 36.0)
        )
        gas_pitch_down_recovery = action_int == 1 and (
            (omega_pre <= -40.0 and body_deg_pre <= 45.0)
            or (omega_pre <= -115.0 and body_deg_pre <= 66.0)
            or (crest_omega_ok_pre and downhill_crest_pre)
            or (body_deg_pre < 38.0 and omega_pre < 45.0 and downhill_crest_pre)
            or low_pitch_stalled_bridge
        )
        air_action = 0 if gas_pitch_down_recovery else action_int
        a_info = self.air_tracker.observe(
            meas["body_angle_deg"],
            meas["ground"],
            meas["outcome_observation_captured_at"],
            contiguous=True,
            eligible=not (meas["terminated"] or crest_lip_level_overhang),
            action=air_action,
        )
        r_air = float(a_info.get("reward_air_balance", 0.0))
        # P0-3 fix: match live_training.py:1347-1350 (phase == "touchdown" and penalty > 0.0)
        td_happened = a_info.get("air_balance_phase") == "touchdown"
        td_penalized = float(a_info.get("air_balance_touchdown_penalty") or 0.0) > 1e-9

        # 5b) Optional anti-stagnation and grounded low-speed brake shaping
        # Keeps airborne, wheel-lift, and steep-tilt braking 100% unpenalized while
        # preventing the simulator from teaching reverse/brake loops on planted hills.
        r_low_speed_brake = 0.0
        low_speed_brake_hit = False
        g_info = meas.get("ground") or {}
        sl_u_raw = g_info.get("terrain_slope_under_deg")
        sl_a_raw = g_info.get("terrain_slope_ahead_deg")
        sl_u_stall = float(sl_u_raw) if sl_u_raw is not None else 0.0
        sl_a_stall = float(sl_a_raw) if sl_a_raw is not None else 0.0
        spd_stall = float(meas.get("speed_mps", 0.0))
        steep_wall_reverse_escape = (
            self._no_progress_seconds > 2.0
            and spd_stall < 2.2
            and (
                sl_u_stall >= 28.0
                or (sl_u_stall >= 22.0 and sl_a_stall >= 30.0)
                or sl_a_stall >= 32.0
            )
        )
        # Distinguish "stuck ON the steep wall" (needs BRAKE/reverse into valley) from
        # "backed into the valley behind the wall" (needs FULL GAS launch at high speed!).
        stuck_on_steep_wall = (
            self._no_progress_seconds > 2.0
            and not bool(g_info.get("airborne"))
            and spd_stall < 2.2
            and sl_u_stall >= 22.0
            and (sl_u_stall >= 28.0 or sl_a_stall >= 30.0)
        )
        valley_runup_charge = (
            not bool(g_info.get("airborne"))
            and sl_u_stall <= -5.0
            and sl_a_stall >= 15.0
            and float(meas["body_angle_deg"]) < 30.0
            and float(g_info.get("front_clearance_radii", 0.0)) < 1.2
        )
        if (
            self.grounded_low_speed_brake_cost_per_second > 0.0
            and action_int == 2
            and not meas["terminated"]
            and not bool(g_info.get("airborne"))
            and not steep_wall_reverse_escape
        ):
            spd_mps = float(meas.get("speed_mps", 0.0))
            body_abs = abs(float(meas["body_angle_deg"]))
            fc_r = float(g_info.get("front_clearance_radii", 0.0))
            sl_u = float(g_info.get("terrain_slope_under_deg", 0.0))
            sl_a = float(g_info.get("terrain_slope_ahead_deg", 0.0))
            pvt_d = a_info.get("pitch_vs_terrain_deg")
            planted_slow = spd_mps < 2.2 and body_abs < 62.0 and fc_r < 0.85 and (pvt_d is None or abs(float(pvt_d)) < 15.0)
            uphill_slow_brake = (
                spd_mps < 2.6 and sl_u > 12.0 and body_abs < 62.0 and fc_r < 0.85 and (pvt_d is None or abs(float(pvt_d)) < 15.0)
            )
            steep_crest_lip_brake = (
                spd_mps < 12.0 and sl_u >= 16.0 and sl_a <= -4.0 and body_abs < 62.0 and fc_r < 0.95
                and (pvt_d is None or abs(float(pvt_d)) < 16.0)
            )
            steep_wall_planted_brake = (
                spd_mps < 14.5 and sl_u >= 18.0 and body_abs < 62.0 and fc_r < 0.90
                and (pvt_d is None or abs(float(pvt_d)) < 16.0)
            )
            brake_base = max(self.grounded_low_speed_brake_cost_per_second, self.planted_uphill_coast_cost_per_second)
            if steep_crest_lip_brake:
                r_low_speed_brake = -6.0 * brake_base * control_dt
                low_speed_brake_hit = True
            elif valley_runup_charge:
                # Never brake on the downhill run-up right before a steep wall!
                r_low_speed_brake = -3.5 * brake_base * control_dt
                low_speed_brake_hit = True
            elif steep_wall_planted_brake:
                steep_b_mult = 3.2 if spd_mps < 6.0 else 2.2
                r_low_speed_brake = -steep_b_mult * brake_base * control_dt
                low_speed_brake_hit = True
            elif planted_slow or uphill_slow_brake:
                r_low_speed_brake = -self.grounded_low_speed_brake_cost_per_second * control_dt
                low_speed_brake_hit = True

        # Discourage hesitant COAST when firmly planted on both wheels on an uphill or
        # crawling slowly on flat/uphill; COAST stays 100% free on downhill, fast cruise,
        # or any wheel-lift / pitch excursion.
        r_uphill_coast = 0.0
        if (
            self.planted_uphill_coast_cost_per_second > 0.0
            and action_int in (0, 1)
            and not meas["terminated"]
            and not bool(g_info.get("airborne"))
            and not stuck_on_steep_wall
        ):
            spd_mps = float(meas.get("speed_mps", 0.0))
            body_abs = abs(float(meas["body_angle_deg"]))
            omega_uc = float(meas.get("omega_deg_s", 0.0))
            fc_r = float(g_info.get("front_clearance_radii", 0.0))
            sl_u = float(g_info.get("terrain_slope_under_deg", 0.0))
            sl_a = float(g_info.get("terrain_slope_ahead_deg", 0.0))
            pvt_d = a_info.get("pitch_vs_terrain_deg")
            steep_crest_lip_planted = (
                sl_u >= 16.0
                and sl_a <= -4.0
                and spd_mps < 12.0
                and body_abs < 62.0
                and omega_uc < 90.0
                and fc_r < 0.95
                and (pvt_d is None or abs(float(pvt_d)) < 16.0)
            )
            if action_int == 1:
                if steep_crest_lip_planted and spd_mps < 6.0:
                    r_uphill_coast = 0.55 * self.planted_uphill_coast_cost_per_second * control_dt
            else:
                steep_wall_planted_coast = (
                    sl_u >= 18.0
                    and spd_mps < 14.5
                    and body_abs < 62.0
                    and omega_uc < 90.0
                    and fc_r < 0.90
                    and (pvt_d is None or abs(float(pvt_d)) < 16.0)
                )
                planted_uphill_coast = (
                    sl_u >= 10.0
                    and spd_mps < 9.5
                    and body_abs < 50.0
                    and omega_uc < 90.0
                    and fc_r < 0.85
                    and (pvt_d is None or abs(float(pvt_d)) < 15.0)
                )
                planted_slow_crawl_coast = (
                    sl_u >= 0.0
                    and spd_mps < 4.5
                    and body_abs < 45.0
                    and fc_r < 0.70
                    and (pvt_d is None or abs(float(pvt_d)) < 12.0)
                )
                if steep_crest_lip_planted:
                    r_uphill_coast = -3.6 * self.planted_uphill_coast_cost_per_second * control_dt
                elif valley_runup_charge:
                    r_uphill_coast = -1.8 * self.planted_uphill_coast_cost_per_second * control_dt
                elif steep_wall_planted_coast:
                    steep_mult = 2.2 if spd_mps < 6.0 else 1.4
                    r_uphill_coast = -steep_mult * self.planted_uphill_coast_cost_per_second * control_dt
                elif planted_uphill_coast:
                    r_uphill_coast = -self.planted_uphill_coast_cost_per_second * control_dt
                elif planted_slow_crawl_coast:
                    r_uphill_coast = -0.5 * self.planted_uphill_coast_cost_per_second * control_dt

        # Penalize COAST/BRAKE during active recoverable forward nosedives,
        # rapid nose-down spins (even while body angle is still positive), and
        # downhill crest-drop pitch-overs so GAS arrests forward endo flips early.
        # On steep downhill crest-lip overhangs while moving, apply advantage-neutral
        # shaping (small GAS bonus, mild COAST cost, strong BRAKE penalty) so PPO
        # prefers GAS > COAST >> BRAKE without slowing down before crests.
        r_nosedive_non_gas = 0.0
        if (
            self.nosedive_non_gas_cost_per_second > 0.0
            and not meas["terminated"]
        ):
            body_deg = float(meas["body_angle_deg"])
            omega_deg_s = float(meas.get("omega_deg_s", 0.0))
            spd_nd = float(meas.get("speed_mps", 0.0))
            rc_r = float(g_info.get("rear_clearance_radii", 0.0))
            fc_r = float(g_info.get("front_clearance_radii", 0.0))
            sl_u_nd = g_info.get("terrain_slope_under_deg")
            sl_a_nd = g_info.get("terrain_slope_ahead_deg")
            pvt_d = a_info.get("pitch_vs_terrain_deg")
            active_nosedive = (
                (-85.0 <= body_deg <= -22.0)
                and (
                    (pvt_d is not None and float(pvt_d) <= -10.0)
                    or (rc_r >= 1.15 and fc_r < 1.2)
                )
            )
            rapid_pitch_down = (
                ((-85.0 <= body_deg <= 66.0) and omega_deg_s <= -135.0)
                or ((-85.0 <= body_deg <= 48.0) and omega_deg_s <= -120.0)
                or ((-85.0 <= body_deg <= 35.0) and omega_deg_s <= -80.0)
            )
            crest_drop_pitch_down = (
                (
                    (-22.0 < body_deg <= 26.0 and omega_deg_s <= -30.0)
                    or (26.0 < body_deg <= 42.0 and omega_deg_s <= -45.0)
                )
                and (
                    (sl_a_nd is not None and float(sl_a_nd) <= -12.0)
                    or (sl_u_nd is not None and float(sl_u_nd) <= -10.0)
                )
            )
            steep_drop_nd = (
                (sl_u_nd is not None and float(sl_u_nd) <= -12.0)
                or (sl_a_nd is not None and float(sl_a_nd) <= -22.0)
            )
            crest_lip_overhang = (
                fc_r >= 1.15
                and (-22.0 <= body_deg <= 36.0)
                and (
                    (
                        omega_deg_s < 100.0
                        and (
                            (sl_u_nd is not None and float(sl_u_nd) <= -8.0)
                            or (sl_a_nd is not None and float(sl_a_nd) <= -18.0)
                        )
                    )
                    or (steep_drop_nd and omega_deg_s < 115.0)
                )
            )
            if action_int in (0, 2) and rapid_pitch_down:
                high_ang_slam = body_deg >= 35.0 and omega_deg_s <= -135.0
                mult = (3.8 if high_ang_slam else 2.8) if action_int == 2 else (1.5 if high_ang_slam else 1.0)
                r_nosedive_non_gas = -mult * self.nosedive_non_gas_cost_per_second * control_dt
            elif action_int in (0, 2) and (active_nosedive or crest_drop_pitch_down):
                mult = 2.8 if (action_int == 2 and crest_drop_pitch_down) else (2.0 if action_int == 2 else 1.0)
                r_nosedive_non_gas = -mult * self.nosedive_non_gas_cost_per_second * control_dt
            elif crest_lip_overhang:
                air_clo = bool(g_info.get("airborne"))
                if action_int == 1:
                    if spd_nd >= 2.0:
                        gas_mult = (0.80 if steep_drop_nd else 0.60) if air_clo else (1.10 if steep_drop_nd else 0.95)
                        r_nosedive_non_gas = gas_mult * self.nosedive_non_gas_cost_per_second * control_dt
                elif action_int == 2:
                    brake_mult = (5.80 if steep_drop_nd else 5.20) if air_clo else (6.00 if steep_drop_nd else 5.50)
                    r_nosedive_non_gas = -brake_mult * self.nosedive_non_gas_cost_per_second * control_dt
                else:
                    coast_mult = (0.25 if steep_drop_nd else 0.20) if air_clo else ((0.25 if steep_drop_nd else 0.20) if spd_nd >= 2.0 else 0.45)
                    r_nosedive_non_gas = -coast_mult * self.nosedive_non_gas_cost_per_second * control_dt

        # Symmetric counterpart: penalize passive COAST and pitch-amplifying GAS during
        # true backflip-onset excursions, explosive valley pitch-up kicks, steep-uphill
        # wheelie rises, and premature GAS re-application at extreme pitch (52..115 deg).
        # BRAKE always pays 0.0 (never positive) so PPO never seeks high-pitch states.
        # Never overlaps normal planted +32..+44 deg climbs (fc < 1.35, omega < 160)
        # or downhill crest launches < 45 deg.
        r_backflip_non_brake = 0.0
        if (
            self.backflip_non_brake_cost_per_second > 0.0
            and action_int in (0, 1)
            and not meas["terminated"]
        ):
            body_deg = float(meas["body_angle_deg"])
            omega_deg_s = float(meas.get("omega_deg_s", 0.0))
            fc_bf = float(g_info.get("front_clearance_radii", 0.0))
            air_bf = bool(g_info.get("airborne"))
            sl_u_bf = g_info.get("terrain_slope_under_deg")
            sl_a_bf = g_info.get("terrain_slope_ahead_deg")
            downhill_crest_bf = (
                (sl_u_bf is not None and float(sl_u_bf) <= -8.0)
                or (sl_a_bf is not None and float(sl_a_bf) <= -18.0)
            )
            pvt_d = a_info.get("pitch_vs_terrain_deg")
            extreme_backflip_hold = (
                (72.0 <= body_deg <= 115.0)
                and omega_deg_s >= -45.0
            )
            critical_high_pitch = (
                (62.0 <= body_deg <= 115.0)
                and omega_deg_s >= 0.0
                and (body_deg >= 66.0 or pvt_d is None or float(pvt_d) >= 20.0)
            )
            steep_wheelie_rise = (
                (50.0 <= body_deg <= 115.0)
                and (fc_bf >= 1.35 or air_bf)
                and omega_deg_s >= 15.0
            )
            explosive_pitch_up = (
                (18.0 <= body_deg <= 115.0)
                and (body_deg >= 45.0 or not downhill_crest_bf)
                and omega_deg_s >= 160.0
                and (body_deg + 0.12 * omega_deg_s) >= 58.0
            )
            rapid_pitch_up = (
                (48.0 <= body_deg <= 115.0)
                and omega_deg_s >= 80.0
                and (pvt_d is None or float(pvt_d) >= 20.0)
            )
            air_nose_up = (
                air_bf
                and (42.0 <= body_deg <= 115.0)
                and omega_deg_s >= 35.0
                and (pvt_d is None or float(pvt_d) >= 22.0)
            )
            high_wheelie_no_gas = (
                action_int == 1
                and (52.0 <= body_deg <= 115.0)
                and (fc_bf >= 1.35 or air_bf)
                and omega_deg_s >= (-60.0 if (downhill_crest_bf and body_deg < 68.0) else -120.0)
            )
            if extreme_backflip_hold:
                mult = 3.0 if action_int == 1 else 1.6
                r_backflip_non_brake = -mult * self.backflip_non_brake_cost_per_second * control_dt
            elif steep_wheelie_rise or critical_high_pitch or rapid_pitch_up or air_nose_up:
                mult = 2.4 if action_int == 1 else 1.15
                r_backflip_non_brake = -mult * self.backflip_non_brake_cost_per_second * control_dt
            elif explosive_pitch_up:
                mult = 2.0 if action_int == 1 else 0.85
                r_backflip_non_brake = -mult * self.backflip_non_brake_cost_per_second * control_dt
            elif high_wheelie_no_gas:
                r_backflip_non_brake = -2.4 * self.backflip_non_brake_cost_per_second * control_dt

        r_low_progress = 0.0
        stagnation_hit = False
        if (
            self.low_progress_stall_cost_per_second > 0.0
            and not meas["terminated"]
            and self._no_progress_seconds > self.low_progress_stall_grace_seconds
        ):
            stagnation_hit = True
            body_deg_lp = float(meas["body_angle_deg"])
            body_abs_lp = abs(body_deg_lp)
            fc_lp = float(g_info.get("front_clearance_radii", 0.0))
            planted_stagnant = (
                (not bool(g_info.get("airborne")))
                and (
                    (fc_lp < 1.0 and body_abs_lp < 58.0)
                    or (-20.0 <= body_deg_lp <= 38.0)
                )
            )
            if stuck_on_steep_wall:
                # Phase 1 of reverse-rock-launch: when stalled >2s ON a steep wall (>=22 deg,
                # wall >=28 deg or ahead >=30 deg), reward reversing into the valley and penalize
                # futile wheel-spinning GAS/COAST at 0 m/s.
                if action_int == 2:
                    r_low_progress = 0.90 * self.low_progress_stall_cost_per_second * control_dt
                    lp_mult = 0.0
                else:
                    lp_mult = 2.4 if action_int == 1 else 1.4
            elif action_int == 2 and steep_wall_reverse_escape:
                lp_mult = 0.0
            elif (
                self._no_progress_seconds > 2.0
                and not bool(g_info.get("airborne"))
                and sl_u_stall <= 10.0
                and sl_a_stall >= 18.0
            ):
                # Phase 2 of reverse-rock-launch: once backed into the valley/back-slope behind
                # the wall, reward FULL GAS to build high initial velocity up the wall!
                if action_int == 1:
                    r_low_progress = 0.90 * self.low_progress_stall_cost_per_second * control_dt
                    lp_mult = 0.0
                else:
                    lp_mult = 2.2
            elif planted_stagnant:
                # Action-aware stagnation shaping: GAS escapes planted stalls; COAST/BRAKE sustain them.
                lp_mult = 0.0 if action_int == 1 else (1.8 if action_int == 2 else 1.2)
            else:
                lp_mult = 0.0 if (action_int == 1 and body_deg_lp < 55.0) else 0.25
            rem_lp = max(0.0, self.low_progress_stall_episode_cap - self._low_progress_paid)
            lp_cost = min(rem_lp, lp_mult * self.low_progress_stall_cost_per_second * control_dt)
            if lp_cost > 0.0:
                self._low_progress_paid += lp_cost
                r_low_progress = -lp_cost

        # 6) Terminal penalty (-20.0 on flip or fuel-out)
        terminated = bool(meas["terminated"])
        truncated = (not terminated) and (
            self.sim.state.time_s >= self._episode_time_limit_s
            or dist_m >= (self.terrain.x_max - 25.0)
        )
        r_terminal = self.terminal_penalty if terminated else 0.0

        total_reward = (
            r_progress + r_refuel + r_stall + r_topple + r_air
            + r_low_speed_brake + r_uphill_coast + r_nosedive_non_gas
            + r_backflip_non_brake + r_low_progress + r_terminal
        )

        merged_info = {
            **meas,
            **t_info,
            **a_info,
            "distance_m": dist_m,
            "raw_distance_m": raw_dist_m,
            "refuel_detected": refuel_confirmed,
            "reward_deferred": False,
            "reward_progress": r_progress,
            "reward_terminal": r_terminal,
            "reward_refuel": r_refuel,
            "reward_stall": r_stall,
            "reward_topple_risk": r_topple,
            "reward_air_balance": r_air,
            "reward_low_speed_brake": r_low_speed_brake,
            "reward_uphill_coast": r_uphill_coast,
            "reward_nosedive_non_gas": r_nosedive_non_gas,
            "reward_backflip_non_brake": r_backflip_non_brake,
            "reward_low_progress_stall": r_low_progress,
            "reward": total_reward,
            "truncated": truncated,
        }

        # P1-5 fix: apply realistic live sensor quantization & dropout to telemetry vector
        tel_info = dict(merged_info)
        if self.telemetry_noise:
            tel_info["distance_m"] = float(math.floor(dist_m))
            if self._rng.random() < 0.012:
                tel_info["distance_m"] = None
            if self._rng.random() < 0.013:
                tel_info["fuel_fraction"] = None
            pose_drop_p = (0.025 if abs(meas["body_angle_deg"]) > 65.0 else 0.012) if self.telemetry_dim == TELEMETRY_V9_DIM else (0.12 if abs(meas["body_angle_deg"]) > 65.0 else 0.05)
            if self._rng.random() < pose_drop_p:
                tel_info["body_angle_deg"] = None
            min_c_val = tel_info.get("min_wheel_clearance_radii")
            ground_drop_p = 0.015 if self.telemetry_dim == TELEMETRY_V9_DIM else 0.07
            if self._rng.random() < ground_drop_p or (min_c_val is not None and min_c_val > 5.0):
                tel_info["ground_valid"] = False
            else:
                if min_c_val is not None and min_c_val < 0.5:
                    tel_info["min_wheel_clearance_radii"] = float(min_c_val + self._rng.gauss(0.20, 0.09))
                for ckey in ("front_clearance_radii", "rear_clearance_radii"):
                    cval = tel_info.get(ckey)
                    if cval is not None and cval < 0.5:
                        tel_info[ckey] = float(cval + self._rng.gauss(0.15, 0.08))
                if tel_info.get("terrain_slope_under_deg") is not None:
                    tel_info["terrain_slope_under_deg"] = float(tel_info["terrain_slope_under_deg"] + self._rng.gauss(0.0, 2.8))
                if tel_info.get("terrain_slope_ahead_deg") is not None:
                    tel_info["terrain_slope_ahead_deg"] = float(tel_info["terrain_slope_ahead_deg"] + self._rng.gauss(0.0, 3.2))

        self.last_telemetry = self.telemetry_tracker.update(action_int, tel_info)

        em = self._episode_metrics
        em["steps"] += 1
        em["episode_return"] += total_reward
        em["reward_progress"] += r_progress
        em["reward_terminal"] += r_terminal
        em["reward_refuel"] += r_refuel
        em["reward_stall"] += r_stall
        em["reward_topple_risk"] += r_topple
        em["reward_air_balance"] += r_air
        wl_pen = float(a_info.get("wheel_lift_throttle_penalty") or 0.0)
        if wl_pen > 0.0:
            em["wheel_lift_throttle_penalty_sum"] += wl_pen
            em["wheel_lift_throttle_steps"] += 1
        if low_speed_brake_hit:
            em["low_speed_brake_steps"] += 1
        if stagnation_hit:
            em["stagnation_steps"] += 1
        if td_happened:
            em["air_touchdown_events"] += 1
        if td_penalized:
            em["air_touchdown_penalties"] += 1
        if refuel_confirmed:
            em["refuels"] += 1
        em["action_counts"][action_int] += 1
        if dist_m > em["max_distance_m"]:
            em["max_distance_m"] = dist_m
        if terminated:
            em["termination_cause"] = meas["termination_cause"]
        elif truncated:
            em["termination_cause"] = "truncated"

        merged_info["episode_summary"] = dict(em)
        self.last_info = merged_info
        return self.last_telemetry.copy(), float(total_reward), terminated, truncated, merged_info
