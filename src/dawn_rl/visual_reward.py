"""Conservative, optional HCR visual reward terms with explicit provenance.

Body angle is never scored against zero. Optional bounded posture costs require
prolonged measured stagnation or sustained high tilt rotating toward inversion.
Missing evidence contributes no new reward and breaks its temporal streak.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import math
import time


@dataclass(frozen=True)
class PreparedVisualMeasurement:
    """Pure measurements bound to one shaper and one immutable source frame."""

    owner: object
    pixels: object
    identity: tuple
    fuel: dict
    pose: dict
    elapsed_ms: float


@dataclass(frozen=True)
class VisualRewardConfig:
    refuel_bonus: float = 1.0
    stall_cost_per_second: float = 0.05
    stall_grace_seconds: float = 3.0
    stall_episode_cap: float = 2.0
    near_vertical_degrees: float = 80.0
    max_sample_gap_seconds: float = 0.25
    pending_refuel_seconds: float = 4.0
    topple_cost_per_second: float = 0.0
    topple_tilt_degrees: float = 65.0
    topple_sustain_seconds: float = 0.15
    topple_min_rotation_degrees: float = 14.0
    topple_incident_cap: float = 0.5
    topple_episode_cap: float = 1.0
    topple_detector_version: int = 1
    topple_eligibility_version: int = 1
    air_balance_cost_per_second: float = 0.0
    air_balance_deadband_deg: float = 22.0
    air_balance_scale_deg: float = 55.0
    air_balance_episode_cap: float = 6.0
    landing_impact_cost_scale: float = 0.0
    landing_deadband_deg: float = 22.0
    landing_scale_deg: float = 45.0
    landing_min_air_seconds: float = 0.20
    wheel_lift_throttle_cost_per_second: float = 0.0
    wheel_lift_clearance_deadband_radii: float = 1.15
    wheel_lift_clearance_scale_radii: float = 2.5
    pose_detector_version: int = 1
    driving_reward_version: int = 1
    motion_stall_cost_per_second: float = 0.08
    motion_stall_grace_seconds: float = 2.0
    inverted_cost_per_second: float = 0.12
    inverted_grace_seconds: float = 1.0
    inverted_degrees: float = 140.0
    recovery_bonus: float = 0.1
    recovery_episode_cap: float = 0.2
    recovery_min_new_progress_m: float = 2.0
    stable_landing_bonus: float = 0.0
    stable_landing_episode_cap: float = 0.5
    stationary_inversion_seconds: float = 0.0
    uphill_rollback_cost_per_second: float = 0.0
    rapid_lift_cost_per_second: float = 0.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number")
        if type(self.pose_detector_version) is not int or self.pose_detector_version not in (1, 2):
            raise ValueError('unknown pose detector version')
        if type(self.driving_reward_version) is not int or self.driving_reward_version not in (1, 2):
            raise ValueError("unknown driving reward version")
        if not 90 < self.inverted_degrees <= 180 or self.recovery_min_new_progress_m <= 0:
            raise ValueError("inverted angle must exceed 90 and recovery progress must be positive")
        if self.motion_stall_grace_seconds <= 0 or self.inverted_grace_seconds <= 0:
            raise ValueError("driving confirmation grace must be positive")
        if self.uphill_rollback_cost_per_second and (self.pose_detector_version != 2 or self.driving_reward_version != 2):
            raise ValueError('uphill rollback requires Trophy v2 and driving v2')
        if self.rapid_lift_cost_per_second and (self.pose_detector_version != 2 or self.driving_reward_version != 2):
            raise ValueError('rapid lift requires Trophy v2 and driving v2')
        if self.stationary_inversion_seconds and (self.stationary_inversion_seconds < 1
                or self.pose_detector_version != 2 or self.driving_reward_version != 2):
            raise ValueError('stationary inversion requires Trophy v2 and at least one second of evidence')
        if self.stable_landing_bonus and (self.driving_reward_version != 2 or not self.landing_impact_cost_scale):
            raise ValueError('stable landing credit requires driving v2 and landing impact measurement')
        if not 0 < self.near_vertical_degrees <= 180:
            raise ValueError("near_vertical_degrees must be in (0, 180]")
        if self.max_sample_gap_seconds <= 0 or self.pending_refuel_seconds <= 0:
            raise ValueError("visual reward time bounds must be positive")
        if not 0 < self.topple_tilt_degrees < 180:
            raise ValueError("topple tilt must be in (0, 180)")
        if self.topple_sustain_seconds <= 0 or not 0 < self.topple_min_rotation_degrees <= 90:
            raise ValueError("topple confirmation needs positive duration and rotation")
        if type(self.topple_detector_version) is not int or self.topple_detector_version not in (1, 2, 3):
            raise ValueError("unknown topple detector version")
        if (type(self.topple_eligibility_version) is not int
                or self.topple_eligibility_version not in (1, 2)
                or self.topple_eligibility_version == 2 and self.topple_detector_version != 3):
            raise ValueError("topple eligibility version two requires detector three")
        if not 0 < self.air_balance_deadband_deg < 180 or not 0 < self.air_balance_scale_deg <= 180:
            raise ValueError("air balance angle bounds must be in (0, 180)")
        if not 0 < self.landing_deadband_deg < 180 or not 0 < self.landing_scale_deg <= 180:
            raise ValueError("landing angle bounds must be in (0, 180)")
        if self.landing_min_air_seconds <= 0:
            raise ValueError("landing_min_air_seconds must be positive")
        if self.wheel_lift_clearance_scale_radii <= 0:
            raise ValueError("wheel_lift_clearance_scale_radii must be positive")


class ToppleRiskTracker:
    """Small source-time cost; accepted image poses are not contact estimates.

    Version one uses three consecutive accepted high-tilt poses. Version two
    accumulates a scalar excursion and retains a confirmed incident until
    measured recovery. Wrapped jumps above45 degrees or360deg/s abstain.
    These bounds reject ambiguous pose flips; they are not physical limits.
    No unobserved interval or past confirmation interval is charged later.

    Version three measures signed, unwrapped rotation relative to the incident
    anchor. Recovery requires actual reversal or a measured upright image
    orientation; continuing through +/-180 degrees is not a reversal. This is
    relative angular motion, not terrain-relative attitude or wheel contact.
    """

    def __init__(self, config: VisualRewardConfig):
        self.config = config
        self.reset()

    def reset(self):
        self.episode_paid = 0.0
        self.break_streak()

    def break_streak(self):
        self.samples = deque(maxlen=3)
        self.started = None
        self.incident_paid = 0.0
        self._excursion_last = None
        self._excursion_anchor = 0.0
        self._excursion_peak = 0.0
        self._excursion_count = 0
        self._excursion_confirmed = False
        self._relative_anchor = 0.0
        self._relative_rotation = 0.0
        self._relative_peak = 0.0
        self._relative_direction = 0
        self._relative_incident_confirmed = False
        self._relative_incident_direction = 0

    def observe(self, angle, timestamp, *, contiguous, eligible):
        if self.config.topple_detector_version == 3:
            return self._observe_relative(angle, timestamp, contiguous=contiguous, eligible=eligible)
        if self.config.topple_detector_version == 2:
            return self._observe_excursion(angle, timestamp, contiguous=contiguous, eligible=eligible)
        info = dict(reward_topple_risk=0.0, topple_risk_confirmed=False,
                    topple_detector_version=1,
                    topple_risk_dt_seconds=0.0, topple_risk_sustained_seconds=0.0,
                    topple_risk_sample_count=0, topple_risk_outward_degrees=0.0,
                    topple_risk_outward_rate_deg_s=0.0, topple_risk_charged_seconds=0.0)
        cfg = self.config
        if not contiguous:
            self.break_streak()
        if (not eligible or angle is None or cfg.topple_cost_per_second == 0
                or abs(angle) < cfg.topple_tilt_degrees):
            self.break_streak()
        else:
            dt = timestamp-self.samples[-1][0] if self.samples else 0.0
            if self.samples:
                previous = self.samples[-1][1]
                wrapped = (angle-previous+180.0) % 360.0-180.0
                if (dt <= 0 or dt > cfg.max_sample_gap_seconds
                        or abs(angle) <= abs(previous)
                        or abs(wrapped) > 45.0 or abs(wrapped)/dt > 360.0):
                    self.break_streak()
                    dt = 0.0
            if not self.samples:
                self.started = timestamp
            self.samples.append((timestamp, angle))
            duration = timestamp-self.started
            span = timestamp-self.samples[0][0]
            rotation = abs(angle)-abs(self.samples[0][1])
            confirmed = (len(self.samples) == 3 and span >= cfg.topple_sustain_seconds
                         and rotation >= cfg.topple_min_rotation_degrees)
            charged = (min(dt, max(0.0, duration-cfg.topple_sustain_seconds)
                           - max(0.0, duration-dt-cfg.topple_sustain_seconds))
                       if confirmed else 0.0)
            cost = min(charged*cfg.topple_cost_per_second,
                       max(0.0, cfg.topple_incident_cap-self.incident_paid),
                       max(0.0, cfg.topple_episode_cap-self.episode_paid))
            self.incident_paid += cost
            self.episode_paid += cost
            info.update(reward_topple_risk=-cost, topple_risk_confirmed=confirmed,
                        topple_risk_dt_seconds=dt, topple_risk_sustained_seconds=duration,
                        topple_risk_sample_count=len(self.samples),
                        topple_risk_outward_degrees=rotation,
                        topple_risk_outward_rate_deg_s=rotation/span if span > 0 else 0.0,
                        topple_risk_charged_seconds=charged)
        info.update(topple_penalty_incident_total=self.incident_paid,
                    topple_penalty_episode_total=self.episode_paid)
        return info

    def _break_relative_evidence(self, *, recovered=False):
        """Unknown intervals cannot buy another incident allowance.

        Only a measured recovery (or the explicit episode reset) starts a new
        incident budget. Evidence is still discarded on every discontinuity.
        Versions one and two deliberately retain their historical semantics.
        """
        retained = (self.incident_paid, self._relative_incident_confirmed,
                    self._relative_incident_direction)
        self.break_streak()
        if not recovered:
            (self.incident_paid, self._relative_incident_confirmed,
             self._relative_incident_direction) = retained

    def _observe_relative(self, angle, timestamp, *, contiguous, eligible):
        """Version three: directional excursion in an unwrapped angle frame.

        Entry requires the same qualified high tilt as v2. The anchor's sign
        chooses the outward direction. Each accepted wrapped increment updates
        signed relative rotation; peak outward rotation is measured from that
        anchor, so a continuing roll through inversion cannot create a false
        drawdown. A 10-degree reversal ends a confirmed incident; a greater
        than 5-degree reversal ends an unconfirmed candidate. A qualified
        image orientation below 60 degrees also ends the incident, including
        a completed roll, without claiming physical contact or safe terrain.

        The recovery interval is never charged. Gaps, missing evidence and
        ambiguous increments discard temporal evidence without resetting the
        incident/episode allowance, incident direction, or confirmed recovery
        threshold. A new qualifying chain must confirm again before charging.
        Its relative rotation starts at zero: no motion is inferred across the
        gap. Freshly observed recovery still uses the retained incident's
        direction and 10-degree reversal threshold, even before reconfirmation.
        """
        cfg = self.config
        info = dict(
            reward_topple_risk=0.0, topple_detector_version=3,
            topple_risk_confirmed=False, topple_risk_persisting=False,
            topple_risk_dt_seconds=0.0, topple_risk_sustained_seconds=0.0,
            topple_risk_sample_count=0, topple_risk_outward_degrees=0.0,
            topple_risk_outward_rate_deg_s=0.0, topple_risk_charged_seconds=0.0,
            topple_risk_anchor_angle_deg=0.0, topple_risk_peak_angle_deg=0.0,
            topple_risk_anchor_signed_angle_deg=0.0,
            topple_risk_relative_rotation_deg=0.0, topple_risk_rotation_direction=0,
            topple_risk_peak_outward_degrees=0.0, topple_risk_reversal_degrees=0.0,
            topple_risk_wrapped_delta_deg=0.0,
            topple_risk_recovery_reason=None, topple_risk_break_reason=None,
        )

        def finish():
            info.update(topple_penalty_incident_total=self.incident_paid,
                        topple_penalty_episode_total=self.episode_paid,
                        topple_risk_incident_confirmed=self._relative_incident_confirmed,
                        topple_risk_incident_direction=self._relative_incident_direction)
            return info

        if type(contiguous) is not bool or type(eligible) is not bool:
            raise ValueError("topple evidence flags must be explicit booleans")
        reason = None
        if not eligible:
            reason = "ineligible"
        elif cfg.topple_cost_per_second == 0:
            reason = "disabled"
        elif type(timestamp) not in (int, float) or not math.isfinite(timestamp) or timestamp < 0:
            reason = "invalid_timestamp"
        elif angle is None:
            reason = "missing_pose"
        elif type(angle) not in (int, float) or not math.isfinite(angle) or not -180 <= angle <= 180:
            reason = "invalid_pose"
        if reason is not None:
            self._break_relative_evidence()
            info["topple_risk_break_reason"] = reason
            return finish()

        angle, timestamp = float(angle), float(timestamp)
        if not contiguous:
            self._break_relative_evidence()
            info["topple_risk_break_reason"] = "context"

        dt = wrapped = rate = 0.0
        if self._excursion_last is not None:
            previous_time, previous_angle = self._excursion_last
            dt = timestamp - previous_time
            wrapped = (angle - previous_angle + 180.0) % 360.0 - 180.0
            if dt <= 0 or dt > cfg.max_sample_gap_seconds:
                self._break_relative_evidence()
                info["topple_risk_break_reason"] = "time_gap"
                dt = wrapped = 0.0
            elif abs(wrapped) > 45.0 or abs(wrapped) / dt > 360.0:
                self._break_relative_evidence()
                info["topple_risk_break_reason"] = "ambiguous_jump"
                dt = wrapped = 0.0
            else:
                self._relative_rotation += wrapped
                outward = self._relative_direction * self._relative_rotation
                reversal = max(0.0, self._relative_peak - outward)
                recovered = (reversal >= 10.0 if self._relative_incident_confirmed else reversal > 5.0)
                if recovered:
                    self._break_relative_evidence(recovered=True)
                    info["topple_risk_recovery_reason"] = "relative_reversal"
                    dt = wrapped = 0.0
                else:
                    rate = self._relative_direction * wrapped / dt

        # A qualified upright image can stop the incident without inferring
        # wheel contact. Do not let the very sample that broke provenance or
        # violated motion bounds erase the incident budget as "recovery".
        if abs(angle) < 60.0:
            had_incident = self.started is not None or self._relative_incident_confirmed
            measured_recovery = info["topple_risk_break_reason"] is None
            self._break_relative_evidence(recovered=measured_recovery)
            if had_incident and measured_recovery:
                info["topple_risk_recovery_reason"] = "upright_orientation"
            return finish()

        if self.started is not None and not self._excursion_confirmed and abs(angle) < cfg.topple_tilt_degrees:
            self._break_relative_evidence()
            info["topple_risk_break_reason"] = "below_entry"
            dt = wrapped = rate = 0.0

        if self._excursion_last is None and abs(angle) >= cfg.topple_tilt_degrees:
            self.started = timestamp
            self._relative_anchor = angle
            self._relative_direction = (self._relative_incident_direction
                                        if self._relative_incident_confirmed
                                        else (1 if angle > 0 else -1))
            self._relative_rotation = self._relative_peak = 0.0

        if self.started is None:
            return finish()

        was_confirmed = self._excursion_confirmed
        self._excursion_count += 1
        signed_outward = self._relative_direction * self._relative_rotation
        self._relative_peak = max(self._relative_peak, signed_outward)
        duration = timestamp - self.started
        outward = max(0.0, signed_outward)
        self._excursion_confirmed = (was_confirmed or (
            self._excursion_count >= 3 and duration >= cfg.topple_sustain_seconds
            and outward >= cfg.topple_min_rotation_degrees
        ))
        if self._excursion_confirmed:
            self._relative_incident_confirmed = True
            self._relative_incident_direction = self._relative_direction
        charged = dt if was_confirmed else 0.0
        cost = min(charged * cfg.topple_cost_per_second,
                   max(0.0, cfg.topple_incident_cap - self.incident_paid),
                   max(0.0, cfg.topple_episode_cap - self.episode_paid))
        self.incident_paid += cost
        self.episode_paid += cost
        self._excursion_last = (timestamp, angle)
        info.update(
            reward_topple_risk=-cost,
            topple_risk_confirmed=self._excursion_confirmed,
            topple_risk_persisting=was_confirmed,
            topple_risk_dt_seconds=dt, topple_risk_sustained_seconds=duration,
            topple_risk_sample_count=self._excursion_count,
            topple_risk_outward_degrees=outward, topple_risk_outward_rate_deg_s=rate,
            topple_risk_charged_seconds=charged,
            topple_risk_anchor_angle_deg=abs(self._relative_anchor),
            topple_risk_peak_angle_deg=abs(self._relative_anchor) + self._relative_peak,
            topple_risk_anchor_signed_angle_deg=self._relative_anchor,
            topple_risk_relative_rotation_deg=self._relative_rotation,
            topple_risk_rotation_direction=self._relative_direction,
            topple_risk_peak_outward_degrees=self._relative_peak,
            topple_risk_reversal_degrees=max(0.0, self._relative_peak - signed_outward),
            topple_risk_wrapped_delta_deg=wrapped,
        )
        return finish()

    def _observe_excursion(self, angle, timestamp, *, contiguous, eligible):
        """Version two retains a bounded scalar excursion, not a pose window.

        A confirmed excursion remains active through a flat pose or a small
        inward correction. It charges only newly observed intervals *after*
        confirmation. Recovery, missing evidence and ambiguous jumps end the
        incident; none of those breaks reset the episode cap. This is measured
        posture risk, with no inferred wheel contact or airborne state.
        """
        cfg = self.config
        info = dict(reward_topple_risk=0.0, topple_detector_version=2,
                    topple_risk_confirmed=False, topple_risk_persisting=False,
                    topple_risk_dt_seconds=0.0, topple_risk_sustained_seconds=0.0,
                    topple_risk_sample_count=0, topple_risk_outward_degrees=0.0,
                    topple_risk_outward_rate_deg_s=0.0, topple_risk_charged_seconds=0.0,
                    topple_risk_anchor_angle_deg=0.0, topple_risk_peak_angle_deg=0.0)
        if not contiguous:
            self.break_streak()
        if not eligible or angle is None or cfg.topple_cost_per_second == 0:
            self.break_streak()
        else:
            absolute = abs(angle)
            dt = 0.0
            rate = 0.0
            if self._excursion_last is not None:
                previous_time, previous_angle = self._excursion_last
                dt = timestamp-previous_time
                wrapped = (angle-previous_angle+180.0) % 360.0-180.0
                drawdown = self._excursion_peak-absolute
                broken = (dt <= 0 or dt > cfg.max_sample_gap_seconds
                          or abs(wrapped) > 45.0 or abs(wrapped)/dt > 360.0)
                recovered = ((absolute < 60.0 or drawdown >= 10.0)
                             if self._excursion_confirmed else
                             (absolute < cfg.topple_tilt_degrees or drawdown > 5.0))
                if broken or recovered:
                    self.break_streak()
                    dt = 0.0
                else:
                    rate = (absolute-abs(previous_angle))/dt
            if self._excursion_last is None and absolute >= cfg.topple_tilt_degrees:
                self.started = timestamp
                self._excursion_anchor = self._excursion_peak = absolute
                self._excursion_count = 0
            if self.started is not None:
                was_confirmed = self._excursion_confirmed
                self._excursion_count += 1
                self._excursion_peak = max(self._excursion_peak, absolute)
                duration = timestamp-self.started
                outward = max(0.0, absolute-self._excursion_anchor)
                self._excursion_confirmed = (was_confirmed or
                    (self._excursion_count >= 3 and duration >= cfg.topple_sustain_seconds
                     and outward >= cfg.topple_min_rotation_degrees))
                # The confirmation interval is deliberately not backfilled.
                charged = dt if was_confirmed else 0.0
                cost = min(charged*cfg.topple_cost_per_second,
                           max(0.0, cfg.topple_incident_cap-self.incident_paid),
                           max(0.0, cfg.topple_episode_cap-self.episode_paid))
                self.incident_paid += cost
                self.episode_paid += cost
                self._excursion_last = (timestamp, angle)
                info.update(reward_topple_risk=-cost,
                            topple_risk_confirmed=self._excursion_confirmed,
                            topple_risk_persisting=was_confirmed,
                            topple_risk_dt_seconds=dt,
                            topple_risk_sustained_seconds=duration,
                            topple_risk_sample_count=self._excursion_count,
                            topple_risk_outward_degrees=outward,
                            topple_risk_outward_rate_deg_s=rate,
                            topple_risk_charged_seconds=charged,
                            topple_risk_anchor_angle_deg=self._excursion_anchor,
                            topple_risk_peak_angle_deg=self._excursion_peak)
        info.update(topple_penalty_incident_total=self.incident_paid,
                    topple_penalty_episode_total=self.episode_paid)
        return info


class AirBalanceTracker:
    """Strictly causal takeoff, mid-air, and touchdown balance cost tracker.

    Never penalizes grounded hill climbing where both wheels touch the terrain.
    Scores vehicle pitch relative to measured terrain slope (blending ahead and
    under-vehicle slopes while airborne) and rewards corrective angular motion
    by sharply reducing cost when spin opposes the pitch error.
    """

    def __init__(self, config: VisualRewardConfig):
        self.config = config
        self.reset()

    def __eq__(self, other):
        return type(self) is type(other) and vars(self) == vars(other)

    def reset(self):
        self.episode_paid = 0.0
        self.touchdown_events = 0
        self.break_streak()

    def break_streak(self):
        self._lift_pose = None
        self._clear_balance()

    def _clear_balance(self):
        self._last_time = None
        self._last_angle = None
        self._last_clearance = None
        self._was_airborne = False
        self._air_time_s = 0.0
        self._last_air_pitch_err = None

    @staticmethod
    def _finite_opt(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None

    def _rapid_lift_cost(self, angle, ground, timestamp, contiguous, action):
        # A missing slope breaks the landing history, not the measured pitch rate.
        previous = self._lift_pose
        self._lift_pose = (timestamp, angle)
        if (not contiguous or previous is None or type(action) is not int or action != 1
                or not 25 <= angle <= 80 or not isinstance(ground, dict)
                or ground.get('ground_valid') is not True or ground.get('airborne') is not False
                or ground.get('single_wheel_contact') is not True):
            return 0.
        dt = timestamp - previous[0]
        if not 0 < dt <= self.config.max_sample_gap_seconds or not 90 <= (angle - previous[1]) / dt <= 360:
            return 0.
        front = self._finite_opt(ground.get('front_clearance_radii'))
        rear = self._finite_opt(ground.get('rear_clearance_radii'))
        if (front is None or rear is None or front <= 2.5 or not -.15 <= rear <= .55
                or self._finite_opt(ground.get('min_wheel_clearance_radii')) != rear):
            return 0.
        under = self._finite_opt(ground.get('terrain_slope_under_deg'))
        ahead = self._finite_opt(ground.get('terrain_slope_ahead_deg'))
        if any(slope is not None and slope >= 15 and angle - slope < 12 for slope in (under, ahead)):
            return 0.
        if angle < 28 and ((under is not None and under <= -10) or (ahead is not None and ahead <= -14)):
            return 0.
        return dt * self.config.rapid_lift_cost_per_second

    def observe(self, angle, ground, timestamp, *, contiguous, eligible, action=None):
        cfg = self.config
        info = {
            "reward_air_balance": 0.0,
            "air_balance_penalty_episode_total": self.episode_paid,
            "air_balance_touchdown_penalty": 0.0,
            "air_balance_touchdown_error_deg": None,
            "wheel_lift_throttle_penalty": 0.0,
            "air_balance_phase": "unknown",
            "ground_valid": False,
            "airborne": False,
            "single_wheel_contact": False,
            "rear_clearance_radii": None,
            "front_clearance_radii": None,
            "min_wheel_clearance_radii": None,
            "clearance_rate_radii_s": None,
            "air_time_seconds": 0.0,
            "terrain_slope_under_deg": None,
            "terrain_slope_ahead_deg": None,
            "pitch_vs_terrain_deg": None,
        }
        valid_time = (not isinstance(timestamp, bool) and isinstance(timestamp, (int, float))
                      and math.isfinite(timestamp) and timestamp >= 0.0)
        valid_angle = (not isinstance(angle, bool) and isinstance(angle, (int, float))
                       and math.isfinite(angle) and -180.0 <= angle <= 180.0)
        g_valid = isinstance(ground, dict) and ground.get("ground_valid") is True
        if not valid_time or not valid_angle:
            self.break_streak()
            return info

        timestamp = float(timestamp)
        angle = float(angle)
        rapid_cost = 0.
        if cfg.rapid_lift_cost_per_second:
            if eligible is not True:
                self.break_streak()
                return info
            rapid_cost = self._rapid_lift_cost(angle, ground, timestamp, contiguous, action)
        if not g_valid:
            self._clear_balance()
            return info
        rear_c = self._finite_opt(ground.get("rear_clearance_radii"))
        front_c = self._finite_opt(ground.get("front_clearance_radii"))
        min_c = self._finite_opt(ground.get("min_wheel_clearance_radii"))
        if rear_c is not None and rear_c < -0.5:
            rear_c = 0.0
        if front_c is not None and front_c < -0.5:
            front_c = 0.0
        if min_c is not None and min_c < -0.5:
            min_c = 0.0
        s_under = self._finite_opt(ground.get("terrain_slope_under_deg"))
        s_ahead = self._finite_opt(ground.get("terrain_slope_ahead_deg"))
        if min_c is None:
            self._clear_balance()
            return info

        if cfg.pose_detector_version == 2:
            # A lone tire, or an inverted truck on its roof, cannot establish flight.
            if (rear_c is None or front_c is None or (s_under is None and s_ahead is None)
                    or (min_c >= 0.65 and ground.get('airborne') is not True)):
                self._clear_balance()
                info.update(ground_valid=True, rear_clearance_radii=rear_c, front_clearance_radii=front_c,
                            min_wheel_clearance_radii=min_c, terrain_slope_under_deg=s_under,
                            terrain_slope_ahead_deg=s_ahead)
                if rapid_cost:
                    cost = min(rapid_cost, max(0., cfg.air_balance_episode_cap - self.episode_paid))
                    self.episode_paid += cost
                    info.update(reward_air_balance=-cost, wheel_lift_throttle_penalty=cost,
                                air_balance_penalty_episode_total=self.episode_paid)
                return info
        airborne = bool(ground.get("airborne")) or min_c >= 0.65
        single_wheel = bool(ground.get("single_wheel_contact"))
        if not contiguous:
            self._clear_balance()

        dt = 0.0
        ang_vel = None
        clearance_rate = None
        if self._last_time is not None:
            dt = timestamp - self._last_time
            if 0.0 < dt <= cfg.max_sample_gap_seconds:
                if self._last_angle is not None:
                    wrapped = (angle - self._last_angle + 180.0) % 360.0 - 180.0
                    if abs(wrapped) <= 60.0 and abs(wrapped) / dt <= 480.0:
                        ang_vel = wrapped / dt
                if self._last_clearance is not None:
                    clearance_rate = (min_c - self._last_clearance) / dt
            else:
                self._clear_balance()
                dt = 0.0

        # Target slope: blend upcoming landing hill when airborne; use slope
        # directly beneath the vehicle while grounded or single-wheel.
        if airborne:
            if s_ahead is not None and s_under is not None:
                target_slope = 0.65 * s_ahead + 0.35 * s_under
            elif s_ahead is not None:
                target_slope = s_ahead
            elif s_under is not None:
                target_slope = s_under
            else:
                target_slope = 0.0
        else:
            if s_under is not None:
                target_slope = s_under
            elif s_ahead is not None:
                target_slope = s_ahead
            else:
                target_slope = 0.0

        pitch_err = (angle - target_slope + 180.0) % 360.0 - 180.0
        prev_was_airborne = self._was_airborne
        prev_air_time = self._air_time_s
        prev_air_pitch_err = self._last_air_pitch_err

        if airborne:
            self._air_time_s = prev_air_time + dt if (prev_was_airborne and dt > 0.0) else 0.0
        else:
            self._air_time_s = 0.0

        is_touchdown = prev_was_airborne and (not airborne) and min_c <= 0.55
        if is_touchdown:
            phase = "touchdown"
        elif airborne:
            if (not prev_was_airborne) or (clearance_rate is not None and clearance_rate > 1.0):
                phase = "outgoing"
            elif clearance_rate is not None and clearance_rate < -1.0:
                phase = "incoming"
            else:
                phase = "airborne"
        elif single_wheel and clearance_rate is not None and clearance_rate > 0.5:
            phase = "outgoing"
        else:
            phase = "grounded"

        continuous_cost = 0.0
        touchdown_cost = 0.0
        wheel_lift_cost = 0.0
        touchdown_err = None
        enabled = (cfg.air_balance_cost_per_second > 0.0
                   or cfg.landing_impact_cost_scale > 0.0
                   or cfg.wheel_lift_throttle_cost_per_second > 0.0
                   or cfg.rapid_lift_cost_per_second > 0.0)
        if eligible and enabled:
            if (airborne or single_wheel) and dt > 0.0 and cfg.air_balance_cost_per_second > 0.0:
                pitch_excess = max(0.0, min(1.0, (abs(pitch_err) - cfg.air_balance_deadband_deg) / cfg.air_balance_scale_deg))
                launch_spin_excess = 0.0
                if ((phase == "outgoing" or single_wheel) and ang_vel is not None
                        and abs(ang_vel) > 90.0 and (pitch_err * ang_vel > 0.0 or abs(pitch_err) < 10.0)):
                    launch_spin_excess = 0.5 * min(1.0, (abs(ang_vel) - 90.0) / 180.0)
                severity = min(1.25, pitch_excess + launch_spin_excess)
                if severity > 0.0:
                    spin_mult = 1.0
                    if ang_vel is not None and abs(pitch_err) >= 10.0:
                        if pitch_err * ang_vel > 0.0 and abs(ang_vel) >= 20.0:
                            spin_mult = 2.0
                        elif pitch_err * ang_vel < 0.0 and abs(ang_vel) >= 20.0:
                            spin_mult = 0.35
                    phase_mult = (1.5 if phase == "incoming" else
                                  1.25 if phase == "outgoing" else
                                  1.0 if phase == "airborne" else 0.85)
                    continuous_cost = dt * cfg.air_balance_cost_per_second * severity * spin_mult * phase_mult

            if dt > 0.0 and cfg.wheel_lift_throttle_cost_per_second > 0.0 and action in (1, 2):
                # Wheel-lift throttle gate: penalize pitch-amplifying pedal (GAS on
                # front-wheel lift, BRAKE on rear-wheel lift) before large angles build.
                # Releasing to COAST (0) or applying counter-torque immediately pays 0.0.
                # Do not penalize GAS on downhill crest drops where terrain falls away
                # under the nose while body pitch is still low (<16 deg); braking or
                # coasting there pitches the car nose-down into trough endo flips.
                deadband = cfg.wheel_lift_clearance_deadband_radii
                scale = cfg.wheel_lift_clearance_scale_radii
                downhill_crest_drop = (
                    angle < 28.0
                    and (
                        (s_under is not None and s_under <= -10.0)
                        or (s_ahead is not None and s_ahead <= -14.0)
                    )
                )
                # Do not penalize GAS on planted climbs aligned with steep slopes (pitch_err < 12 deg)
                # even if large-tire suspension travel raises front_c slightly above deadband.
                aligned_climb = (s_under is not None and s_under >= 15.0 and pitch_err < 12.0)
                if (action == 1 and not downhill_crest_drop and not aligned_climb
                        and front_c is not None and front_c > deadband
                        and (rear_c is None or front_c > rear_c + 0.35)):
                    excess = min(1.0, (front_c - deadband) / scale)
                    wheel_lift_cost = dt * cfg.wheel_lift_throttle_cost_per_second * excess
                elif (action == 2 and rear_c is not None and rear_c > deadband
                        and (front_c is None or rear_c > front_c + 0.35)):
                    excess = min(1.0, (rear_c - deadband) / scale)
                    wheel_lift_cost = dt * cfg.wheel_lift_throttle_cost_per_second * excess

            wheel_lift_cost = max(wheel_lift_cost, rapid_cost)

            if is_touchdown and prev_air_time >= cfg.landing_min_air_seconds and cfg.landing_impact_cost_scale > 0.0:
                self.touchdown_events += 1
                err_candidates = [abs(pitch_err)]
                if prev_air_pitch_err is not None:
                    err_candidates.append(abs(prev_air_pitch_err))
                touchdown_err = max(err_candidates)
                if touchdown_err > cfg.landing_deadband_deg:
                    touchdown_cost = cfg.landing_impact_cost_scale * min(
                        1.0, (touchdown_err - cfg.landing_deadband_deg) / cfg.landing_scale_deg)

        remaining = max(0.0, cfg.air_balance_episode_cap - self.episode_paid)
        raw_total = continuous_cost + touchdown_cost + wheel_lift_cost
        total_cost = min(raw_total, remaining)
        actual_touchdown_cost = min(touchdown_cost, total_cost) if touchdown_cost > 0.0 else 0.0
        actual_wheel_lift_cost = min(wheel_lift_cost, max(0.0, total_cost - actual_touchdown_cost)) if wheel_lift_cost > 0.0 else 0.0
        self.episode_paid += total_cost

        self._last_time = timestamp
        self._last_angle = angle
        self._last_clearance = min_c
        self._was_airborne = airborne
        self._last_air_pitch_err = pitch_err if airborne else None

        info.update({
            "reward_air_balance": -total_cost,
            "air_balance_penalty_episode_total": self.episode_paid,
            "air_balance_touchdown_penalty": actual_touchdown_cost,
            "air_balance_touchdown_error_deg": touchdown_err,
            "wheel_lift_throttle_penalty": actual_wheel_lift_cost,
            "air_balance_phase": phase,
            "ground_valid": True,
            "airborne": airborne,
            "single_wheel_contact": single_wheel,
            "rear_clearance_radii": rear_c,
            "front_clearance_radii": front_c,
            "min_wheel_clearance_radii": min_c,
            "clearance_rate_radii_s": clearance_rate,
            "air_time_seconds": self._air_time_s,
            "terrain_slope_under_deg": s_under,
            "terrain_slope_ahead_deg": s_ahead,
            "pitch_vs_terrain_deg": pitch_err,
        })
        return info


DRIVING_NUMERIC_FIELDS = (
    "driving_dt_seconds", "driving_distance_delta_m", "driving_max_distance_m",
    "driving_new_progress_m", "driving_no_motion_seconds", "driving_inverted_seconds",
    "driving_stall_charged_seconds", "driving_recovery_anchor_m", "driving_recovery_total",
    "driving_action", "landing_bonus_episode_total", "stationary_inverted_seconds",
    "visual_speed_radii_s", "uphill_rollback_seconds",
)
DRIVING_BOOL_FIELDS = (
    "driving_evidence_eligible", "driving_contiguous", "driving_grounded",
    "driving_recovery_confirmed", "driving_recovery_armed", "roof_contact",
)
DRIVING_FIELDS = ("driving_reward_version", "reward_recovery", "reward_landing", "driving_stall_reason",
                  *DRIVING_NUMERIC_FIELDS, *DRIVING_BOOL_FIELDS)


def verified_support(angle, ground, cfg):
    if (not isinstance(ground, dict) or ground.get('ground_valid') is not True
            or ground.get('airborne') is not False or ground.get('single_wheel_contact') is not False):
        return False
    if cfg.pose_detector_version == 2:
        if ground.get('roof_contact') is True and angle is not None and abs(angle) >= 140:
            return True
        if any(type(x) not in (int, float) or not math.isfinite(x)
               for x in (ground.get('front_clearance_radii'), ground.get('rear_clearance_radii'))):
            return False
    height = ground.get('min_wheel_clearance_radii')
    return type(height) in (int, float) and -.5 <= height <= .55


class DrivingRewardTracker:
    """Measured no-motion/inversion and recovery beyond the old frontier.

    Distance quantization is handled conservatively: any measured change breaks
    no-motion. Unknown intervals cancel recovery eligibility and temporal chains,
    but preserve the frontier, episode cost budget and bonus budget. Recovery is
    an extra credit only after a charged incident and new, grounded progress.
    """

    def __init__(self, config):
        self.config = config
        self.max_distance = None
        self.recovery_total = 0.0
        self._still_anchor = None
        self._still_seconds = 0.0
        self.break_streak()

    def __eq__(self, other):
        return type(self) is type(other) and vars(self) == vars(other)

    def break_streak(self):
        self.last = None
        self.no_motion = self.inverted = self.rollback = 0.0
        self.recovery_anchor = None

    def observe(self, angle, ground, distance, timestamp, *, eligible, contiguous, action, paid, visual_speed=None):
        cfg = self.config
        grounded = verified_support(angle, ground, cfg)
        qualified = bool(eligible and angle is not None and grounded)
        if not contiguous or not qualified:
            self.break_streak()
        chain = bool(qualified and self.last is not None)
        dt = timestamp - self.last[0] if chain else 0.0
        delta = distance - self.last[1] if chain else None
        new_progress = (max(0.0, distance - self.max_distance)
                        if chain and self.max_distance is not None else 0.0)
        # A fresh baseline may raise, but never lower or reward, the frontier.
        if eligible:
            self.max_distance = distance if self.max_distance is None else max(self.max_distance, distance)
        # Grass can hide both wheel clearances. Fixed distance and a stable inverted
        # body are separate evidence, never wheel contact or a recovery opportunity.
        previous_still = self._still_seconds
        self._still_seconds = 0.0
        if (cfg.stationary_inversion_seconds and eligible and angle is not None
                and abs(angle) >= cfg.inverted_degrees
                and not (isinstance(ground, dict) and (ground.get('ground_valid') or ground.get('airborne')))):
            if (not contiguous or self._still_anchor is None or distance != self._still_anchor[1]
                    or abs((angle - self._still_anchor[2] + 180) % 360 - 180) > 5):
                self._still_anchor = timestamp, distance, angle
            self._still_seconds = timestamp - self._still_anchor[0]
        else:
            self._still_anchor = None
        previous_motion, previous_inverted = self.no_motion, self.inverted
        held = action in (1, 2) and type(action) is not bool
        slope = ground.get('terrain_slope_under_deg') if grounded else None
        rolling = (chain and cfg.uphill_rollback_cost_per_second > 0 and delta <= 0
                   and action in (0, 1) and self.last[2] in (0, 1) and abs(angle) < 85
                   and type(slope) in (int, float) and 10 <= slope <= 90
                   and visual_speed is not None and visual_speed < -1.)
        previous_rollback = self.rollback
        self.rollback = previous_rollback + dt if rolling else 0.
        self.no_motion = (previous_motion + dt if chain and delta == 0 and held
                          and self.last[2] == action and (visual_speed is None or abs(visual_speed) <= 1.) else 0.0)
        self.inverted = (previous_inverted + dt if chain and abs(angle) >= cfg.inverted_degrees
                         and abs(self.last[3]) >= cfg.inverted_degrees else 0.0)
        reason = None
        charged = rate = 0.0
        if self._still_seconds > cfg.stationary_inversion_seconds:
            reason, rate = 'stationary_inversion', cfg.inverted_cost_per_second
            charged = self._still_seconds - max(previous_still, cfg.stationary_inversion_seconds)
        elif self.inverted > cfg.inverted_grace_seconds:
            reason, rate = "inverted", cfg.inverted_cost_per_second
            charged = max(0.0, self.inverted - cfg.inverted_grace_seconds) - max(
                0.0, previous_inverted - cfg.inverted_grace_seconds)
        elif self.rollback > .3:
            reason, rate = 'uphill_rollback', cfg.uphill_rollback_cost_per_second
            charged = self.rollback - max(.3, previous_rollback)
        elif self.no_motion > cfg.motion_stall_grace_seconds:
            reason, rate = "held_pedal", cfg.motion_stall_cost_per_second
            charged = max(0.0, self.no_motion - cfg.motion_stall_grace_seconds) - max(
                0.0, previous_motion - cfg.motion_stall_grace_seconds)
        cost = min(charged * rate, max(0.0, cfg.stall_episode_cap - paid))
        if cost > 0 and grounded and self.recovery_anchor is None:
            self.recovery_anchor = self.max_distance
        anchor = self.recovery_anchor
        stable = (type(slope) in (int, float) and math.isfinite(slope)
                  and abs((angle - slope + 180) % 360 - 180) <= 30
                  and abs(angle) < 60) if qualified else False
        recovered = bool(chain and stable and anchor is not None and new_progress > 0
                         and distance >= anchor + cfg.recovery_min_new_progress_m)
        bonus = (min(cfg.recovery_bonus, max(0.0, cfg.recovery_episode_cap - self.recovery_total))
                 if recovered else 0.0)
        self.recovery_total += bonus
        if recovered:
            self.recovery_anchor = None
        self.last = (timestamp, distance, action, angle) if qualified else None
        return dict(driving_reward_version=2, reward_stall=-cost, reward_recovery=bonus,
                    driving_evidence_eligible=qualified, driving_contiguous=chain,
                    driving_grounded=grounded, driving_dt_seconds=dt,
                    driving_distance_delta_m=delta, driving_new_progress_m=new_progress,
                    driving_max_distance_m=self.max_distance,
                    driving_no_motion_seconds=self.no_motion, driving_inverted_seconds=self.inverted,
                    stationary_inverted_seconds=self._still_seconds, visual_speed_radii_s=visual_speed,
                    uphill_rollback_seconds=self.rollback,
                    driving_stall_charged_seconds=charged, driving_stall_reason=reason,
                    driving_recovery_confirmed=recovered, driving_recovery_armed=self.recovery_anchor is not None,
                    driving_recovery_anchor_m=anchor, driving_recovery_total=self.recovery_total,
                    driving_action=int(action) if held or action == 0 and type(action) is not bool else None)


class VisualRewardShaper:
    """Observe the same genuine outcome frame used by the base reward.

Estimators are injected for deterministic offline tests. Live defaults are
the separately validated, versioned estimators; the UI gate stays external.
"""

    def __init__(self, config: VisualRewardConfig, *, fuel_estimator=None,
                 pose_estimator=None, refuel_tracker=None):
        if fuel_estimator is None or refuel_tracker is None:
            from .fuel_vision import estimate, RefuelTracker
            fuel_estimator = fuel_estimator or estimate
            refuel_tracker = refuel_tracker or RefuelTracker()
        if pose_estimator is None:
            if config.pose_detector_version == 2:
                from .trophy_vision import cv2, estimate
                if cv2 is None:
                    raise ValueError('Trophy Truck pose verification requires OpenCV')
            else:
                from .pose_vision import estimate
            # NumPy percentile/unique lazily imports masked-array support on
            # its first pose measurement. Load it during construction, before
            # live controls open, without observing a frame or reward state.
            import numpy.ma
            pose_estimator = estimate
        self.config = config
        self.fuel_estimator = fuel_estimator
        self.pose_estimator = pose_estimator
        self.refuel_tracker = refuel_tracker
        self.reset()

    def reset(self):
        self.refuel_tracker.reset()
        self._context = None
        self._time = None
        self._sequence = None
        self._stall_started = None
        self._stall_distance = None
        self._stall_last_time = None
        self._stall_paid = 0.0
        self._pending_refuels = []
        self._paid_events = 0
        self._topple = ToppleRiskTracker(self.config)
        self._air_balance = AirBalanceTracker(self.config)
        self._driving = DrivingRewardTracker(self.config)
        self._landing_paid = 0.0
        self._motion = None
        if self.config.uphill_rollback_cost_per_second:
            from .trophy_motion import TrophyMotion
            self._motion = TrophyMotion()
        self.last_info = {}

    def _break_stall(self):
        self._stall_started = self._stall_distance = self._stall_last_time = None

    def measure(self, pixels, identity):
        """No temporal tracker or reward mutation; safe for one owned worker."""
        if (not hasattr(pixels, 'flags') or pixels.flags.writeable
                or not pixels.flags.owndata or len(identity) != 6):
            raise ValueError('prepared measurement requires immutable source pixels and identity')
        started = time.perf_counter()
        fuel = self.fuel_estimator(pixels, known_gameplay=True)
        pose = self.pose_estimator(pixels, known_gameplay=True)
        return PreparedVisualMeasurement(self, pixels, tuple(identity), fuel, pose,
                                         (time.perf_counter()-started)*1000)

    def validate_prepared(self, prepared, pixels, identity):
        if (not isinstance(prepared, PreparedVisualMeasurement)
                or prepared.owner is not self or prepared.pixels is not pixels
                or prepared.identity != tuple(identity)):
            raise ValueError('prepared visual measurement has different source provenance')

    def observe(self, pixels, *, state, timestamp, sequence_id, episode_id,
                stream_epoch, generation, invalidations, distance_m,
                progress_deferred=False, state_confident=True, prepared_measurement=None,
                action=None, new_progress_m=0.0):
        started = time.perf_counter()
        if prepared_measurement is not None:
            identity = (timestamp, sequence_id, episode_id, stream_epoch, generation, invalidations)
            self.validate_prepared(prepared_measurement, pixels, identity)
            if state != 'gameplay' or not state_confident:
                raise ValueError('prepared visual measurement has different source provenance')
        context = (episode_id, stream_epoch, generation, invalidations)
        valid_time = (type(timestamp) in (int, float) and math.isfinite(timestamp)
                      and type(sequence_id) is int and sequence_id >= 0)
        dt = timestamp - self._time if valid_time and self._time is not None else None
        contiguous = (valid_time and context == self._context and dt is not None
                      and 0 < dt <= self.config.max_sample_gap_seconds
                      and sequence_id > self._sequence)
        if self._context is not None and context[0] != self._context[0]:
            # Only a new episode resets the episode cost cap. A stream change
            # clears temporal evidence below without buying another cost cap.
            self.reset()
        if not contiguous:
            self.refuel_tracker.reset()
            self._pending_refuels.clear()
            self._break_stall()
        self._context = context
        self._time = timestamp if valid_time else None
        self._sequence = sequence_id if valid_time else None
        info = {"reward_refuel": 0.0, "reward_stall": 0.0,
                "fuel_fraction": None, "body_angle_deg": None,
                "near_vertical_stall_seconds": 0.0,
                "stall_penalty_episode_total": self._stall_paid,
                "refuel_detected": False, "refuel_events_paid": self._paid_events,
                "refuel_event_timestamp": None, "refuel_minimum_increase": None,
                "refuel_confirmation_samples": None, "refuel_confirmation_seconds": None,
                "refuel_source_sequence_id": None,
                "refuel_detector_version": 2 if getattr(self.refuel_tracker, "allow_full_topups", False) else 1,
                "refuel_detection_mode": None, "refuel_baseline_fraction": None,
                "refuel_minimum_sustained_fraction": None,
                "visual_reward_suppressed": None,
                "topple_eligibility_version": self.config.topple_eligibility_version,
                "topple_posture_only": False}
        angle = None
        ground = None
        trusted_distance = False
        eligible = state == "gameplay" and state_confident is True and valid_time and pixels is not None
        if self.config.topple_eligibility_version == 2:
            # These are observed boolean gates, not an invented confidence
            # scalar. Distance-only OCR loss cannot erase valid pose samples.
            info.update(topple_frame_eligible=bool(eligible), topple_pose_accepted=False)
        if not eligible:
            self.refuel_tracker.reset()
            self._pending_refuels.clear()
            self._break_stall()
            info["visual_reward_suppressed"] = "ineligible_frame"
        else:
            if prepared_measurement is None:
                fuel = self.fuel_estimator(pixels, known_gameplay=True)
                pose = self.pose_estimator(pixels, known_gameplay=True)
            else:
                fuel, pose = prepared_measurement.fuel, prepared_measurement.pose
            fraction = fuel.get("fill_fraction") if fuel.get("accepted") is True else None
            angle = pose.get("body_angle_deg") if pose.get("pose_accepted") is True else None
            ground = pose.get("ground") if pose.get("pose_accepted") is True else None
            if fraction is not None and (not math.isfinite(fraction) or not 0 <= fraction <= 1):
                raise ValueError("accepted fuel measurement is invalid")
            if angle is not None and (not math.isfinite(angle) or not -180 <= angle <= 180):
                raise ValueError("accepted pose measurement is invalid")
            info.update(fuel_fraction=fraction, body_angle_deg=angle)
            if self.config.topple_eligibility_version == 2:
                info["topple_pose_accepted"] = angle is not None
            event = self.refuel_tracker.update(
                fuel, timestamp=timestamp, episode_id=episode_id,
                stream_id=(stream_epoch, generation, invalidations), sequence_id=sequence_id,
                state=state, stream_contiguous=bool(contiguous))
            if event is not None:
                self._pending_refuels.append(event)
                info["refuel_detected"] = True
                info.update(refuel_event_timestamp=event["timestamp"],
                            refuel_minimum_increase=event.get("minimum_sustained_increase"),
                            refuel_confirmation_samples=event.get("confirmation_samples"),
                            refuel_confirmation_seconds=event.get("confirmation_seconds"),
                            refuel_source_sequence_id=event.get("sequence_id"),
                            refuel_detection_mode=event.get("detection_mode"),
                            refuel_baseline_fraction=event.get("baseline_fraction"),
                            refuel_minimum_sustained_fraction=event.get("minimum_sustained_fraction"))
            self._pending_refuels = [e for e in self._pending_refuels
                                     if 0 <= timestamp-e["timestamp"] <= self.config.pending_refuel_seconds]
            trusted_distance = (not progress_deferred and type(distance_m) in (int, float)
                                and math.isfinite(distance_m))
            if trusted_distance:
                # Preserve the base collector's zero-on-deferred-progress
                # contract; a measured pickup can be paid once OCR recovers.
                count = len(self._pending_refuels)
                if count:
                    paid = self._pending_refuels[-1]
                    info.update(refuel_event_timestamp=paid["timestamp"],
                                refuel_minimum_increase=paid.get("minimum_sustained_increase"),
                                refuel_confirmation_samples=paid.get("confirmation_samples"),
                                refuel_confirmation_seconds=paid.get("confirmation_seconds"),
                                refuel_source_sequence_id=paid.get("sequence_id"),
                                refuel_detection_mode=paid.get("detection_mode"),
                                refuel_baseline_fraction=paid.get("baseline_fraction"),
                                refuel_minimum_sustained_fraction=paid.get("minimum_sustained_fraction"))
                info["reward_refuel"] = count * self.config.refuel_bonus
                self._paid_events += count
                self._pending_refuels.clear()
            else:
                info["visual_reward_suppressed"] = "distance_deferred"
            near_vertical = angle is not None and abs(angle) >= self.config.near_vertical_degrees
            if self.config.driving_reward_version == 2 or not trusted_distance or not near_vertical:
                self._break_stall()
            elif (self._stall_started is None or distance_m != self._stall_distance
                  or not contiguous):
                self._stall_started = self._stall_last_time = timestamp
                self._stall_distance = distance_m
            else:
                elapsed = timestamp-self._stall_started
                previous_elapsed = self._stall_last_time-self._stall_started
                charged_seconds = (max(0.0, elapsed-self.config.stall_grace_seconds)
                                   - max(0.0, previous_elapsed-self.config.stall_grace_seconds))
                cost = min(charged_seconds*self.config.stall_cost_per_second,
                           max(0.0, self.config.stall_episode_cap-self._stall_paid))
                info["reward_stall"] = -cost
                self._stall_paid += cost
                self._stall_last_time = timestamp
                info["near_vertical_stall_seconds"] = elapsed
        posture_only = (self.config.topple_eligibility_version == 2 and eligible
                        and angle is not None and progress_deferred is True and distance_m is None)
        info["topple_posture_only"] = bool(posture_only)
        posture_eligible = bool(eligible and (trusted_distance or posture_only))
        if self.config.driving_reward_version == 2:
            visual_speed = None
            if self._motion is not None:
                if not contiguous or not trusted_distance or angle is None:
                    self._motion.reset()
                if trusted_distance and angle is not None:
                    visual_speed = self._motion.update(pixels, pose, timestamp)
            driving = self._driving.observe(angle, ground, distance_m, timestamp,
                eligible=bool(eligible and trusted_distance), contiguous=contiguous,
                action=action, paid=self._stall_paid, visual_speed=visual_speed)
            info.update(driving)
            self._stall_paid -= driving["reward_stall"]
            # Missing distance never supplies P2 posture evidence. A sustained
            # incident has one cost per interval; grounded inversion/stall wins.
            posture_eligible = bool(eligible and trusted_distance and driving["driving_stall_reason"] is None)
        air_enabled = (self.config.air_balance_cost_per_second > 0
                       or self.config.landing_impact_cost_scale > 0
                       or self.config.wheel_lift_throttle_cost_per_second > 0
                       or self.config.rapid_lift_cost_per_second > 0)
        topple_eligible = posture_eligible
        if (self.config.driving_reward_version == 2 and air_enabled
                and isinstance(ground, dict) and ground.get("ground_valid") is True):
            topple_eligible = False
        info.update(self._topple.observe(angle, timestamp, contiguous=contiguous,
                                        eligible=topple_eligible))
        air_ground = ground
        if self.config.driving_reward_version == 2:
            # Only rapid lift can use a wheel pair without a slope. Flight still needs terrain.
            if not posture_eligible:
                air_ground = None
            elif not self.config.rapid_lift_cost_per_second and isinstance(ground, dict):
                slopes = (ground.get("terrain_slope_under_deg"), ground.get("terrain_slope_ahead_deg"))
                if not any(type(v) in (int, float) and math.isfinite(v) for v in slopes):
                    air_ground = None
        info.update(self._air_balance.observe(angle, air_ground, timestamp, contiguous=contiguous,
                                              eligible=posture_eligible, action=action))
        if self.config.driving_reward_version == 2:
            info['roof_contact'] = False
            if isinstance(ground, dict) and ground.get('ground_valid') is True and angle is not None:
                for name in ('ground_valid', 'airborne', 'single_wheel_contact', 'terrain_slope_under_deg',
                             'terrain_slope_ahead_deg', 'min_wheel_clearance_radii', 'roof_contact',
                             'rear_clearance_radii', 'front_clearance_radii'):
                    if name in ground:
                        info[name] = ground[name]
            landing = 0.0
            error = info['air_balance_touchdown_error_deg']
            if (info['driving_evidence_eligible'] and info['air_balance_phase'] == 'touchdown'
                    and error is not None and error <= self.config.landing_deadband_deg and new_progress_m > 0
                    and not any(info[k] for k in ('reward_recovery', 'reward_stall', 'reward_topple_risk', 'reward_air_balance'))):
                landing = min(self.config.stable_landing_bonus,
                              max(0.0, self.config.stable_landing_episode_cap - self._landing_paid))
                self._landing_paid += landing
            info.update(reward_landing=landing, landing_bonus_episode_total=self._landing_paid)
        info.update(stall_penalty_episode_total=self._stall_paid,
                    refuel_events_paid=self._paid_events,
                    visual_measurement_ms=(time.perf_counter()-started)*1000
                    + (prepared_measurement.elapsed_ms if prepared_measurement is not None else 0.0))
        self.last_info = info
        return (info["reward_refuel"] + info["reward_stall"]
                + info["reward_topple_risk"] + info["reward_air_balance"]
                + info.get("reward_recovery", 0.0) + info.get('reward_landing', 0.0))
