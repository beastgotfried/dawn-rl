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

    def __post_init__(self):
        for name, value in vars(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number")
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
                progress_deferred=False, state_confident=True, prepared_measurement=None):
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
            if not trusted_distance or not near_vertical:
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
        info.update(self._topple.observe(angle, timestamp, contiguous=contiguous,
                                        eligible=bool(eligible and (trusted_distance or posture_only))))
        info.update(stall_penalty_episode_total=self._stall_paid,
                    refuel_events_paid=self._paid_events,
                    visual_measurement_ms=(time.perf_counter()-started)*1000
                    + (prepared_measurement.elapsed_ms if prepared_measurement is not None else 0.0))
        self.last_info = info
        return info["reward_refuel"]+info["reward_stall"]+info["reward_topple_risk"]
