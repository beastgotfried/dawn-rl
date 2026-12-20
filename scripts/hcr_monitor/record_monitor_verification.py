"""Record a low-cost monitoring snapshot; never control or restart training."""
import datetime
from collections import Counter
import json
import math
import runpy
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'artifacts/native-session-002/active-monitor.json'


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, value):
    temporary = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


def verified_manifest_state(current, run_status):
    """Keep explicit operator disposition separate from observed run status."""
    state = current.get('state')
    if isinstance(state, str) and (state == 'parked' or state.startswith('parked_')):
        return state
    stopped = current.get('user_stop')
    if stopped is True or (isinstance(stopped, dict)
                           and stopped.get('recovery_and_relaunch_permitted') is False):
        return 'parked_user_stop'
    return run_status


COMPONENTS = ('reward_progress', 'reward_terminal', 'reward_refuel', 'reward_stall')
TOPPLE_COMPONENT = 'reward_topple_risk'
ALL_COMPONENTS = (*COMPONENTS, TOPPLE_COMPONENT)
OPTIONAL_COMPONENTS = ('reward_air_balance', 'reward_recovery', 'reward_landing')
AUDIT_COMPONENTS = (*ALL_COMPONENTS, *OPTIONAL_COMPONENTS)
TOPPLE_FIELDS = ('topple_risk_dt_seconds', 'topple_risk_sustained_seconds',
    'topple_risk_sample_count', 'topple_risk_outward_degrees', 'topple_risk_outward_rate_deg_s',
    'topple_risk_charged_seconds', 'topple_penalty_incident_total', 'topple_penalty_episode_total')
TOPPLE_V2_FIELDS = ('topple_risk_anchor_angle_deg', 'topple_risk_peak_angle_deg')
TOPPLE_V3_FIELDS = ('topple_risk_anchor_signed_angle_deg', 'topple_risk_relative_rotation_deg',
    'topple_risk_rotation_direction', 'topple_risk_peak_outward_degrees',
    'topple_risk_reversal_degrees', 'topple_risk_wrapped_delta_deg', 'topple_risk_incident_direction')
TOPPLE_V3_REASONS = ('topple_risk_recovery_reason', 'topple_risk_break_reason')
TOPPLE_ELIGIBILITY_FIELDS = ('topple_eligibility_version', 'topple_posture_only',
                             'topple_frame_eligible', 'topple_pose_accepted')
REFUEL_FIELDS = ('refuel_event_timestamp', 'refuel_minimum_increase',
                 'refuel_confirmation_samples', 'refuel_confirmation_seconds',
                 'refuel_source_sequence_id')
STREAM_FIELDS = ('outcome_stream_epoch', 'outcome_observation_generation',
                 'outcome_history_invalidations')
VISUAL_DEFAULTS = dict(refuel_bonus=1.0, stall_cost_per_second=0.05,
    stall_grace_seconds=3.0, stall_episode_cap=2.0, near_vertical_degrees=80.0,
    max_sample_gap_seconds=0.25, pending_refuel_seconds=4.0,
    topple_cost_per_second=0.0, topple_tilt_degrees=65.0, topple_sustain_seconds=0.15,
    topple_min_rotation_degrees=14.0, topple_incident_cap=0.5, topple_episode_cap=1.0,
    topple_detector_version=1, topple_eligibility_version=1,
    driving_reward_version=1, pose_detector_version=1, stationary_inversion_seconds=0.,
    uphill_rollback_cost_per_second=0.,
    motion_stall_cost_per_second=.08, motion_stall_grace_seconds=2.,
    inverted_cost_per_second=.12, inverted_grace_seconds=1., inverted_degrees=140.,
    recovery_bonus=.1, recovery_episode_cap=.2, recovery_min_new_progress_m=2.,
    air_balance_cost_per_second=0., air_balance_deadband_deg=22., air_balance_scale_deg=55.,
    air_balance_episode_cap=6., landing_impact_cost_scale=0., landing_deadband_deg=22.,
    landing_scale_deg=45., landing_min_air_seconds=.2,
    wheel_lift_throttle_cost_per_second=0., wheel_lift_clearance_deadband_radii=1.15,
    wheel_lift_clearance_scale_radii=2.5, rapid_lift_cost_per_second=0.,
    stable_landing_bonus=0., stable_landing_episode_cap=.5)

DRIVING_NUMERIC_FIELDS = (
    'driving_dt_seconds', 'driving_distance_delta_m', 'driving_max_distance_m',
    'driving_new_progress_m', 'driving_no_motion_seconds', 'driving_inverted_seconds',
    'driving_stall_charged_seconds', 'driving_recovery_anchor_m', 'driving_recovery_total',
    'driving_action')
DRIVING_BOOL_FIELDS = ('driving_evidence_eligible', 'driving_contiguous', 'driving_grounded',
    'driving_recovery_confirmed', 'driving_recovery_armed')
PROGRESS_FIELDS = ('reward_progress_version', 'progress_max_before_m', 'progress_max_distance_m',
    'progress_new_max_m', 'progress_scale', 'progress_contiguous', 'progress_distance_trusted')
AIR_NUMERIC_FIELDS = ('air_balance_penalty_episode_total', 'air_balance_touchdown_penalty',
    'air_balance_touchdown_error_deg', 'wheel_lift_throttle_penalty', 'rear_clearance_radii',
    'front_clearance_radii', 'min_wheel_clearance_radii', 'clearance_rate_radii_s',
    'air_time_seconds', 'terrain_slope_under_deg', 'terrain_slope_ahead_deg', 'pitch_vs_terrain_deg')
AIR_BOOL_FIELDS = ('ground_valid', 'airborne', 'single_wheel_contact')


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _pose_eligibility(record, cfg):
    """Independently derive the opt-in gate from retained same-frame evidence."""
    version = record.get('topple_eligibility_version', 1)
    marker = record.get('topple_posture_only', False)
    valid = (type(version) is int and version == cfg['topple_eligibility_version']
             and type(marker) is bool)
    if version != 2:
        return False, (valid and version == 1 and not marker
                       and not any(k in record for k in ('topple_frame_eligible', 'topple_pose_accepted')))
    frame, pose = record.get('topple_frame_eligible'), record.get('topple_pose_accepted')
    angle = record.get('body_angle_deg')
    accepted = _number(angle) and -180 <= angle <= 180
    valid = (valid and cfg['topple_detector_version'] == 3
             and all(k in record for k in TOPPLE_ELIGIBILITY_FIELDS)
             and type(frame) is bool and type(pose) is bool and pose == accepted
             and (not pose or frame) and (not frame or not record.get('terminated'))
             and ((not frame) == (record.get('visual_reward_suppressed') == 'ineligible_frame')))
    if frame:
        stamp = record.get('outcome_observation_captured_at')
        valid = (valid and _number(stamp) and stamp >= 0
                 and _integer(record.get('outcome_source_sequence_id'))
                 and all(_integer(record.get(k)) for k in STREAM_FIELDS))
    expected = (frame is True and pose is True and record.get('reward_deferred') is True
                and record.get('distance_m') is None and not record.get('terminated'))
    valid = (valid and marker == expected
             and (not expected or record.get('visual_reward_suppressed') == 'distance_deferred'))
    return bool(expected and valid), bool(valid)


def _integer(value):
    return _number(value) and value >= 0 and value % 1 == 0


def _close(a, b):
    return _number(a) and _number(b) and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-8)


class _FuelEvidence:
    """Independent temporal replay of retained fractions, never detector claims."""
    def __init__(self):
        self.samples = []
        self.pending = None
        self.rearm_at = None

    def update(self, fraction, stamp, sequence, contiguous, eligible, version):
        if not contiguous or not eligible or not _number(fraction):
            self.samples, self.pending, self.rearm_at = [], None, None
        if not eligible or not _number(fraction):
            return None
        expected = None
        if self.samples:
            if self.rearm_at is not None:
                if fraction <= self.rearm_at:
                    self.rearm_at = None
            elif self.pending:
                candidate = self.pending
                elapsed = stamp-candidate['start']
                threshold = .25 if candidate['mode'] == 'large_rise' else 8/136
                if (fraction-candidate['baseline'] < threshold-1e-12 or elapsed > 1
                        or (candidate['mode'] == 'full_topup' and fraction < 134/136)):
                    self.pending = None
                else:
                    candidate['fractions'].append(fraction)
                    if len(candidate['fractions']) >= 3 and elapsed >= .15:
                        low = min(candidate['fractions'])
                        expected = dict(refuel_event_timestamp=stamp,
                            refuel_source_sequence_id=sequence,
                            refuel_minimum_increase=low-candidate['baseline'],
                            refuel_confirmation_samples=len(candidate['fractions']),
                            refuel_confirmation_seconds=elapsed,
                            refuel_baseline_fraction=candidate['baseline'],
                            refuel_minimum_sustained_fraction=low,
                            refuel_detection_mode=candidate['mode'])
                        self.rearm_at = max(0, fraction-(8/136 if version == 2 else .25))
                        self.pending = None
            else:
                baseline = self.samples[-1][1]
                mode = 'large_rise' if fraction-baseline >= .25-1e-12 else None
                if mode is None and version == 2 and fraction >= 134/136:
                    high, low = max(v for _, v in self.samples), min(v for _, v in self.samples)
                    if (len(self.samples) >= 3 and self.samples[-1][0]-self.samples[0][0] >= .1-1e-12
                            and high-low <= 2/136 and fraction-high >= 8/136-1e-12):
                        baseline, mode = high, 'full_topup'
                if mode:
                    self.pending = dict(start=stamp, baseline=baseline, mode=mode, fractions=[fraction])
        self.samples = [(t, v) for t, v in self.samples if stamp-t <= .25]+[(stamp, fraction)]
        return expected


class _ToppleEvidence:
    """Independent replay from recorded accepted angles and source continuity."""
    def __init__(self):
        self.samples = []
        self.start = None
        self.incident_paid = 0.0
        self.episode_paid = 0.0

    def clear(self):
        self.samples = []
        self.start = None
        self.incident_paid = 0.0

    def update(self, record, contiguous, cfg):
        angle, stamp = record.get('body_angle_deg'), record.get('outcome_observation_captured_at')
        valid = (_number(angle) and -180 <= angle <= 180 and _number(stamp) and stamp >= 0
                 and _integer(record.get('outcome_source_sequence_id'))
                 and all(_integer(record.get(k)) for k in STREAM_FIELDS)
                 and _number(record.get('distance_m')) and not record.get('reward_deferred')
                 and not record.get('terminated') and record.get('visual_reward_suppressed') is None)
        result = {name: 0.0 for name in TOPPLE_FIELDS}
        result.update(reward_topple_risk=0.0, topple_risk_confirmed=False, topple_risk_sample_count=0)
        if not contiguous:
            self.clear()
        if not valid or cfg['topple_cost_per_second'] == 0 or abs(angle) < cfg['topple_tilt_degrees']:
            self.clear()
        else:
            step = 0.0
            if self.samples:
                prior_time, prior_angle = self.samples[-1]
                step = stamp-prior_time
                rotation = (angle-prior_angle+180) % 360-180
                advances = (0 < step <= cfg['max_sample_gap_seconds']
                            and abs(angle) > abs(prior_angle)
                            and abs(rotation) <= 45 and abs(rotation)/step <= 360)
                if not advances:
                    self.clear()
                    step = 0.0
            if not self.samples:
                self.start = stamp
            self.samples = (self.samples+[(stamp, angle)])[-3:]
            duration = stamp-self.start
            span = stamp-self.samples[0][0]
            outward = abs(angle)-abs(self.samples[0][1])
            confirmed = (len(self.samples) == 3 and span >= cfg['topple_sustain_seconds']
                         and outward >= cfg['topple_min_rotation_degrees'])
            # Intersect only this observed interval with time after grace;
            # earlier unconfirmed intervals are never billed retrospectively.
            charge = min(step, max(0.0, duration-cfg['topple_sustain_seconds'])
                         - max(0.0, duration-step-cfg['topple_sustain_seconds'])) if confirmed else 0.0
            cost = min(charge*cfg['topple_cost_per_second'],
                       max(0.0, cfg['topple_incident_cap']-self.incident_paid),
                       max(0.0, cfg['topple_episode_cap']-self.episode_paid))
            self.incident_paid += cost
            self.episode_paid += cost
            result.update(reward_topple_risk=-cost, topple_risk_confirmed=confirmed,
                          topple_risk_dt_seconds=step, topple_risk_sustained_seconds=duration,
                          topple_risk_sample_count=len(self.samples), topple_risk_outward_degrees=outward,
                          topple_risk_outward_rate_deg_s=outward/span if span > 0 else 0.0,
                          topple_risk_charged_seconds=charge)
        result.update(topple_penalty_incident_total=self.incident_paid,
                      topple_penalty_episode_total=self.episode_paid)
        return result


class _ToppleEvidenceV2:
    """Replay a continuous excursion independently of the production tracker.

    Retained measurements determine every state transition. Claimed anchors,
    peaks, persistence flags and charges are outputs to verify, never inputs.
    Episode accounting belongs to the containing rollout; observation loss
    clears incident evidence without refunding the episode budget.
    """
    def __init__(self):
        self.episode_paid = 0.0
        self.clear()

    def clear(self):
        self.first_time = self.previous_time = self.previous_angle = None
        self.anchor = self.peak = 0.0
        self.count = 0
        self.confirmed = False
        self.incident_paid = 0.0

    def update(self, record, contiguous, cfg):
        angle = record.get('body_angle_deg')
        stamp = record.get('outcome_observation_captured_at')
        valid = (_number(angle) and -180 <= angle <= 180 and _number(stamp) and stamp >= 0
                 and _integer(record.get('outcome_source_sequence_id'))
                 and all(_integer(record.get(k)) for k in STREAM_FIELDS)
                 and _number(record.get('distance_m')) and not record.get('reward_deferred')
                 and not record.get('terminated') and record.get('visual_reward_suppressed') is None)
        result = {name: 0.0 for name in (*TOPPLE_FIELDS, *TOPPLE_V2_FIELDS)}
        result.update(reward_topple_risk=0.0, topple_risk_confirmed=False,
                      topple_risk_persisting=False, topple_risk_sample_count=0)
        if not contiguous:
            self.clear()
        if not valid or cfg['topple_cost_per_second'] == 0:
            self.clear()
        else:
            severity = abs(angle)
            step = 0.0
            speed = 0.0
            if self.previous_time is not None:
                step = stamp-self.previous_time
                wrapped = (angle-self.previous_angle+180) % 360-180
                acceptable_step = (0 < step <= cfg['max_sample_gap_seconds']
                                   and abs(wrapped) <= 45 and abs(wrapped)/step <= 360)
                drawdown = self.peak-severity
                retained_incident = (severity >= 60 and drawdown < 10 if self.confirmed
                                     else severity >= cfg['topple_tilt_degrees'] and drawdown <= 5)
                if not acceptable_step or not retained_incident:
                    self.clear()
                    step = 0.0
                else:
                    speed = (severity-abs(self.previous_angle))/step
            if self.previous_time is None and severity >= cfg['topple_tilt_degrees']:
                self.first_time = stamp
                self.anchor = self.peak = severity
            if self.first_time is not None:
                was_confirmed = self.confirmed
                self.count += 1
                self.peak = max(self.peak, severity)
                elapsed = stamp-self.first_time
                excursion = max(0.0, severity-self.anchor)
                self.confirmed = (was_confirmed or (self.count >= 3
                    and elapsed >= cfg['topple_sustain_seconds']
                    and excursion >= cfg['topple_min_rotation_degrees']))
                # The confirmation row is evidence only. Charge this interval
                # only if its previous observation had already confirmed risk.
                charged = step if was_confirmed else 0.0
                cost = min(charged*cfg['topple_cost_per_second'],
                           max(0.0, cfg['topple_incident_cap']-self.incident_paid),
                           max(0.0, cfg['topple_episode_cap']-self.episode_paid))
                self.incident_paid += cost
                self.episode_paid += cost
                result.update(reward_topple_risk=-cost,
                    topple_risk_confirmed=self.confirmed, topple_risk_persisting=was_confirmed,
                    topple_risk_dt_seconds=step, topple_risk_sustained_seconds=elapsed,
                    topple_risk_sample_count=self.count, topple_risk_outward_degrees=excursion,
                    topple_risk_outward_rate_deg_s=speed, topple_risk_charged_seconds=charged,
                    topple_risk_anchor_angle_deg=self.anchor, topple_risk_peak_angle_deg=self.peak)
                self.previous_time, self.previous_angle = stamp, angle
        result.update(topple_penalty_incident_total=self.incident_paid,
                      topple_penalty_episode_total=self.episode_paid)
        return result


class _ToppleEvidenceV3:
    """Independent replay of signed rotation, never production tracker claims.

    Raw pose/source/time/eligibility determine motion, direction and recovery.
    The claimed anchor, relative rotation, recovery reason and charge are only
    compared with this reconstruction. Missing evidence retains both budgets.
    """
    def __init__(self):
        self.episode_paid = 0.0
        self.incident_paid = 0.0
        self.incident_confirmed = False
        self.incident_direction = 0
        self.clear()

    def clear(self, recovered=False):
        self.first_time = self.previous_time = self.previous_angle = None
        self.anchor = self.rotation = self.peak = 0.0
        self.direction = self.count = 0
        self.confirmed = False
        if recovered:
            self.incident_paid = 0.0
            self.incident_confirmed = False
            self.incident_direction = 0

    def update(self, record, contiguous, cfg):
        result = {name: 0.0 for name in (*TOPPLE_FIELDS, *TOPPLE_V2_FIELDS, *TOPPLE_V3_FIELDS)}
        result.update(reward_topple_risk=0.0, topple_risk_confirmed=False,
                      topple_risk_persisting=False, topple_risk_sample_count=0,
                      topple_risk_rotation_direction=0,
                      topple_risk_recovery_reason=None, topple_risk_break_reason=None)

        def finish():
            result.update(topple_penalty_incident_total=self.incident_paid,
                          topple_penalty_episode_total=self.episode_paid,
                          topple_risk_incident_confirmed=self.incident_confirmed,
                          topple_risk_incident_direction=self.incident_direction)
            return result

        angle, stamp = record.get('body_angle_deg'), record.get('outcome_observation_captured_at')
        posture_only, _ = _pose_eligibility(record, cfg)
        admissible = (not record.get('terminated') and (posture_only or (
                      not record.get('reward_deferred')
                      and record.get('visual_reward_suppressed') is None
                      and _number(record.get('distance_m'))))
                      and _integer(record.get('outcome_source_sequence_id'))
                      and all(_integer(record.get(k)) for k in STREAM_FIELDS))
        rejection = None
        if not admissible:
            rejection = 'ineligible'
        elif cfg['topple_cost_per_second'] == 0:
            rejection = 'disabled'
        elif not _number(stamp) or stamp < 0:
            rejection = 'invalid_timestamp'
        elif angle is None:
            rejection = 'missing_pose'
        elif not _number(angle) or not -180 <= angle <= 180:
            rejection = 'invalid_pose'
        if rejection:
            self.clear()
            result['topple_risk_break_reason'] = rejection
            return finish()
        if not contiguous:
            self.clear()
            result['topple_risk_break_reason'] = 'context'

        step = increment = speed = 0.0
        if self.previous_time is not None:
            step = stamp-self.previous_time
            increment = math.remainder(angle-self.previous_angle, 360.0)
            if not 0 < step <= cfg['max_sample_gap_seconds']:
                self.clear()
                result['topple_risk_break_reason'] = 'time_gap'
                step = increment = 0.0
            elif abs(increment) > 45 or abs(increment)/step > 360:
                self.clear()
                result['topple_risk_break_reason'] = 'ambiguous_jump'
                step = increment = 0.0
            else:
                candidate_rotation = self.rotation+increment
                retreat = max(0.0, self.peak-self.direction*candidate_rotation)
                recovery = retreat >= 10 if self.incident_confirmed else retreat > 5
                if recovery:
                    self.clear(recovered=True)
                    result['topple_risk_recovery_reason'] = 'relative_reversal'
                    step = increment = 0.0
                else:
                    self.rotation = candidate_rotation
                    speed = self.direction*increment/step

        if abs(angle) < 60:
            had_incident = self.first_time is not None or self.incident_confirmed
            qualified = result['topple_risk_break_reason'] is None
            self.clear(recovered=qualified)
            if had_incident and qualified:
                result['topple_risk_recovery_reason'] = 'upright_orientation'
            return finish()
        if self.first_time is not None and not self.confirmed and abs(angle) < cfg['topple_tilt_degrees']:
            self.clear()
            result['topple_risk_break_reason'] = 'below_entry'
            step = increment = speed = 0.0
        if self.previous_time is None and abs(angle) >= cfg['topple_tilt_degrees']:
            self.first_time, self.anchor = stamp, angle
            self.direction = self.incident_direction if self.incident_confirmed else (1 if angle > 0 else -1)
            self.rotation = self.peak = 0.0
        if self.first_time is None:
            return finish()

        previous_confirmation = self.confirmed
        self.count += 1
        directional = self.direction*self.rotation
        self.peak = max(self.peak, directional)
        outward = max(0.0, directional)
        elapsed = stamp-self.first_time
        if (self.count >= 3 and elapsed >= cfg['topple_sustain_seconds']
                and outward >= cfg['topple_min_rotation_degrees']):
            self.confirmed = True
        if self.confirmed:
            self.incident_confirmed = True
            self.incident_direction = self.direction
        charged = step if previous_confirmation else 0.0
        cost = min(charged*cfg['topple_cost_per_second'],
                   max(0.0, cfg['topple_incident_cap']-self.incident_paid),
                   max(0.0, cfg['topple_episode_cap']-self.episode_paid))
        self.incident_paid += cost
        self.episode_paid += cost
        self.previous_time, self.previous_angle = stamp, angle
        result.update(reward_topple_risk=-cost,
            topple_risk_confirmed=self.confirmed, topple_risk_persisting=previous_confirmation,
            topple_risk_dt_seconds=step, topple_risk_sustained_seconds=elapsed,
            topple_risk_sample_count=self.count, topple_risk_outward_degrees=outward,
            topple_risk_outward_rate_deg_s=speed, topple_risk_charged_seconds=charged,
            topple_risk_anchor_angle_deg=abs(self.anchor),
            topple_risk_peak_angle_deg=abs(self.anchor)+self.peak,
            topple_risk_anchor_signed_angle_deg=self.anchor,
            topple_risk_relative_rotation_deg=self.rotation,
            topple_risk_rotation_direction=self.direction,
            topple_risk_peak_outward_degrees=self.peak,
            topple_risk_reversal_degrees=max(0.0,self.peak-directional),
            topple_risk_wrapped_delta_deg=increment)
        return finish()



class _DrivingEvidence:
    """Reconstruct P2 incidents from source observations, not claimed counters."""
    def __init__(self):
        self.last = None
        self.frontier = None
        self.motion = self.inverted = self.recovery = 0.0
        self.anchor = None
        self.inversion_start = None
        self.still = self.rollback = 0.

    def update(self, record, contiguous, cfg, paid):
        angle, distance = record.get('body_angle_deg'), record.get('distance_m')
        stamp = record.get('outcome_observation_captured_at')
        eligible = (not record.get('terminated') and not record.get('reward_deferred')
                    and record.get('visual_reward_suppressed') is None and _number(distance))
        grounded = (record.get('ground_valid') is True and record.get('airborne') is False
                    and record.get('single_wheel_contact') is False)
        if cfg['pose_detector_version'] == 2:
            front, rear = record.get('front_clearance_radii'), record.get('rear_clearance_radii')
            contact = ((_number(front) and _number(rear) and -.5 <= min(front, rear) <= .55)
                       or (record.get('roof_contact') is True and _number(angle) and abs(angle) >= 140))
        else:
            clearance = record.get('min_wheel_clearance_radii')
            contact = _number(clearance) and -.5 <= clearance <= .55
        grounded = bool(grounded and contact)
        qualified = bool(eligible and _number(angle) and -180 <= angle <= 180 and grounded)
        if not contiguous or not qualified:
            self.last, self.anchor = None, None
            self.motion = self.inverted = 0.0
        action = record.get('executed_action', record.get('action', record.get('driving_action')))
        held = type(action) is int and action in (1, 2)
        chain = bool(qualified and self.last is not None)
        dt = stamp-self.last[0] if chain else 0.0
        delta = distance-self.last[1] if chain else None
        new = max(0., distance-self.frontier) if chain and self.frontier is not None else 0.
        if eligible:
            self.frontier = distance if self.frontier is None else max(self.frontier, distance)
        old_motion, old_inverted = self.motion, self.inverted
        speed, slope = record.get('visual_speed_radii_s'), record.get('terrain_slope_under_deg')
        rollback_rate = cfg['uphill_rollback_cost_per_second']
        old_rollback = self.rollback
        rolling = (chain and rollback_rate and delta <= 0 and action in (0, 1) and self.last[2] in (0, 1)
                   and abs(angle) < 85 and _number(slope) and 10 <= slope <= 90 and _number(speed) and speed < -1)
        self.rollback = old_rollback+dt if rolling else 0.
        self.motion = (old_motion+dt if chain and delta == 0 and held and self.last[2] == action
                       and (speed is None or _number(speed) and abs(speed) <= 1.) else 0.)
        self.inverted = (old_inverted+dt if chain and abs(angle) >= cfg['inverted_degrees']
                         and abs(self.last[3]) >= cfg['inverted_degrees'] else 0.)
        grace = cfg['stationary_inversion_seconds']
        previous_still, self.still = self.still, 0.
        if (grace and eligible and _number(stamp) and _number(angle) and cfg['inverted_degrees'] <= abs(angle) <= 180
                and record.get('ground_valid') is False and record.get('airborne') is False):
            start = self.inversion_start
            if (not contiguous or not start or distance != start[1]
                    or abs((angle - start[2] + 180) % 360 - 180) > 5):
                self.inversion_start = stamp, distance, angle
            self.still = stamp - self.inversion_start[0]
        else:
            self.inversion_start = None
        reason, charge, rate = None, 0., 0.
        if self.still > grace:
            reason, rate = 'stationary_inversion', cfg['inverted_cost_per_second']
            charge = max(0., self.still-grace) - max(0., previous_still-grace)
        elif self.inverted > cfg['inverted_grace_seconds']:
            reason, rate = 'inverted', cfg['inverted_cost_per_second']
            charge = max(0., self.inverted-cfg['inverted_grace_seconds'])-max(0., old_inverted-cfg['inverted_grace_seconds'])
        elif self.rollback > .3:
            reason, rate = 'uphill_rollback', rollback_rate
            charge = self.rollback - max(.3, old_rollback)
        elif self.motion > cfg['motion_stall_grace_seconds']:
            reason, rate = 'held_pedal', cfg['motion_stall_cost_per_second']
            charge = max(0., self.motion-cfg['motion_stall_grace_seconds'])-max(0., old_motion-cfg['motion_stall_grace_seconds'])
        cost = min(charge*rate, max(0., cfg['stall_episode_cap']-paid))
        if cost > 0 and grounded and self.anchor is None:
            self.anchor = self.frontier
        anchor = self.anchor
        slope = record.get('terrain_slope_under_deg')
        stable = (qualified and _number(slope) and abs(angle) < 60
                  and abs((angle-slope+180) % 360-180) <= 30)
        recovered = bool(chain and stable and anchor is not None and new > 0
                         and distance >= anchor+cfg['recovery_min_new_progress_m'])
        bonus = min(cfg['recovery_bonus'], max(0., cfg['recovery_episode_cap']-self.recovery)) if recovered else 0.
        self.recovery += bonus
        if recovered:
            self.anchor = None
        self.last = (stamp, distance, action, angle) if qualified else None
        return dict(driving_reward_version=2, reward_stall=-cost, reward_recovery=bonus,
            driving_evidence_eligible=qualified, driving_contiguous=chain, driving_grounded=grounded,
            driving_dt_seconds=dt, driving_distance_delta_m=delta, driving_new_progress_m=new,
            driving_max_distance_m=self.frontier, driving_no_motion_seconds=self.motion,
            driving_inverted_seconds=self.inverted, driving_stall_charged_seconds=charge,
            driving_stall_reason=reason, driving_recovery_confirmed=recovered,
            driving_recovery_armed=self.anchor is not None, driving_recovery_anchor_m=anchor,
            driving_recovery_total=self.recovery,
            driving_action=action if type(action) is int and action in (0, 1, 2) else None,
            **({'uphill_rollback_seconds': self.rollback} if rollback_rate or 'uphill_rollback_seconds' in record else {}),
            **({'stationary_inverted_seconds': self.still} if grace or 'stationary_inverted_seconds' in record else {}))


class _AirEvidence:
    """Independent causal air/landing replay from retained same-frame terrain."""
    def __init__(self):
        self.paid = 0.0
        self.clear()

    def clear(self):
        self.rapid_last = None
        self.clear_balance()

    def clear_balance(self):
        self.last = None
        self.air_time = 0.0

    def _rapid_cost(self, record, cfg, eligible):
        angle = record.get('body_angle_deg')
        stamp = record.get('outcome_observation_captured_at')
        previous = self.rapid_last
        if not (eligible and _number(angle) and -180 <= angle <= 180 and _number(stamp) and stamp >= 0):
            self.rapid_last = None
            return 0.
        self.rapid_last = (stamp, angle)
        if previous is None:
            return 0.
        dt = stamp - previous[0]
        if not (0 < dt <= cfg['max_sample_gap_seconds'] and 25 <= angle <= 80
                and 90 <= (angle - previous[1]) / dt <= 360):
            return 0.
        action = record.get('executed_action', record.get('action', record.get('driving_action')))
        front, rear = record.get('front_clearance_radii'), record.get('rear_clearance_radii')
        if not (type(action) is int and action == 1 and record.get('ground_valid') is True
                and record.get('single_wheel_contact') is True and record.get('airborne') is False
                and _number(front) and front > 2.5 and _number(rear) and -.15 <= rear <= .55
                and record.get('min_wheel_clearance_radii') == rear):
            return 0.
        under, ahead = record.get('terrain_slope_under_deg'), record.get('terrain_slope_ahead_deg')
        for slope, drop in ((under, -10), (ahead, -14)):
            if _number(slope) and ((slope >= 15 and angle - slope < 12) or (angle < 28 and slope <= drop)):
                return 0.
        return dt * cfg['rapid_lift_cost_per_second']

    def update(self, record, contiguous, cfg, eligible, driving_v2):
        result = dict(reward_air_balance=0., air_balance_penalty_episode_total=self.paid,
            air_balance_touchdown_penalty=0., air_balance_touchdown_error_deg=None,
            wheel_lift_throttle_penalty=0., air_balance_phase='unknown',
            clearance_rate_radii_s=None, air_time_seconds=0., pitch_vs_terrain_deg=None)
        if not contiguous:
            self.clear()
        rapid_cost = self._rapid_cost(record, cfg, eligible) if cfg['rapid_lift_cost_per_second'] else 0.
        angle, stamp = record.get('body_angle_deg'), record.get('outcome_observation_captured_at')
        under, ahead = record.get('terrain_slope_under_deg'), record.get('terrain_slope_ahead_deg')
        clearance = record.get('min_wheel_clearance_radii')
        valid = (_number(angle) and -180 <= angle <= 180 and _number(stamp) and stamp >= 0
                 and record.get('ground_valid') is True and _number(clearance))
        if cfg['pose_detector_version'] == 2 and valid:
            if (not all(_number(record.get(k)) for k in ('front_clearance_radii', 'rear_clearance_radii'))
                    or not any(_number(v) for v in (under, ahead))
                    or clearance >= .65 and record.get('airborne') is not True):
                valid = False
        if driving_v2 and (not eligible or not any(_number(v) for v in (under, ahead))):
            valid = False
        if not valid:
            self.clear_balance()
            if rapid_cost:
                total = min(rapid_cost, max(0., cfg['air_balance_episode_cap'] - self.paid))
                self.paid += total
                result.update(reward_air_balance=-total,
                              air_balance_penalty_episode_total=self.paid,
                              wheel_lift_throttle_penalty=total)
            return result
        clearance = max(0., clearance) if clearance < -.5 else clearance
        airborne = bool(record.get('airborne')) or clearance >= .65
        single = bool(record.get('single_wheel_contact'))
        dt, velocity, clearance_rate = 0., None, None
        if self.last is not None:
            dt = stamp-self.last['stamp']
            if 0 < dt <= cfg['max_sample_gap_seconds']:
                turn = (angle-self.last['angle']+180) % 360-180
                if abs(turn) <= 60 and abs(turn)/dt <= 480:
                    velocity = turn/dt
                clearance_rate = (clearance-self.last['clearance'])/dt
            else:
                self.clear_balance()
                dt = 0.
        prior_air = self.last is not None and self.last['airborne']
        prior_duration = self.air_time
        if airborne and _number(under) and _number(ahead):
            slope = .65*ahead+.35*under
        else:
            slope = (ahead if airborne and _number(ahead) else under if _number(under)
                     else ahead if _number(ahead) else 0.)
        pitch = (angle-slope+180) % 360-180
        self.air_time = prior_duration+dt if airborne and prior_air and dt > 0 else 0.
        touchdown = prior_air and not airborne and clearance <= .55
        if touchdown:
            phase = 'touchdown'
        elif airborne:
            phase = ('outgoing' if not prior_air or clearance_rate is not None and clearance_rate > 1
                     else 'incoming' if clearance_rate is not None and clearance_rate < -1 else 'airborne')
        else:
            phase = 'outgoing' if single and clearance_rate is not None and clearance_rate > .5 else 'grounded'
        continuous = impact = wheel = 0.
        impact_error = None
        air_enabled = any(cfg[k] > 0 for k in ('air_balance_cost_per_second', 'landing_impact_cost_scale',
                                                'wheel_lift_throttle_cost_per_second', 'rapid_lift_cost_per_second'))
        if eligible and (air_enabled or cfg['stable_landing_bonus'] > 0):
            if (airborne or single) and dt > 0 and cfg['air_balance_cost_per_second'] > 0:
                excess = max(0., min(1., (abs(pitch)-cfg['air_balance_deadband_deg'])/cfg['air_balance_scale_deg']))
                spin = (.5*min(1., (abs(velocity)-90)/180) if (phase == 'outgoing' or single)
                        and velocity is not None and abs(velocity) > 90
                        and (pitch*velocity > 0 or abs(pitch) < 10) else 0.)
                multiplier = (2. if pitch*velocity > 0 else .35) if velocity is not None and abs(pitch) >= 10 and abs(velocity) >= 20 else 1.
                phase_rate = {'incoming': 1.5, 'outgoing': 1.25, 'airborne': 1.}.get(phase, .85)
                continuous = dt*cfg['air_balance_cost_per_second']*min(1.25, excess+spin)*multiplier*phase_rate
            action = record.get('executed_action', record.get('action', record.get('driving_action')))
            front, rear = record.get('front_clearance_radii'), record.get('rear_clearance_radii')
            deadband = cfg['wheel_lift_clearance_deadband_radii']
            if dt > 0 and cfg['wheel_lift_throttle_cost_per_second'] > 0:
                downhill = angle < 28 and (_number(under) and under <= -10 or _number(ahead) and ahead <= -14)
                climb = _number(under) and under >= 15 and pitch < 12
                lift = (front if action == 1 and not downhill and not climb and _number(front) and front > deadband
                        and (not _number(rear) or front > rear+.35) else rear if action == 2 and _number(rear)
                        and rear > deadband and (not _number(front) or rear > front+.35) else None)
                if lift is not None:
                    wheel = dt*cfg['wheel_lift_throttle_cost_per_second']*min(1., (lift-deadband)/cfg['wheel_lift_clearance_scale_radii'])
            wheel = max(wheel, rapid_cost)
            if touchdown and prior_duration >= cfg['landing_min_air_seconds'] and (cfg['landing_impact_cost_scale'] > 0 or cfg['stable_landing_bonus'] > 0):
                impact_error = max(abs(pitch), abs(self.last['pitch']))
                if impact_error > cfg['landing_deadband_deg']:
                    impact = cfg['landing_impact_cost_scale']*min(1., (impact_error-cfg['landing_deadband_deg'])/cfg['landing_scale_deg'])
        total = min(continuous+impact+wheel, max(0., cfg['air_balance_episode_cap']-self.paid))
        impact = min(impact, total)
        wheel = min(wheel, max(0., total-impact))
        self.paid += total
        self.last = dict(stamp=stamp, angle=angle, clearance=clearance, airborne=airborne, pitch=pitch)
        result.update(reward_air_balance=-total, air_balance_penalty_episode_total=self.paid,
            air_balance_touchdown_penalty=impact, air_balance_touchdown_error_deg=impact_error,
            wheel_lift_throttle_penalty=wheel, air_balance_phase=phase,
            clearance_rate_radii_s=clearance_rate, air_time_seconds=self.air_time, pitch_vs_terrain_deg=pitch)
        return result


def _same_evidence(observed, expected):
    if type(expected) is bool:
        return type(observed) is bool and observed == expected
    if expected is None or isinstance(expected, str):
        return observed == expected
    return _close(observed, expected)


def audit_rewards(events, configuration):
    """Pure audit of recorded transitions; no trainer, device or filesystem calls.

    Legacy rollout_index and optional batch_episode_index identify each reset,
    independently of the optimizer batch. Missing reset baselines are explicitly
    unverified; first/terminal/missing observations are otherwise checked.
    """
    base = configuration.get('reward', {})
    scale, terminal_penalty = base.get('distance_scale', 1.0), base.get('terminal_penalty', -5.0)
    enabled = 'visual_reward' in configuration
    cfg = {**VISUAL_DEFAULTS, **configuration.get('visual_reward', {})}
    if (not _number(scale) or scale < 0 or not _number(terminal_penalty) or terminal_penalty > 0
            or any(not _number(value) or value < 0 for value in cfg.values())):
        raise ValueError('Reward audit requires finite configured reward parameters')
    if (not 0 < cfg['topple_tilt_degrees'] < 180 or cfg['topple_sustain_seconds'] <= 0
            or not 0 < cfg['topple_min_rotation_degrees'] <= 90 or cfg['max_sample_gap_seconds'] <= 0):
        raise ValueError('Reward audit requires valid topple confirmation bounds')
    topple_version = cfg['topple_detector_version']
    if type(topple_version) is not int or topple_version not in (1, 2, 3):
        raise ValueError('Reward audit requires supported integer topple detector version')
    eligibility_version = cfg['topple_eligibility_version']
    if (type(eligibility_version) is not int or eligibility_version not in (1, 2)
            or eligibility_version == 2 and topple_version != 3):
        raise ValueError('Reward audit requires supported topple eligibility version')
    driving_version, progress_version = cfg['driving_reward_version'], base.get('version', 1)
    if (type(driving_version) is not int or driving_version not in (1, 2)
            or type(progress_version) is not int or progress_version != driving_version
            or type(cfg['pose_detector_version']) is not int or cfg['pose_detector_version'] not in (1, 2)):
        raise ValueError('Reward audit requires matching supported progress/driving versions')
    if cfg['uphill_rollback_cost_per_second'] and (driving_version != 2 or cfg['pose_detector_version'] != 2):
        raise ValueError('Rollback requires driving v2 and Trophy v2')
    if cfg['rapid_lift_cost_per_second'] and (driving_version != 2 or cfg['pose_detector_version'] != 2):
        raise ValueError('Rapid lift requires driving v2 and Trophy v2')
    if cfg['stationary_inversion_seconds'] and (cfg['stationary_inversion_seconds'] < 1
            or driving_version != 2 or cfg['pose_detector_version'] != 2):
        raise ValueError('Stationary inversion requires Trophy v2 and at least one second of evidence')
    if (not 90 < cfg['inverted_degrees'] <= 180 or cfg['recovery_min_new_progress_m'] <= 0
            or min(cfg['motion_stall_grace_seconds'], cfg['inverted_grace_seconds'],
                   cfg['air_balance_scale_deg'], cfg['landing_scale_deg'],
                   cfg['landing_min_air_seconds'], cfg['wheel_lift_clearance_scale_radii']) <= 0):
        raise ValueError('Reward audit requires valid driving/air bounds')
    air_enabled = any(cfg[k] > 0 for k in ('air_balance_cost_per_second',
        'landing_impact_cost_scale', 'wheel_lift_throttle_cost_per_second', 'rapid_lift_cost_per_second'))
    progress_records = {}
    topple_enabled = enabled and cfg['topple_cost_per_second'] > 0
    previous = {}
    states = {}
    checked = mismatches = transitions = shaped = deferred_count = detected_count = paid_count = 0
    totals = {name: 0.0 for name in AUDIT_COMPONENTS}
    total_reward = 0.0
    max_episode_stall = 0.0
    max_episode_topple = max_incident_topple = 0.0
    topple_checked = topple_confirmed = 0
    excluded = dict(first_measurements=0, terminal_transitions=0, missing_distance_observations=0)
    errors, examples = Counter(), []
    coverage = Counter()
    progress_seen = set()

    def episode_key(event):
        return (event.get('rollout_index'), event.get('batch_episode_index', 0))

    def error(event, reason):
        errors[reason] += 1
        if len(examples) < 24:
            examples.append(dict(rollout_index=event.get('rollout_index'), index=event.get('index'), reason=reason))

    def check_progress(event, record, progress):
        nonlocal checked, mismatches
        rollout, distance = episode_key(event), record.get('distance_m')
        if rollout not in progress_seen:
            progress_seen.add(rollout)
            baseline = event.get('reward_baseline')
            if baseline is None:
                coverage['reset_baseline_missing'] += 1
            elif (not isinstance(baseline, dict) or not _number(baseline.get('distance_m'))
                    or not _number(baseline.get('confidence'))
                    or baseline['confidence'] < base.get('min_confidence', .9)
                    or not _number(baseline.get('state_confidence'))
                    or baseline['state_confidence'] < base.get('min_confidence', .9)
                    or not _number(baseline.get('captured_at'))
                    or not _integer(baseline.get('source_sequence_id'))
                    or not _number(record.get('outcome_observation_captured_at'))
                    or baseline['captured_at'] >= record['outcome_observation_captured_at']
                    or baseline['source_sequence_id'] >= record.get('outcome_source_sequence_id', -1)
                    or baseline.get('stream_epoch') != record.get('outcome_stream_epoch')):
                error(event, 'reset_baseline_evidence_invalid')
            else:
                previous[rollout] = baseline['distance_m']
        if progress_version == 2:
            prior = progress_records.get(rollout)
            chain = (prior is None or (all(record.get(k) == prior.get(k) for k in STREAM_FIELDS)
                     and _integer(record.get('outcome_source_sequence_id'))
                     and record['outcome_source_sequence_id'] > prior.get('outcome_source_sequence_id', -1)))
            trusted = _number(distance) and not record.get('reward_deferred')
            frontier = previous.get(rollout)
            new = (max(0., distance-frontier) if trusted and frontier is not None and chain
                   and not (prior and prior.get('reward_deferred')) and not record.get('terminated') else 0.)
            after = max(frontier, distance) if trusted and frontier is not None else distance if trusted else frontier
            expected_fields = dict(reward_progress_version=2, progress_max_before_m=frontier,
                progress_max_distance_m=after, progress_new_max_m=new, progress_scale=scale,
                progress_contiguous=chain, progress_distance_trusted=trusted)
            for name, value in expected_fields.items():
                if name not in record or not _same_evidence(record[name], value):
                    error(event, 'progress_evidence_mismatch:'+name)
            if type(record.get('reward_progress_version')) is not int:
                error(event, 'progress_version_not_integer')
            checked += 1
            mismatches += not _close(progress, new*scale)
            if after is not None:
                previous[rollout] = after
            progress_records[rollout] = record
            if record.get('terminated'):
                coverage['terminal_progress_checked'] += 1
            return
        if distance is None:
            excluded['missing_distance_observations'] += 1
            if record.get('terminated'):
                coverage['terminal_distance_unavailable'] += 1
            expected = 0.0
        elif _number(distance) and rollout in previous:
            expected = scale*(distance-previous[rollout])
        elif _number(distance):
            excluded['first_measurements'] += 1
            coverage['first_progress_without_baseline'] += 1
            previous[rollout] = distance
            return
        else:
            expected = None
        checked += 1
        mismatches += not _close(progress, expected)
        if _number(distance):
            previous[rollout] = distance
        if record.get('terminated'):
            coverage['terminal_progress_checked'] += 1

    for event in events:
        if event.get('event') != 'transition':
            continue
        transitions += 1
        rollout, distance = episode_key(event), event.get('distance_m')
        if (not _integer(event.get('rollout_index'))
                or not _integer(event.get('batch_episode_index', 0))):
            error(event, 'episode_accounting_identity_invalid')
            continue
        has_components = any(name in event for name in AUDIT_COMPONENTS)
        progress = event.get('reward_progress') if has_components or enabled else event.get('reward')
        if event.get('late_terminal'):
            before, extension = event.get('pre_terminal_visual_reward_evidence'), event.get('terminal_extension_components')
            if isinstance(before, dict) and isinstance(extension, dict):
                check_progress(event, {**before, 'reward_deferred': event.get('pre_terminal_reward_deferred', False)},
                               before.get('reward_progress'))
                if progress_version == 2:
                    checked += 1
                    mismatches += not _close(extension.get('reward_progress'), 0.)
                else:
                    check_progress(event, event, extension.get('reward_progress'))
            else:
                error(event, 'late_terminal_progress_evidence_missing')
        else:
            if not has_components and event.get('terminated') and _number(progress):
                progress -= terminal_penalty
            check_progress(event, event, progress)
        if not has_components:
            if enabled:
                error(event, 'configured_shaping_components_missing')
            continue
        shaped += 1
        if not enabled:
            error(event, 'shaping_components_without_configuration')
        if (not all(_number(event.get(name)) for name in COMPONENTS)
                or any(not _number(event.get(k, 0.0)) for k in (TOPPLE_COMPONENT, *OPTIONAL_COMPONENTS))
                or not _number(event.get('reward'))):
            error(event, 'components_or_total_not_finite')
            continue
        if driving_version == 1 and ('reward_recovery' in event or event.get('driving_reward_version', 1) != 1):
            error(event, 'legacy_row_carries_driving_v2')
        if driving_version == 2 and any(k not in event for k in ('reward_recovery', 'driving_reward_version')):
            error(event, 'configured_driving_components_missing')
        if air_enabled and 'reward_air_balance' not in event:
            error(event, 'configured_air_component_missing')
        if cfg['stable_landing_bonus'] > 0 and 'reward_landing' not in event:
            error(event, 'configured_landing_component_missing')
        if topple_enabled and TOPPLE_COMPONENT not in event:
            error(event, 'configured_topple_component_missing')
        if topple_enabled or (enabled and topple_version in (2, 3)) or 'topple_detector_version' in event:
            row_version = event.get('topple_detector_version', 1)
            if type(row_version) is not int or row_version != topple_version:
                error(event, 'topple_row_version_invalid_or_configuration_mismatch')
        outer_posture_only, eligibility_valid = _pose_eligibility(event, cfg)
        if not eligibility_valid:
            error(event, 'topple_eligibility_invalid_or_configuration_mismatch')
        components = {name: event.get(name, 0.0) for name in AUDIT_COMPONENTS}
        for name, value in components.items():
            totals[name] += value
        total_reward += event['reward']
        if not _close(sum(components.values()), event['reward']):
            error(event, 'component_sum_mismatch')
        if (components['reward_terminal'] > 0 or components['reward_refuel'] < 0
                or components['reward_stall'] > 0 or components[TOPPLE_COMPONENT] > 0
                or components['reward_air_balance'] > 0 or components['reward_recovery'] < 0
                or components['reward_landing'] < 0):
            error(event, 'component_sign_violation')
        if not air_enabled and components['reward_air_balance']:
            error(event, 'air_penalty_without_enabled_configuration')
        if not cfg['stable_landing_bonus'] and components['reward_landing']:
            error(event, 'landing_bonus_without_enabled_configuration')
        if not topple_enabled and components[TOPPLE_COMPONENT]:
            error(event, 'topple_penalty_without_enabled_configuration')
        if not _close(components['reward_terminal'], terminal_penalty if event.get('terminated') else 0):
            error(event, 'terminal_component_mismatch')
        if event.get('reward_deferred') is True:
            deferred_count += 1
            if (any(components[name] for name in (*COMPONENTS, 'reward_recovery', 'reward_landing'))
                    or (components[TOPPLE_COMPONENT] or components['reward_air_balance']) and not outer_posture_only
                    or event.get('distance_m') is not None or event.get('terminated')):
                error(event, 'deferred_reward_not_zero_or_inconsistent')

        # A late terminal extends an already executed gameplay transition. Its
        # nested evidence describes the visual terms earned before the terminal.
        record = event
        if event.get('late_terminal'):
            before = event.get('pre_terminal_visual_reward_evidence')
            extension = event.get('terminal_extension_components')
            if (not isinstance(before, dict) or not isinstance(extension, dict)
                    or not all(_number(before.get(k)) and _number(extension.get(k)) for k in COMPONENTS)
                    or not _number(before.get(TOPPLE_COMPONENT, 0.0))
                    or not _number(extension.get(TOPPLE_COMPONENT, 0.0))
                    or any(not _number(r.get(k, 0.)) for r in (before, extension) for k in OPTIONAL_COMPONENTS)):
                error(event, 'late_terminal_component_evidence_missing')
                continue
            required = []
            if driving_version == 2:
                required += [*PROGRESS_FIELDS, *DRIVING_NUMERIC_FIELDS, *DRIVING_BOOL_FIELDS,
                             'driving_reward_version', 'driving_stall_reason', 'reward_recovery']
            if air_enabled or components['reward_air_balance']:
                required += ['reward_air_balance', 'air_balance_phase', *AIR_NUMERIC_FIELDS, *AIR_BOOL_FIELDS]
            if cfg['stable_landing_bonus']:
                required += ['reward_landing', 'landing_bonus_episode_total']
            if any(name not in before for name in required):
                error(event, 'late_terminal_retained_provenance_missing')
            if driving_version == 2 and any(k not in extension for k in ('reward_recovery', 'reward_air_balance')):
                error(event, 'late_terminal_optional_components_missing')
            if cfg['stable_landing_bonus'] and 'reward_landing' not in extension:
                error(event, 'late_terminal_landing_component_missing')
            if topple_enabled and (TOPPLE_COMPONENT not in before or TOPPLE_COMPONENT not in extension):
                error(event, 'late_terminal_topple_component_missing')
            if any(not _close(before.get(k, 0.0)+extension.get(k, 0.0), components[k]) for k in AUDIT_COMPONENTS):
                error(event, 'late_terminal_component_sum_mismatch')
            if any(extension.get(k, 0.) for k in ('reward_refuel', 'reward_stall', TOPPLE_COMPONENT, *OPTIONAL_COMPONENTS)):
                error(event, 'late_terminal_extension_paid_visual_reward')
            record = {**event, **before, 'terminated': False,
                      'reward_deferred': event.get('pre_terminal_reward_deferred', False)}
            components = {name: before.get(name, 0.0) for name in AUDIT_COMPONENTS}
            pre_posture_only, pre_eligibility_valid = _pose_eligibility(record, cfg)
            if not pre_eligibility_valid:
                error(event, 'pre_terminal_topple_eligibility_invalid')
            if record['reward_deferred'] and (any(components[name] for name in (*COMPONENTS, 'reward_recovery', 'reward_landing'))
                    or (components[TOPPLE_COMPONENT] or components['reward_air_balance']) and not pre_posture_only):
                error(event, 'pre_terminal_deferred_reward_not_zero')

        topple_type = {1: _ToppleEvidence, 2: _ToppleEvidenceV2, 3: _ToppleEvidenceV3}[topple_version]
        state = states.setdefault(rollout, {'paid': 0, 'stall': 0.0, 'last': None, 'pending': {}, 'seen': set(), 'stall_started': None, 'fuel': _FuelEvidence(), 'topple': topple_type(), 'driving': _DrivingEvidence(), 'air': _AirEvidence(), 'landing': 0., 'version': None})
        last = state['last']
        stamp = record.get('outcome_observation_captured_at')
        sequence = record.get('outcome_source_sequence_id')
        context = tuple(record.get(k) for k in STREAM_FIELDS)
        prior_stamp = last.get('outcome_observation_captured_at') if last else None
        dt = stamp-prior_stamp if _number(stamp) and _number(prior_stamp) else None
        contiguous = (last is not None and context == tuple(last.get(k) for k in STREAM_FIELDS)
                      and _number(dt) and 0 < dt <= cfg['max_sample_gap_seconds']
                      and _integer(sequence) and _integer(last.get('outcome_source_sequence_id'))
                      and sequence > last['outcome_source_sequence_id'])
        if last is not None and not contiguous:
            state['pending'].clear()
        suppressed = record.get('visual_reward_suppressed')
        if suppressed not in (None, 'ineligible_frame', 'distance_deferred'):
            error(event, 'unknown_suppression_reason')
        if suppressed == 'ineligible_frame':
            state['pending'].clear()
            if components['reward_refuel'] or components['reward_stall'] or components[TOPPLE_COMPONENT]:
                error(event, 'ineligible_frame_paid_visual_reward')
        if record.get('reward_deferred') or suppressed == 'distance_deferred':
            posture_only, _ = _pose_eligibility(record, cfg)
            if (components['reward_refuel'] or components['reward_stall']
                    or components[TOPPLE_COMPONENT] and not posture_only):
                error(event, 'deferred_frame_paid_visual_reward')
        for name in ('fuel_fraction', 'body_angle_deg', 'near_vertical_stall_seconds',
                     'stall_penalty_episode_total', 'refuel_events_paid', 'visual_measurement_ms', *REFUEL_FIELDS):
            value = record.get(name)
            if value is not None and not _number(value):
                error(event, 'visual_measurement_not_finite:'+name)
        fraction, angle = record.get('fuel_fraction'), record.get('body_angle_deg')
        if fraction is not None and (not _number(fraction) or not 0 <= fraction <= 1):
            error(event, 'fuel_fraction_out_of_bounds')
        if angle is not None and (not _number(angle) or not -180 <= angle <= 180):
            error(event, 'body_angle_out_of_bounds')
        has_topple_evidence = (topple_enabled or (enabled and topple_version in (2, 3))
                              or any(name in record for name in (*TOPPLE_FIELDS, *TOPPLE_V2_FIELDS))
                              or 'topple_risk_confirmed' in record or 'topple_detector_version' in record
                              or 'topple_risk_persisting' in record)
        expected_driving = None
        if driving_version == 2:
            speed = record.get('visual_speed_radii_s')
            if ((cfg['uphill_rollback_cost_per_second'] and 'visual_speed_radii_s' not in record)
                    or (speed is not None and (not cfg['uphill_rollback_cost_per_second'] or not _number(speed)
                        or abs(speed) > 24 or not contiguous or not _number(angle) or suppressed is not None
                        or not _number(record.get('distance_m')) or record.get('reward_deferred')))):
                error(event, 'invalid_visual_speed_evidence')
            expected_driving = state['driving'].update(record, contiguous, cfg, state['stall'])
            for name, value in expected_driving.items():
                # Historical P2 rows did not retain ground on deferred frames.
                # Ground cannot qualify or pay anything on those rows anyway.
                if name == 'driving_grounded' and cfg['pose_detector_version'] == 1 and record.get('reward_deferred'):
                    if type(record.get(name)) is not bool:
                        error(event, 'driving_ground_flag_not_boolean')
                    continue
                if name not in record or not _same_evidence(record[name], value):
                    error(event, 'driving_evidence_mismatch:'+name)
            if type(record.get('driving_reward_version')) is not int:
                error(event, 'driving_version_not_integer')
        posture_only, _ = _pose_eligibility(record, cfg)
        posture_eligible = (not record.get('terminated') and suppressed != 'ineligible_frame'
            and (_number(record.get('distance_m')) and not record.get('reward_deferred') or posture_only))
        if driving_version == 2:
            posture_eligible = (not record.get('terminated') and suppressed is None
                and _number(record.get('distance_m')) and not record.get('reward_deferred')
                and expected_driving['driving_stall_reason'] is None)
        topple_record = record
        if driving_version == 2 and (not posture_eligible or air_enabled and record.get('ground_valid') is True):
            topple_record = {**record, 'visual_reward_suppressed': 'ineligible_frame', 'reward_deferred': False}
        expected_topple = state['topple'].update(topple_record, contiguous, cfg)
        has_air = air_enabled or 'reward_air_balance' in record
        if has_air:
            for name in AIR_BOOL_FIELDS:
                if type(record.get(name)) is not bool:
                    error(event, 'air_boolean_evidence_invalid:'+name)
            for name in AIR_NUMERIC_FIELDS:
                if name not in record or record[name] is not None and not _number(record[name]):
                    error(event, 'air_numeric_evidence_invalid:'+name)
            expected_air = state['air'].update(record, contiguous, cfg, posture_eligible, driving_version == 2)
            for name, value in expected_air.items():
                if name not in record or not _same_evidence(record[name], value):
                    error(event, 'air_evidence_mismatch:'+name)
        else:
            expected_air = dict(air_balance_phase='unknown', air_balance_touchdown_error_deg=None)
        if components['reward_recovery'] and (components[TOPPLE_COMPONENT] or components['reward_air_balance']):
            error(event, 'recovery_duplicates_posture_cost')
        if cfg['stable_landing_bonus'] or 'reward_landing' in record:
            landing_error = expected_air.get('air_balance_touchdown_error_deg')
            clean = (driving_version == 2 and expected_driving['driving_evidence_eligible'] and posture_eligible
                     and expected_air['air_balance_phase'] == 'touchdown'
                     and landing_error is not None and landing_error <= cfg['landing_deadband_deg']
                     and _number(record.get('progress_new_max_m')) and record['progress_new_max_m'] > 0
                     and not any(components[k] for k in ('reward_stall', TOPPLE_COMPONENT, 'reward_recovery', 'reward_air_balance')))
            landing = min(cfg['stable_landing_bonus'], max(0., cfg['stable_landing_episode_cap']-state['landing'])) if clean else 0.
            state['landing'] += landing
            if not _close(components['reward_landing'], landing) or not _close(record.get('landing_bonus_episode_total'), state['landing']):
                error(event, 'landing_bonus_evidence_mismatch')
        if has_topple_evidence:
            topple_checked += 1
            observed_version = record.get('topple_detector_version', 1)
            if type(observed_version) is not int or observed_version != topple_version:
                error(event, 'topple_detector_version_invalid_or_configuration_mismatch')
            if (not _number(stamp) or stamp < 0 or not _integer(sequence)
                    or not all(_integer(value) for value in context)):
                error(event, 'topple_source_provenance_invalid')
            confirmed = record.get('topple_risk_confirmed')
            if type(confirmed) is not bool or confirmed is not expected_topple['topple_risk_confirmed']:
                error(event, 'topple_confirmation_not_supported_by_observations')
            topple_confirmed += expected_topple['topple_risk_confirmed']
            if topple_version in (2, 3):
                persisting = record.get('topple_risk_persisting')
                if type(persisting) is not bool or persisting is not expected_topple['topple_risk_persisting']:
                    error(event, 'topple_persistence_not_supported_by_observations')
            fields = (*TOPPLE_FIELDS, *TOPPLE_V2_FIELDS) if topple_version in (2, 3) else TOPPLE_FIELDS
            if topple_version == 3:
                fields += TOPPLE_V3_FIELDS
                incident_confirmed = record.get('topple_risk_incident_confirmed')
                if (type(incident_confirmed) is not bool
                        or incident_confirmed is not expected_topple['topple_risk_incident_confirmed']):
                    error(event, 'topple_incident_confirmation_not_supported_by_observations')
                for name in TOPPLE_V3_REASONS:
                    if name not in record or record[name] != expected_topple[name]:
                        error(event, 'topple_reason_disagrees_with_observations:'+name)
            for name in fields:
                value = record.get(name)
                signed_rate = (topple_version in (2, 3) and name == 'topple_risk_outward_rate_deg_s'
                    or topple_version == 3 and name in ('topple_risk_anchor_signed_angle_deg',
                        'topple_risk_relative_rotation_deg', 'topple_risk_rotation_direction',
                        'topple_risk_wrapped_delta_deg', 'topple_risk_incident_direction'))
                if not _number(value) or (value < 0 and not signed_rate):
                    error(event, 'topple_provenance_invalid:'+name)
                elif not _close(value, expected_topple[name]):
                    error(event, 'topple_provenance_disagrees_with_observations:'+name)
            if (not _integer(record.get('topple_risk_sample_count'))
                    or (topple_version == 1 and record.get('topple_risk_sample_count', 0) > 3)):
                error(event, 'topple_sample_count_invalid')
        if not _close(components[TOPPLE_COMPONENT], expected_topple[TOPPLE_COMPONENT]):
            error(event, 'topple_penalty_rate_or_cap_mismatch')
        max_episode_topple = max(max_episode_topple, expected_topple['topple_penalty_episode_total'])
        max_incident_topple = max(max_incident_topple, expected_topple['topple_penalty_incident_total'])
        version = record.get('refuel_detector_version', 1)
        if version not in (1, 2) or (state['version'] is not None and version != state['version']):
            error(event, 'refuel_detector_version_invalid_or_changed')
        state['version'] = version
        expected_fuel = state['fuel'].update(fraction, stamp, sequence, contiguous,
            suppressed != 'ineligible_frame' and _number(stamp) and _integer(sequence), version)
        detected = record.get('refuel_detected')
        if bool(expected_fuel) != detected:
            error(event, 'refuel_detection_not_supported_by_samples')
        if expected_fuel:
            for name, value in expected_fuel.items():
                if name in REFUEL_FIELDS or version == 2:
                    if not (record.get(name) == value if isinstance(value, str) else _close(record.get(name), value)):
                        error(event, 'refuel_confirmation_disagrees_with_samples:'+name)
        if type(detected) is not bool:
            error(event, 'refuel_detection_not_boolean')
        elif detected:
            detected_count += 1
            if suppressed == 'ineligible_frame':
                error(event, 'refuel_detected_on_ineligible_frame')
        evidence_valid = all(_number(record.get(k)) for k in REFUEL_FIELDS)
        if evidence_valid:
            fuel_time, increase, samples, duration, source = (record[k] for k in REFUEL_FIELDS)
            evidence_valid = (fuel_time >= 0 and (8/136 if version == 2 and record.get('refuel_detection_mode') == 'full_topup' else .25)-1e-12 <= increase <= 1
                and _integer(samples) and samples >= 3 and .15-1e-12 <= duration <= 1
                and _integer(source) and _number(stamp) and 0 <= stamp-fuel_time <= cfg['pending_refuel_seconds']
                and _integer(sequence) and source <= sequence and all(_integer(v) for v in context))
        key = (context, record.get('refuel_event_timestamp'), record.get('refuel_source_sequence_id'))
        if detected or components['reward_refuel'] > 0:
            if not evidence_valid:
                error(event, 'refuel_confirmation_evidence_invalid')
            elif detected and expected_fuel:
                if key in state['seen']:
                    error(event, 'refuel_detection_repeated')
                state['seen'].add(key)
                state['pending'][key] = expected_fuel
        if _number(stamp):
            state['pending'] = {key:value for key,value in state['pending'].items()
                                if key[0] == context and 0 <= stamp-value['refuel_event_timestamp'] <= cfg['pending_refuel_seconds']}
        counter = record.get('refuel_events_paid')
        if not _integer(counter) or counter < state['paid']:
            error(event, 'refuel_paid_counter_invalid')
            increment = 0
        else:
            increment = int(counter-state['paid'])
            paid_count += increment
            if not _close(components['reward_refuel'], increment*cfg['refuel_bonus']):
                error(event, 'refuel_payment_counter_or_config_mismatch')
            if increment:
                if record.get('reward_deferred') or not _number(record.get('distance_m')):
                    error(event, 'refuel_paid_without_trusted_distance')
                if not evidence_valid or key not in state['pending'] or len(state['pending']) < increment:
                    error(event, 'refuel_payment_without_unpaid_confirmation')
                else:
                    for name, value in state['pending'][key].items():
                        if name in REFUEL_FIELDS or version == 2:
                            if not (record.get(name) == value if isinstance(value, str) else _close(record.get(name), value)):
                                error(event, 'refuel_payment_evidence_disagrees_with_confirmation:'+name)
                    oldest = sorted(state['pending'], key=lambda k: state['pending'][k]['refuel_event_timestamp'])[:increment]
                    for candidate in oldest:
                        state['pending'].pop(candidate)
            state['paid'] = int(counter)
        penalty = -components['reward_stall']
        cumulative = record.get('stall_penalty_episode_total')
        if (not _number(cumulative) or cumulative < 0 or cumulative > cfg['stall_episode_cap']+1e-8
                or not _close(cumulative, state['stall']+penalty)):
            error(event, 'stall_episode_counter_or_cap_mismatch')
        if _number(cumulative):
            max_episode_stall = max(max_episode_stall, cumulative)
        elapsed = record.get('near_vertical_stall_seconds')
        stall_observation = (_number(angle) and abs(angle) >= cfg['near_vertical_degrees']
            and _number(stamp) and _number(record.get('distance_m'))
            and not record.get('reward_deferred') and suppressed is None)
        if not stall_observation:
            state['stall_started'] = None
        elif (state['stall_started'] is None or not contiguous
                or not _close(record['distance_m'], last.get('distance_m'))):
            state['stall_started'] = stamp
        observed_elapsed = 0.0 if state['stall_started'] is None else stamp-state['stall_started']
        if not _number(elapsed) or elapsed < 0 or driving_version == 1 and not _close(elapsed, observed_elapsed):
            error(event, 'stall_duration_not_supported_by_observations')
        latency = record.get('visual_measurement_ms')
        if latency is not None and (not _number(latency) or latency < 0):
            error(event, 'visual_measurement_latency_invalid')
        # Reconstruct every charge, including zero, without trusting the
        # reported elapsed duration, component or cumulative counter.
        previous_elapsed = state.get('observed_elapsed', 0.0) if contiguous else 0.0
        charged = (max(0.0, observed_elapsed-cfg['stall_grace_seconds'])
                   - max(0.0, previous_elapsed-cfg['stall_grace_seconds'])) if observed_elapsed else 0.0
        expected_penalty = min(max(0.0, charged)*cfg['stall_cost_per_second'],
                               max(0.0, cfg['stall_episode_cap']-state['stall']))
        if driving_version == 1 and not _close(penalty, expected_penalty):
            error(event, 'stall_penalty_rate_mismatch')
        if driving_version == 2:
            expected_penalty = -expected_driving['reward_stall']
            if not _close(elapsed, 0.):
                error(event, 'driving_v2_claims_legacy_stall_duration')
        state['stall'] += expected_penalty
        state['observed_elapsed'] = observed_elapsed
        state['last'] = record
    component_report = {
        'enabled_by_configuration': enabled, 'shaped_transitions': shaped,
        'component_totals': totals, 'recorded_total_reward': total_reward,
        'refuel_events_detected': detected_count, 'refuel_events_paid': paid_count,
        'air_balance_penalty_total': -totals['reward_air_balance'],
        'recovery_reward_total': totals['reward_recovery'], 'landing_reward_total': totals['reward_landing'],
        'driving_reward_version': driving_version, 'reward_progress_version': progress_version,
        'refuel_reward_total': totals['reward_refuel'], 'stall_penalty_total': -totals['reward_stall'],
        'topple_risk_enabled': topple_enabled, 'topple_penalty_total': -totals[TOPPLE_COMPONENT],
        'topple_detector_version': topple_version,
        'topple_eligibility_version': eligibility_version,
        'topple_charges_checked': topple_checked, 'topple_confirmations_reconstructed': topple_confirmed,
        'maximum_episode_topple_penalty': max_episode_topple,
        'maximum_incident_topple_penalty': max_incident_topple,
        'episode_topple_cap': cfg['topple_episode_cap'], 'incident_topple_cap': cfg['topple_incident_cap'],
        'maximum_episode_stall_penalty': max_episode_stall, 'episode_stall_cap': cfg['stall_episode_cap'],
        'deferred_transitions': deferred_count, 'evidence_errors': sum(errors.values()),
        'evidence_error_counts': dict(errors), 'evidence_error_examples': examples,
        'passed': not errors, 'stall_charges_checked': shaped,
        'fuel_detections_reconstructed_from_samples': True,
        'scope': 'Independent reconstruction from retained fuel, pose, terrain, distance, actions and timestamps; frontier progress, stall/recovery, air/landing and topple terms including zero charges, continuity and episode budgets. Not independent source-pixel ground truth. rollout_index plus optional batch_episode_index identifies each episode reset.',
    }
    return dict(snapshot_transitions=transitions, rollouts=len(previous), checked_deltas=checked,
        mismatches=mismatches, exclusions=excluded, distance_scale=scale,
        passed=mismatches == 0 and not errors, component_audit=component_report,
        coverage=dict(coverage), coverage_complete=not coverage['reset_baseline_missing'] and not coverage['first_progress_without_baseline'],
        fully_verified=mismatches == 0 and not errors and not coverage['reset_baseline_missing'] and not coverage['first_progress_without_baseline'],
        scope='All measurable progress including terminal and missing-distance zero terms, plus first rows with explicit reset baselines. Legacy missing baselines remain unverified; passed only describes checked evidence, fully_verified requires complete baseline coverage.')


def main():
    verifier = runpy.run_path(str(Path(__file__).with_name('verify_current_run.py')))
    lock, identity = verifier['manifest_lock'], verifier['identity']
    with lock():
        m = read_json(MANIFEST)
    r = ROOT / m['run_dir']
    v = verifier['build_report'](m)
    s = read_json(r / 'status.json') if (r / 'status.json').exists() else None
    if s is not None:
        v['guard_configuration'] = {
            'available': True,
            'max_collection_retries': (s.get('limits') or {}).get('max_collection_retries'),
            **{key: s.get(key) for key in ('collection_retries', 'discarded_rollouts',
                                         'failed_collection_attempts', 'discarded_completed_steps')},
        }
    else:
        v['guard_configuration'] = {
            'available': False, 'reason': 'status.json not published',
            'configured_max_collection_retries': m.get('max_collection_retries'),
            'collection_retries': None, 'discarded_rollouts': None,
            'failed_collection_attempts': None, 'discarded_completed_steps': None,
        }
    saved_configuration = v.get('configuration') or {}
    v['guard_configuration'].update(
        timing_configuration_available=bool(saved_configuration),
        timing_guards=saved_configuration.get('timing_guards'),
        configuration_file=saved_configuration.get('path'),
        configuration_sha256=saved_configuration.get('sha256'),
        configuration_matches_launch_identity=saved_configuration.get('matches_launch_identity'),
    )
    configuration_path = r / 'configuration.json'
    events_path = r / 'events.jsonl'
    if configuration_path.exists() and events_path.exists() and v['audit'].get('available'):
        events = []
        for line in events_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                v['events_incomplete_tail'] = True
                break
        reward_audit = audit_rewards(events, read_json(configuration_path))
        v['reward_component_audit'] = reward_audit.pop('component_audit')
        v['reward_delta_audit'] = {
            'available': True,
            'verified_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'run_dir': m['run_dir'], 'configuration_file': str(configuration_path.relative_to(ROOT)),
            **reward_audit,
        }
    else:
        unavailable = {'available': False, 'passed': None, 'fully_verified': False,
                       'reason': 'No recorded transition evidence to audit', 'transitions': 0}
        v['reward_component_audit'] = dict(unavailable)
        v['reward_delta_audit'] = dict(unavailable)
    for key in ('deadline_guard', 'caffeinate'):
        recorded = m.get(key) or {}
        pid = recorded.get('pid')
        actual = subprocess.run(['ps', '-p', str(pid), '-o', 'command='],
                                capture_output=True, text=True).stdout.strip() if pid else ''
        expected = recorded.get('command') or recorded.get('process_identity', {}).get('command')
        v[key] = {'pid': pid, 'process_matches': bool(actual and expected and actual == expected),
                  'command': actual, 'expected_command_recorded': bool(expected)}
    deadline_report = ROOT / ('artifacts/native-session-002/deadline-' + m['window_id'] + '.json')
    v['deadline_guard_report_exists'] = deadline_report.exists()
    v['progress_since_previous_verification'] = {
        key: m.get(key) for key in ('last_verified_at_utc', 'checkpoint_policy_version',
                                  'updates_completed', 'transitions_collected')}
    # Merge only verification fields into the latest manifest under the same
    # lock used by the launcher. Never write the expensive audit's stale copy.
    with lock():
        current = read_json(MANIFEST)
        if identity(current) != identity(m):
            raise RuntimeError('Run identity changed during monitor verification; no report or manifest written')
        v['manifest_identity_unchanged'] = True
        report_path = r / 'monitor-verification.json'
        save_json(report_path, v)
        current.update(
            state=verified_manifest_state(current, v['status']),
            verified_run_status=v['status'], last_verified_at_utc=v['verified_at_utc'],
            process_alive=v['process_matches'],
            updates_completed=v['updates_completed'], transitions_collected=v['transitions_collected'],
            verification_file=str(report_path.relative_to(ROOT)),
            last_audit=v['audit'], last_reward_delta_audit=v['reward_delta_audit'],
            last_reward_component_audit=v['reward_component_audit'],
            last_guard_configuration=v['guard_configuration'],
        )
        if s is not None:
            durable = s.get('durable_checkpoint') or {}
            counters = durable.get('learner_counters') or v.get('learner_counters') or {}
            if counters.get('policy_version') is not None:
                current['checkpoint_policy_version'] = counters['policy_version']
            current['last_durable_checkpoint'] = s.get('durable_checkpoint')
        else:
            # A preserved checkpoint is predecessor evidence. Do not present it
            # as this run's update or replace an existing durable identity.
            checkpoint = v.get('checkpoint') or {}
            if checkpoint.get('role') == 'preserved_resume_checkpoint':
                current['last_verified_preserved_checkpoint'] = checkpoint
                if checkpoint.get('matches_preserved_sha256') and checkpoint.get('policy_version') is not None:
                    current['checkpoint_policy_version'] = checkpoint['policy_version']
        current['latest_measurements'] = {
            key: (v['last_rollout'] or {}).get(key) for key in (
                'observed_source_hz', 'scheduled_action_hz', 'action_switches_per_second',
                'completed_action_run_mean_seconds', 'episode_return', 'termination_reason',
                'inference_p95_ms', 'stream_epoch', 'publication_age_p95_ms',
                'source_age_at_schedule_p95_ms', 'visual_measurement_p95_ms')}
        current['latest_measurements_scope'] = ('completed_run_rollout' if v['last_rollout'] else
                                                 'unavailable_no_completed_rollout')
        for key in ('deadline_guard', 'caffeinate'):
            if v[key]['process_matches']:
                current[key]['verified_at_utc'] = v['verified_at_utc']
        save_json(MANIFEST, current)
    summary = {key: v.get(key) for key in (
        'verified_at_utc', 'run_dir', 'status', 'status_available', 'events_available',
        'process_matches', 'updates_completed', 'transitions_collected', 'learner_counters',
        'checkpoint', 'guard_configuration', 'audit', 'reward_delta_audit', 'reward_component_audit',
        'deadline_guard', 'caffeinate', 'deadline_guard_report_exists', 'absolute_stop', 'error')}
    summary['latest_measurements'] = current['latest_measurements']
    summary['manifest_state'] = current['state']
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
