#!/usr/bin/env python3
"""Read retained events only; emit a descriptive learning watch without device/Torch access.

update_completed is emitted after save_checkpoint in live_training.py. This watcher
requires that event, a matching complete transition group and confirmed halt. It
never infers durability from status.last_update or an in-progress collection.
"""
from __future__ import annotations
import argparse
import fcntl
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

ROOT = Path(__file__).resolve().parents[2]
COMPONENTS = ('reward_progress', 'reward_terminal', 'reward_refuel', 'reward_stall', 'reward_topple_risk')
OPERATING_CONDITIONS = ROOT/'artifacts/pipeline-repair-20261122/operating-conditions.json'


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def config_fingerprint(config):
    return digest(json.dumps(config, sort_keys=True, separators=(',', ':')).encode())


def cohort_fingerprint(configuration_fingerprint, operating_condition_id):
    if configuration_fingerprint is None:
        return None
    return digest(json.dumps([configuration_fingerprint, operating_condition_id], separators=(',', ':')).encode())


def condition_id(record):
    # Absence of a condition record is not evidence that two runs share physics.
    return record.get('operating_condition_id') or 'unverified-run:'+record['run']


def cohort_key(record):
    return cohort_fingerprint(record.get('configuration_fingerprint'), condition_id(record))


def operating_condition(run, registry):
    record = registry.get('runs', {}).get(run)
    if record is None:
        return {'operating_condition_id':'unverified-run:'+run,
                'operating_condition_verified':False,
                'operating_condition_scope':'No bound condition evidence; isolated to this run.'}
    if not isinstance(record, dict) or not isinstance(record.get('operating_condition_id'), str) or not record['operating_condition_id'].strip():
        raise ValueError('Operating-condition record needs a nonempty identity: '+run)
    refs = record.get('evidence')
    if not isinstance(refs, list) or not refs:
        raise ValueError('Operating-condition identity needs hash-bound evidence: '+run)
    for ref in refs:
        if not isinstance(ref, dict) or not isinstance(ref.get('path'), str):
            raise ValueError('Invalid operating-condition evidence reference: '+run)
        path = Path(ref['path']); path = path if path.is_absolute() else ROOT/path
        if not path.is_file() or digest(path.read_bytes()) != ref.get('sha256'):
            raise ValueError('Operating-condition evidence is absent or changed: '+run)
    return {'operating_condition_id':record['operating_condition_id'],
            'operating_condition_verified':True,
            'operating_condition_scope':record.get('description'),
            'operating_condition_evidence':refs}


def bind_operating_conditions(episodes, runs, registry, warnings):
    if not isinstance(registry, dict) or registry.get('schema_version') != 1 or not isinstance(registry.get('runs'), dict):
        raise ValueError('Invalid operating-condition registry')
    identities = {}
    for run in sorted({row['run'] for row in [*runs, *episodes]}):
        identities[run] = operating_condition(run, registry)
        if not identities[run]['operating_condition_verified']:
            warnings.append(run+': operating conditions unbound; cross-run pooling disabled')
    for row in [*runs, *episodes]:
        row.update(identities[row['run']])
        row['cohort_fingerprint'] = cohort_key(row)


def relative(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load(path):
    return json.loads(path.read_text())


def median(values):
    values = [x for x in values if number(x)]
    return statistics.median(values) if values else None


def mean(values):
    values = [x for x in values if number(x)]
    return statistics.fmean(values) if values else None


def episode_summary(rows, metrics, config, run, index, *, learning):
    minimum = config.get('reward', {}).get('min_confidence', .9)
    visual = config.get('visual_reward', {})
    trusted = [r for r in rows if number(r.get('distance_m')) and r['distance_m'] >= 0
               and number(r.get('distance_confidence')) and r['distance_confidence'] >= minimum]
    first, last = rows[0], rows[-1]
    baseline = first.get('reward_baseline', {})
    baseline_m = baseline.get('distance_m')
    baseline_ok = number(baseline_m) and number(baseline.get('confidence')) and baseline['confidence'] >= minimum
    started = baseline.get('captured_at', first.get('decision_observation_captured_at'))
    ended = last.get('outcome_observation_captured_at')
    source_seconds = ended-started if number(started) and number(ended) and ended > started else None
    progress = trusted[-1]['distance_m']-baseline_m if trusted and baseline_ok else None
    terminal = last.get('terminated') is True
    truncated = last.get('truncated') is True
    reason = last.get('truncation_reason') or metrics.get('termination_reason')
    if terminal:
        boundary = 'terminal'
    elif reason == 'clock_renewal_margin':
        boundary = 'clock_renewal_truncation'
    elif reason in ('time_limit', 'episode_time_limit'):
        boundary = 'time_limit_truncation'
    elif reason == 'rollout_limit':
        boundary = 'step_limit_truncation'
    elif truncated:
        boundary = 'other_or_unspecified_truncation'
    else:
        boundary = 'unknown'
    stall_seconds = stall_over_grace = max_stall = 0.0
    prior_stall = 0.0
    stall_evidence_rows = 0
    confirmed_rows = confirmed_bouts = pose_rows = high_tilt_rows = 0
    prior_confirmed = False
    topple_evidence_rows = 0
    grace = visual.get('stall_grace_seconds', 3.0)
    tilt = visual.get('topple_tilt_degrees', 65.0)
    for row in rows:
        stall = row.get('near_vertical_stall_seconds')
        if number(stall) and stall >= 0:
            stall_evidence_rows += 1
            # A reset/decrease begins a new measured same-distance vertical bout.
            previous = prior_stall if stall >= prior_stall else 0.0
            stall_seconds += max(0.0, stall-previous)
            stall_over_grace += max(0.0, max(0.0, stall-grace)-max(0.0, previous-grace))
            max_stall = max(max_stall, stall)
            prior_stall = stall
        else:
            prior_stall = 0.0
        confirmed = row.get('topple_risk_confirmed')
        if type(confirmed) is bool:
            topple_evidence_rows += 1
            confirmed_rows += int(confirmed)
            confirmed_bouts += int(confirmed and not prior_confirmed)
        prior_confirmed = confirmed is True
        angle = row.get('body_angle_deg')
        if number(angle):
            pose_rows += 1
            high_tilt_rows += int(abs(angle) >= tilt)
    actions = Counter(row.get('action') for row in rows)
    empirical_entropy = -sum((n/len(rows))*math.log(n/len(rows)) for n in actions.values())
    components = {key: sum(r[key] for r in rows if number(r.get(key))) for key in COMPONENTS}
    component_coverage = {key: sum(number(r.get(key)) for r in rows) for key in COMPONENTS}
    row_count = len(rows)
    unique = metrics.get('unique_rows_optimized') if learning else 0
    exposures = metrics.get('optimizer_exposures') if learning else 0
    direct_valid = type(unique) is int and 0 <= unique <= row_count
    first_risk_at = next((r.get('outcome_observation_captured_at') for r in rows if r.get('topple_risk_confirmed') is True), None)
    first_cost_at = next((r.get('outcome_observation_captured_at') for r in rows if number(r.get('reward_topple_risk')) and r['reward_topple_risk'] < 0), None)
    return {
        'run': relative(run), 'rollout_index': index, 'configuration_fingerprint': config_fingerprint(config),
        'behavior_policy': first.get('policy_version'),
        'result_policy': metrics.get('policy_version') if learning else first.get('policy_version'),
        'checkpointed_update': learning, 'rows': row_count,
        'elapsed_seconds_at_completion': metrics.get('elapsed_seconds'),
        'terminal': terminal, 'truncated': truncated, 'boundary': boundary, 'recorded_reason': reason,
        'maximum_trusted_metres': max((r['distance_m'] for r in trusted), default=None),
        'last_trusted_metres': trusted[-1]['distance_m'] if trusted else None,
        'terminal_metres': last.get('distance_m') if terminal and last in trusted else None,
        'trusted_distance_samples': len(trusted),
        'beyond_410m': any(r['distance_m'] > 410 for r in trusted),
        'beyond_500m': any(r['distance_m'] > 500 for r in trusted),
        'source_duration_seconds': source_seconds, 'reported_episode_seconds': metrics.get('episode_seconds'),
        'baseline_metres': baseline_m if baseline_ok else None,
        'measured_net_progress_metres': progress,
        'measured_net_progress_m_per_s': progress/source_seconds if number(progress) and source_seconds else None,
        'near_vertical_same_distance_seconds': stall_seconds if stall_evidence_rows == row_count else None,
        'near_vertical_seconds_after_grace': stall_over_grace if stall_evidence_rows == row_count else None,
        'maximum_near_vertical_bout_seconds': max_stall if stall_evidence_rows else None,
        'stall_evidence_rows': stall_evidence_rows,
        'topple_risk_confirmed_samples': confirmed_rows if topple_evidence_rows == row_count else None,
        'topple_risk_confirmation_bouts': confirmed_bouts if topple_evidence_rows == row_count else None,
        'any_confirmed_topple_risk': confirmed_rows > 0 if topple_evidence_rows == row_count else None,
        'topple_evidence_rows': topple_evidence_rows,
        'pose_samples': pose_rows, 'high_tilt_pose_samples': high_tilt_rows,
        'high_tilt_fraction_of_available_poses': high_tilt_rows/pose_rows if pose_rows else None,
        'sampling_policy_entropy_nats': metrics.get('sampling_entropy_mean'),
        'empirical_action_entropy_nats': empirical_entropy, 'action_counts': dict(actions),
        'direct_optimizer_unique_rows': unique if direct_valid else None,
        'direct_optimizer_row_coverage': unique/row_count if direct_valid else None,
        'optimizer_exposures': exposures if type(exposures) is int and exposures >= 0 else None,
        'optimizer_steps': metrics.get('optimizer_steps') if learning else 0,
        'epochs_completed': metrics.get('epochs_completed') if learning else 0,
        'early_stop_kl': metrics.get('early_stop_kl') if learning else None,
        'final_full_batch_approx_kl': metrics.get('final_full_batch_approx_kl') if learning else None,
        'first_topple_cost_after_confirmation_seconds': first_cost_at-first_risk_at if number(first_cost_at) and number(first_risk_at) else None,
        'terminal_after_first_risk_confirmation_seconds': ended-first_risk_at if terminal and number(ended) and number(first_risk_at) else None,
        'reward_components': components, 'reward_component_coverage': component_coverage,
        'recorded_return': sum(r['reward'] for r in rows if number(r.get('reward'))),
    }


def read_training_run(run, warnings):
    config_path = run/'configuration.json'
    events_path = run/'events.jsonl'
    if not config_path.is_file():
        return [], {'run': relative(run), 'available': False, 'reason': 'configuration absent'}
    raw_config = config_path.read_bytes()
    config = json.loads(raw_config)
    config_info = {'run': relative(run), 'configuration_sha256': digest(raw_config),
                   'configuration_fingerprint': config_fingerprint(config),
                   'reward_settings': config.get('visual_reward', {}),
                   'episode_time_limit_seconds': config.get('environment', {}).get('max_episode_seconds')}
    if not events_path.is_file():
        return [], {**config_info, 'available': False, 'reason': 'events absent; saved configuration identified',
                    'checkpointed_updates': 0}
    # Freeze the byte boundary before reading a live append-only event stream.
    boundary = events_path.stat().st_size
    consumed = 0
    sha = hashlib.sha256()
    groups = {}
    collected = {}
    seen_updates = set()
    active = None
    episodes = []
    excluded = 0
    with events_path.open('rb') as stream:
        while consumed < boundary:
            raw = stream.readline(boundary-consumed)
            if not raw:
                break
            consumed += len(raw)
            sha.update(raw)
            if not raw.endswith(b'\n'):
                warnings.append(f'{relative(run)}: ignored unfinished final event line')
                break
            try:
                event = json.loads(raw)
            except json.JSONDecodeError as error:
                raise ValueError(f'Invalid complete event line in {relative(run)}') from error
            kind = event.get('event')
            if kind == 'transition':
                active = event.get('rollout_index')
                if type(active) is not int:
                    raise ValueError('Transition lacks integer rollout_index')
                groups.setdefault(active, []).append(event)
            elif kind == 'rollout_collected':
                index = event.get('rollout_index', active)
                collected[index] = event
            elif kind == 'update_completed':
                index = event.get('rollout_index', active)
                rows = groups.pop(index, [])
                collection = collected.pop(index, {})
                valid = (index not in seen_updates and rows and event.get('updated') is True
                         and event.get('rollout_steps') == len(rows)
                         and collection.get('collected_steps') == len(rows)
                         and collection.get('halt_confirmed') is True
                         and all(row.get('index') == i for i, row in enumerate(rows)))
                seen_updates.add(index)
                if not valid:
                    warnings.append(f'{relative(run)}:{index}: excluded incomplete/ambiguous checkpointed update evidence')
                    excluded += len(rows)
                    continue
                episodes.append(episode_summary(rows, event, config, run, index, learning=True))
    excluded += sum(map(len, groups.values()))
    return episodes, {'run': relative(run), 'available': True, 'events_snapshot_bytes': consumed,
                     'events_snapshot_sha256': sha.hexdigest(), 'configuration_sha256': digest(raw_config),
                     'configuration_fingerprint': config_fingerprint(config),
                     'checkpointed_updates': len(episodes), 'excluded_noncheckpointed_or_invalid_rows': excluded,
                     'reward_settings': config.get('visual_reward', {}),
                     'episode_time_limit_seconds': config.get('environment', {}).get('max_episode_seconds')}


def aggregate(episodes):
    known_distance = [e for e in episodes if number(e['maximum_trusted_metres'])]
    duration = sum(e['source_duration_seconds'] for e in episodes if number(e['source_duration_seconds']))
    stalled = [e['near_vertical_same_distance_seconds'] for e in episodes]
    all_stall = len(stalled) == len(episodes) and all(number(x) for x in stalled)
    confirmed = [e['any_confirmed_topple_risk'] for e in episodes]
    all_topple = all(type(x) is bool for x in confirmed)
    unique = [e['direct_optimizer_unique_rows'] for e in episodes]
    rows = sum(e['rows'] for e in episodes)
    return {'episodes': len(episodes), 'episodes_with_trusted_metres': len(known_distance),
            'median_maximum_trusted_metres': median(e['maximum_trusted_metres'] for e in episodes),
            'mean_maximum_trusted_metres': mean(e['maximum_trusted_metres'] for e in episodes),
            'beyond_410_count': sum(e['beyond_410m'] for e in known_distance),
            'beyond_500_count': sum(e['beyond_500m'] for e in known_distance),
            'beyond_410_rate': sum(e['beyond_410m'] for e in known_distance)/len(known_distance) if known_distance else None,
            'beyond_500_rate': sum(e['beyond_500m'] for e in known_distance)/len(known_distance) if known_distance else None,
            'median_progress_m_per_s': median(e['measured_net_progress_m_per_s'] for e in episodes),
            'mean_sampling_entropy_nats': mean(e['sampling_policy_entropy_nats'] for e in episodes),
            'source_duration_seconds': duration,
            'near_vertical_same_distance_seconds': sum(stalled) if all_stall else None,
            'near_vertical_time_fraction': sum(stalled)/duration if all_stall and duration else None,
            'confirmed_topple_risk_episode_count': sum(confirmed) if all_topple else None,
            'confirmed_topple_risk_episode_rate': sum(confirmed)/len(episodes) if all_topple and episodes else None,
            'rows_submitted': rows,
            'direct_optimizer_unique_rows': sum(unique) if all(number(x) for x in unique) else None,
            'direct_optimizer_row_coverage': sum(unique)/rows if rows and all(number(x) for x in unique) else None,
            'kl_stopped_updates': sum(number(e['early_stop_kl']) for e in episodes),
            'mean_final_full_batch_approx_kl': mean(e['final_full_batch_approx_kl'] for e in episodes),
            'trusted_distance_row_fraction': sum(e['trusted_distance_samples'] for e in episodes)/rows if rows else None,
            'mean_return': mean(e['recorded_return'] for e in episodes),
            'reward_component_totals': {key:sum(e['reward_components'][key] for e in episodes) for key in COMPONENTS},
            'median_terminal_after_first_risk_confirmation_seconds': median(e['terminal_after_first_risk_confirmation_seconds'] for e in episodes),
            'last_trusted_distance_100m_bands': dict(Counter(str(100*int(e['last_trusted_metres']//100))+'–'+str(100*int(e['last_trusted_metres']//100)+99)+' m' for e in episodes if number(e['last_trusted_metres'])))}


def compare_cohorts(episodes, group_size, fingerprint=None, operating_condition_id=None):
    # Both configuration and operating condition must match. An unbound run is
    # isolated rather than assumed to share another run's vehicle/settings.
    configured = [e for e in episodes if e['configuration_fingerprint'] == fingerprint]
    if operating_condition_id is None and configured:
        operating_condition_id = condition_id(configured[-1])
    same = [e for e in configured if condition_id(e) == operating_condition_id]
    terminals = [e for e in same if e['terminal']]
    result = {'configuration_fingerprint': fingerprint,
              'operating_condition_id':operating_condition_id,
              'cohort_fingerprint':cohort_fingerprint(fingerprint, operating_condition_id),
              'configuration_terminal_count':sum(e['terminal'] for e in configured),
              'terminal_count': len(terminals),
              'required_terminals_per_disjoint_cohort': group_size, 'cohorts_disjoint': True,
              'status': 'insufficient_terminal_evidence', 'tuning_recommendation': None,
              'recommendation_is_automatic_action': False,
              'scope': 'Descriptive changing-policy training cohorts, not a randomized fixed-policy evaluation. Return is never a tuning trigger.'}
    if len(terminals) < 2*group_size:
        result['reason'] = f'Need {2*group_size} terminal episodes under one configuration and operating condition; have {len(terminals)}. Truncations are censored, not failures.'
        return result
    earlier = terminals[-2*group_size:-group_size]
    later = terminals[-group_size:]
    a,b = aggregate(earlier),aggregate(later)
    result.update(earlier=a, later=b, earlier_episode_ids=[e['id'] for e in earlier], later_episode_ids=[e['id'] for e in later])
    if a['episodes_with_trusted_metres'] != group_size or b['episodes_with_trusted_metres'] != group_size:
        result.update(status='insufficient_measurement_coverage', reason='Every terminal episode needs trusted distance evidence.')
        return result
    change = b['median_maximum_trusted_metres']-a['median_maximum_trusted_metres']
    result['median_distance_change_metres'] = change
    mean_change = b['mean_maximum_trusted_metres']-a['mean_maximum_trusted_metres']
    result['mean_distance_change_metres'] = mean_change
    threshold_gain = b['beyond_410_rate'] > a['beyond_410_rate'] or b['beyond_500_rate'] > a['beyond_500_rate']
    # Better tail crossings must not suppress diagnosis when both central
    # distance measures decline. This selects review, never parameter changes.
    if change < 0 and mean_change < 0:
        reason = 'Both mean and median distance declined; assess mechanism evidence, not shaped return.'
        if threshold_gain:
            reason += ' Distance-threshold crossing gains remain mixed evidence and do not remove the need for diagnosis.'
        result.update(status='descriptive_decline_in_disjoint_cohorts', reason=reason)
    elif change > 0 or mean_change > 0 or threshold_gain:
        result.update(status='descriptive_distance_gain_or_mixed_signal', reason='At least one distance measure increased; this is not a causal improvement claim.')
        return result
    else:
        result.update(status='descriptive_stagnation_in_disjoint_cohorts', reason='Neither median/mean distance nor either distance threshold improved; assess mechanism evidence, not shaped return.')
    mechanisms=[]
    if number(b['near_vertical_time_fraction']) and b['near_vertical_time_fraction'] >= .10:
        mechanisms.append('At least 10% of later terminal source time was measured near-vertical at unchanged trusted distance. Review those recorded bouts before considering a bounded stall parameter change; current grace is already recorded in reward_settings.')
    if number(b['confirmed_topple_risk_episode_rate']) and b['confirmed_topple_risk_episode_rate'] >= .50:
        mechanisms.append('At least half of later terminal episodes contained confirmed image-angle topple-risk evidence. Review timing against loss of progress before considering a bounded topple-cost change; this does not establish the cause of death.')
    if mechanisms:
        result['tuning_recommendation']={'kind':'evidence_review_only','reasons':mechanisms,'requires':'Inspect retained episodes and rule out censoring or changed operating conditions before selecting any parameter. No parameter value or restart is prescribed.'}
    return result


def rolling_terminal_statistics(episodes, size=10):
    groups={};result=[]
    for episode in episodes:
        if not episode['terminal']:
            continue
        group=groups.setdefault(cohort_key(episode),[])
        group.append(episode)
        if len(group)>=size:
            recent=group[-size:]
            values=aggregate(recent)
            result.append({'ordinal':episode['ordinal'],'configuration_fingerprint':episode['configuration_fingerprint'],
                           'operating_condition_id':condition_id(episode),'cohort_fingerprint':cohort_key(episode),
                           'terminal_window_size':size,'median_maximum_trusted_metres':values['median_maximum_trusted_metres'],
                           'mean_maximum_trusted_metres':values['mean_maximum_trusted_metres'],
                           'beyond_410_rate':values['beyond_410_rate'],'beyond_500_rate':values['beyond_500_rate']})
    return result


def diagnostic_checklist(episodes, comparison):
    eligible = comparison['status'] in ('descriptive_decline_in_disjoint_cohorts', 'descriptive_stagnation_in_disjoint_cohorts')
    current = [e for e in episodes if cohort_key(e) == comparison['cohort_fingerprint']]
    terminal = [e for e in current if e['terminal']]
    a = comparison.get('earlier', {})
    b = comparison.get('later', aggregate(terminal))
    return {'assessment_status':'evidence_review_due' if eligible else 'descriptive_checks_only_no_stagnation_conclusion',
            'configuration_fingerprint': comparison['configuration_fingerprint'],
            'operating_condition_id':comparison['operating_condition_id'],
            'cohort_fingerprint':comparison['cohort_fingerprint'],
            'current_condition_terminal_count': len(terminal),
            'current_configuration_terminal_count':comparison['configuration_terminal_count'],
            'eligible_for_stagnation_review':eligible,
            'checks':[
                {'topic':'Reward components versus metres', 'evidence':{'earlier_mean_return':a.get('mean_return'),'later_mean_return':b.get('mean_return'),'earlier_mean_max_metres':a.get('mean_maximum_trusted_metres'),'later_mean_max_metres':b.get('mean_maximum_trusted_metres'),'later_components':b.get('reward_component_totals')}, 'question':'Does refuel reward grow while metres and threshold crossing stay flat? Keep stall/topple costs separate; higher return alone is not better driving.'},
                {'topic':'Topple cost timing', 'evidence':{'later_risk_episode_rate':b.get('confirmed_topple_risk_episode_rate'),'later_median_seconds_first_confirmation_to_terminal':b.get('median_terminal_after_first_risk_confirmation_seconds')}, 'question':'Inspect confirmed risk bouts and cost onset against the approach to terminal. Angles are not contact/terrain truth, so this alone cannot establish that the penalty was too late.'},
                {'topic':'Terrain or distance bottleneck', 'evidence':{'earlier_last_trusted_100m_bands':a.get('last_trusted_distance_100m_bands'),'later_last_trusted_100m_bands':b.get('last_trusted_distance_100m_bands')}, 'question':'Do repeated terminal episodes cluster near the same section with similar action/tilt traces? Last readable distance can precede death; bands suggest review locations, not a proven terrain cause.'},
                {'topic':'Optimizer coverage, KL and entropy', 'evidence':{'later_direct_coverage':b.get('direct_optimizer_row_coverage'),'later_kl_stopped_updates':b.get('kl_stopped_updates'),'later_mean_full_batch_kl':b.get('mean_final_full_batch_approx_kl'),'earlier_entropy':a.get('mean_sampling_entropy_nats'),'later_entropy':b.get('mean_sampling_entropy_nats')}, 'question':'Check whether poor direct row inclusion, KL early stopping or collapsing sampling entropy accompanies weak distance gains before attributing the problem to rewards.'},
                {'topic':'Censoring and distance visibility', 'evidence':{'current_condition_boundary_counts':dict(Counter(e['boundary'] for e in current)),'earlier_trusted_distance_fraction':a.get('trusted_distance_row_fraction'),'later_trusted_distance_fraction':b.get('trusted_distance_row_fraction')}, 'question':'Keep clock/time/step resets out of terminal failure cohorts and inspect missing-distance coverage. A short censored rollout or unreadable terminal is not evidence of poor driving.'},
                {'topic':'Stall rule already active after three seconds', 'evidence':{'later_measured_near_vertical_seconds':b.get('near_vertical_same_distance_seconds'),'later_measured_near_vertical_time_fraction':b.get('near_vertical_time_fraction')}, 'question':'Review real near-vertical, unchanged-distance bouts. General low-speed or horizontal stalls are outside this measurement; do not claim that lowering the existing three-second grace fixes unmeasured behavior.'}]}


def read_canary(path, target_fingerprint, warnings):
    if not (path/'report.json').is_file() or not (path/'configuration.json').is_file():
        return {'available':False,'reason':'Canary report/configuration absent'}
    report=load(path/'report.json');config=load(path/'configuration.json');episodes=[]
    if report.get('passed') is not True or report.get('optimizer_updates') != 0:
        return {'available':False,'reason':'Canary is not a passed frozen-policy no-learning report'}
    for ep in report.get('episodes',[]):
        file=path/f"transitions-{ep['index']:02d}.jsonl"
        rows=[json.loads(line) for line in file.read_text().splitlines() if line]
        if not rows or ep.get('passed') is not True or ep['metrics'].get('halt_confirmed') is not True:
            warnings.append(f'{relative(path)}:{ep["index"]}: excluded incomplete canary episode');continue
        episodes.append(episode_summary(rows,ep['metrics'],config,path,ep['index'],learning=False))
    terminal=[e for e in episodes if e['terminal']]
    return {'available':True,'run':relative(path),'same_configuration':config_fingerprint(config)==target_fingerprint,
            'configuration_sha256':digest((path/'configuration.json').read_bytes()),
            'configuration_fingerprint':config_fingerprint(config),'frozen_behavior_policies':sorted({e['behavior_policy'] for e in episodes}),
            'optimizer_updates':0,'episodes':episodes,'terminal_summary':aggregate(terminal),
            'comparison_status':'underpowered_descriptive_reference_only',
            'limitation':'Only three terminal episodes at frozen policy167; changing-policy training is not a matched evaluation. No improvement or regression claim against this canary.'}


HTML = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HCR1 learning watch</title><style>
html,body,main{background:transparent}body{margin:0;color:var(--foreground,#263644);font:14px/1.45 system-ui,sans-serif}main{margin:0;padding:0}h2{font-size:17px;margin:0 0 10px}.muted{color:var(--muted-foreground,#607385)}article{background:var(--card,transparent);border:1px solid var(--border,#d5dce2);border-radius:var(--radius,12px);padding:16px;margin:12px 0}.stats{display:flex;gap:20px;flex-wrap:wrap}.stat strong{font-size:23px;display:block}svg{display:block;width:100%;height:300px}.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12px}.dot{display:inline-block;border:2px solid var(--chart-1,#16856f);background:var(--chart-1,#16856f);width:8px;height:8px;border-radius:50%;margin-right:6px}.hollow{background:transparent}.orange{background:var(--chart-2,#b77913);border-color:var(--chart-2,#b77913)}.median-line{display:inline-block;width:16px;border-top:3px solid var(--chart-3,#6b5cbe);margin-right:6px}table{border-collapse:collapse;width:100%;font-size:12px}td,th{text-align:right;border-bottom:1px solid var(--border,#d5dce2);padding:6px}td:first-child,th:first-child{text-align:left}.scroll{overflow:auto}.badge{color:var(--foreground,#263644);font-weight:600}#detail{min-height:38px;color:var(--muted-foreground,#607385);font-size:12px}code{font-size:11px;overflow-wrap:anywhere}footer{font-size:12px;color:var(--muted-foreground,#607385)}details summary{cursor:pointer;font-weight:600}</style><main>
<p class="muted" id="subtitle"></p><article><div class="stats" id="stats"></div><p class="badge" id="verdict"></p><p id="reason"></p><p>Only completed, checkpointed updates are included. A hollow point is a censored episode: clock, time or step truncation is not a failed drive.</p></article>
<article><h2>Maximum trusted metres per completed episode</h2><div class="legend"><span><i class="dot"></i>Terminal</span><span><i class="dot hollow"></i>Truncated</span><span><i class="dot orange"></i>Frozen policy167 canary</span><span><i class="median-line"></i>Rolling10-terminal median</span></div><svg id="chart" viewBox="0 0 1100 390" role="img" aria-label="Measured distance by completed episode"></svg><p id="detail">Hover, focus or select a point for its measured evidence.</p><p class="muted">Dashed reference lines show 410 m and 500 m. Death distance may be unreadable; each point is the maximum accepted measurement. The three-episode canary is underpowered. Rolling medians use overlapping windows for visualization; comparisons below use disjoint cohorts.</p></article>
<article><h2>Disjoint terminal cohorts</h2><p id="cohorts"></p><div class="scroll" id="comparison"></div><p id="recommendation"></p></article>
<article><details><summary>Completed episode evidence</summary><p class="muted">Topple risk is an image-angle heuristic, not verified physical overturning. Stall duration covers only near-vertical posture at unchanged trusted distance. Entropy is the mean sampling-policy entropy in nats.</p><div class="scroll"><table id="episodes"></table></div></details></article>
<article><details><summary>Adversarial diagnostic checks</summary><p id="diagnostic-status"></p><div id="diagnostics"></div></details></article><footer><details><summary>Settings, definitions and limitations</summary><p id="settings"></p><p id="limits"></p><p id="warnings"></p></details></footer></main><script>
const D=__DATA__;const $=id=>document.getElementById(id);const fmt=(x,n=1)=>typeof x==='number'&&Number.isFinite(x)?x.toFixed(n):'unknown';const esc=x=>String(x??'unknown').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const C=D.cohort_comparison;
$('subtitle').textContent='Generated '+D.generated_at_utc+' · window '+(D.window_id??'unknown');
$('stats').innerHTML=[['Checkpointed episodes',D.episodes.length],['Terminal episodes',D.episodes.filter(e=>e.terminal).length],['Censored episodes',D.episodes.filter(e=>e.truncated).length],['Best trusted metres',fmt(Math.max(...D.episodes.map(e=>e.maximum_trusted_metres??0)))],['Direct optimizer coverage',D.overall.direct_optimizer_row_coverage===null?'unknown':fmt(100*D.overall.direct_optimizer_row_coverage)+'%']].map(([k,v])=>'<div class="stat"><strong>'+esc(v)+'</strong>'+esc(k)+'</div>').join('');
$('verdict').textContent=C.status.replaceAll('_',' ');$('reason').textContent=C.reason;
$('cohorts').textContent='Requires '+C.required_terminals_per_disjoint_cohort+' earlier and '+C.required_terminals_per_disjoint_cohort+' later terminal episodes under one identical configuration and operating condition. Available: '+C.terminal_count+'. '+C.scope;
if(C.earlier){const keys=[['Median max metres','median_maximum_trusted_metres'],['Beyond410 rate','beyond_410_rate'],['Beyond500 rate','beyond_500_rate'],['Median progress m/s','median_progress_m_per_s'],['Stall time fraction','near_vertical_time_fraction'],['Topple-risk episode rate','confirmed_topple_risk_episode_rate'],['Mean policy entropy','mean_sampling_entropy_nats']];$('comparison').innerHTML='<table><tr><th>Measure</th><th>Earlier</th><th>Later</th></tr>'+keys.map(([label,key])=>'<tr><td>'+label+'</td><td>'+fmt(C.earlier[key],3)+'</td><td>'+fmt(C.later[key],3)+'</td></tr>').join('')+'</table>'}
$('recommendation').textContent=C.tuning_recommendation?C.tuning_recommendation.reasons.join(' ')+' '+C.tuning_recommendation.requires:'No parameter change is recommended from this snapshot. Shaped return alone never triggers tuning.';
const cols=[['Episode',e=>e.ordinal],['Policy',e=>e.behavior_policy+' → '+e.result_policy],['Max m',e=>fmt(e.maximum_trusted_metres)],['End',e=>e.boundary],['m/s',e=>fmt(e.measured_net_progress_m_per_s,2)],['Stall s',e=>fmt(e.near_vertical_same_distance_seconds)],['Risk bouts',e=>e.topple_risk_confirmation_bouts],['Entropy',e=>fmt(e.sampling_policy_entropy_nats,3)],['Direct rows',e=>e.direct_optimizer_unique_rows+'/'+e.rows]];
$('episodes').innerHTML='<tr>'+cols.map(([name])=>'<th>'+esc(name)+'</th>').join('')+'</tr>'+D.episodes.map(e=>'<tr>'+cols.map(([,f])=>'<td>'+esc(f(e))+'</td>').join('')+'</tr>').join('');
$('settings').textContent='Saved reward settings: '+JSON.stringify(D.current_reward_settings)+'. The stall grace is already '+(D.current_reward_settings.stall_grace_seconds??'unknown')+' seconds.';$('limits').textContent=D.limitations.join(' ');$('warnings').textContent=D.warnings.length?'Snapshot warnings: '+D.warnings.join('; '):'No snapshot parsing or coverage warnings.';
$('diagnostic-status').textContent=D.adversarial_diagnostics.assessment_status.replaceAll('_',' ');$('diagnostics').innerHTML=D.adversarial_diagnostics.checks.map(c=>'<p><strong>'+esc(c.topic)+'</strong><br>'+esc(c.question)+'<br><code>'+esc(JSON.stringify(c.evidence))+'</code></p>').join('');
const theme=getComputedStyle(document.body),color=(name,fallback)=>theme.getPropertyValue(name).trim()||fallback;const grid=color('--border','#d5dce2'),label=color('--muted-foreground','#607385'),green=color('--chart-1','#16856f'),orange=color('--chart-2','#b77913'),purple=color('--chart-3','#6b5cbe'),surface=color('--card','#ffffff');const svg=$('chart'),NS='http://www.w3.org/2000/svg',shape=(tag,attrs,text)=>{const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;svg.append(n);return n};const base=D.canary_reference.available?D.canary_reference.episodes:[];const points=[...base.map(e=>({...e,canary:true})),...D.episodes];const maxY=Math.max(550,...points.map(e=>e.maximum_trusted_metres??0))*1.08,left=65,right=1060,plotTop=20,bottom=330;const x=i=>left+(i+1)/(points.length+1)*(right-left),y=m=>bottom-m/maxY*(bottom-plotTop);
for(let m=0;m<=maxY;m+=100){shape('line',{x1:left,x2:right,y1:y(m),y2:y(m),stroke:grid});shape('text',{x:left-10,y:y(m)+5,fill:label,'text-anchor':'end','font-size':12},m)}
for(const m of [410,500]){shape('line',{x1:left,x2:right,y1:y(m),y2:y(m),stroke:label,'stroke-dasharray':'5 5'});shape('text',{x:right,y:y(m)-5,fill:label,'text-anchor':'end','font-size':12},m+' m')}
if(base.length){const sep=(x(base.length-1)+x(base.length))/2;shape('line',{x1:sep,x2:sep,y1:plotTop,y2:bottom,stroke:orange,'stroke-dasharray':'3 5'})}
let medianPath='',priorConfig=null;for(const item of D.rolling_terminal_statistics){medianPath+=(priorConfig===item.cohort_fingerprint?'L':'M')+x(base.length+item.ordinal-1)+' '+y(item.median_maximum_trusted_metres)+' ';priorConfig=item.cohort_fingerprint}if(medianPath)shape('path',{d:medianPath,fill:'none',stroke:purple,'stroke-width':3,opacity:.85});points.forEach((e,i)=>{if(e.maximum_trusted_metres===null)return;const color=e.canary?orange:green;const n=shape('circle',{cx:x(i),cy:y(e.maximum_trusted_metres),r:5,fill:e.truncated?surface:color,stroke:color,'stroke-width':2,tabindex:0});const detail=(e.canary?'Frozen canary '+(e.rollout_index+1):'Episode '+e.ordinal)+' · '+fmt(e.maximum_trusted_metres)+' m · '+e.boundary+' · policy '+e.behavior_policy+' · '+fmt(e.measured_net_progress_m_per_s,2)+' m/s · near-vertical same-distance '+fmt(e.near_vertical_same_distance_seconds)+' s · confirmed risk bouts '+(e.topple_risk_confirmation_bouts??'unknown')+' · '+e.run;const title=document.createElementNS(NS,'title');title.textContent=detail;n.append(title);for(const event of ['pointerenter','focus','click'])n.addEventListener(event,()=>$('detail').textContent=detail);if(points.length<=25||i===0||i===points.length-1||i%Math.ceil(points.length/15)===0)shape('text',{x:x(i),y:bottom+23,fill:label,'text-anchor':'middle','font-size':11},e.canary?'C'+(i+1):e.ordinal)});shape('text',{x:(left+right)/2,y:bottom+50,fill:label,'text-anchor':'middle','font-size':13},'Canary reference, then chronological checkpointed training episodes');
</script></html>'''


def atomic_write(path, contents):
    descriptor, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w') as stream:
            stream.write(contents); stream.flush(); os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name): os.unlink(name)


def active_configuration(manifest, runs):
    active = Path(manifest['run_dir'])
    active = active if active.is_absolute() else ROOT/active
    info = next((row for row in runs if (ROOT/row['run']).resolve()==active.resolve()), None)
    saved = active/'configuration.json'
    if info:
        return {**info, 'configuration_fingerprint':info.get('configuration_fingerprint'),
                'reward_settings':info.get('reward_settings',{}),
                'identity_source':'active_run_saved_configuration' if info.get('configuration_fingerprint') else 'active_run_configuration_not_yet_available'}
    if saved.is_file():
        raw = saved.read_bytes(); config = json.loads(raw)
        return {'run':relative(active),'configuration_sha256':digest(raw),
                'configuration_fingerprint':config_fingerprint(config),
                'reward_settings':config.get('visual_reward',{}),
                'identity_source':'active_run_saved_configuration'}
    # Never promote the last historical episode's configuration into a new run.
    return {'run':relative(active),'configuration_fingerprint':None,'reward_settings':{},
            'identity_source':'active_run_configuration_not_yet_available'}


def write_snapshot(args):
    manifest=load(args.manifest);run_paths=manifest.get('new_window_runs',[])
    if not isinstance(run_paths,list) or not all(isinstance(p,str) for p in run_paths):
        raise ValueError('Manifest new_window_runs must be a path list')
    warnings=[];episodes=[];runs=[]
    for name in dict.fromkeys(run_paths):
        run=Path(name);run=run if run.is_absolute() else ROOT/run
        group,info=read_training_run(run,warnings);episodes.extend(group);runs.append(info)
    registry_path=getattr(args,'operating_conditions',OPERATING_CONDITIONS)
    registry=load(registry_path) if registry_path.is_file() else {'schema_version':1,'runs':{}}
    bind_operating_conditions(episodes,runs,registry,warnings)
    for i,e in enumerate(episodes,1):
        e['ordinal']=i;e['id']=e['run']+':'+str(e['rollout_index'])
    active=active_configuration(manifest,runs)
    active.update(operating_condition(active['run'],registry))
    active['cohort_fingerprint']=cohort_key(active)
    comparison=compare_cohorts(episodes,args.cohort_size,active['configuration_fingerprint'],active['operating_condition_id'])
    reference=read_canary(args.canary,comparison['configuration_fingerprint'],warnings)
    canary_condition=operating_condition(relative(args.canary),registry)
    reference.update(canary_condition, same_operating_condition=canary_condition['operating_condition_id']==active['operating_condition_id'])
    data={'schema_version':3,'generated_at_utc':datetime.now(timezone.utc).isoformat(),
          'window_id':manifest.get('window_id'),'manifest':relative(args.manifest),
          'active_run':manifest['run_dir'],'active_configuration':active,
          'fixed_cutoff_utc':manifest.get('monitor_stop_after_utc'),
          'operating_conditions_registry':{'path':relative(registry_path),'sha256':digest(registry_path.read_bytes()) if registry_path.is_file() else None},
          'scope':'Completed checkpointed update events only; startup, failed partials and uncheckpointed work excluded.',
          'durability_evidence':'update_completed is emitted only after save_checkpoint. No checkpoint/Torch load or status inference.',
          'runs':runs,'episodes':episodes,'overall':aggregate(episodes),
          'boundary_counts':dict(Counter(e['boundary'] for e in episodes)),
          'current_reward_settings':active['reward_settings'],
          'cohort_comparison':comparison,'canary_reference':reference,'warnings':warnings,
          'adversarial_diagnostics':diagnostic_checklist(episodes,comparison),
          'rolling_terminal_statistics':rolling_terminal_statistics(episodes,args.cohort_size),
          'limitations':['Trusted maximum or last metres can precede an unreadable terminal; actual death distance is unknown then.',
                        'Truncations are censored observations and excluded from terminal cohort comparisons, never counted as driving failures.',
                        'Net progress rate is last trusted distance minus reset baseline divided by source-time episode duration, independent of additive rewards.',
                        'Near-vertical stall evidence covers unchanged trusted distance with the configured angle condition; other stuck behavior is unmeasured.',
                        'Confirmed topple-risk bouts are consecutive image-angle confirmation intervals, not verified physical overturns or causes of death.',
                        'Sampling entropy and direct optimizer row coverage are reported separately from empirical action frequencies and submitted row counts.',
                        'Two disjoint terminal cohorts are a descriptive monitoring threshold, not statistical proof. Changing policies, censoring and adaptive inspection limit causal inference.',
                        'Configuration equality alone does not establish equal vehicle/settings; unbound operating conditions are isolated by run.',
                        'The three frozen-policy167 canary episodes are an underpowered reference. No tuning action, device action or source/configuration modification is performed.']}
    json_path=args.output/'summary.json';html_path=args.output/'index.html'
    atomic_write(json_path,json.dumps(data,indent=2,allow_nan=False)+'\n')
    embedded=json.dumps(data,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    atomic_write(html_path,HTML.replace('__DATA__',embedded))
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=ROOT/'artifacts/native-session-002/active-monitor.json')
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/pipeline-repair-20261122/learning-watch')
    parser.add_argument('--canary',type=Path,default=ROOT/'artifacts/pipeline-repair-20261122/native-10hz-topple-003')
    parser.add_argument('--operating-conditions',type=Path,default=OPERATING_CONDITIONS)
    parser.add_argument('--cohort-size',type=int,default=10)
    args=parser.parse_args()
    if args.cohort_size<10:
        parser.error('Cohort size cannot be below10 terminal episodes')
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'.learning-watch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        data=write_snapshot(args)
    comparison=data['cohort_comparison']
    print(json.dumps({'summary':relative(args.output/'summary.json'),'chart':relative(args.output/'index.html'),'checkpointed_updates':len(data['episodes']),
                      'boundary_counts':data['boundary_counts'],'cohort_status':comparison['status'],
                      'terminal_cohort_count':comparison['terminal_count'],'tuning_recommendation':comparison['tuning_recommendation'],
                      'warnings':data['warnings']},indent=2))


if __name__=='__main__':
    main()
