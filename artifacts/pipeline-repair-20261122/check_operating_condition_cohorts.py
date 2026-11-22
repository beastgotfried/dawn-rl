#!/usr/bin/env python3
"""Focused offline checks for operating-condition-aware monitoring.

Only read retained run evidence and exercise pure monitor functions. Snapshot
output is temporary; active manifest/reward-loop state are never written.
"""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'artifacts/pipeline-repair-20261122'
REPORT = BASE / 'operating-condition-cohort-checks.json'
checks = []


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(name, condition, detail=None):
    checks.append({'name': name, 'passed': bool(condition), **({'detail': detail} if detail else {})})
    if not condition:
        raise AssertionError(name)


def rejects(name, function):
    try:
        function()
    except ValueError:
        check(name, True)
    else:
        check(name, False)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    monitor_paths = [ROOT / 'artifacts/native-session-002/active-monitor.json', BASE / 'reward-loop-state.json']
    before = {str(p.relative_to(ROOT)): sha(p) for p in monitor_paths}
    watcher = module('operating_condition_check_watcher', BASE / 'learning_watch.py')
    loop = module('operating_condition_check_loop', BASE / 'reward_loop.py')
    manifest = json.loads(monitor_paths[0].read_text())
    old_state = json.loads(monitor_paths[1].read_text())
    registry = json.loads((BASE / 'operating-conditions.json').read_text())

    with tempfile.TemporaryDirectory(prefix='hcr-condition-checks-') as temp:
        args = SimpleNamespace(manifest=monitor_paths[0], output=Path(temp),
                               canary=BASE / 'native-10hz-topple-003', cohort_size=10)
        actual = watcher.write_snapshot(args)
        comp = actual['cohort_comparison']
        active = actual['active_configuration']
        check('actual active run is completed run027', actual['active_run'] == 'artifacts/hcr-10hz-027')
        check('all checkpointed history preserved', len(actual['episodes']) == 77)
        check('config-only terminal count preserved separately', comp['configuration_terminal_count'] == 41)
        check('upgraded-car active terminal count is twenty', comp['terminal_count'] == 20)
        check('both active disjoint cohorts contain only upgraded run027 episodes',
              len(comp['earlier_episode_ids']) == len(comp['later_episode_ids']) == 10
              and all(x.startswith('artifacts/hcr-10hz-027:') for x in comp['earlier_episode_ids'] + comp['later_episode_ids']))
        check('active condition is independently verified', active['operating_condition_verified'] is True)
        check('existing final distance means retained',
              comp['earlier']['mean_maximum_trusted_metres'] == 239.8
              and comp['later']['mean_maximum_trusted_metres'] == 281.9)
        condition_rolling = [r for r in actual['rolling_terminal_statistics']
                             if r['cohort_fingerprint'] == active['cohort_fingerprint']]
        post_terminals = [e for e in actual['episodes']
                          if e['run'] == actual['active_run'] and e['terminal']]
        check('rolling statistics wait for ten terminals within upgraded condition',
              len(condition_rolling) == 11
              and condition_rolling[0]['ordinal'] == post_terminals[9]['ordinal']
              and condition_rolling[0]['median_maximum_trusted_metres'] == 163.0)
        check('diagnostics retain configuration count but use active condition evidence',
              actual['adversarial_diagnostics']['current_condition_terminal_count'] == 20
              and actual['adversarial_diagnostics']['current_configuration_terminal_count'] == 41)

        # Unknown runs with identical configurations must not silently share a cohort.
        template = actual['episodes'][0]
        raw = [dict(copy.deepcopy(template), run='artifacts/unknown-a', id='unknown-a:0'),
               dict(copy.deepcopy(template), run='artifacts/unknown-b', id='unknown-b:0')]
        run_infos = [{'run': row['run'], 'configuration_fingerprint': row['configuration_fingerprint']} for row in raw]
        warnings = []
        watcher.bind_operating_conditions(raw, run_infos, {'schema_version': 1, 'runs': {}}, warnings)
        check('unknown conditions use separate run-isolated fallbacks',
              raw[0]['operating_condition_id'] == 'unverified-run:artifacts/unknown-a'
              and raw[1]['operating_condition_id'] == 'unverified-run:artifacts/unknown-b'
              and raw[0]['cohort_fingerprint'] != raw[1]['cohort_fingerprint'])
        check('unknown condition is explicitly unverified',
              not raw[0]['operating_condition_verified'] and not raw[1]['operating_condition_verified'])
        check('condition-specific comparison excludes another same-config unknown run',
              watcher.compare_cohorts(raw, 10, raw[0]['configuration_fingerprint'], raw[0]['operating_condition_id'])['terminal_count'] == int(raw[0]['terminal']))

        # Same confirmed condition should permit continuation across run directories.
        reference = next(iter(registry['runs'].values()))
        synthetic_registry = {'schema_version': 1, 'runs': {
            'artifacts/unknown-a': copy.deepcopy(reference),
            'artifacts/unknown-b': copy.deepcopy(reference)}}
        watcher.bind_operating_conditions(raw, run_infos, synthetic_registry, [])
        check('bound shared condition pools only matching configuration and condition',
              raw[0]['operating_condition_verified'] and raw[1]['operating_condition_verified']
              and raw[0]['cohort_fingerprint'] == raw[1]['cohort_fingerprint'])
        for label, mutate in [
            ('changed evidence hash rejects pooling', lambda x: x['evidence'][0].update(sha256='0'*64)),
            ('absent evidence file rejects pooling', lambda x: x['evidence'][0].update(path='artifacts/nonexistent-condition-evidence.json')),
            ('empty evidence list rejects pooling', lambda x: x.update(evidence=[])),
            ('empty condition identity rejects pooling', lambda x: x.update(operating_condition_id='')),
        ]:
            invalid_registry = copy.deepcopy(synthetic_registry)
            mutate(invalid_registry['runs']['artifacts/unknown-a'])
            rejects(label, lambda: watcher.bind_operating_conditions(copy.deepcopy(raw), copy.deepcopy(run_infos), invalid_registry, []))
        rejects('unsupported registry schema rejects pooling',
                lambda: watcher.bind_operating_conditions([], [], {'schema_version': 2, 'runs': {}}, []))

        # Existing unresolved review must survive while new condition cadence starts anew.
        now = datetime.now(timezone.utc)
        future = dict(copy.deepcopy(manifest), state='collecting',
                      monitor_stop_after_utc=(now + timedelta(hours=2)).isoformat())
        previous = copy.deepcopy(old_state)
        previous['reviews'] = [r for r in previous['reviews'] if r.get('cohort_fingerprint') != active['cohort_fingerprint']]
        historical = next(r for r in reversed(previous['reviews']) if not r.get('cohort_fingerprint'))
        previous['pending_review'] = dict(historical, status='pending', window_id=manifest['window_id'])
        previous['pending_candidate'] = None
        previous_before = copy.deepcopy(previous)
        result, snapshots = loop.evaluate(future, actual, previous, now)
        check('evaluate preserves historical review input objects unchanged', previous == previous_before)
        pending_id = previous['pending_review']['review_id']
        check('historical pending review retained', result['pending_review']['review_id'] == pending_id)
        new_reviews = [r for r in result['reviews'] if r not in previous['reviews']]
        check('new condition creates its own review despite older configuration count',
              len(new_reviews) == 1 and new_reviews[0]['terminal_count'] == 20
              and len(snapshots) == 1)
        check('new review identity differs from old config-only review',
              new_reviews[0]['review_id'] != pending_id
              and new_reviews[0]['cohort_fingerprint'] == active['cohort_fingerprint'])
        again, repeat_snapshots = loop.evaluate(future, actual, result, now + timedelta(seconds=1))
        check('repeated unchanged condition snapshot does not duplicate review',
              not repeat_snapshots and len(again['reviews']) == len(result['reviews']))
        check('pending historical review stays pending on repeated invocation',
              again['pending_review']['review_id'] == pending_id)

        candidate = {'revision_id': 'offline-condition-binding-fixture',
                     'status': 'awaiting_validation',
                     'config': 'configs/hcr-live-10hz-visual-v5.json',
                     'source_run': 'artifacts/offline-candidate-origin',
                     'source_configuration_fingerprint': active['configuration_fingerprint'],
                     'source_operating_condition_id': active['operating_condition_id'],
                     'source_cohort_fingerprint': active['cohort_fingerprint'],
                     'window_id': manifest['window_id']}
        candidate_previous = copy.deepcopy(previous)
        candidate_previous['candidate_history'] = []
        candidate_previous['pending_candidate'] = dict(candidate, source_operating_condition_id='different-verified-vehicle-condition')
        stale_result, _ = loop.evaluate(future, actual, candidate_previous, now)
        check('candidate bound to different operating condition archives stale despite same config and completed updates',
              stale_result['pending_candidate'] is None
              and len(stale_result['candidate_history']) == 1
              and stale_result['candidate_history'][0]['status'] == 'stale'
              and not stale_result['candidate_history'][0].get('applied_run'))

        candidate_previous['pending_candidate'] = copy.deepcopy(candidate)
        no_completed = copy.deepcopy(actual)
        for row in no_completed['episodes']:
            if row['run'] == manifest['run_dir']:
                row['checkpointed_update'] = False
        admitted_result, _ = loop.evaluate(future, no_completed, candidate_previous, now)
        check('matching condition candidate is admitted but not applied without checkpointed updates',
              admitted_result['pending_candidate']['status'] == 'admitted_no_updates'
              and not admitted_result['candidate_history'])
        applied_result, _ = loop.evaluate(future, actual, candidate_previous, now)
        check('matching condition candidate applies only when checkpointed updates exist',
              applied_result['pending_candidate'] is None
              and len(applied_result['candidate_history']) == 1
              and applied_result['candidate_history'][0]['status'] == 'applied'
              and applied_result['candidate_history'][0]['applied_run'] == manifest['run_dir']
              and applied_result['candidate_history'][0]['completed_checkpointed_updates'] == 21)

    after = {str(p.relative_to(ROOT)): sha(p) for p in monitor_paths}
    check('offline check leaves authoritative monitor and reward-loop state unchanged', before == after)
    report = {'schema_version': 1, 'kind': 'focused_offline_operating_condition_checks',
              'passed': all(c['passed'] for c in checks), 'check_count': len(checks), 'checks': checks,
              'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in [
                  BASE/'learning_watch.py', BASE/'reward_loop.py', BASE/'operating-conditions.json', Path(__file__)]},
              'actual_evidence': {'run': actual['active_run'], 'checkpointed_updates': len(actual['episodes']),
                                  'active_condition_terminal_count': comp['terminal_count'],
                                  'configuration_terminal_count': comp['configuration_terminal_count'],
                                  'cohort_fingerprint': active['cohort_fingerprint'],
                                  'condition_id': active['operating_condition_id']},
              'scope': 'Retained artifact reads and temporary scalar/JSON snapshots only; no Torch, native operations, trainer signals, production edits, or authoritative state writes.',
              'completed_at_utc': datetime.now(timezone.utc).isoformat()}
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'passed': report['passed'], 'checks': len(checks), 'report': str(REPORT.relative_to(ROOT))}, indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        failure = {'schema_version': 1, 'passed': False, 'checks': checks,
                   'error_type': type(error).__name__, 'error': str(error),
                   'completed_at_utc': datetime.now(timezone.utc).isoformat()}
        REPORT.with_name('operating-condition-cohort-checks-failed.json').write_text(json.dumps(failure, indent=2) + '\n')
        raise
