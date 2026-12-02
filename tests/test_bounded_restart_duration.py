"""No-device checks for explicit two/four-hour windows and unchanged recovery deadlines."""
import copy
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
from types import ModuleType

import pytest

from test_completed_window_restart import case, check, write


@pytest.mark.parametrize('duration', [7200, 14400])
def test_explicit_supported_restart_duration_check_is_read_only(case, duration):
    case.manifest['restart_request']['duration_seconds'] = duration
    before = copy.deepcopy(case.manifest)
    assert check(case)[0] == case.previous
    assert case.manifest == before
    assert not Path('artifacts/new-run').exists()


@pytest.mark.parametrize('duration', [None, True, 7200., 14400., '14400', 0, 3600, 10800, 14401, 28800])
def test_other_or_non_integer_restart_durations_are_rejected(case, duration):
    case.manifest['restart_request']['duration_seconds'] = duration
    with pytest.raises(RuntimeError, match='exactly 7200 or 14400'):
        check(case)


def bounded_manifest(case, duration=14400):
    now = datetime.now(timezone.utc)
    request_id = 'explicit-duration-request'
    window_id = now.strftime('%Y%m%dT%H%M%S%fZ')
    return now, {
        'window_id': window_id, 'window_duration_seconds': duration,
        'window_started_at_utc': now.isoformat(),
        'monitor_stop_after_utc': (now + timedelta(seconds=duration)).isoformat(),
        'consumed_restart_request_ids': [request_id],
        'restart_request': {
            'id': request_id, 'duration_seconds': duration, 'consumed': True,
            'new_window_id': window_id, 'requested_at_utc': (now-timedelta(seconds=1)).isoformat(),
            'consumed_at_utc': now.isoformat(),
        },
    }


@pytest.mark.parametrize('duration', [7200, 14400])
def test_recovery_budget_shrinks_against_fixed_cutoff_without_reconsuming(case, duration):
    now, manifest = bounded_manifest(case, duration)
    before = copy.deepcopy(manifest)
    assert case.launcher._training_budget(manifest, now) == duration-90
    assert case.launcher._training_budget(manifest, now+timedelta(seconds=3600)) == duration-3690
    assert case.launcher._training_budget(manifest, now+timedelta(seconds=duration-211)) == 121
    with pytest.raises(RuntimeError, match='insufficient'):
        case.launcher._training_budget(manifest, now+timedelta(seconds=duration-210))
    with pytest.raises(RuntimeError, match='insufficient'):
        case.launcher._training_budget(manifest, now+timedelta(seconds=duration))
    assert manifest == before


@pytest.mark.parametrize('mutation', [
    'duration', 'bool_duration', 'missing_request', 'missing_history', 'duplicate_history',
    'unconsumed', 'wrong_window', 'wrong_request_duration', 'wrong_id', 'changed_cutoff',
    'changed_start', 'changed_consumption_time', 'request_after_start', 'future_start',
])
def test_recorded_extended_window_requires_exact_one_use_request_and_cutoff_binding(case, mutation):
    now, manifest = bounded_manifest(case)
    request = manifest['restart_request']
    if mutation == 'duration':
        manifest['window_duration_seconds'] = 28800
    elif mutation == 'bool_duration':
        manifest['window_duration_seconds'] = True
    elif mutation == 'missing_request':
        manifest.pop('restart_request')
    elif mutation == 'missing_history':
        manifest.pop('consumed_restart_request_ids')
    elif mutation == 'duplicate_history':
        manifest['consumed_restart_request_ids'].append(request['id'])
    elif mutation == 'unconsumed':
        request['consumed'] = False
    elif mutation == 'wrong_window':
        request['new_window_id'] = 'another-window'
    elif mutation == 'wrong_request_duration':
        request['duration_seconds'] = 7200
    elif mutation == 'wrong_id':
        request['id'] = 'another-request'
    elif mutation == 'changed_cutoff':
        manifest['monitor_stop_after_utc'] = (now+timedelta(seconds=14401)).isoformat()
    elif mutation == 'changed_start':
        manifest['window_started_at_utc'] = (now+timedelta(seconds=1)).isoformat()
    elif mutation == 'changed_consumption_time':
        request['consumed_at_utc'] = (now-timedelta(seconds=1)).isoformat()
    elif mutation == 'request_after_start':
        request['requested_at_utc'] = (now+timedelta(seconds=1)).isoformat()
    else:
        now -= timedelta(seconds=1)
    with pytest.raises(RuntimeError):
        case.launcher._training_budget(manifest, now)


def test_legacy_manifest_keeps_two_hour_cap_and_cannot_gain_time_from_new_request(case):
    now = datetime.now(timezone.utc)
    manifest = {'monitor_stop_after_utc': (now+timedelta(seconds=14400)).isoformat(),
                'restart_request': {'duration_seconds': 14400, 'consumed': False}}
    assert case.launcher._training_budget(manifest, now) == 7200
    manifest['monitor_stop_after_utc'] = (now+timedelta(seconds=1000)).isoformat()
    assert case.launcher._training_budget(manifest, now) == 910


@pytest.mark.parametrize('duration', [7200, 14400])
def test_actual_launch_atomically_binds_duration_and_consumes_once_without_device(case, monkeypatch, duration):
    case.manifest['restart_request']['duration_seconds'] = duration
    package = ModuleType('dawn_rl')
    package.__path__ = []
    modules = {name: ModuleType('dawn_rl.'+name) for name in ('live_training', 'live_cli', 'hud_policy', 'live_env')}
    modules['live_training'].collect_rollout = lambda *a, **kw: None
    captured = []
    modules['live_cli'].main = lambda args: captured.extend(args) or 0
    modules['hud_policy'].HudImpalaActorCritic = type('Model', (), {})
    modules['live_env'].LiveRaceEnv = type('Environment', (), {})
    monkeypatch.setitem(sys.modules, 'dawn_rl', package)
    for name, module in modules.items():
        setattr(package, name, module)
        monkeypatch.setitem(sys.modules, 'dawn_rl.'+name, module)
    monkeypatch.setattr(case.launcher, '_install_collection_stage_hooks', lambda *a: lambda: None)
    identity = {'pid': os.getpid(), 'started_at': 'fixture launch time',
                'command': 'python launcher.py', 'argv': ['python', 'launcher.py']}
    monkeypatch.setattr(case.launcher, '_process_identity', lambda pid: identity if pid == os.getpid() else None)
    path = write('artifacts/native-session-002/active-monitor.json', case.manifest)
    monkeypatch.setattr(sys, 'argv', ['launcher', '--new-window', '--run-dir', 'artifacts/new-run',
                                   '--resume', str(case.checkpoint)])
    old_files = {str(p): p.read_bytes() for p in case.previous.iterdir()}
    assert case.launcher.main() == 0
    result = json.loads(path.read_text())
    assert result['window_duration_seconds'] == duration
    assert result['max_training_seconds'] == duration-90
    assert captured[captured.index('--max-seconds')+1] == str(duration-90)
    assert captured[captured.index('--max-collection-retries')+1] == '0'
    assert result['previous_monitor_stop_after_utc'] == case.manifest['monitor_stop_after_utc']
    assert result['previous_window_id'] == case.manifest['window_id']
    assert result['restart_request']['consumed'] is True
    assert result['consumed_restart_request_ids'] == [case.manifest['restart_request']['id']]
    started = datetime.fromisoformat(result['window_started_at_utc'])
    cutoff = datetime.fromisoformat(result['monitor_stop_after_utc'])
    assert (cutoff-started).total_seconds() == duration
    assert case.launcher._training_budget(result, started+timedelta(seconds=60)) == duration-150
    # Even if the window is later parked, the consumed request cannot open it again.
    result['state'] = 'parked_for_restart'
    with pytest.raises(RuntimeError, match='already used'):
        case.launcher._validate_restart_request(result, started+timedelta(seconds=60))
    assert all(Path(name).read_bytes() == data for name, data in old_files.items())
