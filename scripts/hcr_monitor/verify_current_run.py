"""Read-only low-cost monitoring report; no model import or device actions."""
from collections import Counter
from contextlib import contextmanager
import datetime
import fcntl
import hashlib
import json
import math
from pathlib import Path
import runpy
import subprocess

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'artifacts/native-session-002/active-monitor.json'
IDENTITY_FIELDS = ('run_dir', 'pid', 'window_id', 'process_identity',
                   'monitor_stop_after_utc', 'resume_checkpoint', 'launch_configuration_identity')


@contextmanager
def manifest_lock():
    # Same lock inode as the launcher; expensive audit/hash work stays outside.
    with MANIFEST.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def identity(manifest):
    return {key: manifest.get(key) for key in IDENTITY_FIELDS}


def read_optional(path):
    return json.loads(path.read_text()) if path.exists() else None


def checkpoint_metadata(path):
    source = ROOT / path
    if not source.is_file():
        return {'path': str(path), 'available': False}
    value = {'path': str(path), 'available': True, 'bytes': source.stat().st_size,
             'mtime_utc': datetime.datetime.fromtimestamp(source.stat().st_mtime, datetime.timezone.utc).isoformat()}
    return value


def timing_guard_configuration(configuration):
    """Describe the saved run configuration without importing model/device code.

    Defaults match TimingConfig and the legacy fixed 20ms visual-selection
    limit. This reports configured limits, never measured timing performance.
    """
    timing = configuration.get('timing') or {}
    environment = configuration.get('environment') or {}
    capture_hz = timing.get('capture_hz', 30.0)
    control_hz = timing.get('control_hz', 20.0)
    frame_age = timing.get('max_frame_age_seconds', 0.05)
    selection_age = environment.get('max_visual_selection_age_seconds', 0.020)
    visual_enabled = 'visual_reward' in configuration
    return {
        'capture_hz': capture_hz,
        'history_hz': timing.get('history_hz') or capture_hz,
        'control_hz': control_hz,
        'control_period_seconds': 1.0 / control_hz,
        'max_frame_age_seconds': frame_age,
        'max_visual_selection_age_seconds': selection_age,
        'effective_visual_selection_age_seconds': min(frame_age, selection_age) if visual_enabled else None,
        'visual_reward_enabled': visual_enabled,
        'visual_selection_age_source': ('environment.max_visual_selection_age_seconds'
                                        if 'max_visual_selection_age_seconds' in environment
                                        else 'legacy_default'),
        'max_action_age_seconds': timing.get('max_action_age_seconds', 0.10),
        'max_history_gap_seconds': timing.get('max_history_gap_seconds', 0.075),
    }


def build_report(manifest):
    run = ROOT / manifest['run_dir']
    now = datetime.datetime.now(datetime.timezone.utc)
    matches = runpy.run_path(str(Path(__file__).with_name('watch_training_deadline.py')))['matches']
    process_matches, command = matches(manifest)
    out = {'verified_at_utc': now.isoformat(), 'run_dir': manifest['run_dir'], 'pid': manifest['pid'],
           'window_id': manifest.get('window_id'), 'run_identity': identity(manifest),
           'process_matches': process_matches, 'process': command,
           'process_identity_recorded': isinstance(manifest.get('process_identity'), dict),
           'absolute_stop': manifest['monitor_stop_after_utc'], 'status_available': False,
           'events_available': (run/'events.jsonl').is_file(), 'learner_counters': None,
           'last_rollout': None, 'last_update': None, 'updates_completed': None,
           'transitions_collected': None, 'event_counts': {}, 'recent_updates': [],
           'audit': {'available': False, 'passed': None, 'reason': 'transition evidence unavailable'}}
    status = read_optional(run/'status.json')
    error = read_optional(run/'launch-error.json')
    validation = read_optional(run/'validation.json')
    readiness = read_optional(run/'readiness.json')
    configuration = read_optional(run/'configuration.json')
    if configuration is not None:
        actual = hashlib.sha256((run/'configuration.json').read_bytes()).hexdigest()
        expected = (manifest.get('launch_configuration_identity') or {}).get('sha256')
        out['configuration'] = {'path': str((run/'configuration.json').relative_to(ROOT)),
                                'sha256': actual, 'expected_launch_sha256': expected,
                                'matches_launch_identity': actual == expected if expected else None,
                                'timing': configuration.get('timing'),
                                'timing_guards': timing_guard_configuration(configuration)}
    if readiness is not None:
        out['readiness'] = {key: readiness.get(key) for key in (
            'configuration_complete', 'live_validated', 'training_started', 'blockers',
            'calibration_sha256', 'capture_hz_target', 'history_hz_target', 'control_hz_target',
            'timing_guards')}
    if validation is not None:
        out['validation'] = {key: validation.get(key) for key in ('passed','failures','measurements')}
    if error is not None:
        out['error'] = {key: error.get(key) for key in (
            'status', 'error_type', 'message', 'diagnostic', 'training_started', 'collection_failure',
            'transport_diagnostics', 'cleanup_transport_diagnostics') if key in error}
        out['environment_failure'] = {key:value for key,value in (error.get('environment_diagnostics') or {}).items()
                                      if key != 'recent_frames'}
    if status is not None:
        out.update(status_available=True, status=status['status'], **{key:status.get(key) for key in (
            'updates_completed','transitions_collected','learner_counters','last_rollout','last_update')})
        out['status_age_seconds'] = (now-datetime.datetime.fromtimestamp((run/'status.json').stat().st_mtime,
                                                                        datetime.timezone.utc)).total_seconds()
    else:
        startup_failed = error is not None and error.get('training_started') is False
        out['status'] = 'startup_validation_failed' if startup_failed else (
            'startup_pending' if process_matches else 'startup_status_unavailable')
        out['training_started'] = False if startup_failed else None
        if startup_failed:
            # Explicit launch failure is the evidence for zero new PPO, not the
            # mere absence of status/events or inherited manifest counters.
            out.update(updates_completed=0, transitions_collected=0,
                       new_optimizer_updates=0, new_trained_transitions=0,
                       progress_evidence='launch-error training_started=false before status publication')
        preserved = manifest.get('preserved_checkpoint') or {}
        checkpoint = manifest.get('resume_checkpoint') or preserved.get('path')
        if checkpoint:
            value = checkpoint_metadata(checkpoint)
            expected = preserved.get('sha256') if preserved.get('path') == checkpoint else None
            if value['available']:
                value['sha256'] = hashlib.sha256((ROOT/checkpoint).read_bytes()).hexdigest()
            value.update(role='preserved_resume_checkpoint', expected_sha256=expected,
                         matches_preserved_sha256=value.get('sha256') == expected if expected else None,
                         policy_version=preserved.get('policy_version') if preserved.get('path') == checkpoint else None,
                         policy_version_source='manifest preserved_checkpoint; checkpoint was not loaded')
            out['checkpoint'] = value
    if out['events_available']:
        events=[]
        for line in (run/'events.jsonl').read_text().splitlines():
            if not line.strip(): continue
            try: events.append(json.loads(line))
            except json.JSONDecodeError:
                out['events_incomplete_tail'] = True
                break
        transitions=[row for row in events if row.get('event')=='transition']
        updates=[row for row in events if row.get('event')=='update_completed']
        out['event_counts']=dict(Counter(row.get('event') for row in events))
        if transitions:
            out['audit']={'available':True,'transitions':len(transitions),
                'invalid_decision_histories':sum(row.get('decision_history_valid_frames')!=4 for row in transitions),
                'invalid_nonterminal_outcomes':sum(row.get('outcome_history_valid_frames')!=4 for row in transitions if not row['terminated']),
                'max_lease_expirations':max((row.get('lease_expirations') or 0 for row in transitions),default=0),
                'crossed_stream_epochs':sum(row.get('decision_stream_epoch')!=row.get('outcome_stream_epoch') for row in transitions),
                'stream_epochs':sorted({row['decision_stream_epoch'] for row in transitions if 'decision_stream_epoch' in row}),
                'terminal_transitions':sum(row['terminated'] for row in transitions),
                'rewards_finite':all(math.isfinite(row['reward']) for row in transitions),
                'measured_rewards':sum(row['reward'] for row in transitions),
                'max_measured_distance':max((row['distance_m'] for row in transitions if row.get('distance_m') is not None),default=None)}
        out['recent_updates']=[{key:row.get(key) for key in ('policy_version','rollout_steps','episode_return',
            'termination_reason','stream_epoch','approx_kl','entropy')} for row in updates[-3:]]
    if (run/'checkpoint-latest.pt').is_file():
        out['checkpoint']=checkpoint_metadata(str((run/'checkpoint-latest.pt').relative_to(ROOT)))
        out['checkpoint']['role']='run_checkpoint'
    return out


def main():
    with manifest_lock():
        manifest = json.loads(MANIFEST.read_text())
    report = build_report(manifest)
    with manifest_lock():
        current = json.loads(MANIFEST.read_text())
        report['manifest_identity_unchanged'] = identity(current) == identity(manifest)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
