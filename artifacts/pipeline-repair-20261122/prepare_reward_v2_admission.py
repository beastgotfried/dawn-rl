"""Check retained evidence for the planned 023 -> 024 reward revision.

Default: read-only validation and a compact result. --apply writes an absent
admission directory and only the manifest's candidate configuration, planned
request, and recovery approval. It preserves the previous approval. It never
launches training, opens a device, imports Torch, or starts/extends a window.
The generic launcher's separate --check and launch must follow admission.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]
BASE = Path('artifacts/pipeline-repair-20261122')
CHECKS = BASE / 'reward-v2-checks'
MANIFEST = Path('artifacts/native-session-002/active-monitor.json')
PREVIOUS = Path('artifacts/hcr-10hz-023')
NEXT = Path('artifacts/hcr-10hz-024')
CONFIG = Path('configs/hcr-live-10hz-visual-v4.json')
CONFIG_SHA = '105f11c0081e8c78b2e491ac67be789fea91579c462ddf0b9f31e29b2a9f1b6a'
RESUME = PREVIOUS / 'checkpoint-preserved-policy-201.pt'
CHECKPOINT_SHA = 'ae881bc074a6f98658a63d4db0f5506eca54703d7f1afec06d540528d48f9556'
WINDOW = '20261122T105805447206Z'
CUTOFF = '2026-11-22T12:58:05.447206+00:00'
NATIVE_DIR = BASE / 'native-10hz-topple-v2-001'
REPLAY = CHECKS / 'archived-trajectory-replay/report.json'
LAUNCHER = Path('scripts/hcr_monitor/launch_recovered_training.py')


def require(condition, message):
    if not condition:
        raise RuntimeError('Reward admission rejected: ' + message)


def relative(value):
    path = Path(value)
    require('..' not in path.parts, 'path traversal')
    try:
        return path.resolve().relative_to(ROOT)
    except ValueError:
        raise RuntimeError('Reward admission rejected: path outside repository') from None


def sha(path):
    path = relative(path)
    require(path.is_file() and path.stat().st_size > 0, 'missing evidence: ' + str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(relative(path).read_text())


def ref(path):
    return {'path': str(relative(path)), 'sha256': sha(path)}


def verify_hashes(mapping):
    require(isinstance(mapping, dict) and bool(mapping), 'missing source/evidence hash map')
    for path, digest in mapping.items():
        require(isinstance(digest, str) and sha(path) == digest, 'changed source/evidence: ' + path)


def verify_reference(value):
    require(isinstance(value, dict) and sha(value.get('path', 'missing')) == value.get('sha256'),
            'missing or changed referenced evidence')


def verify_xml(path, expected):
    root = ET.parse(relative(path)).getroot()
    suites = [root] if root.tag == 'testsuite' else list(root.iter('testsuite'))
    require(bool(suites) and sum(int(s.get('tests', 0)) for s in suites) == expected
            and all(int(s.get(k, 0)) == 0 for s in suites for k in ('failures', 'errors', 'skipped')),
            'focused XML failed or count differs: ' + str(path))
    return {**ref(path), 'passed_checks': expected}


def focused_evidence():
    result = []
    for name, count in (('reward-collector-checks', 332), ('monitor-v1-v2-checks', 95),
                        ('boundary-planned-revision-final', 125)):
        path = CHECKS / (name + '.json')
        report = read(path)
        require(report.get('passed') is True, 'focused receipt did not pass: ' + name)
        verify_hashes(report.get('source_sha256'))
        if report.get('test_sha256'):
            verify_hashes(report['test_sha256'])
        if name == 'reward-collector-checks':
            xml = {'path': report['junit_xml'], 'sha256': report['junit_sha256']}
        elif name == 'monitor-v1-v2-checks':
            xml = {'path': report['xml_file'], 'sha256': report['xml_sha256']}
            require(report.get('archive_replay_sha256') == sha(REPLAY), 'archived replay receipt differs')
        else:
            xml = report['xml']
            # Retain failures as failures; the final passing receipt explains them.
            for failed in report.get('retained_failed_reports', []):
                verify_reference(failed)
        verify_reference(xml)
        result.append({'receipt': ref(path), 'xml': verify_xml(xml['path'], count)})
    replay = read(REPLAY)
    verify_hashes(replay.get('implementation_sha256'))
    for evidence in replay.get('source_evidence', []):
        verify_reference(evidence)
    require(replay.get('all_production_independent_and_original_v1_comparisons_passed') is True
            and replay.get('negative_control_region_zero_cost') is True
            and replay.get('original_v1_audit', {}).get('fully_verified') is True
            and replay.get('cases') and all(c.get('independent_replay_mismatches') == 0 for c in replay['cases']),
            'archived trajectory replay is incomplete or disagrees')
    return result, replay


def source_map(calibration):
    paths = set(Path('src/dawn_rl').rglob('*.py'))
    paths.update(Path('scripts/hcr_monitor').glob('*.py'))
    paths.update(Path('artifacts/native-session-002') / (name + '.py') for name in
                 ('launch_recovered_training', 'watch_training_deadline',
                  'record_monitor_verification', 'verify_current_run'))
    paths.update((Path('scripts/native_pipeline_probe.py'), Path('scripts/hcr_host_activity.py'),
                  calibration, relative(__file__)))
    return {str(relative(p)): sha(p) for p in sorted(paths)}


def prepare(args, manifest, manifest_bytes):
    output, native_path = relative(args.output), relative(args.native)
    require(not output.exists() and not NEXT.exists(), 'admission and next-run directories must be absent')
    require(manifest.get('run_dir') == str(PREVIOUS) and manifest.get('state') == 'stopped',
            'manifest no longer describes stopped 023')
    require(manifest.get('window_id') == WINDOW and manifest.get('monitor_stop_after_utc') == CUTOFF,
            'fixed window or cutoff differs')
    require(datetime.now(timezone.utc) < datetime.fromisoformat(CUTOFF), 'fixed window has expired')
    require(manifest.get('max_collection_retries') == 0 and manifest.get('max_updates') == 1000
            and manifest.get('torch_threads') == 1
            and manifest.get('cpu_runtime_environment') == {'OMP_WAIT_POLICY': 'PASSIVE', 'KMP_BLOCKTIME': '0'},
            'runtime safeguards differ')
    prior_request = manifest.get('planned_reward_revision_request')
    require(prior_request is None or prior_request.get('consumed') is True, 'an unused revision request already exists')
    pid = manifest.get('pid')
    require(type(pid) is int and pid > 0, 'invalid predecessor PID')
    observed = subprocess.run(['ps', '-p', str(pid), '-o', 'pid='], capture_output=True, text=True, check=False)
    require(observed.returncode == 1 and not observed.stdout.strip(), 'predecessor PID is not demonstrably absent')
    state, old, new = read(PREVIOUS / 'status.json'), read(PREVIOUS / 'configuration.json'), read(CONFIG)
    expected = copy.deepcopy(old)
    expected['visual_reward']['topple_detector_version'] = 2
    require(new == expected and old['visual_reward'].get('topple_detector_version', 1) == 1
            and sha(CONFIG) == CONFIG_SHA, 'candidate changes more than the approved detector version')
    require(sha(RESUME) == CHECKPOINT_SHA == state.get('durable_checkpoint', {}).get('sha256')
            == sha(state.get('last_checkpoint', 'missing')), 'preserved final completed checkpoint differs')
    require(state.get('durable_checkpoint', {}).get('learner_counters', {}).get('policy_version') == 201,
            'completed checkpoint is not policy201')
    calibration = relative(new['race_calibration'])
    require(sha(calibration) == manifest.get('calibration_sha256'), 'calibration identity differs')
    focused, replay = focused_evidence()
    require(replay.get('candidate_visual_reward_configuration') == new['visual_reward'],
            'archived replay used a different candidate reward configuration')
    sources = source_map(calibration)
    native = read(native_path)
    require(native.get('kind') == 'native_pipeline_no_learning' and native.get('passed') is True
            and not native.get('error_type') and not native.get('cleanup_error_type')
            and not native.get('collection_failure'), 'native validation did not finish cleanly')
    require(relative(native.get('config', 'missing')) == CONFIG
            and sha(native_path.parent / 'configuration.json') == CONFIG_SHA
            and relative(native.get('checkpoint', 'missing')) == RESUME
            and native.get('calibration_sha256') == sha(calibration)
            and native.get('torch_threads') == 1
            and native.get('cpu_runtime_environment') == manifest['cpu_runtime_environment'],
            'native candidate, checkpoint, calibration or runtime differs')
    episodes = native.get('episodes')
    require(isinstance(episodes, list) and len(episodes) >= 2
            and all(e.get('index') == i and e.get('passed') is True and not e.get('failures')
                    for i, e in enumerate(episodes)), 'two completed passed native collections are required')
    total = sum(e.get('metrics', {}).get('transitions', 0) for e in episodes)
    audit_path = relative(args.independent_audit)
    audit = read(audit_path)
    require(audit.get('passed') is True and audit.get('fully_verified') is True
            and audit.get('snapshot_transitions') == total and audit.get('component_audit', {}).get('passed') is True
            and audit['component_audit'].get('topple_detector_version') == 2,
            'independent native reward audit is incomplete or differs')
    summary_path = relative(args.independent_summary)
    summary = read(summary_path)
    require(summary.get('schema_version') == 1
            and summary.get('kind') == 'independent_native_v2_canary_audit'
            and summary.get('passed') is True and summary.get('error_count') == 0
            and summary.get('transitions') == total and len(summary.get('episodes', [])) == len(episodes)
            and summary.get('optimizer_updates') == 0 and summary.get('checkpoint_unchanged') is True
            and summary.get('initial_counters') == summary.get('final_counters') == native.get('initial_counters')
            and summary.get('environment_closed') is True
            and summary.get('native_source_sha256') == native.get('source_sha256'),
            'independent native timing/provenance summary is incomplete or differs')
    verify_reference(summary.get('reward_audit'))
    require(relative(summary['reward_audit']['path']) == audit_path, 'independent summary binds another audit')
    evidence_refs = summary.get('evidence')
    require(isinstance(evidence_refs, list) and bool(evidence_refs), 'independent native raw evidence is missing')
    for evidence in evidence_refs:
        verify_reference(evidence)
    required_raw = {native_path, native_path.parent / 'configuration.json', RESUME, calibration}
    require(required_raw <= {relative(e['path']) for e in evidence_refs}, 'independent raw evidence coverage differs')
    verify_hashes(summary.get('audit_source_sha256'))
    sources.update(summary['audit_source_sha256'])
    cleanup_path = relative(args.cleanup)
    cleanup = read(cleanup_path)
    require(cleanup.get('status_sha256') == sha(PREVIOUS / 'status.json')
            and cleanup.get('events_sha256') == sha(PREVIOUS / 'events.jsonl'), 'cleanup predecessor hashes differ')
    verify_hashes(cleanup.get('evidence_sha256'))
    stamp = datetime.now(timezone.utc).isoformat()
    request_id = 'reward-v2-023-024-policy201-' + CONFIG_SHA[:16]
    request = {'schema_version': 1, 'kind': 'user_authorized_reward_revision', 'id': request_id,
        'consumed': False, 'requested_at_utc': stamp, 'from_run_dir': str(PREVIOUS),
        'intended_next_run_dir': str(NEXT), 'window_id': WINDOW, 'monitor_stop_after_utc': CUTOFF,
        'checkpoint_sha256': CHECKPOINT_SHA, 'old_config_sha256': sha(PREVIOUS / 'configuration.json'),
        'new_config_sha256': CONFIG_SHA, 'status_sha256': sha(PREVIOUS / 'status.json'),
        'events_sha256': sha(PREVIOUS / 'events.jsonl'),
        'changed_parameters': ['visual_reward.topple_detector_version'],
        'evidence': {'review': ref(REPLAY), 'cleanup': ref(cleanup_path), 'native': ref(native_path),
                     'independent_reward_audit': ref(audit_path), 'independent_native_summary': ref(summary_path)}}
    if state.get('stop_reason') == 'planned_reward_revision':
        request['boundary_request_id'] = state.get('reward_boundary_request_id')
    updated = copy.deepcopy(manifest)
    updated.update(config=str(CONFIG), planned_reward_revision_request=request,
                   recovery_validation={'kind': 'user_authorized_reward_revision', 'consumed': False,
                       'from_run_dir': str(PREVIOUS), 'reward_revision_request_id': request_id})
    # Load only the stdlib launcher definitions; never call its main/launch path.
    validators = runpy.run_path(str(LAUNCHER), run_name='reward_admission_validation')
    validators['_validate_planned_reward_revision'](updated, PREVIOUS, state, RESUME, CONFIG_SHA,
                                                    new_window=False)
    diagnostics = {'schema_version': 1, 'kind': 'planned_reward_revision_review', 'created_at_utc': stamp,
        'from_run_dir': str(PREVIOUS), 'intended_next_run_dir': str(NEXT),
        'reason': 'Version1 loses slow outward motion and resets on tiny measured reversals; version2 retains a bounded scalar excursion.',
        'review': ref(REPLAY), 'native': ref(native_path), 'independent_reward_audit': ref(audit_path),
        'independent_native_summary': ref(summary_path),
        'cleanup': ref(cleanup_path), 'limitations': replay.get('limitations', []),
        'predecessor_remains_clean_stopped': True, 'historical_failed_reports_remain_failed': True}
    repair = {'schema_version': 1, 'kind': 'user_authorized_reward_revision', 'created_at_utc': stamp,
        'config_sha256': CONFIG_SHA, 'source_sha256': sources, 'request': request,
        'changes': ['visual_reward.topple_detector_version: historical default1 -> 2'],
        'focused_evidence': focused, 'review': ref(REPLAY),
        'retained': 'Fixed window, completed policy201, all model/PPO/timing/history/lease/clock/retry settings; preview open.'}
    checks = {'schema_version': 1, 'kind': 'hash_bound_planned_reward_revision_checks',
        'created_at_utc': stamp, 'config_sha256': CONFIG_SHA, 'source_sha256': sources,
        'focused_evidence': focused, 'native': ref(native_path), 'native_collections': len(episodes),
        'native_transitions': total, 'independent_reward_audit': ref(audit_path),
        'independent_native_summary': ref(summary_path),
        'checks': [{'name': name, 'status': 'passed'} for name in (
            'Clean stopped predecessor, completed durable policy201 and final-event counter chain',
            'Same unexpired window and absent024; no restart-window consumption',
            'Only approved detector-version configuration difference',
            '332 reward/collector,95 independent monitor and125 boundary/recovery focused checks',
            'Archived production-independent replay and crossing negative controls',
            'At least two passed complete native collections with exact source/config/checkpoint bindings',
            'No native learning; native halt, environment closure and worker exits',
            'Independent component/progress audit covers every native transition',
            'Predecessor cleanup bound to original stopped status/events and actual process inventory')]}
    previous_approval = {'schema_version': 1, 'manifest_before_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
        'config': manifest.get('config'), 'recovery_validation': manifest.get('recovery_validation'),
        'planned_reward_revision_request': prior_request}
    payloads = {output / name: encode(value) for name, value in (
        ('diagnosis.json', diagnostics), ('repair-report.json', repair), ('checks.json', checks),
        ('previous-approval.json', previous_approval))}
    approval = updated['recovery_validation']
    approval.update(config_sha256=CONFIG_SHA, source_sha256=sources,
                    diagnosis_file=str(output / 'diagnosis.json'), repair_report=str(output / 'repair-report.json'),
                    check_report=str(output / 'checks.json'))
    approval['evidence_sha256'] = {key: hashlib.sha256(payloads[Path(approval[key])]).hexdigest()
                                 for key in ('diagnosis_file', 'repair_report', 'check_report')}
    require({k for k in updated if updated[k] != manifest.get(k)} ==
            {'config', 'planned_reward_revision_request', 'recovery_validation'}, 'unexpected manifest mutation')
    return payloads, updated, {'passed': True, 'applied': False, 'from_run_dir': str(PREVIOUS),
        'next_run_dir': str(NEXT), 'resume': str(RESUME), 'checkpoint_policy_version': 201,
        'window_id': WINDOW, 'monitor_stop_after_utc': CUTOFF, 'config_sha256': CONFIG_SHA,
        'source_files': len(sources), 'native_collections': len(episodes), 'native_transitions': total,
        'focused_checks': 552, 'output': str(output), 'training_launched': False, 'new_window_consumed': False}


def encode(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()


def atomic_write(path, data):
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', default=str(NATIVE_DIR / 'report.json'))
    parser.add_argument('--independent-audit', default=str(NATIVE_DIR / 'independent-reward-audit.json'))
    parser.add_argument('--independent-summary', default=str(NATIVE_DIR / 'independent-native-summary.json'))
    parser.add_argument('--cleanup', default=str(CHECKS / 'cleanup023-process-inventory.json'))
    parser.add_argument('--output', default=str(BASE / 'admission-reward-v2-main024'))
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    if args.apply:
        with MANIFEST.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            before = MANIFEST.read_bytes()
            payloads, updated, result = prepare(args, json.loads(before), before)
            require(MANIFEST.read_bytes() == before, 'manifest changed during validation')
            relative(args.output).mkdir(parents=True, exist_ok=False)
            for path, data in payloads.items():
                atomic_write(path, data)
            require(MANIFEST.read_bytes() == before, 'manifest changed before admission publication')
            atomic_write(MANIFEST, encode(updated))
            result['applied'] = True
    else:
        before = MANIFEST.read_bytes()
        _, _, result = prepare(args, json.loads(before), before)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
