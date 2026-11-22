"""Prepare same-window startup recovery024 -> absent025 without launching.

Default/--check is read-only. --apply writes a new admission directory and only
the manifest configuration, recovery approval and explicit lease-mitigation
metadata. The failed startup receives no invented status/events/checkpoint.
The completed policy201 and original cutoff remain authoritative. Helpers and
launcher validators loaded below use only the standard library; main is never
called, no Torch is imported and no device or training operation is issued.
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
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]
BASE = Path('artifacts/pipeline-repair-20261122')
MANIFEST = Path('artifacts/native-session-002/active-monitor.json')
PREVIOUS = Path('artifacts/hcr-10hz-024')
ORIGIN = Path('artifacts/hcr-10hz-023')
NEXT = Path('artifacts/hcr-10hz-025')
CONFIG = Path('configs/hcr-live-10hz-visual-v5.json')
CONFIG_SHA = '8ffe334c9503298d1e8fffaf76af925b281a2f8599ce6f798e938128e69d40d3'
RESUME = ORIGIN / 'checkpoint-preserved-policy-201.pt'
CHECKPOINT_SHA = 'ae881bc074a6f98658a63d4db0f5506eca54703d7f1afec06d540528d48f9556'
WINDOW = '20261122T105805447206Z'
CUTOFF = '2026-11-22T12:58:05.447206+00:00'
NATIVE = BASE / 'native-10hz-lease250-001'
REPLAY = BASE / 'reward-v2-checks/archived-trajectory-replay/report.json'
LAUNCHER = Path('scripts/hcr_monitor/launch_recovered_training.py')
HELPERS = BASE / 'prepare_reward_v2_admission.py'


def load_helpers():
    shared = runpy.run_path(str(HELPERS), run_name='lease_admission_helpers')
    for name in ('require', 'relative', 'sha', 'read', 'ref', 'verify_hashes',
                 'verify_reference', 'verify_xml', 'source_map', 'encode', 'atomic_write'):
        globals()[name] = shared[name]


def check_receipt(path):
    """Verify passed XML/check receipts and their current source bindings."""
    report = read(path)
    require(report.get('passed') is True, 'focused receipt did not pass: ' + str(path))
    bound = False
    for name in ('source_sha256', 'test_sha256', 'implementation_sha256'):
        if report.get(name):
            verify_hashes(report[name])
            bound = True
    for evidence in report.get('source_evidence', []):
        verify_reference(evidence)
        bound = True
    require(bound, 'focused receipt has no current source bindings')
    xmls = []
    if report.get('xml'):
        xmls.append(report['xml'])
    for file_key, hash_key in (('junit_xml', 'junit_sha256'), ('xml_file', 'xml_sha256')):
        if report.get(file_key):
            xmls.append({'path': report[file_key], 'sha256': report[hash_key]})
    for result in report.get('test_results', []):
        require(int(result.get('tests', 0)) > 0 and all(int(result.get(k, 0)) == 0
                for k in ('failures', 'errors', 'skipped')), 'failed focused test result')
        require(isinstance(result.get('sha256'), str), 'focused XML identity is missing')
        xmls.append({'path': result['path'], 'sha256': result['sha256']})
    checked = []
    for reference in xmls:
        verify_reference(reference)
        root = ET.parse(relative(reference['path'])).getroot()
        suites = [root] if root.tag == 'testsuite' else list(root.iter('testsuite'))
        count = sum(int(s.get('tests', 0)) for s in suites)
        require(count > 0, 'empty focused XML')
        checked.append(verify_xml(reference['path'], count))
    if not checked:
        checks = report.get('checks')
        require(isinstance(checks, list) and bool(checks)
                and all(c.get('status') == 'passed' for c in checks), 'receipt has no passed checks')
    for name in ('configuration_before', 'configuration_after'):
        if report.get(name):
            verify_reference(report[name])
    if report.get('configuration_after'):
        require(report['configuration_after']['sha256'] == CONFIG_SHA, 'focused candidate config differs')
    if report.get('candidate_config'):
        verify_reference(report['candidate_config'])
        require(report['candidate_config']['sha256'] == CONFIG_SHA, 'profile candidate config differs')
    return {'receipt': ref(path), 'xml': checked}


def prepare(args, manifest, before):
    output, native_path = relative(args.output), relative(args.native)
    require(not output.exists() and not NEXT.exists(), 'admission and025 directories must be absent')
    require(manifest.get('run_dir') == str(PREVIOUS)
            and manifest.get('state') == 'startup_validation_failed', 'predecessor is no longer failed startup024')
    require(manifest.get('window_id') == WINDOW and manifest.get('monitor_stop_after_utc') == CUTOFF
            and datetime.now(timezone.utc) < datetime.fromisoformat(CUTOFF), 'fixed window differs or expired')
    require(manifest.get('max_updates') == 1000 and manifest.get('max_collection_retries') == 0
            and manifest.get('torch_threads') == 1, 'runtime policy changed')
    for name in ('status.json', 'events.jsonl', 'checkpoint-initial.pt', 'checkpoint-latest.pt'):
        require(not (PREVIOUS / name).exists(), 'startup unexpectedly has training artifact: ' + name)
    pid = manifest.get('pid')
    require(type(pid) is int and pid > 0, 'invalid predecessor PID')
    process = subprocess.run(['ps', '-p', str(pid), '-o', 'command='], capture_output=True, text=True, check=False)
    require(process.returncode == 1 and not process.stdout.strip(), 'startup trainer PID is not absent')
    old, new = read(PREVIOUS / 'configuration.json'), read(CONFIG)
    expected = copy.deepcopy(old)
    require(old['transport']['max_action_age_seconds'] == old['timing']['max_action_age_seconds'] == .2,
            'predecessor lease differs')
    expected['transport']['max_action_age_seconds'] = .25
    expected['timing']['max_action_age_seconds'] = .25
    require(new == expected and sha(CONFIG) == CONFIG_SHA, 'candidate changes more than the authorized lease bounds')
    require(new['timing']['control_hz'] == 10 and new['timing']['max_frame_age_seconds'] == .08
            and new['environment']['max_visual_selection_age_seconds'] == .04
            and new['timing']['max_history_gap_seconds'] == .075
            and new['transport']['source_uncertainty_seconds'] == .002, 'unchanged timing safeguards differ')
    original, failure = read(ORIGIN / 'status.json'), read(PREVIOUS / 'launch-error.json')
    durable = original['durable_checkpoint']
    counters = durable['learner_counters']
    require(counters['policy_version'] == 201 and sha(RESUME) == CHECKPOINT_SHA
            == durable['sha256'] == sha(original['last_checkpoint']), 'completed policy201 bytes differ')
    require(failure.get('training_started') is False and failure.get('status') == 'failed'
            and failure.get('collection_failure', {}).get('completed_partial_steps') == 13,
            'original failed13-step startup evidence differs')
    events_raw = (ORIGIN / 'events.jsonl').read_bytes()
    require(events_raw.endswith(b'\n'), 'origin event publication is incomplete')
    events = [json.loads(line) for line in events_raw.splitlines() if line.strip()]
    updates = [e for e in events if e.get('event') == 'update_completed']
    require(len(updates) == original['updates_completed'] == 34
            and all(e.get('updated') is True for e in updates)
            and updates[-1]['policy_version'] == counters['policy_version']
            and updates[-1]['total_optimizer_steps'] == counters['optimizer_steps']
            and events[-1].get('event') == 'run_finished' and events[-1].get('durable_checkpoint') == durable
            and events[-1].get('environment_closed') is True, 'origin completed-update chain differs')
    # Prove the changed transport source is only the two declared ceiling lines.
    transport = Path('src/dawn_rl/emulator_stream.py')
    text = transport.read_text()
    require(text.count('if self.max_action_age_seconds > 0.25:') == 1
            and text.count('action freshness must not exceed 250 ms') == 1, 'transport ceiling source differs')
    restored = text.replace('if self.max_action_age_seconds > 0.25:',
                            'if self.max_action_age_seconds > 0.2:').replace(
                            'action freshness must not exceed 250 ms', 'action freshness must not exceed 200 ms')
    prior_sources = manifest.get('recovery_validation', {}).get('source_sha256', {})
    require(hashlib.sha256(restored.encode()).hexdigest() == prior_sources.get(str(transport)),
            'transport change includes more than the declared bound and message')
    receipt_paths = dict.fromkeys((
        BASE / 'reward-v2-checks/reward-collector-checks.json',
        BASE / 'reward-v2-checks/monitor-v1-v2-checks.json',
        relative(args.guard_checks), relative(args.boundary_checks), relative(args.profile_checks)))
    focused = [check_receipt(path) for path in receipt_paths]
    replay = read(REPLAY)
    verify_hashes(replay['implementation_sha256'])
    for evidence in replay['source_evidence']:
        verify_reference(evidence)
    require(replay.get('all_production_independent_and_original_v1_comparisons_passed') is True
            and replay.get('negative_control_region_zero_cost') is True
            and replay.get('candidate_visual_reward_configuration') == new['visual_reward'], 'reward replay differs')
    calibration = relative(new['race_calibration'])
    require(sha(calibration) == manifest.get('calibration_sha256'), 'calibration identity differs')
    sources = source_map(calibration)
    sources[str(relative(__file__))] = sha(__file__)
    native = read(native_path)
    native_sources = {str(p): sha(p) for p in sorted(Path('src/dawn_rl').glob('*.py'))}
    require(native.get('kind') == 'native_pipeline_no_learning' and native.get('passed') is True
            and not native.get('error_type') and not native.get('cleanup_error_type')
            and not native.get('collection_failure') and native.get('source_sha256') == native_sources,
            'native validation failed or source differs')
    require(native.get('config_sha256') == CONFIG_SHA == sha(native_path.parent / 'configuration.json')
            and relative(native.get('config', 'missing')) == CONFIG
            and native.get('checkpoint_sha256') == CHECKPOINT_SHA
            and relative(native.get('checkpoint', 'missing')) == RESUME
            and native.get('calibration_sha256') == sha(calibration), 'native identities differ')
    expected_counters = [counters[k] for k in ('policy_version', 'optimizer_steps', 'transitions_processed')]
    require(native.get('initial_counters') == native.get('final_counters') == expected_counters
            and native.get('optimizer_updates') == 0 and native.get('torch_threads') == 1
            and native.get('cpu_runtime_environment') == manifest.get('cpu_runtime_environment')
            == {'OMP_WAIT_POLICY': 'PASSIVE', 'KMP_BLOCKTIME': '0'}
            and native.get('learner_configuration', {}).get('effective_ppo') == new['ppo'],
            'native learner state or runtime changed')
    episodes = native.get('episodes')
    require(isinstance(episodes, list) and len(episodes) >= 3
            and all(e.get('index') == i and e.get('passed') is True and not e.get('failures')
                    and type(e.get('metrics', {}).get('transitions')) is int and e['metrics']['transitions'] >= 100
                    and e['metrics'].get('halt_confirmed') is True for i, e in enumerate(episodes)),
            'three passed complete native collections of100+ transitions are required')
    cleanup = native.get('cleanup_transport_diagnostics', {})
    require(native.get('environment_closed') is True and cleanup.get('failure_code') is None
            and all(cleanup.get(k) is v for k, v in
                    (('closed', True), ('stop_requested', True), ('bridge_alive', False), ('guardian_alive', False))),
            'native cleanup is incomplete')
    total = sum(e['metrics']['transitions'] for e in episodes)
    audit_path, summary_path = relative(args.independent_audit), relative(args.independent_summary)
    audit, summary = read(audit_path), read(summary_path)
    require(audit.get('passed') is True and audit.get('fully_verified') is True
            and audit.get('snapshot_transitions') == total and audit.get('component_audit', {}).get('passed') is True
            and audit['component_audit'].get('topple_detector_version') == 2, 'independent rewards are not fully verified')
    require(summary.get('passed') is True and summary.get('error_count') == 0
            and summary.get('transitions') == total and len(summary.get('episodes', [])) == len(episodes)
            and summary.get('native_source_sha256') == native_sources and summary.get('checkpoint_unchanged') is True
            and summary.get('initial_counters') == summary.get('final_counters') == expected_counters
            and summary.get('optimizer_updates') == 0 and summary.get('environment_closed') is True,
            'independent native timing/provenance summary differs')
    verify_reference(summary['reward_audit'])
    require(relative(summary['reward_audit']['path']) == audit_path, 'summary binds another reward audit')
    for evidence in summary['evidence']:
        verify_reference(evidence)
    require({native_path, native_path.parent / 'configuration.json', RESUME, calibration}
            <= {relative(e['path']) for e in summary['evidence']}, 'independent raw evidence coverage differs')
    verify_hashes(summary['audit_source_sha256'])
    sources.update(summary['audit_source_sha256'])
    startup = {'schema_version': 1, 'from_run_dir': str(PREVIOUS), 'origin_run_dir': str(ORIGIN),
        'window_id': WINDOW, 'monitor_stop_after_utc': CUTOFF, 'pid': pid,
        'launch_error_sha256': sha(PREVIOUS / 'launch-error.json'),
        'readiness_sha256': sha(PREVIOUS / 'readiness.json'),
        'configuration_sha256': sha(PREVIOUS / 'configuration.json'),
        'origin_status_sha256': sha(ORIGIN / 'status.json'),
        'checkpoint': {'path': original['last_checkpoint'], 'sha256': CHECKPOINT_SHA, 'learner_counters': counters}}
    stamp = datetime.now(timezone.utc).isoformat()
    mitigation = {'schema_version': 1, 'kind': 'bounded_prior_lease_headroom_mitigation',
        'created_at_utc': stamp, 'from_run_dir': str(PREVIOUS), 'intended_next_run_dir': str(NEXT),
        'user_permitted_modest_timing_relaxation': True, 'old_lease_seconds': .2, 'new_lease_seconds': .25,
        'changed_parameters': ['timing.max_action_age_seconds', 'transport.max_action_age_seconds'],
        'unchanged_input_freshness_seconds': .08, 'unchanged_selection_seconds': .04, 'unchanged_control_hz': 10,
        'original_failure_remains_failed': True, 'discarded_startup_partial_steps': 13,
        'underlying_latency_spike_cause_resolved': False,
        'limitations': ['This adds50ms held-input tolerance; it does not make delayed frames or inference faster.',
                       'The original guard rejected an expired200ms lease correctly.250ms remains an enforced bound.',
                       'Three native passes do not guarantee the remaining window is free of latency faults.']}
    updated = copy.deepcopy(manifest)
    updated.update(config=str(CONFIG), lease_budget_mitigation=mitigation,
        recovery_validation={'kind': 'bounded_lease_headroom_startup_recovery', 'from_run_dir': str(PREVIOUS),
            'consumed': False, 'startup_failure_checkpoint': startup})
    validators = runpy.run_path(str(LAUNCHER), run_name='lease_admission_validation')
    # Internal provenance result is deliberately not saved as a startup status.
    validators['_startup_failure_predecessor'](updated, PREVIOUS, RESUME, process.stdout, new_window=False)
    validators['_runtime_settings'](updated)
    validators['_training_budget'](updated, datetime.now(timezone.utc))
    refs = {'failure': ref(PREVIOUS / 'launch-error.json'), 'timeline': ref(PREVIOUS / 'failure-timeline-analysis.json'),
            'native': ref(native_path), 'independent_reward_audit': ref(audit_path),
            'independent_native_summary': ref(summary_path), 'reward_replay': ref(REPLAY)}
    diagnosis = {'schema_version': 1, 'kind': 'failed_startup_lease_timeline_review', 'created_at_utc': stamp,
        'from_run_dir': str(PREVIOUS), 'failure_preserved': True, 'training_started': False,
        'failed_startup_partial_steps': 13, 'evidence': refs,
        'measured_mechanism': '30.345542ms unsplit post-selection interval plus41.994250ms inference exhausted the prior lease.',
        'attribution_limit': 'No demonstrated host/source/GIL/GPU/preview root cause; no fabricated startup counters or status.'}
    repair = {'schema_version': 1, 'kind': 'bounded_lease_headroom_startup_recovery', 'created_at_utc': stamp,
        'source_sha256': sources, 'config_sha256': CONFIG_SHA, 'mitigation': mitigation,
        'startup_failure_checkpoint': startup, 'focused_evidence': focused, 'evidence': refs}
    checks = {'schema_version': 1, 'kind': 'hash_bound_startup_recovery_admission', 'created_at_utc': stamp,
        'source_sha256': sources, 'config_sha256': CONFIG_SHA, 'focused_evidence': focused, 'evidence': refs,
        'native_collections': len(episodes), 'native_transitions': total,
        'checks': [{'name': name, 'status': 'passed'} for name in (
            'Failed untrained024 and exact original durable201 checkpoint provenance',
            'Only declared transport/timing lease configuration changes; all other safeguards retained',
            'Current source-bound reward, monitor, lease, refreshed boundary and stage-profile checks',
            'Three complete no-learning native collections and unchanged learner counters',
            'Native exact source/config/calibration/checkpoint and fully verified independent audit',
            'Confirmed startup/native halt and closed transport workers',
            'Same unexpired window; absent025; no new status/checkpoint fabricated')]}
    old_approval = {'schema_version': 1, 'manifest_before_sha256': hashlib.sha256(before).hexdigest(),
        'config': manifest.get('config'), 'recovery_validation': manifest.get('recovery_validation'),
        'planned_reward_revision_request': manifest.get('planned_reward_revision_request')}
    payloads = {output / name: encode(value) for name, value in (
        ('diagnosis.json', diagnosis), ('repair-report.json', repair), ('checks.json', checks),
        ('previous-approval.json', old_approval))}
    approval = updated['recovery_validation']
    approval.update(config_sha256=CONFIG_SHA, source_sha256=sources,
        diagnosis_file=str(output / 'diagnosis.json'), repair_report=str(output / 'repair-report.json'),
        check_report=str(output / 'checks.json'))
    approval['evidence_sha256'] = {k: hashlib.sha256(payloads[Path(approval[k])]).hexdigest()
                                 for k in ('diagnosis_file', 'repair_report', 'check_report')}
    require({k for k in updated if updated[k] != manifest.get(k)} ==
            {'config', 'recovery_validation', 'lease_budget_mitigation'}, 'unexpected manifest mutation')
    return payloads, updated, {'passed': True, 'applied': False, 'from_run_dir': str(PREVIOUS),
        'next_run_dir': str(NEXT), 'resume': str(RESUME), 'checkpoint_policy_version': 201,
        'window_id': WINDOW, 'monitor_stop_after_utc': CUTOFF, 'config_sha256': CONFIG_SHA,
        'source_files': len(sources), 'native_collections': len(episodes), 'native_transitions': total,
        'output': str(output), 'training_launched': False, 'new_window_consumed': False,
        'startup_status_created': False, 'underlying_latency_spike_cause_resolved': False}


def main():
    os.chdir(ROOT)
    load_helpers()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', default=str(NATIVE / 'report.json'))
    parser.add_argument('--independent-audit', default=str(NATIVE / 'independent-reward-audit.json'))
    parser.add_argument('--independent-summary', default=str(NATIVE / 'independent-native-summary.json'))
    parser.add_argument('--guard-checks', default=str(BASE / 'lease-250ms-checks/focused-checks.json'))
    current_profile = str(BASE / 'lease-250ms-checks/boundary-profile-current.json')
    parser.add_argument('--boundary-checks', default=current_profile,
                        help='Fresh source-bound boundary receipt after profiler changes')
    parser.add_argument('--profile-checks', default=current_profile,
                        help='Fresh source-bound bounded stage profiler checks; shared receipts counted once')
    parser.add_argument('--output', default=str(BASE / 'admission-lease250-main025'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='Read-only default; no admission writes')
    mode.add_argument('--apply', action='store_true')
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
            require(MANIFEST.read_bytes() == before, 'manifest changed before publication')
            atomic_write(MANIFEST, encode(updated))
            result['applied'] = True
    else:
        before = MANIFEST.read_bytes()
        _, _, result = prepare(args, json.loads(before), before)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
