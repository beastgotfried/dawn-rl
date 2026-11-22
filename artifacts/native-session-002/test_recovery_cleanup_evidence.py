"""No-device subprocess coverage for the local recovery admission check."""
import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


SOURCE = Path(__file__).resolve().parents[2] / 'scripts/hcr_monitor/launch_recovered_training.py'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def case(tmp_path):
    now = dt.datetime.now(dt.timezone.utc)
    stamp = lambda seconds: (now + dt.timedelta(seconds=seconds)).isoformat()
    local = tmp_path / 'artifacts/native-session-002'
    local.mkdir(parents=True)
    script = local / SOURCE.name
    shutil.copyfile(SOURCE, script)
    # The implementation now binds all critical source/check evidence. These
    # disposable scalar stubs are fixture identities, never live pipeline code.
    sources = [script]
    for name in ('live_training','live_env','live_cli','ppo','race_vision','emulator_stream','stream_frames','fuel_vision','visual_reward','policy','hud_policy'):
        path = tmp_path / ('src/dawn_rl/' + name + '.py')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('# disposable source identity fixture\n')
        sources.append(path)
    for name in ('watch_training_deadline','record_monitor_verification','verify_current_run'):
        path = local / (name + '.py'); path.write_text('# disposable monitor identity fixture\n'); sources.append(path)

    previous = tmp_path / 'artifacts/failed'
    previous.mkdir()
    checkpoint = previous / 'checkpoint-latest.pt'
    checkpoint.write_bytes(b'fixture-checkpoint-' * 128)
    calibration = tmp_path / 'calibration.json'
    calibration.write_text('{}')
    config = tmp_path / 'config.json'
    write(config, {'transport': {}, 'race_calibration': str(calibration)})
    cleanup = {'failure_code': 'frame_stream_failed', 'closed': True,
               'stop_requested': True, 'bridge_alive': False, 'guardian_alive': False,
               'stream_failure': {'stage': 'decode', 'reason': 'clock_offset_changed'}}
    status = {'status': 'failed', 'environment_closed': False, 'updates_completed': 3,
              'last_checkpoint': str(checkpoint), 'learner_counters': {'policy_version': 82}}
    failure = {'status': 'failed', 'cleanup_transport_diagnostics': cleanup}
    status_path, failure_path = previous / 'status.json', previous / 'launch-error.json'
    write(status_path, status)
    write(failure_path, failure)
    for path in (status_path, failure_path):
        old = now.timestamp() - 300
        os.utime(path, (old, old))
    image = previous / 'stopped.png'
    image.write_bytes(b'nonempty-image-fixture')
    stopped_record = {'state': 'terminal', 'recognized': True, 'captured_at_utc': stamp(-5),
                      'calibration_sha256': sha(calibration), 'image_path': str(image),
                      'image_sha256': sha(image)}
    stopped_path = previous / 'stopped-state.json'
    write(stopped_path, stopped_record)
    diagnosis, repair, tests = previous / 'diagnosis.json', previous / 'repair.json', previous / 'tests.xml'
    write(diagnosis, {'fixture': True})
    write(repair, {'fixture': True})
    tests.write_text('<testsuite tests="1" failures="0" errors="0"/>')
    evidence_path = previous / 'cleanup-evidence.json'
    manifest = {
        'run_dir': 'artifacts/failed', 'pid': 99999999, 'window_id': 'fixture-window',
        'process_command_marker': 'fixture-trainer --run-dir artifacts/failed',
        'monitor_stop_after_utc': stamp(3600), 'config': str(config),
        'state': 'parked_for_analysis',
        'authorization_file': str(tmp_path / 'authorization-fixture-not-read'),
        'menu_command': 'fixture-menu',
        'calibration_sha256': sha(calibration),
        'recovery_validation': {'from_run_dir': 'artifacts/failed',
            'cleanup_evidence_file': str(evidence_path), 'diagnosis_file': str(diagnosis),
            'repair_report': str(repair), 'test_report': str(tests)},
    }
    manifest['recovery_validation'].update(config_sha256=sha(config),
        evidence_sha256={'diagnosis_file':sha(diagnosis),'repair_report':sha(repair),'test_report':sha(tests)},
        source_sha256={str(path.relative_to(tmp_path)):sha(path) for path in sources})
    evidence = {
        'schema_version': 1, 'kind': 'post_failure_cleanup', 'from_run_dir': 'artifacts/failed',
        **{key: manifest[key] for key in ('pid', 'process_command_marker', 'window_id', 'monitor_stop_after_utc')},
        'observed_at_utc': stamp(-1), 'status_sha256': sha(status_path),
        'launch_error_sha256': sha(failure_path), 'trainer_command_absent': True,
        'transport_cleanup': copy.deepcopy(cleanup),
        'checkpoint': {'path': str(checkpoint), 'sha256': sha(checkpoint), 'policy_version': 82},
        'release': {'operation': 'release_all', 'contacts': [0, 1, 2], 'pressure': 0,
                    'rpc_timeout_seconds': 0.02, 'acknowledgements': [
                        {'acknowledged': True, 'started_at_utc': stamp(-10 + i),
                         'completed_at_utc': stamp(-9.999 + i), 'elapsed_seconds': 0.001}
                        for i in range(3)]},
        'stopped_state': {'state': 'terminal', 'recognized': True, 'captured_at_utc': stamp(-5),
                          'evidence_file': str(stopped_path), 'evidence_sha256': sha(stopped_path)},
    }
    manifest_path = local / 'active-monitor.json'
    write(manifest_path, manifest)
    write(evidence_path, evidence)
    fake_bin = tmp_path / 'bin'
    fake_bin.mkdir()
    ps = fake_bin / 'ps'
    # The old-trainer lookup stays synthetic. Launch bookkeeping also verifies
    # this subprocess's own start/argv; let that read-only query reach real ps.
    ps.write_text('#!/bin/sh\ncase "$*" in *lstart=*) exec /bin/ps "$@";; esac\nprintf "%s" "${FIXTURE_PS_COMMAND-}"\n')
    ps.chmod(0o755)
    return dict(root=tmp_path, script=script, manifest=manifest, manifest_path=manifest_path,
                evidence=evidence, evidence_path=evidence_path, checkpoint=checkpoint,
                status=status, status_path=status_path, failure=failure, failure_path=failure_path,
                stopped_record=stopped_record, stopped_path=stopped_path, image=image,
                fake_bin=fake_bin, stamp=stamp)


def check(case, *, extra=(), ps_command=''):
    write(case['manifest_path'], case['manifest'])
    if case['evidence'] is not None:
        write(case['evidence_path'], case['evidence'])
    environment = {**os.environ, 'PATH': str(case['fake_bin']) + os.pathsep + os.environ['PATH'],
                   'FIXTURE_PS_COMMAND': ps_command}
    return subprocess.run([sys.executable, str(case['script']), '--check',
                           '--run-dir', 'artifacts/new-run', '--resume', str(case['checkpoint']), *extra],
                          cwd=case['root'], env=environment, text=True, capture_output=True, timeout=5)


def reject(case, text, **kwargs):
    result = check(case, **kwargs)
    assert result.returncode != 0
    assert text in result.stderr
    assert not (case['root'] / 'artifacts/new-run').exists()


def test_valid_certificate_accepts_without_mutating_failed_artifacts_or_deadline(case):
    before = {key: case[key].read_bytes() for key in ('status_path', 'failure_path', 'checkpoint')}
    deadline = case['manifest']['monitor_stop_after_utc']
    result = check(case)
    assert result.returncode == 0, result.stderr
    assert 'no device connection or training started' in result.stdout
    assert all(case[key].read_bytes() == value for key, value in before.items())
    assert json.loads(case['manifest_path'].read_text())['monitor_stop_after_utc'] == deadline
    assert not (case['root'] / 'artifacts/new-run').exists()


def test_existing_clean_cleanup_path_is_unchanged(case):
    case['status']['environment_closed'] = True
    write(case['status_path'], case['status'])
    case['manifest']['recovery_validation'].pop('cleanup_evidence_file')
    assert check(case).returncode == 0


def test_missing_certificate_rejected(case):
    case['evidence_path'].unlink()
    case['evidence'] = None
    reject(case, 'cleanup certificate is missing')


@pytest.mark.parametrize('key,value,reason', [
    ('from_run_dir', 'artifacts/other', 'mismatched failed run'),
    ('pid', 99999998, 'mismatched pid'),
    ('window_id', 'old-window', 'mismatched window_id'),
    ('process_command_marker', 'other-trainer', 'mismatched process_command_marker'),
    ('monitor_stop_after_utc', '2999-01-01T00:00:00+00:00', 'mismatched monitor_stop_after_utc'),
    ('trainer_command_absent', False, 'trainer exit was not verified'),
    ('status_sha256', '0' * 64, 'original status changed'),
    ('launch_error_sha256', '0' * 64, 'original launch error changed'),
])
def test_mismatched_evidence_rejected(case, key, value, reason):
    case['evidence'][key] = value
    reject(case, reason)


@pytest.mark.parametrize('age,reason', [(-400, 'outside the failed run/window'), (-121, 'certificate is stale'), (60, 'outside the failed run/window')])
def test_invalid_certificate_time_rejected(case, age, reason):
    case['evidence']['observed_at_utc'] = case['stamp'](age)
    reject(case, reason)


def test_expired_deadline_rejected(case):
    case['manifest']['monitor_stop_after_utc'] = case['stamp'](-0.5)
    case['evidence']['monitor_stop_after_utc'] = case['manifest']['monitor_stop_after_utc']
    reject(case, 'outside the failed run/window')


def test_recovery_cannot_extend_window(case):
    reject(case, 'explicit restart request is missing', extra=('--new-window',))


@pytest.mark.parametrize('command,reason', [
    ('fixture-trainer --run-dir artifacts/failed', 'Existing trainer still active'),
    ('unrelated-reused-pid', 'previous trainer PID is still present'),
])
def test_actual_existing_pid_rejected(case, command, reason):
    reject(case, reason, ps_command=command)


def test_empty_ps_output_does_not_hide_a_live_pid(case):
    case['manifest']['pid'] = case['evidence']['pid'] = os.getpid()
    reject(case, 'previous trainer PID still exists')


@pytest.mark.parametrize('key,value', [('closed', False), ('stop_requested', False), ('bridge_alive', True), ('guardian_alive', True)])
def test_incomplete_worker_cleanup_rejected(case, key, value):
    case['failure']['cleanup_transport_diagnostics'][key] = value
    write(case['failure_path'], case['failure'])
    case['evidence']['launch_error_sha256'] = sha(case['failure_path'])
    case['evidence']['transport_cleanup'][key] = value
    reject(case, 'original transport workers did not finish cleanup')


def test_altered_worker_evidence_rejected(case):
    case['evidence']['transport_cleanup']['failure_code'] = None
    reject(case, 'retained transport cleanup differs')


def test_changed_checkpoint_rejected(case):
    case['checkpoint'].write_bytes(b'changed-checkpoint-' * 128)
    reject(case, 'completed checkpoint changed')


@pytest.mark.parametrize('key,value,reason', [
    ('path', 'other.pt', 'checkpoint path differs'),
    ('policy_version', 81, 'checkpoint policy differs'),
])
def test_wrong_checkpoint_identity_rejected(case, key, value, reason):
    case['evidence']['checkpoint'][key] = value
    reject(case, reason)


@pytest.mark.parametrize('key,value,reason', [
    ('operation', 'tap', 'release did not target all contacts'),
    ('contacts', [0, 1], 'release did not target all contacts'),
    ('pressure', 1, 'release did not target all contacts'),
    ('rpc_timeout_seconds', 1.0, 'release RPC timeout differs'),
])
def test_wrong_release_operation_rejected(case, key, value, reason):
    case['evidence']['release'][key] = value
    reject(case, reason)


def test_too_few_acknowledgements_rejected(case):
    case['evidence']['release']['acknowledgements'].pop()
    reject(case, 'three bounded release acknowledgements')


def test_unacknowledged_release_rejected(case):
    case['evidence']['release']['acknowledgements'][1]['acknowledged'] = False
    reject(case, 'release RPC was not acknowledged')


@pytest.mark.parametrize('elapsed', [-0.1, 0.021, float('nan'), float('inf'), True])
def test_invalid_release_duration_rejected(case, elapsed):
    case['evidence']['release']['acknowledgements'][0]['elapsed_seconds'] = elapsed
    reject(case, 'release RPC exceeded its bound')


def test_release_before_failure_rejected(case):
    case['evidence']['release']['acknowledgements'][0]['started_at_utc'] = case['stamp'](-400)
    reject(case, 'release timestamps are stale or out of order')


@pytest.mark.parametrize('state', ['gameplay', 'unknown', 'revive', 'promotion', 'bonus'])
def test_unrecognized_or_nonaccepted_stopped_state_rejected(case, state):
    case['evidence']['stopped_state']['state'] = state
    reject(case, 'stopped state was not positively recognized')


def test_stopped_capture_before_last_release_rejected(case):
    case['evidence']['stopped_state']['captured_at_utc'] = case['stamp'](-9)
    reject(case, 'stopped frame is not fresh after release')


def test_stale_stopped_capture_rejected(case):
    for i, ack in enumerate(case['evidence']['release']['acknowledgements']):
        ack['started_at_utc'], ack['completed_at_utc'] = case['stamp'](-40+i), case['stamp'](-39.999+i)
    case['evidence']['stopped_state']['captured_at_utc'] = case['stamp'](-35)
    reject(case, 'stopped frame is not fresh after release')


def test_missing_stopped_reference_rejected(case):
    case['stopped_path'].unlink()
    reject(case, 'stopped-state reference changed or is missing')


def test_changed_stopped_reference_rejected(case):
    case['stopped_path'].write_text('{}')
    reject(case, 'stopped-state reference changed or is missing')


@pytest.mark.parametrize('key,value,reason', [
    ('state', 'paused', 'reference disagrees'),
    ('recognized', False, 'reference disagrees'),
    ('calibration_sha256', '0'*64, 'reference uses different calibration'),
])
def test_inconsistent_recognition_reference_rejected(case, key, value, reason):
    case['stopped_record'][key] = value
    write(case['stopped_path'], case['stopped_record'])
    case['evidence']['stopped_state']['evidence_sha256'] = sha(case['stopped_path'])
    reject(case, reason)


def test_changed_stopped_image_rejected(case):
    case['image'].write_bytes(b'changed-image')
    reject(case, 'stopped-state image changed or is missing')


def test_existing_recovery_test_guard_retained(case):
    Path(case['manifest']['recovery_validation']['test_report']).write_text('<testsuite tests="1" failures="1" errors="0"/>')
    reject(case, 'recovery evidence hash mismatch: test_report')



def authorize_explicit_new_window(case):
    case['manifest']['monitor_stop_after_utc'] = case['stamp'](-200)
    case['evidence']['monitor_stop_after_utc'] = case['manifest']['monitor_stop_after_utc']
    case['manifest']['restart_request'] = {
        'id': 'fixture-unique-restart-001', 'requested_at_utc': case['stamp'](-20),
        'duration_seconds': 7200, 'consumed': False,
    }


def test_expired_window_accepts_fresh_explicit_request_without_check_mutation(case):
    authorize_explicit_new_window(case)
    before = copy.deepcopy(case['manifest'])
    retained = {key: case[key].read_bytes() for key in ('status_path', 'failure_path', 'checkpoint')}
    result = check(case, extra=('--new-window',))
    assert result.returncode == 0, result.stderr
    assert json.loads(case['manifest_path'].read_text()) == before
    assert all(case[key].read_bytes() == content for key, content in retained.items())
    assert not case['manifest_path'].with_suffix('.lock').exists()
    assert not list(case['manifest_path'].parent.glob('*.tmp'))
    assert not (case['root'] / 'artifacts/new-run').exists()


@pytest.mark.parametrize('state', ['parked_for_analysis', 'parked_for_restart'])
def test_only_named_parked_states_admit_explicit_restart(case, state):
    authorize_explicit_new_window(case)
    case['manifest']['state'] = state
    assert check(case, extra=('--new-window',)).returncode == 0


@pytest.mark.parametrize('state', ['failed', 'stopped', 'profiling_validation', 'parked', None])
def test_nonparked_explicit_restart_rejected(case, state):
    authorize_explicit_new_window(case)
    case['manifest']['state'] = state
    reject(case, 'predecessor is not parked', extra=('--new-window',))


@pytest.mark.parametrize('key,value,reason', [
    ('consumed', True, 'unconsumed status'),
    ('consumed', None, 'unconsumed status'),
    ('duration_seconds', 3600, 'exactly 7200 seconds'),
    ('duration_seconds', True, 'exactly 7200 seconds'),
    ('id', '', 'request ID is invalid'),
    ('id', 'fixture-window', 'request ID was already used'),
])
def test_invalid_restart_request_rejected(case, key, value, reason):
    authorize_explicit_new_window(case)
    case['manifest']['restart_request'][key] = value
    reject(case, reason, extra=('--new-window',))


def test_consumed_request_id_cannot_be_reintroduced(case):
    authorize_explicit_new_window(case)
    case['manifest']['consumed_restart_request_ids'] = [case['manifest']['restart_request']['id']]
    reject(case, 'request ID was already used', extra=('--new-window',))


@pytest.mark.parametrize('requested,reason', [
    (60, 'request timestamp is in the future'),
    (-400, 'outside the failed run/request'),
    (-0.5, 'outside the failed run/request'),
])
def test_restart_request_ordering_rejected(case, requested, reason):
    authorize_explicit_new_window(case)
    case['manifest']['restart_request']['requested_at_utc'] = case['stamp'](requested)
    reject(case, reason, extra=('--new-window',))


def test_cleanup_observation_cannot_reuse_release_acks_before_request(case):
    authorize_explicit_new_window(case)
    case['manifest']['restart_request']['requested_at_utc'] = case['stamp'](-6)
    reject(case, 'release timestamps are stale or out of order', extra=('--new-window',))


def test_new_window_still_rejects_stale_certificate(case):
    authorize_explicit_new_window(case)
    case['manifest']['restart_request']['requested_at_utc'] = case['stamp'](-200)
    case['evidence']['observed_at_utc'] = case['stamp'](-121)
    reject(case, 'cleanup certificate is stale', extra=('--new-window',))


@pytest.mark.parametrize('key,value,reason', [
    ('window_id', 'foreign-window', 'mismatched window_id'),
    ('status_sha256', '0'*64, 'original status changed'),
    ('launch_error_sha256', '0'*64, 'original launch error changed'),
    ('trainer_command_absent', False, 'trainer exit was not verified'),
])
def test_new_window_retains_old_failure_and_window_binding(case, key, value, reason):
    authorize_explicit_new_window(case)
    case['evidence'][key] = value
    reject(case, reason, extra=('--new-window',))


def test_new_window_still_rejects_live_old_pid(case):
    authorize_explicit_new_window(case)
    case['manifest']['pid'] = case['evidence']['pid'] = os.getpid()
    reject(case, 'previous trainer PID still exists', extra=('--new-window',))


def test_new_window_requires_failed_unconfirmed_predecessor(case):
    authorize_explicit_new_window(case)
    case['status']['environment_closed'] = True
    write(case['status_path'], case['status'])
    reject(case, 'original status changed', extra=('--new-window',))


def test_explicit_request_does_not_extend_automatic_recovery(case):
    authorize_explicit_new_window(case)
    reject(case, 'outside the failed run/window')
    assert case['manifest']['restart_request']['consumed'] is False


def test_clean_previous_environment_still_cannot_bypass_expired_cutoff(case):
    case['status']['environment_closed'] = True
    write(case['status_path'], case['status'])
    case['manifest']['monitor_stop_after_utc'] = case['stamp'](-1)
    reject(case, 'original cutoff leaves insufficient')


def test_invalid_selected_config_hash_rejected(case):
    case['manifest']['recovery_validation']['config_sha256'] = '0'*64
    reject(case, 'recovery configuration hash mismatch')


def run_with_fake_training(case, *, fail_on_import=False):
    """Exercise launch bookkeeping against fake modules, never a device."""
    write(case['manifest_path'], case['manifest'])
    write(case['evidence_path'], case['evidence'])
    package = case['root'] / 'fake-package/dawn_rl'
    package.mkdir(parents=True)
    (package/'__init__.py').write_text('')
    (package/'live_training.py').write_text(
        "raise RuntimeError('fixture import failed')\n" if fail_on_import else
        "def _sample(*a, **k): return None\ndef _images(*a, **k): return None\n"
        "def _audit_observation(*a, **k): return None\ndef _audit_visual_reward(*a, **k): return None\n"
        "def collect_rollout(*a, **k): return None\n")
    (package/'hud_policy.py').write_text(
        "class HudImpalaActorCritic:\n def forward(*a, **k): return None\n def get_action_and_value(*a, **k): return None\n")
    (package/'live_env.py').write_text(
        "class LiveRaceEnv:\n def step(*a, **k): return None\n def _advance_reward(*a, **k): return None\n"
        " @staticmethod\n def _copy_images(*a, **k): return None\n")
    (package/'live_cli.py').write_text(
        "import json\nfrom pathlib import Path\ndef main(args):\n Path('captured-args.json').write_text(json.dumps(args))\n return 0\n")
    environment = {**os.environ, 'PATH': str(case['fake_bin'])+os.pathsep+os.environ['PATH'],
                   'FIXTURE_PS_COMMAND': '', 'PYTHONPATH': str(package.parent)}
    return subprocess.run([sys.executable, str(case['script']), '--new-window',
                           '--run-dir', 'artifacts/new-run', '--resume', str(case['checkpoint'])],
                          cwd=case['root'], env=environment, text=True, capture_output=True, timeout=5)


def test_new_window_atomically_consumes_request_and_uses_selected_config(case):
    authorize_explicit_new_window(case)
    old_deadline = case['manifest']['monitor_stop_after_utc']
    old_window = case['manifest']['window_id']
    request_id = case['manifest']['restart_request']['id']
    selected_config = case['root'] / 'validated-visual-reward-config.json'
    shutil.copyfile(case['manifest']['config'], selected_config)
    case['manifest']['config'] = str(selected_config)
    case['manifest']['recovery_validation']['config_sha256'] = sha(selected_config)
    retained = {key: case[key].read_bytes() for key in ('status_path','failure_path','checkpoint')}
    result = run_with_fake_training(case)
    assert result.returncode == 0, result.stderr
    actual = json.loads(case['manifest_path'].read_text())
    assert actual['restart_request']['consumed'] is True
    assert actual['consumed_restart_request_ids'] == [request_id]
    assert actual['restart_request']['new_window_id'] == actual['window_id'] != old_window
    assert actual['previous_window_id'] == old_window
    assert actual['previous_monitor_stop_after_utc'] == old_deadline
    started = dt.datetime.fromisoformat(actual['window_started_at_utc'])
    cutoff = dt.datetime.fromisoformat(actual['monitor_stop_after_utc'])
    assert (cutoff-started).total_seconds() == 7200
    assert actual['max_training_seconds'] == 7110
    assert actual['launch_configuration_identity']['path'] == str(selected_config)
    assert actual['launch_configuration_identity']['sha256'] == sha(selected_config)
    args = json.loads((case['root']/'captured-args.json').read_text())
    assert args[args.index('--config')+1] == str(selected_config)
    assert args[args.index('--max-collection-retries')+1] == '0'
    assert all(case[key].read_bytes() == value for key,value in retained.items())
    assert not list(case['manifest_path'].parent.glob('*.tmp'))


def test_failed_import_does_not_consume_restart_request(case):
    authorize_explicit_new_window(case)
    before = copy.deepcopy(case['manifest'])
    result = run_with_fake_training(case, fail_on_import=True)
    assert result.returncode != 0
    assert 'fixture import failed' in result.stderr
    assert json.loads(case['manifest_path'].read_text()) == before
    assert not case['manifest_path'].with_suffix('.lock').exists()


def test_failed_remaining_checks_do_not_consume_restart_request(case):
    authorize_explicit_new_window(case)
    Path(case['manifest']['recovery_validation']['test_report']).write_text(
        '<testsuite tests="1" failures="1" errors="0"/>')
    before = copy.deepcopy(case['manifest'])
    reject(case, 'recovery evidence hash mismatch: test_report', extra=('--new-window',))
    assert json.loads(case['manifest_path'].read_text()) == before
