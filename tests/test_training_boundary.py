"""Disposable file/scalar checks; no native process, signals, or trainer."""
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT/path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


boundary = module('boundary_checks', 'src/dawn_rl/training_boundary.py')
helper = module('boundary_request_checks', 'scripts/hcr_monitor/request_reward_boundary.py')


@pytest.fixture
def context(tmp_path, monkeypatch):
    now = datetime.now(timezone.utc)
    config = b'{"timing":{"control_hz":10}}\n'
    (tmp_path/'configuration.json').write_bytes(config)
    identity = {'pid': 42, 'started_at': 'Sun Nov 22 10:00:00 2026',
                'command': 'python trainer.py', 'argv': ['python', 'trainer.py']}
    counters = {'policy_version': 12, 'optimizer_steps': 20,
                'rollouts_processed': 12, 'transitions_processed': 100}
    state = {'started_at_utc': (now-timedelta(minutes=5)).isoformat(), 'status': 'checkpointed',
             'last_rollout': {'halt_confirmed': True}, 'updates_completed': 2,
             'durable_checkpoint': {'learner_counters': counters, 'sha256': 'c'*64},
             'learner_counters': dict(counters)}
    request = {'schema_version': 1, 'kind': 'user_authorized_reward_revision', 'id': 'revision-one',
               'consumed': False, 'from_run_dir': str(tmp_path.resolve()), 'started_at_utc': state['started_at_utc'],
               'process_identity': identity, 'configuration_sha256': hashlib.sha256(config).hexdigest(),
               'window_id': 'window-one', 'monitor_stop_after_utc': (now+timedelta(hours=1)).isoformat(),
               'requested_at_utc': (now-timedelta(seconds=3)).isoformat(), 'minimum_completed_policy_version': 12,
               'reason_evidence': {'path': 'review.json', 'sha256': 'd'*64}}
    monkeypatch.setenv('HCR_TRAINING_WINDOW_ID', request['window_id'])
    monkeypatch.setenv('HCR_TRAINING_CUTOFF_UTC', request['monitor_stop_after_utc'])
    return tmp_path, state, request, identity, now


def validate(context, request=None, state=None):
    path, original_state, original_request, identity, now = context
    return boundary.validate_request(request or original_request, directory=path,
        state=state or original_state, identity=identity,
        config_sha256=original_request['configuration_sha256'], window_id='window-one',
        cutoff_utc=original_request['monitor_stop_after_utc'], now=now)


def test_accepts_exact_durable_boundary_and_preserves_request_once(context):
    path, state, request, identity, now = context
    raw = json.dumps(request).encode()
    (path/boundary.REQUEST_NAME).write_bytes(raw)
    assert validate(context) is None
    result = boundary.consume_reward_boundary(path, state, identity=identity, now=now)
    assert result['accepted'] and result['request_id'] == request['id']
    assert result['durable_checkpoint'] == state['durable_checkpoint']
    assert result['request_sha256'] == hashlib.sha256(raw).hexdigest()
    assert (path/boundary.REQUEST_NAME).read_bytes() == raw
    assert boundary.consume_reward_boundary(path, state, identity=identity, now=now) is None


@pytest.mark.parametrize('key,value,reason', [
    ('consumed', True, 'invalid_kind_or_consumption'),
    ('kind', 'automatic_retry', 'invalid_kind_or_consumption'),
    ('from_run_dir', '/another/run', 'run_mismatch'),
    ('started_at_utc', 'wrong', 'run_start_mismatch'),
    ('process_identity', {'pid': 42}, 'process_identity_mismatch'),
    ('configuration_sha256', 'x'*64, 'configuration_mismatch'),
    ('window_id', 'old-window', 'window_mismatch'),
    ('monitor_stop_after_utc', 'wrong', 'window_mismatch'),
    ('minimum_completed_policy_version', 13, 'minimum_policy_pending'),
    ('minimum_completed_policy_version', True, 'invalid_minimum_policy'),
    ('reason_evidence', {}, 'missing_evidence_binding'),
])
def test_rejects_stale_or_unbound_requests(context, key, value, reason):
    request = copy.deepcopy(context[2]); request[key] = value
    assert validate(context, request=request) == reason


@pytest.mark.parametrize('phase', ['collecting', 'updating', 'failed', 'starting'])
def test_never_accepts_request_before_durable_checkpoint_phase(context, phase):
    state = copy.deepcopy(context[1]); state['status'] = phase
    assert validate(context, state=state) == 'not_confirmed_checkpoint_boundary'


def test_expired_request_is_not_consumed(context):
    path,state,request,identity,now=context
    (path/boundary.REQUEST_NAME).write_text(json.dumps(request))
    result=boundary.consume_reward_boundary(path,state,identity=identity,now=now+timedelta(hours=2))
    assert not result['accepted'] and result['reason']=='expired_or_invalid_request_time'
    assert not (path/boundary.RECEIPT_NAME).exists()


def test_oversized_invalid_and_failed_publication_leave_training_unaffected(context, monkeypatch):
    path,state,request,identity,now=context
    (path/boundary.REQUEST_NAME).write_bytes(b'x'*(boundary.MAX_REQUEST_BYTES+1))
    assert boundary.consume_reward_boundary(path,state,identity=identity,now=now)['reason']=='request_too_large'
    (path/boundary.REQUEST_NAME).write_text(json.dumps(request))
    monkeypatch.setattr(boundary.os, 'link', lambda *_: (_ for _ in ()).throw(OSError('disk error')))
    result=boundary.consume_reward_boundary(path,state,identity=identity,now=now)
    assert result['accepted'] is False
    assert not (path/boundary.RECEIPT_NAME).exists()


def test_request_preparation_binds_next_policy_without_signals(context):
    path,state,request,identity,now=context
    evidence=path/'review.json';evidence.write_text('{"reviewed":true}')
    manifest={'run_dir':str(path),'pid':42,'process_identity':identity,'window_id':'window-one',
              'monitor_stop_after_utc':request['monitor_stop_after_utc']}
    result=helper.prepare_request(manifest,state,evidence=evidence,now=now,observed_identity=identity)
    assert result['minimum_completed_policy_version']==13
    assert result['process_identity']==identity
    assert not (path/boundary.REQUEST_NAME).exists()
    with pytest.raises(RuntimeError,match='Exact trainer'):
        helper.prepare_request(manifest,state,evidence=evidence,now=now,observed_identity={**identity,'started_at':'changed'})
