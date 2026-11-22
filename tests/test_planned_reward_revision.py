"""Fixture-only admission checks for clean within-window reward revisions."""
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('planned_revision_launcher',ROOT/'scripts/hcr_monitor/launch_recovered_training.py')
launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)


@pytest.fixture
def revision(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    previous=Path('run-old');previous.mkdir()
    def write(path,data):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(data)+'\n');return path
    def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    now=datetime.now(timezone.utc)
    counters={'policy_version':12,'optimizer_steps':20,'rollouts_processed':12,'transitions_processed':200}
    initial={'policy_version':10,'optimizer_steps':10,'rollouts_processed':10,'transitions_processed':0}
    checkpoint=previous/'checkpoint-latest.pt';checkpoint.write_bytes(b'checkpoint-fixture')
    durable={'path':str(checkpoint.resolve()),'sha256':sha(checkpoint),'learner_counters':counters}
    state={'status':'stopped','stop_reason':'cancelled','environment_closed':True,
           'started_at_utc':(now-timedelta(minutes=20)).isoformat(),'updates_completed':2,
           'transitions_collected':200,'limits':{'max_collection_retries':0},'last_rollout':{'halt_confirmed':True},
           'initial_counters':initial,'learner_counters':counters,'durable_checkpoint':durable,
           'last_checkpoint':str(checkpoint.resolve()),'discarded_rollouts':0,'failed_collection_attempts':0,
           'discarded_completed_steps':0,'collection_retries':0}
    final={'event':'run_finished',**{k:state[k] for k in ('status','environment_closed','durable_checkpoint','updates_completed','transitions_collected','discarded_rollouts','failed_collection_attempts','discarded_completed_steps','collection_retries')}}
    events=[{'event':'update_completed','updated':True,'policy_version':p,'total_optimizer_steps':steps,'rollout_steps':100}
            for p,steps in [(11,15),(12,20)]]+[final]
    (previous/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    write(previous/'status.json',state)
    old={'timing':{'control_hz':10},'reward':{'distance_scale':.1,'min_confidence':.9},'visual_reward':{'topple_cost_per_second':.25}}
    new=copy.deepcopy(old);new['visual_reward']['topple_cost_per_second']=.5
    write(previous/'configuration.json',old);config=write('config.json',new)
    source=Path('src/dawn_rl/test_source.py');source.parent.mkdir(parents=True);source.write_text('#fixture')
    transport={'failure_code':None,'closed':True,'stop_requested':True,'bridge_alive':False,'guardian_alive':False}
    cleanup=write('cleanup.json',{'from_run_dir':str(previous),'trainer_absent':True,'environment_closed':True,'cleanup_transport_diagnostics':transport})
    native=write('native.json',{'passed':True,'config_sha256':sha(config),'checkpoint_sha256':sha(checkpoint),
        'optimizer_updates':0,'initial_counters':[12,20,200],'final_counters':[12,20,200],
        'episodes':[{'passed':True,'metrics':{'halt_confirmed':True,'transitions':100}}],
        'source_sha256':{str(source):sha(source)},'environment_closed':True,'cleanup_transport_diagnostics':transport})
    review=write('review.json',{'concrete_review':True})
    request={'kind':'user_authorized_reward_revision','id':'revision-one','consumed':False,
        'from_run_dir':str(previous),'window_id':'fixed-window','monitor_stop_after_utc':(now+timedelta(minutes=20)).isoformat(),
        'requested_at_utc':(now-timedelta(minutes=1)).isoformat(),'checkpoint_sha256':sha(checkpoint),
        'old_config_sha256':sha(previous/'configuration.json'),'new_config_sha256':sha(config),
        'status_sha256':sha(previous/'status.json'),'events_sha256':sha(previous/'events.jsonl'),
        'changed_parameters':['visual_reward.topple_cost_per_second'],
        'evidence':{key:{'path':str(path),'sha256':sha(path)} for key,path in [('cleanup',cleanup),('native',native),('review',review)]}}
    manifest={'config':str(config),'window_id':'fixed-window','monitor_stop_after_utc':request['monitor_stop_after_utc'],
        'planned_reward_revision_request':request,'recovery_validation':{'kind':'user_authorized_reward_revision','reward_revision_request_id':'revision-one'}}
    return manifest,previous,state,checkpoint,sha(config)


def check(revision,**kwargs):
    launcher._validate_planned_reward_revision(*revision,new_window=kwargs.get('new_window',False))


def test_clean_cancelled_completed_policy_admitted_without_new_window(revision):
    check(revision)


def test_new_window_forbidden(revision):
    with pytest.raises(RuntimeError,match='original window'):check(revision,new_window=True)


@pytest.mark.parametrize('field,value', [('status','failed'),('stop_reason','cancelled_before_update'),
    ('discarded_rollouts',1),('failed_collection_attempts',1),('collection_retries',1),
    ('environment_closed',False),('updates_completed',0)])
def test_unclean_or_failed_predecessor_never_relabelled_planned(revision,field,value):
    revision[2][field]=value
    with pytest.raises(RuntimeError):check(revision)


@pytest.mark.parametrize('field,value', [('consumed',True),('window_id','another'),
    ('monitor_stop_after_utc','2099-01-01T00:00:00+00:00'),('checkpoint_sha256','x'*64),
    ('old_config_sha256','x'*64),('new_config_sha256','x'*64),('events_sha256','x'*64),
    ('status_sha256','x'*64),('changed_parameters',[])])
def test_request_identity_and_evidence_bindings_fail_closed(revision,field,value):
    revision[0]['planned_reward_revision_request'][field]=value
    with pytest.raises(RuntimeError):check(revision)


def test_used_revision_id_rejected(revision):
    revision[0]['consumed_reward_revision_request_ids']=['revision-one']
    with pytest.raises(RuntimeError,match='already used'):check(revision)


def test_native_evidence_must_be_exact_current_source(revision):
    Path('src/dawn_rl/test_source.py').write_text('#changed')
    with pytest.raises(RuntimeError,match='source identity'):check(revision)
