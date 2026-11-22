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


@pytest.fixture
def operating(revision):
    """The existing durable stop protocol may carry a non-reward reason."""
    manifest, previous, state, checkpoint, _ = revision
    def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    def write(path, value): Path(path).write_text(json.dumps(value)+'\n')
    now = datetime.now(timezone.utc)
    request = manifest.pop('planned_reward_revision_request')
    request.update(kind='user_authorized_operating_condition_change', changed_parameters=[],
                   boundary_request_id='boundary-vehicle-one')
    config = Path(manifest['config'])
    config.write_bytes((previous/'configuration.json').read_bytes())
    request['new_config_sha256'] = sha(config)
    state.update(stop_reason='planned_reward_revision', reward_boundary_request_id='boundary-vehicle-one')
    state['durable_checkpoint']['saved_at_utc'] = (now-timedelta(seconds=30)).isoformat()
    write(previous/'status.json', state)
    events = [json.loads(line) for line in (previous/'events.jsonl').read_text().splitlines()]
    events[-1]['durable_checkpoint'] = state['durable_checkpoint']
    (previous/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    request.update(status_sha256=sha(previous/'status.json'), events_sha256=sha(previous/'events.jsonl'))
    boundary = {'id':'boundary-vehicle-one', 'reason_evidence':request['evidence']['review']}
    write(previous/'request-reward-boundary.json', boundary)
    write(previous/'reward-boundary-consumed.json', {'accepted':True, 'request_id':'boundary-vehicle-one',
        'request_sha256':sha(previous/'request-reward-boundary.json'), 'durable_checkpoint':state['durable_checkpoint'],
        'window_id':manifest['window_id'], 'monitor_stop_after_utc':manifest['monitor_stop_after_utc']})
    native_path = Path(request['evidence']['native']['path'])
    native = json.loads(native_path.read_text())
    native.update(config_sha256=sha(config), started_at_utc=(now-timedelta(seconds=5)).isoformat())
    write(native_path, native)
    request['evidence']['native']['sha256'] = sha(native_path)
    Path('before.png').write_bytes(b'before-fixture')
    Path('after.png').write_bytes(b'after-fixture')
    vehicle = {'kind':'vehicle_upgrade', 'from_run_dir':str(previous),
        'vehicle_before':'Hill Climber', 'vehicle_after':'Hill Climber',
        'purchases_currency':'earned_coins', 'real_money_spent':False,
        'completed_at_utc':(now-timedelta(seconds=10)).isoformat(),
        'upgrades_before':{'engine':1}, 'upgrades_after':{'engine':2},
        'coins_before':10000, 'coins_after':5000,
        'before':{'path':'before.png','sha256':sha('before.png')},
        'after':{'path':'after.png','sha256':sha('after.png')}}
    write('vehicle.json', vehicle)
    request['evidence']['vehicle'] = {'path':'vehicle.json','sha256':sha('vehicle.json')}
    manifest['planned_operating_condition_request'] = request
    manifest['recovery_validation'] = {'kind':request['kind'], 'operating_condition_request_id':request['id']}
    return manifest, previous, state, checkpoint, sha(config)


def test_vehicle_change_admits_clean_same_config_boundary(operating):
    launcher._validate_planned_operating_condition_change(*operating,new_window=False)
    assert 'planned_reward_revision_request' not in operating[0]


@pytest.mark.parametrize('group,key,value', [('timing','control_hz',20),('reward','distance_scale',.2),
                                           ('visual_reward','topple_cost_per_second',.5)])
def test_vehicle_change_rejects_any_pipeline_configuration_revision(operating,group,key,value):
    manifest, previous, state, checkpoint, _ = operating
    path=Path(manifest['config']);value_config=json.loads(path.read_text());value_config[group][key]=value
    path.write_text(json.dumps(value_config))
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest['planned_operating_condition_request']['new_config_sha256']=digest
    with pytest.raises(RuntimeError,match='pipeline configuration'):
        launcher._validate_planned_operating_condition_change(manifest,previous,state,checkpoint,digest,new_window=False)


@pytest.mark.parametrize('field,value',[('vehicle_after','Monster Truck'),('purchases_currency','purchased_coins'),
    ('real_money_spent',True),('upgrades_after',{'engine':1}),('coins_after',10000),
    ('completed_at_utc','2000-01-01T00:00:00+00:00')])
def test_vehicle_evidence_rejects_unsupported_or_unordered_changes(operating,field,value):
    path=Path('vehicle.json');vehicle=json.loads(path.read_text());vehicle[field]=value
    path.write_text(json.dumps(vehicle))
    operating[0]['planned_operating_condition_request']['evidence']['vehicle']['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(RuntimeError):launcher._validate_planned_operating_condition_change(*operating,new_window=False)


@pytest.mark.parametrize('mutation',['screenshot','boundary','consumed','used_id','cancelled','new_window'])
def test_vehicle_admission_rejects_unbound_reused_or_unplanned_transition(operating,mutation):
    if mutation=='screenshot': Path('after.png').write_bytes(b'changed')
    elif mutation=='boundary': Path('run-old/request-reward-boundary.json').write_text('{}')
    elif mutation=='consumed': operating[0]['planned_operating_condition_request']['consumed']=True
    elif mutation=='used_id': operating[0]['consumed_operating_condition_request_ids']=['revision-one']
    elif mutation=='cancelled': operating[2]['stop_reason']='cancelled'
    with pytest.raises(RuntimeError):
        launcher._validate_planned_operating_condition_change(*operating,new_window=mutation=='new_window')


@pytest.fixture
def reporting_failure(operating):
    manifest,previous,state,checkpoint,digest=operating
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def write(p,v):Path(p).write_text(json.dumps(v)+'\n')
    state.update(status='failed',error={'type':'TypeError','phase':'checkpointed'})
    write(previous/'status.json',state)
    events=[json.loads(line) for line in (previous/'events.jsonl').read_text().splitlines()]
    events[-1]['status']='failed'
    (previous/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    write(previous/'launch-error.json',{'error_type':'TypeError','collection_failure':None})
    source=Path('src/dawn_rl/live_training.py');source.write_text('# repaired event dispatch fixture')
    native_path=Path(manifest['planned_operating_condition_request']['evidence']['native']['path'])
    native=json.loads(native_path.read_text());native['source_sha256'][str(source)]=sha(source);write(native_path,native)
    write('focused-repair.json',{'passed':True})
    report={'kind':'boundary_event_keyword_collision_repair','passed':True,'from_run_dir':str(previous),
        'source_sha256':{str(source):sha(source)},
        'evidence_sha256':{str(previous/n):sha(previous/n) for n in
            ('status.json','events.jsonl','launch-error.json','reward-boundary-consumed.json')},
        'focused_checks':{'path':'focused-repair.json','sha256':sha('focused-repair.json')}}
    write('reporting-repair.json',report)
    request=manifest['planned_operating_condition_request']
    request.update(status_sha256=sha(previous/'status.json'),events_sha256=sha(previous/'events.jsonl'))
    request['evidence']['native']['sha256']=sha(native_path)
    request['evidence']['boundary_reporting_repair']={'path':'reporting-repair.json','sha256':sha('reporting-repair.json')}
    return operating


def test_reporting_only_failure_is_admitted_without_relabelling_failed_record(reporting_failure):
    before=(Path('run-old/status.json').read_bytes(),Path('run-old/events.jsonl').read_bytes())
    launcher._validate_planned_operating_condition_change(*reporting_failure,new_window=False)
    assert reporting_failure[2]['status']=='failed'
    assert before==(Path('run-old/status.json').read_bytes(),Path('run-old/events.jsonl').read_bytes())


@pytest.mark.parametrize('mutation',['error_type','phase','partial','source','report','receipt','no_diagnosis'])
def test_reporting_failure_exception_rejects_unrelated_or_unbound_failure(reporting_failure,mutation):
    manifest,previous,state,checkpoint,digest=reporting_failure
    if mutation=='error_type':state['error']['type']='LiveTimingError'
    elif mutation=='phase':state['error']['phase']='collecting'
    elif mutation=='partial':state['discarded_completed_steps']=1
    elif mutation=='source':Path('src/dawn_rl/live_training.py').write_text('#changed')
    elif mutation=='report':Path('reporting-repair.json').write_text('{}')
    elif mutation=='receipt':(previous/'reward-boundary-consumed.json').write_text('{}')
    else:manifest['planned_operating_condition_request']['evidence'].pop('boundary_reporting_repair')
    with pytest.raises(RuntimeError):launcher._validate_planned_operating_condition_change(*reporting_failure,new_window=False)
