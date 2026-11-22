"""No-device admission checks for a fresh window after clean completed learning."""
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

SOURCE=Path(__file__).resolve().parents[1]/'scripts/hcr_monitor/launch_recovered_training.py'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value)+'\n')
    return path


def ref(path):
    return {'path':str(path),'sha256':sha(path)}


@pytest.fixture
def case(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    script=Path('scripts/hcr_monitor/launch_recovered_training.py')
    script.parent.mkdir(parents=True);script.write_text(SOURCE.read_text())
    spec=importlib.util.spec_from_file_location('completed_restart_fixture',script)
    launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
    monkeypatch.setattr(launcher.subprocess,'run',lambda *a,**kw:SimpleNamespace(stdout='',stderr='',returncode=1))
    def absent(*args):raise ProcessLookupError
    monkeypatch.setattr(launcher.os,'kill',absent)
    now=datetime.now(timezone.utc)
    stamp=lambda seconds:(now+timedelta(seconds=seconds)).isoformat()
    previous=Path('artifacts/completed');previous.mkdir(parents=True)
    checkpoint=previous/'checkpoint-latest.pt';checkpoint.write_bytes(b'durable-fixture'*200)
    counters={'policy_version':12,'optimizer_steps':20,'rollouts_processed':12,'transitions_processed':200}
    initial={'policy_version':10,'optimizer_steps':10,'rollouts_processed':10,'transitions_processed':0}
    durable={'path':str(checkpoint.resolve()),'sha256':sha(checkpoint),'learner_counters':counters,'saved_at_utc':stamp(-400)}
    zero={'discarded_rollouts':0,'failed_collection_attempts':0,'discarded_completed_steps':0,'collection_retries':0}
    state={'status':'completed','stop_reason':'time_limit','environment_closed':True,
           'updates_completed':2,'transitions_collected':200,'limits':{'max_collection_retries':0},
           'last_rollout':{'halt_confirmed':True},'initial_counters':initial,'learner_counters':counters,
           'durable_checkpoint':durable,'last_checkpoint':str(checkpoint.resolve()),**zero}
    final={'event':'run_finished',**{k:state[k] for k in ('status','stop_reason','environment_closed','updates_completed',
           'transitions_collected','durable_checkpoint')},**zero}
    events=[{'event':'update_completed','updated':True,'policy_version':p,'total_optimizer_steps':steps,'rollout_steps':100}
            for p,steps in [(11,15),(12,20)]]+[final]
    write(previous/'status.json',state)
    (previous/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    for path in (previous/'status.json',previous/'events.jsonl'):
        os.utime(path,(now.timestamp()-300,now.timestamp()-300))
    calibration=write('calibration.json',{})
    config_data={'transport':{'rpc_timeout_seconds':.02},'timing':{'max_frame_age_seconds':.08},'race_calibration':str(calibration)}
    write(previous/'configuration.json',config_data)
    config=write('config.json',{**config_data,'trajectory_evidence':{'enabled':True}})
    sources=[script]
    for name in ('live_training','live_env','live_cli','ppo','race_vision','emulator_stream','stream_frames',
                 'fuel_vision','visual_reward','policy','hud_policy','trajectory_evidence'):
        path=Path('src/dawn_rl')/(name+'.py');path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# fixture\n');sources.append(path)
    for name in ('launch_recovered_training','watch_training_deadline','record_monitor_verification','verify_current_run'):
        path=Path('artifacts/native-session-002')/(name+'.py');path.parent.mkdir(parents=True,exist_ok=True);path.write_text('# fixture\n');sources.append(path)
    guardian=script.with_name('watch_training_deadline.py');guardian.write_text('# fixture\n');sources.append(guardian)
    source_hashes={str(p):sha(p) for p in sources}
    identity={'pid':99999999,'started_at':'Sun Nov 22 18:10:52 2026','command':'python train.py','argv':['python','train.py']}
    manifest={'run_dir':str(previous),'pid':identity['pid'],'process_identity':identity,'process_command_marker':identity['command'],
              'state':'parked_for_restart','window_id':'old-window','monitor_stop_after_utc':stamp(-250),
              'config':str(config),'calibration_sha256':sha(calibration),
              'authorization_file':'unused-fixture-credential-path','menu_command':'fixture-menu',
              'restart_request':{'id':'fresh-request-001','consumed':False,'duration_seconds':7200,'requested_at_utc':stamp(-200)}}
    transport={'failure_code':None,'closed':True,'stop_requested':True,'bridge_alive':False,'guardian_alive':False}
    native={'kind':'native_pipeline_no_learning','passed':True,'started_at_utc':stamp(-100),'completed_at_utc':stamp(-50),
            'config_sha256':sha(config),'checkpoint_sha256':sha(checkpoint),'optimizer_updates':0,
            'initial_counters':[12,20,200],'final_counters':[12,20,200],
            'episodes':[{'passed':True,'metrics':{'halt_confirmed':True,'transitions':100}}],
            'source_sha256':{str(p):sha(p) for p in Path('src/dawn_rl').glob('*.py')},
            'environment_closed':True,'cleanup_transport_diagnostics':transport}
    native_path=write('native.json',native)
    image=Path('stopped.png');image.write_bytes(b'exact-native-image-fixture')
    stopped={'recognized':True,'state':'paused','captured_at_utc':stamp(-19.42),'calibration_sha256':sha(calibration),'image':ref(image),
             'samples':[{'sequence_id':i+1,'captured_at_utc':stamp(-20+i*.02),'observed_age_seconds':.01,
                         'state':'paused','terminal_reason':None} for i in range(30)]}
    stopped_path=write('stopped-state.json',stopped)
    verifier=Path('verifier.py');verifier.write_text('# fixture verifier\n')
    absence={'expected_process_identity':identity,'returncode':1,'stdout':'','stderr':'','observed_at_utc':stamp(-40)}
    cleanup={'schema_version':1,'kind':'normal_completion_cleanup','passed':True,'verifier_client_closed':True,
             'status':'completed','trainer_absent':True,'environment_closed':True,'from_run_dir':str(previous),
             **{k:manifest[k] for k in ('window_id','monitor_stop_after_utc','process_identity')},
             'observed_at_utc':stamp(-1),'checkpoint':{**ref(checkpoint),'learner_counters':counters},
             'evidence':[ref(p) for p in (previous/'status.json',previous/'events.jsonl',previous/'configuration.json',calibration)],
             'verifier':ref(verifier),'process_absence_observation':absence,'process_absence_immediately_before_connection':copy.deepcopy(absence),
             'worker_exit_inventory':{'scan_succeeded':True,'scope':'all_python_multiprocessing_spawn_workers_and_trainer_children',
                                      'trainer_pid':identity['pid'],'matching_processes':[],'observed_at_utc':stamp(-40)},
             'release':{'operation':'release_all','contacts':[0,1,2],'pressure':0,'rpc_timeout_seconds':.02,
                        'acknowledgements':[{'acknowledged':True,'started_at_utc':stamp(-30+i),
                                            'completed_at_utc':stamp(-29.999+i),'elapsed_seconds':.001} for i in range(3)]},
             'stopped_state':{**ref(stopped_path),'samples':30,'state':'paused','recognized':True}}
    cleanup_path=write('cleanup.json',cleanup)
    diagnosis=write('diagnosis.json',{'kind':'new_explicit_window'})
    repair=write('repair.json',{'kind':'bounded_optional_evidence'})
    checks=write('checks.json',{'config_sha256':sha(config),'source_sha256':source_hashes,'checks':[{'name':'focused-fixture','status':'passed'}]})
    approval={'kind':'user_requested_completed_window_restart','restart_request_id':manifest['restart_request']['id'],
              'from_run_dir':str(previous),'consumed':False,'status_sha256':sha(previous/'status.json'),
              'events_sha256':sha(previous/'events.jsonl'),'config_sha256':sha(config),'source_sha256':source_hashes,
              'diagnosis_file':str(diagnosis),'repair_report':str(repair),'check_report':str(checks),
              'cleanup_evidence_file':str(cleanup_path),'native_report_file':str(native_path),
              'evidence_sha256':{k:sha(p) for k,p in [('diagnosis_file',diagnosis),('repair_report',repair),('check_report',checks),
                                                     ('cleanup_evidence_file',cleanup_path),('native_report_file',native_path)]}}
    manifest['recovery_validation']=approval
    return SimpleNamespace(**locals())


def check(c,new_window=True):
    return c.launcher._preflight(c.manifest,Path('artifacts/new-run'),c.checkpoint,new_window=new_window)


def rebind(c,kind):
    value=getattr(c,kind);path=getattr(c,kind+'_path')
    write(path,value)
    c.approval['evidence_sha256'][{'native':'native_report_file','cleanup':'cleanup_evidence_file'}[kind]]=sha(path)


def test_clean_completed_new_window_check_is_read_only(case):
    before=copy.deepcopy(case.manifest)
    files={str(p):p.read_bytes() for p in case.previous.iterdir()}
    previous,state,digest=check(case)
    assert previous==case.previous and state==case.state and digest==sha(case.config)
    assert case.manifest==before
    assert all(Path(p).read_bytes()==data for p,data in files.items())
    assert not Path('artifacts/new-run').exists()


def test_completed_restart_launch_consumes_request_once_with_fixed_two_hour_cutoff(case,monkeypatch):
    package=ModuleType('dawn_rl');package.__path__=[]
    modules={name:ModuleType('dawn_rl.'+name) for name in ('live_training','live_cli','hud_policy','live_env')}
    modules['live_training'].collect_rollout=lambda *a,**kw:None
    captured=[]
    modules['live_cli'].main=lambda args:captured.extend(args) or 0
    modules['hud_policy'].HudImpalaActorCritic=type('Model',(),{})
    modules['live_env'].LiveRaceEnv=type('Environment',(),{})
    monkeypatch.setitem(sys.modules,'dawn_rl',package)
    for name,module in modules.items():
        setattr(package,name,module);monkeypatch.setitem(sys.modules,'dawn_rl.'+name,module)
    monkeypatch.setattr(case.launcher,'_install_collection_stage_hooks',lambda *a:lambda:None)
    launcher_identity={'pid':os.getpid(),'started_at':'fixture launch time','command':'python launcher.py',
                       'argv':['python','launcher.py']}
    monkeypatch.setattr(case.launcher,'_process_identity',lambda pid:launcher_identity if pid==os.getpid() else None)
    manifest_path=write('artifacts/native-session-002/active-monitor.json',case.manifest)
    monkeypatch.setattr(sys,'argv',['launcher','--new-window','--run-dir','artifacts/new-run','--resume',str(case.checkpoint)])
    before={str(p):p.read_bytes() for p in case.previous.iterdir()}
    assert case.launcher.main()==0
    actual=json.loads(manifest_path.read_text())
    assert actual['restart_request']['consumed'] is True
    assert actual['consumed_restart_request_ids']==[case.manifest['restart_request']['id']]
    assert actual['recovery_validation']['consumed'] is True
    assert actual['previous_window_id']==case.manifest['window_id']
    assert actual['previous_monitor_stop_after_utc']==case.manifest['monitor_stop_after_utc']
    assert actual['window_id']!=case.manifest['window_id']
    assert (datetime.fromisoformat(actual['monitor_stop_after_utc'])-datetime.fromisoformat(actual['window_started_at_utc'])).total_seconds()==7200
    assert actual['max_training_seconds']==7110 and actual['checkpoint_policy_version']==12
    assert captured[captured.index('--max-collection-retries')+1]=='0'
    assert captured[captured.index('--resume')+1]==str(case.checkpoint)
    assert all(Path(p).read_bytes()==content for p,content in before.items())


def test_completed_canary_continuation_still_retains_original_window(case):
    case.state['stop_reason']='update_limit';case.state['limits']['max_updates']=2
    write(case.previous/'status.json',case.state)
    case.approval.update(kind='completed_canary_continuation',status_sha256=sha(case.previous/'status.json'))
    case.manifest['monitor_stop_after_utc']=case.stamp(1000)
    before=copy.deepcopy(case.manifest)
    check(case,new_window=False)
    assert case.manifest==before


def test_clean_failed_recovery_path_still_retains_original_window(case):
    case.state['status']='failed';write(case.previous/'status.json',case.state)
    case.approval['kind']='mechanical_repair'
    case.manifest['monitor_stop_after_utc']=case.stamp(1000)
    before=copy.deepcopy(case.manifest)
    check(case,new_window=False)
    assert case.manifest==before


@pytest.mark.parametrize('field,value',[('consumed',True),('duration_seconds',3600),('requested_at_utc','2099-01-01T00:00:00+00:00')])
def test_invalid_or_consumed_request_rejected(case,field,value):
    case.manifest['restart_request'][field]=value
    with pytest.raises(RuntimeError):check(case)


def test_consumed_request_id_rejected(case):
    case.manifest['consumed_restart_request_ids']=[case.manifest['restart_request']['id']]
    with pytest.raises(RuntimeError,match='already used'):check(case)


def test_completed_restart_cannot_be_used_as_automatic_recovery(case):
    with pytest.raises(RuntimeError,match='canary'):check(case,new_window=False)


@pytest.mark.parametrize('field,value',[('status','failed'),('environment_closed',False),('updates_completed',0),
    ('failed_collection_attempts',1),('collection_retries',1),('discarded_completed_steps',1),('stop_reason','cancelled')])
def test_unclean_predecessor_rejected_without_relabelling(case,field,value):
    case.state[field]=value;write(case.previous/'status.json',case.state)
    with pytest.raises(RuntimeError):check(case)
    assert json.loads((case.previous/'status.json').read_text())[field]==value


@pytest.mark.parametrize('name',['status_sha256','events_sha256','restart_request_id','config_sha256'])
def test_admission_identity_mismatch_rejected(case,name):
    case.approval[name]='mismatched'
    with pytest.raises(RuntimeError):check(case)


def test_original_failure_file_forbids_clean_completed_path(case):
    write(case.previous/'launch-error.json',{'status':'failed'})
    with pytest.raises(RuntimeError,match='not clean'):check(case)


def test_changed_checkpoint_rejected(case):
    case.checkpoint.write_bytes(b'different-checkpoint'*200)
    with pytest.raises(RuntimeError,match='durable checkpoint'):check(case)


def test_actual_live_pid_rejected_even_if_ps_is_empty(case,monkeypatch):
    monkeypatch.setattr(case.launcher.os,'kill',lambda *args:None)
    with pytest.raises(RuntimeError,match='PID still exists'):check(case)


def test_changed_source_invalidates_native_evidence(case):
    Path('src/dawn_rl/trajectory_evidence.py').write_text('# changed\n')
    with pytest.raises(RuntimeError,match='source identity'):check(case)


@pytest.mark.parametrize('field,value',[('passed',False),('optimizer_updates',1),('checkpoint_sha256','bad'),
    ('config_sha256','bad'),('environment_closed',False),('final_counters',[13,21,201])])
def test_native_failure_or_learning_is_never_admitted(case,field,value):
    case.native[field]=value;rebind(case,'native')
    with pytest.raises(RuntimeError,match='native'):check(case)


@pytest.mark.parametrize('mutation',['stale','failed','client_open','worker_alive','wrong_process','missing_ack','slow_ack','old_ack'])
def test_independent_cleanup_must_be_fresh_and_complete(case,mutation):
    if mutation=='stale':case.cleanup['observed_at_utc']=case.stamp(-121)
    if mutation=='failed':case.cleanup['passed']=False
    if mutation=='client_open':case.cleanup['verifier_client_closed']=False
    if mutation=='worker_alive':case.cleanup['worker_exit_inventory']['matching_processes']=[{'pid':2}]
    if mutation=='wrong_process':case.cleanup['process_identity']={}
    if mutation=='missing_ack':case.cleanup['release']['acknowledgements'].pop()
    if mutation=='slow_ack':case.cleanup['release']['acknowledgements'][0]['elapsed_seconds']=.021
    if mutation=='old_ack':case.cleanup['release']['acknowledgements'][0]['started_at_utc']=case.stamp(-60)
    rebind(case,'cleanup')
    with pytest.raises(RuntimeError,match='normal-completion'):check(case)


@pytest.mark.parametrize('mutation',['too_few','stale','repeated_sequence','revive','gameplay','bad_image'])
def test_stopped_pixels_need_exact_fresh_ordered_provenance(case,mutation):
    if mutation=='too_few':case.stopped['samples'].pop()
    if mutation=='stale':case.stopped['samples'][0]['observed_age_seconds']=.081
    if mutation=='repeated_sequence':case.stopped['samples'][1]['sequence_id']=1
    if mutation=='revive':case.stopped['samples'][0]['terminal_reason']='revive_prompt'
    if mutation=='gameplay':case.stopped['samples'][0]['state']='gameplay'
    if mutation=='bad_image':case.stopped['image']['sha256']='bad'
    write(case.stopped_path,case.stopped);case.cleanup['stopped_state']['sha256']=sha(case.stopped_path)
    rebind(case,'cleanup')
    with pytest.raises(RuntimeError,match='normal-completion'):check(case)
