"""Offline native-adapter contracts; no device or native stream is contacted."""
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from dawn_rl.evaluation import EvaluationError,canonical,digest,file_identity,make_identity,make_plan,publish_once,read_json
from dawn_rl.native_evaluation import check_conditions,check_native_setup,main,required_source_files


@pytest.fixture
def prepared(tmp_path):
    root=Path(__file__).resolve().parents[1]
    config=root/'configs/hcr-live-10hz-visual-v5-evidence.json'
    payload=json.loads(config.read_text())
    from PIL import Image
    image=tmp_path/'conditions.png';Image.new('RGB',(4,4),(40,80,120)).save(image)
    menu=tmp_path/'agent-device';menu.write_text('#!/bin/sh\nexit 99\n');menu.chmod(0o700)
    checkpoint=tmp_path/'checkpoint.pt';checkpoint.write_text('synthetic-checkpoint-not-loaded')
    identity=make_identity(configuration=config,calibration=root/payload['race_calibration'],source_files=required_source_files(),
                           course='test-course',vehicle='test-car',settings={'all_upgrades':5,'draw_dirt':'off'})
    plan=make_plan([{'id':'candidate','checkpoint':checkpoint}],identity,modes=('deterministic',),attempts_per_candidate=1)
    plan_path=tmp_path/'plan.json';publish_once(plan_path,plan)
    now=datetime.now(timezone.utc)
    receipt={'schema_version':1,'plan_sha256':plan['plan_sha256'],'evaluation_identity_sha256':digest(identity),
             'observed_at_utc':now.isoformat(),'observer':'synthetic fixture',
             'observed_conditions':{k:identity[k] for k in ('course','vehicle','settings')},
             'screenshots':[file_identity(image)]}
    receipt['receipt_sha256']=digest(receipt)
    receipt_path=tmp_path/'conditions.json';publish_once(receipt_path,receipt)
    return plan,plan_path,receipt,receipt_path,menu,now


def test_offline_native_check_uses_existing_identity_and_attestation(prepared,monkeypatch):
    from dawn_rl import emulator_stream
    monkeypatch.setattr(emulator_stream,'EmulatorStreamTransport',lambda *_:pytest.fail('must not contact device'))
    plan,pp,r,rp,menu,now=prepared
    _,_,report=check_native_setup(pp,rp,menu,now=now)
    assert report['device_contacted'] is False and report['native_ready'] is False
    assert report['conditions']['attestation_only'] is True
    assert report['conditions']['automatic_course_vehicle_detection'] is False


@pytest.mark.parametrize('bad',['stale','future','condition','screenshot','digest','plan','not_image','incomplete_image'])
def test_conditions_fail_closed(prepared,bad):
    plan,pp,receipt,path,menu,now=prepared
    if bad=='stale':receipt['observed_at_utc']=(now-timedelta(hours=1)).isoformat()
    elif bad=='future':receipt['observed_at_utc']=(now+timedelta(seconds=1)).isoformat()
    elif bad=='condition':receipt['observed_conditions']['vehicle']='wrong'
    elif bad=='screenshot':Path(receipt['screenshots'][0]['path']).write_bytes(b'changed')
    elif bad=='plan':receipt['plan_sha256']='a'*64
    elif bad=='not_image':
        p=Path(receipt['screenshots'][0]['path']);p.write_text('not image')
        receipt['screenshots'][0]=file_identity(p)
    elif bad=='incomplete_image':
        p=Path(receipt['screenshots'][0]['path']);p.write_bytes(b'\x89PNG\r\n\x1a\ntruncated')
        receipt['screenshots'][0]=file_identity(p)
    else:receipt['observer']='tampered'
    if bad!='digest':receipt['receipt_sha256']=digest({k:v for k,v in receipt.items() if k!='receipt_sha256'})
    path.write_bytes(canonical(receipt))
    with pytest.raises((ValueError,EvaluationError)):
        check_conditions(plan,path,now=now)


def test_check_requires_bound_executable_and_all_source_identities(prepared,tmp_path):
    plan,pp,receipt,path,menu,now=prepared
    with pytest.raises(ValueError,match='absolute executable'):
        check_native_setup(pp,path,tmp_path/'missing',now=now)
    plan['identity']['source_files']=plan['identity']['source_files'][:1]
    plan['plan_sha256']=digest({k:v for k,v in plan.items() if k!='plan_sha256'})
    pp.write_bytes(canonical(plan))
    with pytest.raises(EvaluationError,match='source identities'):
        check_native_setup(pp,path,menu,now=now)


def test_check_cli_never_reads_authorization_file(prepared,tmp_path,capsys):
    plan,pp,receipt,path,menu,now=prepared
    secret=tmp_path/'secret';secret.write_text('NEVER-PRINT-THIS')
    assert main(['check','--plan',str(pp),'--conditions',str(path),'--menu-command',str(menu),
                 '--authorization-file',str(secret)]) in (0,2)
    text=capsys.readouterr().out
    assert 'NEVER-PRINT-THIS' not in text
    assert json.loads(text)['device_contacted'] is False


def test_private_options_limits_are_local_and_output_never_contains_values(tmp_path):
    from dawn_rl.native_evaluation import _private_options
    p=tmp_path/'secret';p.write_bytes(b'x'*16385)
    with pytest.raises(ValueError,match='size'):_private_options(p)
    p.write_text('  token-value  ')
    assert _private_options(p)=={'authorization':'token-value'}
    p.write_text(' ')
    with pytest.raises(ValueError,match='empty'):_private_options(p)


def test_native_adapter_warmup_and_measurement_failure_recording_without_native_work(prepared,tmp_path,monkeypatch):
    torch=pytest.importorskip('torch')
    from dawn_rl import native_evaluation as native,live_training,live_cli
    plan,pp,receipt,path,menu,now=prepared
    _,payload,readiness=check_native_setup(pp,path,menu,now=now)
    readiness['configuration_complete']=True
    monkeypatch.setattr(native,'check_native_setup',lambda *_:(plan,payload,readiness))
    monkeypatch.setattr(native,'_private_options',lambda *_:{})
    from dawn_rl.ppo import PPOTrainer
    loaded=[]
    class Model:
        config=SimpleNamespace(observation_shapes={'screen':(12,72,160),'fuel':(3,16,96),'rpm':(3,48,64)})
        def eval(self):pass
        def get_action_and_value(self,images,*,deterministic):
            assert deterministic is True
            loaded.append('warmup')
    monkeypatch.setattr(PPOTrainer,'load_checkpoint',lambda *a,**kw:SimpleNamespace(model=Model()))
    rollout=SimpleNamespace(batch=SimpleNamespace(size=4),metrics={'action_selection_mode':'deterministic','termination_reason':'terminal',
        'observed_source_hz':10.,'scheduled_action_hz':10.,'source_age_at_schedule_p95_ms':10.,'action_interval_p95_ms':100.})
    monkeypatch.setattr(live_training,'collect_rollout',lambda *a,**kw:rollout)
    def fake_run(plan,out,factory,**kwargs):
        kwargs['trainer_loader']('ignored')
        assert loaded==['warmup']*10
        with pytest.raises(live_training.CollectionError) as failure:
            kwargs['collector'](None,None,None)
        assert failure.value.native_evaluation_validation['passed'] is False
        assert failure.value.collection_failure['halt_confirmed'] is True
        assert kwargs['execution_context']['native_setup']['device_contacted'] is False
        # Do not invoke factory: no transport, menu, or device operation.
        return {'schedule_complete':False}
    monkeypatch.setattr(native,'run_evaluation',fake_run)
    assert native.run_native_evaluation(pp,path,menu,tmp_path/'result')=={'schedule_complete':False}


@pytest.mark.parametrize('constructor_fails', [False, True])
def test_native_factory_owns_and_closes_only_its_transport(prepared,tmp_path,monkeypatch,constructor_fails):
    """Exercise the actual factory with offline doubles, including its failure path."""
    from dawn_rl import native_evaluation as native, emulator_stream, live_env
    from dawn_rl.ppo import PPOTrainer
    plan,pp,receipt,path,menu,now=prepared
    _,payload,readiness=check_native_setup(pp,path,menu,now=now)
    readiness['configuration_complete']=True
    payload.pop('visual_reward',None)
    monkeypatch.setattr(native,'check_native_setup',lambda *_:(plan,payload,readiness))
    order=[]
    class Model:
        config=SimpleNamespace(observation_shapes={'screen':(1,1,1)})
        def eval(self):pass
        def get_action_and_value(self,images,*,deterministic):
            assert deterministic
            order.append('warmup')
    monkeypatch.setattr(PPOTrainer,'load_checkpoint',lambda *a,**kw:SimpleNamespace(model=Model()))
    class Transport:
        def __init__(self,configuration):
            assert order==['warmup']*10
            order.append('transport_open')
        def close(self):order.append('transport_close')
    monkeypatch.setattr(emulator_stream,'EmulatorStreamTransport',Transport)
    class Environment:
        def __init__(self,transport,*args,**kwargs):
            self.transport=transport
            if constructor_fails:raise RuntimeError('synthetic environment constructor failure')
        def halt(self):order.append('halt')
        def close(self):self.transport.close()
    monkeypatch.setattr(live_env,'LiveRaceEnv',Environment)
    def run(plan,out,factory,**kwargs):
        kwargs['trainer_loader']('ignored')
        if constructor_fails:
            with pytest.raises(RuntimeError,match='constructor failure'):
                factory(plan['schedule'][0],plan['candidates'][0])
            assert order==['warmup']*10+['transport_open','transport_close']
        else:
            binding=factory(plan['schedule'][0],plan['candidates'][0])
            assert binding.identity==plan['identity'] and not binding.environment_seed_applied
            binding.environment.halt()
            binding.environment.close()
            assert order==['warmup']*10+['transport_open','halt','transport_close']
        return {'schedule_complete':False}
    monkeypatch.setattr(native,'run_evaluation',run)
    native.run_native_evaluation(pp,path,menu,tmp_path/'result')


def test_one_action_terminal_preserves_outcome_but_cannot_claim_measured_cadence():
    from dawn_rl.native_evaluation import native_measurement_validation
    from dawn_rl.realtime import TimingConfig
    timing=TimingConfig(capture_hz=60,history_hz=30,control_hz=10,max_action_age_seconds=.25)
    measures={'transitions':1,'observed_source_hz':60.,'source_age_at_schedule_p95_ms':12.}
    result=native_measurement_validation(measures,terminal=True,timing=timing)
    assert result['passed'] and not result['cadence_estimable']
    assert result['unavailable']==['scheduled_action_hz','action_interval_p95_ms']
    assert 'scheduled_action_hz' not in result['measurements']
    assert not native_measurement_validation(measures,terminal=False,timing=timing)['passed']
    assert not native_measurement_validation({**measures,'transitions':2},terminal=True,timing=timing)['passed']
    assert not native_measurement_validation({**measures,'observed_source_hz':0},terminal=True,timing=timing)['passed']
    assert not native_measurement_validation({**measures,'source_age_at_schedule_p95_ms':120},terminal=True,timing=timing)['passed']
    assert not native_measurement_validation({**measures,'scheduled_action_hz':0},terminal=True,timing=timing)['passed']
    invented={**measures,'scheduled_action_hz':10.,'action_interval_p95_ms':100.}
    result=native_measurement_validation(invented,terminal=True,timing=timing)
    assert not result['passed'] and not result['cadence_estimable']
