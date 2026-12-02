"""Synthetic contract fixtures; no test result is evidence of native driving."""
import copy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest

from dawn_rl.evaluation import (
    DEFAULT_CRITERIA, EnvironmentBinding, EvaluationError, analyze_evaluation,
    canonical, digest, file_identity, load_plan, make_identity, make_plan,
    publish_once, read_json, run_evaluation, summarize_rollout, validate_plan, wilson,
    _execution_record,
)


@pytest.fixture
def identities(tmp_path):
    for name in ("configuration", "calibration", "source", "first", "second"):
        (tmp_path/name).write_text(name)
    identity = make_identity(configuration=tmp_path/"configuration", calibration=tmp_path/"calibration",
                             source_files=[tmp_path/"source"], course="synthetic-test-course",
                             vehicle="synthetic-test-vehicle", settings={"synthetic_unit_test": True})
    candidates = [{"id":n, "checkpoint":tmp_path/n} for n in ("first", "second")]
    return identity, candidates


def plan_for(identities, **kwargs):
    identity, candidates = identities
    return make_plan(candidates, identity, modes=("stochastic",), **kwargs)


def synthetic_native_context(plan):
    return {'native_setup':{'plan_sha256':plan['plan_sha256'],'configuration_complete':True,
        'distance_min_confidence':.9,
        'menu_command':plan['identity']['source_files'][0],
        'configuration_check':{'timing_guards':{'capture_hz':60.,'control_hz':10.,'max_frame_age_seconds':.08}},
        'conditions':{'receipt':plan['identity']['calibration'],'observed_at_utc':'2026-01-01T00:00:00+00:00',
            'screenshot_count':1,'attestation_only':True,'automatic_course_vehicle_detection':False}}}


def write_records(directory, plan, outcome_fn=lambda attempt: ("terminal", 400.), *, execution_type='generic', native_validation=None):
    directory.mkdir()
    publish_once(directory/"plan.json", plan)
    execution=_execution_record(plan,synthetic_native_context(plan) if execution_type=='native' else None,execution_type)
    publish_once(directory/'execution.json',execution)
    binding={key:execution[key] for key in ('execution_type','execution_sha256')}
    recorded=0;stop_reason='schedule_complete'
    for attempt in plan["schedule"]:
        candidate = next(c for c in plan["candidates"] if c["id"] == attempt["candidate_id"])
        started=datetime(2026,1,1,tzinfo=timezone.utc)+timedelta(seconds=attempt['index']*10+1)
        base = {"schema_version":1,"plan_sha256":plan["plan_sha256"],**attempt,**binding,
                "checkpoint_sha256":candidate["checkpoint"]["sha256"],
                "evaluation_identity_sha256":digest(plan["identity"]),"started_at_utc":started.isoformat()}
        publish_once(directory/f"attempt-{attempt['index']:06d}.started.json", base)
        outcome, distance = outcome_fn(attempt)
        record = {**base,"outcome":outcome,"reason":"clock_renewal_margin" if outcome=="censored" else 'evaluation_contract' if outcome=='mechanical_failure' else outcome,
                  "trusted_max_distance_m":distance,"trusted_distance_samples":int(distance is not None),
                  "distance_evidence":[{"index":0,"distance_m":distance,"distance_confidence":1.,
                      "outcome_source_sequence_id":1,"outcome_stream_epoch":1,
                      "outcome_observation_captured_at":1.}] if distance is not None else [],
                  "accepted_steps":1,"halt_confirmed":True,"environment_closed":True,"learner_unchanged":True,
                  'environment_seed_applied':False,'episode_seconds':3.,'elapsed_seconds':attempt['index']*10+4.,
                  'finished_at_utc':(started+timedelta(seconds=3)).isoformat(),
                  'learner_counters':{'policy_version':0,'optimizer_steps':0,'rollouts_processed':0,'transitions_processed':0}}
        if native_validation is not None:
            record['native_validation']=copy.deepcopy(native_validation)
            record['accepted_steps']=int(native_validation['measurements']['transitions'])
        record["record_sha256"] = digest(record)
        publish_once(directory/f"attempt-{attempt['index']:06d}.json", record)
        recorded+=1
        if outcome in ('mechanical_failure','cancelled'):
            stop_reason=record['reason']
            break
    publish_once(directory/"completion.json", {
        "schema_version":1,"plan_sha256":plan["plan_sha256"],**binding,"attempts_recorded":recorded,
        "planned_attempts":len(plan["schedule"]),"schedule_complete":recorded==len(plan['schedule']),
        "stop_reason":stop_reason,'new_training':False,'optimizer_updates':0})


def test_plan_hashes_files_balances_rounds_and_rejects_tampering(identities):
    plan = plan_for(identities)
    validate_plan(plan, verify_files=True)
    assert len(plan["schedule"]) == 60
    for i in range(30):
        block = plan["schedule"][i*2:i*2+2]
        assert {a["candidate_id"] for a in block} == {"first", "second"}
        assert len({a["action_seed"] for a in block}) == 1
    altered = copy.deepcopy(plan)
    altered["criteria"]["minimum_median_gain_m"] = 0
    with pytest.raises(EvaluationError, match="digest"):
        validate_plan(altered)
    Path(plan["candidates"][0]["checkpoint"]["path"]).write_text("changed")
    with pytest.raises(EvaluationError, match="resource changed"):
        validate_plan(plan, verify_files=True)


def test_plan_cannot_rehash_a_cherry_picked_order(identities):
    plan = plan_for(identities)
    plan["schedule"].reverse()
    plan["plan_sha256"] = digest({k:v for k,v in plan.items() if k != "plan_sha256"})
    with pytest.raises(EvaluationError, match="schedule"):
        validate_plan(plan)


@pytest.mark.parametrize("field,value", [("attempts_per_candidate", True),("max_seconds",float("nan")),
                                         ("max_steps",0),("modes",("stochastic","stochastic"))])
def test_plan_rejects_invalid_limits(identities, field, value):
    kwargs={field:value}
    identity,candidates=identities
    with pytest.raises((ValueError,TypeError)):
        make_plan(candidates,identity,**kwargs)


def test_plan_rejects_duplicate_checkpoint_and_weak_sample_gate(identities):
    identity,candidates=identities
    with pytest.raises(ValueError,match="unique"):
        make_plan([candidates[0],{**candidates[0],"id":"other"}],identity)
    with pytest.raises(ValueError,match="minimum_planned_attempts"):
        plan_for(identities,criteria={"minimum_planned_attempts":2})


def test_training_intervention_does_not_change_common_evaluation_identity(identities):
    identity,candidates=identities
    candidates[1]["training_intervention"]={"reward_version":3,"learning_rate":.000125}
    plan=make_plan(candidates,identity)
    assert plan["candidates"][0]["training_intervention"] == {}
    assert plan["candidates"][1]["training_intervention"]["reward_version"] == 3
    assert plan["identity"] == identity


def test_duplicate_json_keys_and_nonfinite_are_rejected(tmp_path):
    p=tmp_path/"bad.json"
    p.write_text('{"a":1,"a":2}')
    with pytest.raises(ValueError,match="duplicate"):
        read_json(p)
    p.write_text('{"a":NaN}')
    with pytest.raises(ValueError,match="nonfinite"):
        read_json(p)


def test_atomic_evidence_never_overwrites_or_publishes_partial_file(tmp_path, monkeypatch):
    p=tmp_path/"result.json"
    publish_once(p,{"complete":True})
    with pytest.raises(FileExistsError):
        publish_once(p,{"complete":False})
    assert read_json(p)=={"complete":True}
    import dawn_rl.evaluation as module
    monkeypatch.setattr(module.os,"link",lambda *_: (_ for _ in ()).throw(OSError("injected publication failure")))
    with pytest.raises(OSError):
        publish_once(tmp_path/"missing.json",{"complete":True})
    assert not (tmp_path/"missing.json").exists()
    assert not list(tmp_path.glob('.evaluation-*'))


def test_missing_result_after_durable_start_is_inconclusive(identities,tmp_path):
    plan=plan_for(identities)
    out=tmp_path/"results";out.mkdir();publish_once(out/"plan.json",plan)
    execution=_execution_record(plan)
    publish_once(out/'execution.json',execution)
    attempt=plan['schedule'][0];candidate=next(c for c in plan['candidates'] if c['id']==attempt['candidate_id'])
    publish_once(out/"attempt-000000.started.json",{
        'schema_version':1,'started_at_utc':'2026-01-01T00:00:00+00:00',
        'execution_type':execution['execution_type'],'execution_sha256':execution['execution_sha256'],
        'plan_sha256':plan['plan_sha256'],**attempt,'checkpoint_sha256':candidate['checkpoint']['sha256'],
        'evaluation_identity_sha256':digest(plan['identity'])})
    report=analyze_evaluation(out)
    assert report["pending_attempts"]==[0]
    assert not report["schedule_complete"]
    assert report["modes"]["stochastic"]["decision"]["winner"] is None


def test_fully_completed_clear_gain_can_select_without_using_record_run(identities,tmp_path):
    plan=plan_for(identities,criteria={"bootstrap_resamples":1000})
    out=tmp_path/"results"
    def outcome(a):
        # A rare giant result does not overcome the consistently inferior median.
        return "terminal", (10000. if a['round']==0 else 300.) if a['candidate_id']=='first' else 500.
    write_records(out,plan,outcome)
    report=analyze_evaluation(out)
    decision=report['modes']['stochastic']['decision']
    assert decision['status']=='selected' and decision['winner']=='second'
    assert report['modes']['stochastic']['candidates']['first']['maximum_distance_m']==10000


def test_unknown_terminal_distances_cannot_be_dropped_to_promote_a_policy(identities,tmp_path):
    plan=plan_for(identities,criteria={'bootstrap_resamples':1000})
    out=tmp_path/'unknown-terminals'
    def outcome(attempt):
        if attempt['candidate_id']=='second' and attempt['round']<3:
            return 'terminal',None
        return 'terminal',500. if attempt['candidate_id']=='second' else 300.
    write_records(out,plan,outcome)
    mode=analyze_evaluation(out)['modes']['stochastic']
    candidate=mode['candidates']['second']
    assert candidate['terminal_episodes_without_distance']==3
    assert candidate['selection_gates']['terminal_fraction']
    assert not candidate['selection_gates']['no_unmeasured_terminal_episodes']
    assert mode['decision']['winner'] is None


def test_stochastic_and_deterministic_winners_are_separate(identities,tmp_path):
    identity,candidates=identities
    plan=make_plan(candidates,identity,criteria={"bootstrap_resamples":1000})
    out=tmp_path/"results"
    def outcome(a):
        better=(a['candidate_id']=='first') == (a['mode']=='stochastic')
        return 'terminal',600. if better else 300.
    write_records(out,plan,outcome)
    report=analyze_evaluation(out)
    assert report['modes']['stochastic']['decision']['winner']=='first'
    assert report['modes']['deterministic']['decision']['winner']=='second'


def test_censored_distances_never_enter_terminal_distribution(identities,tmp_path):
    plan=plan_for(identities,criteria={"bootstrap_resamples":1000})
    out=tmp_path/"results"
    write_records(out,plan,lambda a:('censored',9999.) if a['round']<6 else ('terminal',400.))
    group=analyze_evaluation(out)['modes']['stochastic']['candidates']['first']
    assert group['median_distance_m']==group['p10_distance_m']==400
    assert group['crossings']['550']['count']==0
    assert group['censored_crossings']['550']=={'count':6,'denominator':6}
    assert group['censoring_reasons']=={'clock_renewal_margin':6}


def test_incomplete_or_failed_trial_cannot_promote(identities,tmp_path):
    plan=plan_for(identities,attempts_per_candidate=2)
    out=tmp_path/"small"
    write_records(out,plan,lambda a:('terminal',700. if a['candidate_id']=='first' else 200.))
    assert analyze_evaluation(out)['modes']['stochastic']['decision']['winner'] is None
    plan=plan_for(identities)
    out=tmp_path/"failed"
    write_records(out,plan,lambda a:('mechanical_failure',None) if a['index']==1 else ('terminal',500.))
    assert analyze_evaluation(out)['modes']['stochastic']['decision']['winner'] is None


def test_unmeasured_terminal_distance_is_unknown_not_zero(identities,tmp_path):
    out=tmp_path/"results";plan=plan_for(identities)
    write_records(out,plan,lambda _:('terminal',None))
    group=analyze_evaluation(out)['modes']['stochastic']['candidates']['first']
    assert group['median_distance_m'] is None and group['crossings']['410']['rate'] is None
    assert group['terminal_episodes_without_distance']==30
    assert not group['eligible']


def test_wilson_zero_failures_does_not_claim_zero_failure_probability():
    lo,hi=wilson(0,30)
    assert abs(lo)<1e-12 and .10<hi<.12
    assert wilson(0,0) is None


@pytest.mark.parametrize('tamper',['record','distance','cleanup','duplicate','order'])
def test_journal_rejects_tampering_and_unplanned_attempts(identities,tmp_path,tamper):
    plan=plan_for(identities,attempts_per_candidate=2);out=tmp_path/'results';write_records(out,plan)
    p=out/'attempt-000000.json';record=read_json(p)
    if tamper=='duplicate':
        (out/'attempt-999999.json').write_text(p.read_text())
    elif tamper=='order':
        (out/'attempt-000000.started.json').unlink();p.unlink()
    else:
        if tamper=='record':record['reason']='tampered'
        elif tamper=='distance':record['trusted_max_distance_m']=500.
        else:record['environment_closed']=False
        if tamper!='record':record['record_sha256']=digest({k:v for k,v in record.items() if k!='record_sha256'})
        p.write_bytes(canonical(record))
    with pytest.raises(EvaluationError):analyze_evaluation(out)


def test_rollout_summary_uses_trusted_max_not_raw_ocr_or_reward():
    rows=[{'index':i,'policy_version':7,'action_accepted':True,'terminated':i==2,'truncated':False,
           'distance_m':d,'raw_distance_m':99999,'reward':9999,'distance_confidence':1.,
           'outcome_source_sequence_id':i,'outcome_stream_epoch':1,'outcome_observation_captured_at':float(i)}
          for i,d in enumerate([20.,45.,30.])]
    rollout=SimpleNamespace(transitions=rows,batch=SimpleNamespace(size=3),
                            metrics={'halt_confirmed':True,'episode_complete':True,'episode_seconds':3})
    result=summarize_rollout(rollout,7)
    assert result['trusted_max_distance_m']==45
    rows[0]['reward_deferred']=True
    with pytest.raises(EvaluationError):summarize_rollout(rollout,7)


def late_terminal_rollout(terminal_distance=None):
    pre = {'distance_m':520., 'raw_distance_m':99999., 'distance_confidence':.95,
           'reward_deferred':False, 'reward_deferred_seconds':0.,
           'outcome_source_sequence_id':10, 'outcome_stream_epoch':2,
           'outcome_observation_captured_at':1.}
    row = {'index':0,'policy_version':7,'action_accepted':True,'terminated':True,'truncated':False,
           'late_terminal':True,'distance_m':terminal_distance,'distance_confidence':.9,
           'reward_deferred':False,'outcome_source_sequence_id':11,'outcome_stream_epoch':2,
           'outcome_observation_captured_at':2.,'pre_terminal_distance_evidence':pre}
    return SimpleNamespace(transitions=[row],batch=SimpleNamespace(size=1),
                           metrics={'halt_confirmed':True,'episode_complete':True,'episode_seconds':3})


@pytest.mark.parametrize('terminal_distance,expected,samples', [(None,520.,1),(500.,520.,2),(550.,550.,2)])
def test_late_terminal_preserves_last_trusted_maximum(terminal_distance,expected,samples):
    result=summarize_rollout(late_terminal_rollout(terminal_distance),7)
    assert result['trusted_max_distance_m']==expected
    assert result['accepted_steps']==1 and result['trusted_distance_samples']==samples
    assert result['distance_evidence'][0]['measurement_phase']=='pre_terminal'
    assert result['distance_evidence'][0]['outcome_source_sequence_id']==10
    assert result['distance_evidence'][0]['distance_confidence']==.95
    if samples==2:
        assert result['distance_evidence'][1]['measurement_phase']=='outcome'
        assert result['distance_evidence'][1]['outcome_source_sequence_id']==11


@pytest.mark.parametrize('field,value', [('reward_deferred',True),('reward_deferred',None),
    ('distance_confidence',None),('distance_confidence',1.1),('outcome_stream_epoch',3),
    ('outcome_source_sequence_id',11),('outcome_observation_captured_at',2.)])
def test_late_terminal_rejects_untrusted_or_mixed_source_evidence(field,value):
    rollout=late_terminal_rollout()
    rollout.transitions[0]['pre_terminal_distance_evidence'][field]=value
    with pytest.raises((EvaluationError,ValueError)):
        summarize_rollout(rollout,7)


def test_legacy_preterminal_evidence_never_borrows_terminal_confidence():
    rollout=late_terminal_rollout()
    row=rollout.transitions[0]
    legacy=row.pop('pre_terminal_distance_evidence')
    legacy.pop('reward_deferred')
    row['pre_terminal_visual_reward_evidence']=legacy
    row['pre_terminal_reward_deferred']=False
    assert summarize_rollout(rollout,7)['trusted_max_distance_m']==520.
    legacy.pop('distance_confidence')
    result=summarize_rollout(rollout,7)
    assert result['trusted_max_distance_m'] is None and result['trusted_distance_samples']==0


def test_analysis_accepts_two_measurement_phases_but_rejects_duplicate_phases(identities,tmp_path):
    plan=plan_for(identities,attempts_per_candidate=2);out=tmp_path/'results';write_records(out,plan)
    path=out/'attempt-000000.json';record=read_json(path)
    record.update(summarize_rollout(late_terminal_rollout(500.),7))
    record['record_sha256']=digest({k:v for k,v in record.items() if k!='record_sha256'})
    path.write_bytes(canonical(record))
    assert analyze_evaluation(out)['schedule_complete']
    record['distance_evidence'][1]['measurement_phase']='pre_terminal'
    record['record_sha256']=digest({k:v for k,v in record.items() if k!='record_sha256'})
    path.write_bytes(canonical(record))
    with pytest.raises(EvaluationError,match='duplicated'):
        analyze_evaluation(out)


@pytest.fixture
def actual_plan(identities,tmp_path):
    torch=pytest.importorskip('torch')
    from dawn_rl.hud_policy import HudImpalaActorCritic,HudPolicyConfig
    from dawn_rl.ppo import PPOTrainer,PPOConfig
    identity,_=identities;candidates=[]
    torch.set_num_threads(1)
    for i in range(2):
        torch.manual_seed(100+i)
        model=HudImpalaActorCritic(HudPolicyConfig(image_height=8,image_width=16,depths=(2,2,2),embedding_dim=8,hidden_dim=4,
                                                  fuel_height=8,fuel_width=16,rpm_height=8,rpm_width=8,hud_embedding_dim=4))
        trainer=PPOTrainer(model,PPOConfig(epochs=1,minibatch_size=2))
        path=tmp_path/f'policy-{i}.pt';trainer.save_checkpoint(path)
        candidates.append({'id':f'policy_{i}','checkpoint':path})
    return make_plan(candidates,identity,modes=('deterministic',),attempts_per_candidate=2,max_steps=4)


class SyntheticEnvironment:
    def __init__(self,shapes,*,close_fails=False,halt_fails=False):
        self.shapes=shapes;self.steps=0;self.closed=False;self.halted=False
        self.close_fails=close_fails;self.halt_fails=halt_fails
    def observation(self):
        import numpy as np
        return {k:np.full(s,self.steps,dtype=np.uint8) for k,s in self.shapes.items()}
    def reset(self):
        self.steps=0
        return self.observation(),{'source':'synthetic unit test'}
    def step(self,action):
        self.steps+=1
        return self.observation(),9999.,self.steps==3,False,{
            'action_accepted':True,'executed_action':int(action),'distance_m':float(self.steps*10),'raw_distance_m':99999.,
            'distance_confidence':1.,'source_sequence_id':self.steps,'stream_epoch':1,
            'observation_captured_at':time.monotonic(),'max_frame_age_seconds':1.,'history_valid_frames':4}
    def halt(self):
        if self.halt_fails:raise RuntimeError('injected halt failure')
        self.halted=True
    def close(self):
        if self.close_fails:raise RuntimeError('injected close failure')
        self.closed=True


@pytest.mark.parametrize('terminal_distance', [None,5.,20.])
def test_actual_collector_late_terminal_preserves_distance_without_visual_shaping(actual_plan,terminal_distance):
    from dawn_rl.live_env import TerminalBeforeDispatch
    from dawn_rl.live_training import collect_rollout, CollectorConfig
    from dawn_rl.ppo import PPOTrainer
    trainer=PPOTrainer.load_checkpoint(actual_plan['candidates'][0]['checkpoint']['path'],restore_rng=False)
    class LateTerminalEnvironment(SyntheticEnvironment):
        def step(self,action):
            if self.steps:
                raise TerminalBeforeDispatch(-5.,{'game_state':'terminal','distance_m':terminal_distance,
                    'raw_distance_m':99999.,'distance_confidence':.9,'reward_deferred':False,
                    'reward_deferred_seconds':0.,'source_sequence_id':2,'stream_epoch':1,
                    'observation_captured_at':time.monotonic(),'history_valid_frames':0})
            return super().step(action)
    env=LateTerminalEnvironment(trainer.model.config.observation_shapes)
    result=collect_rollout(trainer,env,CollectorConfig(max_steps=4),deterministic=True)
    summary=summarize_rollout(result,trainer.policy_version)
    assert summary['trusted_max_distance_m']==max(10.,terminal_distance or 0.)
    assert summary['accepted_steps']==1
    pre=result.transitions[0]['pre_terminal_distance_evidence']
    assert pre['distance_m']==10. and pre['outcome_source_sequence_id']==1
    assert pre['distance_confidence']==1. and pre['reward_deferred'] is False
    assert 'pre_terminal_visual_reward_evidence' not in result.transitions[0]
    assert result.batch.size==1 and trainer.optimizer_steps==0 and env.halted


def runner_factory(plan, **kwargs):
    from dawn_rl.hud_policy import HudPolicyConfig
    shapes=HudPolicyConfig(image_height=8,image_width=16,depths=(2,2,2),embedding_dim=8,hidden_dim=4,
                           fuel_height=8,fuel_width=16,rpm_height=8,rpm_width=8,hud_embedding_dim=4).observation_shapes
    envs=[]
    def factory(attempt,candidate):
        env=SyntheticEnvironment(shapes,**kwargs);envs.append(env)
        return EnvironmentBinding(env,plan['identity'])
    return factory,envs


def test_actual_collector_loads_fresh_frozen_models_no_updates(actual_plan,tmp_path):
    before=[file_identity(c['checkpoint']['path']) for c in actual_plan['candidates']]
    factory,envs=runner_factory(actual_plan)
    out=tmp_path/'actual'
    report=run_evaluation(actual_plan,out,factory)
    assert report['schedule_complete'] and len(envs)==4
    assert all(e.halted and e.closed for e in envs)
    assert [file_identity(c['checkpoint']['path']) for c in actual_plan['candidates']]==before
    for p in out.glob('attempt-*.json'):
        if '.started.' not in p.name:
            record=read_json(p)
            assert record['learner_unchanged'] and record['learner_counters']['optimizer_steps']==0
            assert record['trusted_max_distance_m']==30
    with pytest.raises(FileExistsError):run_evaluation(actual_plan,out,factory)


@pytest.mark.parametrize('fault',['close','halt','checkpoint','parameters','update','identity'])
def test_actual_runner_stops_on_faults_without_retry(actual_plan,tmp_path,fault):
    from dawn_rl.live_training import collect_rollout
    import torch
    factory,envs=runner_factory(actual_plan,close_fails=fault=='close',halt_fails=fault=='halt')
    if fault=='identity':
        original=factory
        def factory(a,c):
            b=original(a,c)
            return EnvironmentBinding(b.environment,{**b.identity,'course':'wrong'})
    def collector(trainer,env,*args,**kwargs):
        if fault=='update':trainer.update(None)
        result=collect_rollout(trainer,env,*args,**kwargs)
        if fault=='checkpoint':Path(actual_plan['candidates'][0]['checkpoint']['path']).write_bytes(b'tampered')
        if fault=='parameters':
            with torch.no_grad():next(trainer.model.parameters()).add_(1)
        return result
    out=tmp_path/'fault'
    report=run_evaluation(actual_plan,out,factory,collector=collector)
    assert len(envs)==1 and report['attempts_recorded']==1 and not report['schedule_complete']
    record=read_json(out/'attempt-000000.json')
    assert record['outcome']=='mechanical_failure'
    assert report['modes']['deterministic']['decision']['winner'] is None


def test_cancel_before_first_attempt_opens_no_environment(actual_plan,tmp_path):
    event=threading.Event();event.set()
    report=run_evaluation(actual_plan,tmp_path/'cancel',lambda *_:pytest.fail('must not open'),stop_event=event)
    assert report['attempts_recorded']==0 and not report['schedule_complete']


def test_wall_deadline_stops_before_next_attempt(actual_plan,tmp_path):
    values=iter([0.,actual_plan['max_seconds']+1])
    report=run_evaluation(actual_plan,tmp_path/'deadline',lambda *_:pytest.fail('must not open'),clock=lambda:next(values))
    assert report['attempts_recorded']==0


def test_cli_plan_and_check_are_offline(identities,tmp_path,capsys):
    from dawn_rl.evaluation_cli import main
    identity,candidates=identities;settings=tmp_path/'settings.json';settings.write_bytes(canonical(identity['settings']))
    target=tmp_path/'plan.json'
    main(['plan','--candidate',f"first={candidates[0]['checkpoint']}",'--candidate',f"second={candidates[1]['checkpoint']}",
          '--config',identity['configuration']['path'],'--calibration',identity['calibration']['path'],
          '--source-file',identity['source_files'][0]['path'],'--course',identity['course'],'--vehicle',identity['vehicle'],
          '--settings',str(settings),'--output',str(target)])
    assert json.loads(capsys.readouterr().out)['device_contacted'] is False
    assert main(['check',str(target)])==0
    assert json.loads(capsys.readouterr().out)['native_readiness'] is False


def rewrite_record(path,record):
    record['record_sha256']=digest({key:value for key,value in record.items() if key!='record_sha256'})
    path.write_bytes(canonical(record))


@pytest.mark.parametrize('filename', ['attempt-000000.started.json','attempt-000000.json','completion.json','execution.json'])
@pytest.mark.parametrize('mutation', ['schema','extra_field','missing_field'])
def test_journal_requires_exact_versioned_schemas_even_when_rehashed(identities,tmp_path,filename,mutation):
    plan=plan_for(identities,attempts_per_candidate=2);out=tmp_path/'results';write_records(out,plan)
    path=out/filename;value=read_json(path)
    if mutation=='schema':value['schema_version']=999
    elif mutation=='extra_field':value['unregistered_contract_bypass']=True
    else:value.pop('schema_version')
    if filename=='attempt-000000.json':rewrite_record(path,value)
    elif filename=='execution.json':
        value['execution_sha256']=digest({k:v for k,v in value.items() if k!='execution_sha256'})
        path.write_bytes(canonical(value))
    else:path.write_bytes(canonical(value))
    with pytest.raises(EvaluationError):analyze_evaluation(out)


@pytest.mark.parametrize('mutation',['delete','context','type'])
def test_execution_receipt_cannot_be_removed_or_rebound(identities,tmp_path,mutation):
    plan=plan_for(identities,attempts_per_candidate=2);out=tmp_path/'results';write_records(out,plan)
    path=out/'execution.json'
    if mutation=='delete':path.unlink()
    else:
        value=read_json(path)
        if mutation=='context':value['context']['different_runtime']=True
        else:value['execution_type']='native'
        value['execution_sha256']=digest({k:v for k,v in value.items() if k!='execution_sha256'})
        path.write_bytes(canonical(value))
    with pytest.raises(EvaluationError):analyze_evaluation(out)


@pytest.mark.parametrize('field,value',[('outcome_source_sequence_id',0),('outcome_stream_epoch',100),
                                       ('outcome_observation_captured_at',0.)])
def test_all_distance_observations_require_one_epoch_and_increasing_source_order(identities,tmp_path,field,value):
    rows=[{'index':i,'policy_version':7,'action_accepted':True,'terminated':i==1,'truncated':False,
           'distance_m':400.+i,'distance_confidence':1.,'outcome_source_sequence_id':i+1,
           'outcome_stream_epoch':1,'outcome_observation_captured_at':float(i+1)} for i in range(2)]
    rollout=SimpleNamespace(transitions=rows,batch=SimpleNamespace(size=2),
        metrics={'halt_confirmed':True,'episode_complete':True,'episode_seconds':3})
    valid=summarize_rollout(rollout,7)
    rows[1][field]=value
    with pytest.raises(EvaluationError,match='epoch'):summarize_rollout(rollout,7)
    plan=plan_for(identities,attempts_per_candidate=2);out=tmp_path/'results';write_records(out,plan)
    path=out/'attempt-000000.json';record=read_json(path);record.update(valid)
    record['distance_evidence'][1][field]=value
    rewrite_record(path,record)
    with pytest.raises(EvaluationError,match='epoch'):analyze_evaluation(out)


def native_validation(*,cadence=True):
    return {'passed':True,'cadence_estimable':cadence,
        'unavailable':[] if cadence else ['scheduled_action_hz','action_interval_p95_ms'],
        'reason':'passed','measurements':{'observed_source_hz':60.,'scheduled_action_hz':10. if cadence else None,
            'source_age_at_schedule_p95_ms':40.,'action_interval_p95_ms':100. if cadence else None,'transitions':2. if cadence else 1.}}


@pytest.mark.parametrize('mutation',['missing','failed','zero_source','bad_action','old_input','bad_interval',
                                    'wrong_count','wrong_unavailable','multiaction_unestimable','censored_unestimable','low_distance_confidence','invented_single_action_cadence'])
def test_completed_native_records_must_pass_bound_measurement_contract(identities,tmp_path,mutation):
    plan=plan_for(identities,attempts_per_candidate=2);out=tmp_path/'results'
    write_records(out,plan,execution_type='native',native_validation=native_validation())
    path=out/'attempt-000000.json';record=read_json(path);v=record['native_validation']
    if mutation=='missing':record.pop('native_validation')
    elif mutation=='failed':v.update(passed=False,reason='native_measurements_failed')
    elif mutation=='zero_source':v['measurements']['observed_source_hz']=0.
    elif mutation=='bad_action':v['measurements']['scheduled_action_hz']=2.
    elif mutation=='old_input':v['measurements']['source_age_at_schedule_p95_ms']=85.
    elif mutation=='bad_interval':v['measurements']['action_interval_p95_ms']=120.
    elif mutation=='wrong_count':v['measurements']['transitions']=3.
    elif mutation=='wrong_unavailable':v['unavailable']=['observed_source_hz']
    elif mutation=='low_distance_confidence':record['distance_evidence'][0]['distance_confidence']=.01
    elif mutation=='invented_single_action_cadence':
        record['accepted_steps']=1;v['measurements']['transitions']=1.
    else:
        record['native_validation']=native_validation(cadence=False)
        if mutation=='multiaction_unestimable':
            record['accepted_steps']=2;record['native_validation']['measurements']['transitions']=2.
        else:record.update(outcome='censored',reason='episode_time_limit')
    rewrite_record(path,record)
    with pytest.raises((EvaluationError,ValueError)):analyze_evaluation(out)


def test_native_short_terminal_is_preserved_but_unvalidated_cadence_blocks_selection(identities,tmp_path):
    plan=plan_for(identities,criteria={'bootstrap_resamples':1000});out=tmp_path/'results'
    write_records(out,plan,lambda a:('terminal',600. if a['candidate_id']=='first' else 300.),
                  execution_type='native',native_validation=native_validation())
    assert analyze_evaluation(out)['modes']['stochastic']['decision']['winner']=='first'
    path=out/'attempt-000000.json';record=read_json(path)
    record['native_validation']=native_validation(cadence=False)
    record['accepted_steps']=1
    rewrite_record(path,record)
    result=analyze_evaluation(out)
    group=result['modes']['stochastic']['candidates'][record['candidate_id']]
    assert group['terminal_episodes_with_distance']==30
    assert group['native_cadence_unestimable_attempts']==1
    assert not group['selection_gates']['native_measurements_complete']
    assert result['modes']['stochastic']['decision']['winner'] is None
    record['native_validation']=native_validation()
    record['native_validation']['measurements']['transitions']=1.
    rewrite_record(path,record)
    with pytest.raises(EvaluationError,match='two accepted actions'):
        analyze_evaluation(out)


@pytest.mark.parametrize('case',['passing','missing_validation','low_distance_confidence'])
def test_native_contract_is_enforced_before_next_attempt_without_native_operations(actual_plan,tmp_path,case):
    from dawn_rl.live_training import collect_rollout
    factory,envs=runner_factory(actual_plan)
    def collect(trainer,env,*args,**kwargs):
        result=collect_rollout(trainer,env,*args,**kwargs)
        if case!='missing_validation':
            validation=native_validation();validation['measurements']['transitions']=result.batch.size
            result.metrics['native_evaluation_validation']=validation
        if case=='low_distance_confidence':result.transitions[0]['distance_confidence']=.01
        return result
    out=tmp_path/'native-contract'
    result=run_evaluation(actual_plan,out,factory,collector=collect,execution_type='native',
                          execution_context=synthetic_native_context(actual_plan))
    assert result['execution_type']=='native'
    assert all(env.closed and env.halted for env in envs)
    if case=='passing':assert result['schedule_complete'] and len(envs)==4
    else:
        assert not result['schedule_complete'] and len(envs)==1
        assert read_json(out/'attempt-000000.json')['outcome']=='mechanical_failure'


@pytest.mark.parametrize('mutation',['episode_reason','finish_before_start','changed_start','nonboolean_cleanup',
                                    'completion_claim','completion_updates'])
def test_journal_crossfield_inconsistencies_cannot_select(identities,tmp_path,mutation):
    plan=plan_for(identities,attempts_per_candidate=2);out=tmp_path/'results';write_records(out,plan)
    path=out/'attempt-000000.json';record=read_json(path)
    if mutation=='episode_reason':record['reason']='clock_renewal_margin'
    elif mutation=='finish_before_start':record['finished_at_utc']='2020-01-01T00:00:00+00:00'
    elif mutation=='changed_start':record['started_at_utc']='2025-01-01T00:00:00+00:00'
    elif mutation=='nonboolean_cleanup':record['halt_confirmed']=1
    else:
        path=out/'completion.json';record=read_json(path)
        if mutation=='completion_claim':record['schedule_complete']=False
        else:record['optimizer_updates']=1
        path.write_bytes(canonical(record))
    if not mutation.startswith('completion'):rewrite_record(path,record)
    with pytest.raises(EvaluationError):analyze_evaluation(out)
