"""Bounded launcher observation tests: no trainer, Torch, signals or device."""
from collections import deque
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('stage_diagnostic_launcher',ROOT/'scripts/hcr_monitor/launch_recovered_training.py')
M=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(M)


def clocks(monkeypatch):
    wall=iter([1.0,1.031,2.0,2.042,3.0,3.005,4.0,4.003])
    cpu=iter([1000000,3000000,4000000,9000000,10000000,11000000,12000000,13000000])
    monkeypatch.setattr(M.time,'monotonic',lambda:next(wall))
    monkeypatch.setattr(M.time,'thread_time_ns',lambda:next(cpu))
    monkeypatch.setattr(M.threading,'get_native_id',lambda:321)


def test_records_wall_and_calling_cpu_without_causal_inference(monkeypatch):
    clocks(monkeypatch);profile=M._BoundedStageProfile(capacity=2);profile.active=True;legacy=deque(maxlen=2)
    wrapped=profile.measured('model_forward',lambda value:value+1,legacy)
    assert wrapped(2)==3 and wrapped(4)==5 and wrapped(6)==7
    snapshot=profile.snapshot(SimpleNamespace(_halted=True,_closed=False))
    assert snapshot['total_entries']==3 and snapshot['retained_entries']==2 and snapshot['evicted_entries']==1
    assert snapshot['entries'][0]=={'stage':'model_forward','started_at':2.0,'ended_at':2.042,'thread_cpu_seconds':.005,'native_thread_id':321}
    assert list(legacy)==[(2.0,2.042),(3.0,3.005)]
    assert snapshot['retained_started_at']==2 and snapshot['retained_ended_at']==3.005
    assert not any('non_cpu' in key or 'cause' in key for key in snapshot['entries'][0])


def test_inactive_profile_does_not_measure_or_change_return(monkeypatch):
    profile=M._BoundedStageProfile();called=[]
    monkeypatch.setattr(M.time,'monotonic',lambda:(_ for _ in ()).throw(AssertionError('unexpected clock')))
    marker=object();wrapped=profile.measured('warmup',lambda:called.append(True) or marker)
    assert wrapped() is marker and called==[True] and profile.total==0


def test_exception_identity_preserved_and_failed_call_is_timed(monkeypatch):
    clocks(monkeypatch);profile=M._BoundedStageProfile();profile.active=True;error=ValueError('fixture error')
    def fail():raise error
    with pytest.raises(ValueError) as caught:profile.measured('visual_reward',fail)()
    assert caught.value is error and profile.total==1
    assert profile.rows[0][2]==1.031


def test_diagnostic_append_failure_does_not_replace_original_exception(monkeypatch):
    clocks(monkeypatch);profile=M._BoundedStageProfile();profile.active=True
    class BrokenRows:
        def append(self,*_):raise OSError('fixture append failure')
    profile.rows=BrokenRows();error=RuntimeError('original')
    def fail():raise error
    with pytest.raises(RuntimeError) as caught:profile.measured('copy',fail)()
    assert caught.value is error and profile.dropped==1 and profile.total==0


def test_snapshot_requires_confirmed_halt_or_close_and_empty_ring_is_truthful():
    profile=M._BoundedStageProfile()
    result=profile.snapshot(SimpleNamespace(_halted=False,_closed=False))
    assert result['available'] is False and 'entries' not in result
    result=profile.snapshot(SimpleNamespace(_halted=False,_closed=True))
    assert result['available'] is True and result['entries']==[] and result['retained_started_at'] is None


@pytest.mark.parametrize('capacity',[0,-1,32769,True,1.5])
def test_capacity_is_bounded(capacity):
    with pytest.raises(ValueError):M._BoundedStageProfile(capacity)


def fixture_owners():
    training=SimpleNamespace(_sample=lambda value:value+1,_forward=lambda value:value+2,_images=lambda value:value,
                             _audit_observation=lambda value:value,_audit_visual_reward=lambda value:value)
    class Model:
        def forward(self,value):return value+2
        def get_action_and_value(self,value):return self.forward(value)+3
    class Environment:
        @staticmethod
        def _copy_images(value):return {'copy':value}
        def _advance_reward(self,value):return value+4
        def step(self,value):return self._copy_images(self._advance_reward(value))
    return training,Model,Environment


def test_hooks_preserve_nested_methods_static_binding_and_restore():
    training,model,env=fixture_owners();profile=M._BoundedStageProfile();legacy=deque(maxlen=4);images=deque(maxlen=4)
    original_static=env.__dict__['_copy_images'];original_sample=training._sample
    original_forward=training._forward
    restore=M._install_collection_stage_hooks(profile,training,model,env,legacy,images)
    assert model().get_action_and_value(1)==6 and not profile.rows
    profile.active=True
    assert model().get_action_and_value(1)==6 and env().step(2)=={'copy':6}
    assert env._copy_images(3)=={'copy':3} and env()._copy_images(4)=={'copy':4}
    assert training._sample(1)==2 and training._images(9)==9
    assert training._forward(1)==3
    assert training._audit_observation(5)==5 and training._audit_visual_reward(7)==7
    stages={row[0] for row in profile.rows}
    assert stages=={'model_forward','action_distribution','environment_step','visual_reward','environment_image_copy',
                    'inference','prepared_forward','collector_images','collector_observation_audit','collector_visual_reward_audit'}
    assert len(legacy)==len(images)==1
    restore()
    assert env.__dict__['_copy_images'] is original_static and training._sample is original_sample
    assert training._forward is original_forward


def test_partial_hook_install_restores_every_modified_attribute():
    training,model,env=fixture_owners();profile=M._BoundedStageProfile()
    original=training._sample;del training._audit_visual_reward
    with pytest.raises(KeyError):M._install_collection_stage_hooks(profile,training,model,env,[],[])
    assert training._sample is original


def test_post_halt_export_preserves_legacy_profile_fields(tmp_path,monkeypatch):
    profile=M._BoundedStageProfile();profile.active=True;profile.measured('inference',lambda:1)()
    monkeypatch.setattr(M,'_export_capture_diagnostics',lambda *_args,**_kw:{'available':True})
    M._record_collection_profile(tmp_path,SimpleNamespace(_halted=True,_closed=False),{'passed':True},
        gc_events=[{'generation':2,'start':1,'end':2,'collected':0}],inference=[(1,2)],image_copy=[(3,4)],
        collections=[],diagnostic_errors=[],stages=profile)
    saved=json.loads((tmp_path/'runtime-profile.json').read_text())
    assert saved['inference']==[[1,2]] and saved['image_copy']==[[3,4]] and saved['gc'][0]['generation']==2
    assert 'draw/validation only' in saved['inference_scope']
    assert saved['stages']['available'] and len(saved['stages']['entries'])==1 and saved['collections']==[{'passed':True,'capture_diagnostics':{'available':True}}]


def test_profile_write_failure_is_diagnostic_and_never_raised(tmp_path,monkeypatch):
    monkeypatch.setattr(M,'_export_capture_diagnostics',lambda *_args,**_kw:{'available':True})
    monkeypatch.setattr(M,'_atomic_write_diagnostics',lambda *_:(_ for _ in ()).throw(OSError('fixture')))
    errors=[]
    M._record_collection_profile(tmp_path,SimpleNamespace(_halted=True,_closed=False),{'passed':False},
        gc_events=[],inference=[],image_copy=[],collections=[],diagnostic_errors=errors,stages=M._BoundedStageProfile())
    assert errors[0]['operation']=='runtime_profile_write'
