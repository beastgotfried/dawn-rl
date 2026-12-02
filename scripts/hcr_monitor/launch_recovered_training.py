"""Bounded timing observation around the unchanged live training CLI."""
from pathlib import Path
import copy
from collections import deque
import argparse,datetime,gc,json,os,subprocess,time,hashlib,math,tempfile,fcntl,shlex,threading,xml.etree.ElementTree as ET


def _require(condition, message):
 if not condition:
  raise RuntimeError('Post-failure cleanup evidence rejected: '+message)


def _timestamp(value):
 _require(isinstance(value,str),'timestamp is missing')
 try:
  parsed=datetime.datetime.fromisoformat(value)
 except ValueError:
  raise RuntimeError('Post-failure cleanup evidence rejected: invalid timestamp') from None
 _require(parsed.tzinfo is not None and parsed.utcoffset() is not None,'timestamp must include timezone')
 return parsed


def _sha256(path):
 return hashlib.sha256(path.read_bytes()).hexdigest()


def _process_identity(pid):
 result=subprocess.run(['ps','-p',str(pid),'-o','lstart=','-o','command='],capture_output=True,text=True,check=False)
 parts=result.stdout.strip().split(None,5)
 if result.returncode or len(parts)!=6:return None
 return {'pid':pid,'started_at': ' '.join(parts[:5]),'command':parts[5], 'argv':shlex.split(parts[5])}


def _validate_recovery_evidence(approval, previous, config_hash):
 """Bind concrete passed measurements to the exact source and config admitted."""
 _require(approval.get('from_run_dir')==str(previous),'recovery evidence is not for this predecessor')
 _require(approval.get('consumed') is not True,'recovery evidence was already consumed')
 _require(approval.get('config_sha256')==config_hash,'recovery configuration hash mismatch')
 hashes=approval.get('evidence_sha256')
 _require(isinstance(hashes,dict),'recovery evidence hashes are missing')
 check_key='check_report' if approval.get('check_report') else 'test_report'
 for key in ('diagnosis_file','repair_report',check_key):
  path=Path(approval.get(key,'missing'))
  _require(path.is_file() and path.stat().st_size>0,'recovery evidence is missing: '+key)
  _require(hashes.get(key)==_sha256(path),'recovery evidence hash mismatch: '+key)
 source=approval.get('source_sha256')
 required={'src/dawn_rl/'+name+'.py' for name in ('live_training','live_env','live_cli','ppo','race_vision',
           'emulator_stream','stream_frames','fuel_vision','visual_reward','policy','hud_policy')}
 required.update(str(path.resolve().relative_to(Path.cwd().resolve())) for path in
                 (Path(__file__),Path(__file__).with_name('watch_training_deadline.py')))
 required.update(str(path) for path in Path('src/dawn_rl').glob('*.py'))
 required.update('artifacts/native-session-002/'+name+'.py' for name in
                 ('launch_recovered_training','watch_training_deadline','record_monitor_verification','verify_current_run'))
 _require(isinstance(source,dict) and required<=source.keys(),'critical source identities are incomplete')
 for name,digest in source.items():
  path=Path(name)
  _require(path.is_file() and isinstance(digest,str) and digest==_sha256(path),'source identity mismatch: '+name)
 report_path=Path(approval[check_key])
 if report_path.suffix.lower()=='.json':
  report=json.loads(report_path.read_text())
  _require(report.get('source_sha256')==source and report.get('config_sha256')==config_hash,
           'focused check report is not bound to the admitted source/config')
  checks=report.get('checks')
  _require(isinstance(checks,list) and len(checks)>0,'focused check report contains no checks')
  _require(all(isinstance(row,dict) and isinstance(row.get('name'),str) and row['name'].strip()
               and row.get('status')=='passed' for row in checks),'focused checks have not all passed')
 else:
  test_root=ET.parse(report_path).getroot()
  suites=[test_root] if test_root.tag=='testsuite' else list(test_root.iter('testsuite'))
  _require(bool(suites) and sum(int(s.get('tests','0')) for s in suites)>0,'focused test report contains no tests')
  _require(all(not int(s.get('failures','0')) and not int(s.get('errors','0')) for s in suites),
           'focused tests have not passed')


def _runtime_settings(manifest):
 settings={}
 for key,default,lower,upper in (('rollout_steps',2048,1,16384),('validation_steps',256,100,2000),('torch_threads',4,1,64),
                                ('max_updates',1000,1,1000000),('max_transitions',200000,1,100000000)):
  value=manifest.get(key,default)
  _require(type(value) is int and lower<=value<=upper,'invalid '+key)
  settings[key]=value
 for key in ('override_discounts','override_learning_rate'):
  override=manifest.get(key,False)
  _require(type(override) is bool,key+' must be an explicit boolean')
  settings[key]=override
 runtime=manifest.get('cpu_runtime_environment',{})
 _require(isinstance(runtime,dict) and (not runtime or runtime=={'OMP_WAIT_POLICY':'PASSIVE','KMP_BLOCKTIME':'0'}),'unsupported CPU runtime environment')
 settings['cpu_runtime_environment']=runtime
 return settings


def _validate_restart_request(manifest, now):
 """Admit a new window only for a one-use, explicit user restart request."""
 request=manifest.get('restart_request')
 _require(isinstance(request,dict),'explicit restart request is missing; automatic recovery must retain the original cutoff')
 _require(manifest.get('state') in {'parked_for_analysis','parked_for_restart'},'new-window predecessor is not parked')
 request_id=request.get('id')
 _require(isinstance(request_id,str) and len(request_id)>=8 and request_id.strip()==request_id,
          'restart request ID is invalid')
 history=manifest.get('consumed_restart_request_ids',[])
 _require(isinstance(history,list) and all(isinstance(value,str) for value in history),'restart request history is invalid')
 _require(request_id not in history and request_id!=manifest.get('window_id'),'restart request ID was already used')
 _require(request.get('consumed') is False,'restart request is missing unconsumed status')
 _require(type(request.get('duration_seconds')) is int and request['duration_seconds'] in (7200,14400),
          'restart request must authorize exactly 7200 or 14400 seconds')
 requested=_timestamp(request.get('requested_at_utc'))
 _require(requested<=now,'restart request timestamp is in the future')
 return requested


def _training_budget(manifest, now):
 """Use only this window's remaining cutoff; recovery never opens a new one.

 Legacy manifests retain their original two-hour cap. New windows persist
 their authorized duration alongside the consumed request and fixed cutoff in
 one atomic manifest publication. A larger budget requires that exact binding,
 rather than an unconsumed request or a future cutoff alone.
 """
 duration=manifest.get('window_duration_seconds',7200)
 _require(type(duration) is int and duration in (7200,14400),'invalid recorded window duration')
 cutoff=_timestamp(manifest['monitor_stop_after_utc'])
 if 'window_duration_seconds' in manifest:
  request=manifest.get('restart_request')
  history=manifest.get('consumed_restart_request_ids')
  window_id=manifest.get('window_id')
  _require(isinstance(request,dict) and isinstance(history,list)
           and all(isinstance(value,str) for value in history)
           and isinstance(window_id,str) and bool(window_id)
           and isinstance(request.get('id'),str) and len(request['id'])>=8
           and request['id'].strip()==request['id'] and history.count(request['id'])==1
           and request.get('consumed') is True and request.get('new_window_id')==window_id
           and type(request.get('duration_seconds')) is int and request['duration_seconds']==duration,
           'recorded window lacks its consumed restart request binding')
  started=_timestamp(manifest.get('window_started_at_utc'))
  consumed=_timestamp(request.get('consumed_at_utc'))
  requested=_timestamp(request.get('requested_at_utc'))
  _require(requested<=started<=now and consumed==started
           and (cutoff-started).total_seconds()==duration,
           'recorded window start, cutoff, or consumed request timestamp changed')
 budget=min(duration,int((cutoff-now).total_seconds())-90)
 _require(budget>120,'original cutoff leaves insufficient training/cleanup time')
 return budget


def _atomic_write_manifest(path, manifest):
 """Publish request consumption and the new window in one filesystem replace."""
 descriptor,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
 try:
  with os.fdopen(descriptor,'w') as output:
   output.write(json.dumps(manifest,indent=2)+'\n')
   output.flush();os.fsync(output.fileno())
  os.replace(name,path)
 finally:
  if os.path.exists(name):os.unlink(name)


def _diagnostic_error_type(error):
 """Fixed diagnostic categories only; never serialize arbitrary error text."""
 for kind in (KeyboardInterrupt,SystemExit,MemoryError,TimeoutError,OSError,ValueError,TypeError,RuntimeError):
  if isinstance(error,kind):return kind.__name__
 return 'ExternalError'


def _atomic_write_diagnostics(path, payload):
 """Bounded post-halt evidence replaces the previous file atomically."""
 descriptor,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
 try:
  with os.fdopen(descriptor,'w') as output:
   json.dump(payload,output,separators=(',',':'),allow_nan=False)
   output.write('\n');output.flush();os.fsync(output.fileno())
  os.replace(name,path)
 finally:
  if os.path.exists(name):os.unlink(name)


def _export_capture_diagnostics(run, env, *, collection_index, passed):
 """Export current-epoch scalar traces only after confirmed halt or close.

 The collector has already attempted release. If that did not establish the
 stopped flag, write only an unavailable marker; never snapshot a large ring
 before control release. Diagnostic errors cannot admit a failed collection.
 """
 errors={}
 payload={'schema_version':1,'kind':'post_collection_capture_diagnostics',
          'collection_index':collection_index,'passed':passed,'available':False,
          'observed_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'observed_at_monotonic':time.monotonic()}
 status={'available':False,'diagnostic_error_types':errors}
 try:
  transport=getattr(env,'transport',None)
  native=getattr(transport,'transport',transport)
  native_enabled=getattr(getattr(native,'config',None),'diagnostic_trace',False) is True
  perception_enabled=getattr(getattr(env,'config',None),'diagnostic_trace',False) is True
  halted=getattr(env,'_halted',False) is True
  closed=getattr(env,'_closed',False) is True
  epoch=getattr(env,'_stream_epoch',None)
  payload.update(stream_epoch=epoch if type(epoch) is int else None,
                 halted=halted,closed=closed,
                 trace_configuration={'native':native_enabled,'perception':perception_enabled})
  if not native_enabled and not perception_enabled:
   payload['reason']='trace_disabled'
  elif not halted and not closed:
   payload['reason']='halt_or_close_unconfirmed'
  else:
   fields=[]
   if native_enabled:
    fields.append(('capture_trace',native,'capture_trace_snapshot'))
   if perception_enabled:
    fields.extend((('perception_trace',getattr(env,'capture',None),'diagnostic_trace_snapshot'),
                   ('selection_trace',env,'selection_trace_snapshot')))
   complete=True
   for field,owner,method in fields:
    try:
     operation=getattr(owner,method,None)
     value=operation() if callable(operation) else None
     if not isinstance(value,dict):value={'available':False,'reason':'trace_unavailable'}
     payload[field]=value
     complete=complete and value.get('available') is not False
    except BaseException as error:
     errors[field]=_diagnostic_error_type(error)
     payload[field]={'available':False,'reason':'trace_export_failed'}
     complete=False
   payload['available']=complete
  status.update(available=payload['available'],reason=payload.get('reason'),stream_epoch=payload.get('stream_epoch'))
 except BaseException as error:
  errors['capture_export']=_diagnostic_error_type(error)
  payload['reason']='trace_export_failed'
 payload['diagnostic_error_types']=dict(errors)
 targets=[('latest_file',run/'capture-diagnostics-latest.json')]
 if not passed:targets.append(('failure_file',run/'capture-diagnostics-failure.json'))
 for key,path in targets:
  try:
   if key=='failure_file' and path.exists():
    status[key]=path.name;status['existing_failure_preserved']=True
    continue
   _atomic_write_diagnostics(path,payload)
   status[key]=path.name
  except BaseException as error:
   errors[key]=_diagnostic_error_type(error)
   status['available']=False
   status['reason']='trace_write_failed'
 return status


class _BoundedStageProfile:
 """Scalar-only collection trace; no file I/O or process-resource snapshots.

 Nested stages overlap and must not be summed. Calling-thread CPU excludes
 native worker threads; elapsed minus CPU is not a causal diagnosis.
 """
 def __init__(self, capacity=8192):
  if type(capacity) is not int or not 1<=capacity<=32768:raise ValueError('invalid profile capacity')
  self.rows=deque(maxlen=capacity);self.total=0;self.dropped=0;self.active=False

 def measured(self, stage, original, legacy_rows=None):
  def call(*args,**kwargs):
   if not self.active:return original(*args,**kwargs)
   started=time.monotonic();cpu_started=time.thread_time_ns()
   try:return original(*args,**kwargs)
   finally:
    # Never replace the result or exception with a diagnostic append failure.
    try:
     ended=time.monotonic();cpu_seconds=(time.thread_time_ns()-cpu_started)/1e9
     if legacy_rows is not None:legacy_rows.append((started,ended))
     self.rows.append((stage,started,ended,cpu_seconds,threading.get_native_id()))
     self.total+=1
    except BaseException:
     self.dropped+=1
  return call

 def snapshot(self, env):
  halted=getattr(env,'_halted',False) is True;closed=getattr(env,'_closed',False) is True
  result={'schema_version':1,'scope':'bounded_recent_collection_stages_only',
          'available':halted or closed,'capacity':self.rows.maxlen,'total_entries':self.total,
          'retained_entries':len(self.rows),'evicted_entries':max(0,self.total-len(self.rows)),
          'diagnostic_append_failures':self.dropped,'halted':halted,'closed':closed,
          'clock':'host_monotonic_seconds','cpu_scope':'calling_thread_cpu_only; native worker CPU is excluded',
          'limitations':['Nested stage intervals overlap; do not sum them.',
                        'Elapsed minus calling-thread CPU cannot identify scheduler, GIL, source or transport causation.',
                        'Ring retains only recent entries; earlier collection/startup evidence may be evicted.',
                        'Collection only: PPO optimization and model warmup are not traced.']}
  if not result['available']:
   result['reason']='halt_or_close_unconfirmed';return result
  result['retained_started_at']=min((row[1] for row in self.rows),default=None)
  result['retained_ended_at']=max((row[2] for row in self.rows),default=None)
  result['entries']=[dict(zip(('stage','started_at','ended_at','thread_cpu_seconds','native_thread_id'),row)) for row in self.rows]
  return result


def _install_collection_stage_hooks(profile, training, model_class, env_class, inference, image_copy):
 """Patch only known call boundaries; return an exact restoration callback."""
 originals=[]
 def hook(owner,name,stage,legacy=None,static=False):
  original=owner.__dict__[name]
  function=original.__func__ if static else original
  replacement=profile.measured(stage,function,legacy)
  originals.append((owner,name,original))
  setattr(owner,name,staticmethod(replacement) if static else replacement)
 try:
  hook(training,'_sample','inference',inference)
  hook(training,'_forward','prepared_forward')
  from dawn_rl.visual_reward import VisualRewardShaper
  hook(VisualRewardShaper,'measure','visual_measurement')
  from dawn_rl.policy import ImpalaActorCritic
  hook(ImpalaActorCritic,'get_action_and_value_from_output','action_distribution_finish')
  hook(training,'_images','collector_images',image_copy)
  hook(training,'_audit_observation','collector_observation_audit')
  hook(training,'_audit_visual_reward','collector_visual_reward_audit')
  hook(model_class,'forward','model_forward')
  hook(model_class,'get_action_and_value','action_distribution')
  hook(env_class,'step','environment_step')
  hook(env_class,'_advance_reward','visual_reward')
  hook(env_class,'_copy_images','environment_image_copy',static=True)
 except BaseException:
  for owner,name,original in reversed(originals):setattr(owner,name,original)
  raise
 def restore():
  for owner,name,original in reversed(originals):setattr(owner,name,original)
 return restore


def _export_trajectory_evidence(env, directory, *, collection_passed):
 archive=env.save_trajectory_evidence(directory)
 manifest_file=directory/'manifest.json'
 # A successful collection is not proof of a checkpointed PPO update.
 # Match source IDs/epoch/index to completed events in downstream analysis.
 return {'directory':str(directory),'collection_passed':collection_passed,
     'training_status':'not_asserted_by_diagnostic_archive','manifest_file':str(manifest_file),
     'manifest_sha256':_sha256(manifest_file),'retained_frames':archive['retained_frames'],
     'retained_crop_bytes':archive['retained_crop_bytes'],'counts':archive['counts'],
     'export_complete':archive['export_complete'],'coverage_complete':False}


def _record_final_trajectory_evidence(run, env, collections):
 """Recover a failed collection's ring only after close confirms release."""
 if getattr(env,'_trajectory_evidence',None) is None or not getattr(env,'_closed',False):return
 last=collections[-1] if collections else {}
 if (last.get('trajectory_evidence') or {}).get('export_complete') is True:return
 try:
  report=_export_trajectory_evidence(env,run/'trajectory-evidence'/'final-cleanup',
      collection_passed=last.get('passed'))
 except BaseException as error:
  report={'available':False,'error_type':_diagnostic_error_type(error)}
 report['collection_index']=len(collections)-1 if collections else None
 _atomic_write_diagnostics(run/'trajectory-evidence-final.json',report)


def _record_collection_profile(run, env, record, *, gc_events, inference, image_copy, collections, diagnostic_errors, stages=None):
 """Never replace a collector result/error with a post-halt reporting failure."""
 if getattr(env,'_trajectory_evidence',None) is not None:
  try:
   directory=run/'trajectory-evidence'/f'collection-{len(collections):04d}'
   record['trajectory_evidence']=_export_trajectory_evidence(env,directory,collection_passed=record['passed'])
  except BaseException as error:
   record['trajectory_evidence']={'available':False,'error_type':_diagnostic_error_type(error)}
 try:
  record['capture_diagnostics']=_export_capture_diagnostics(
      run,env,collection_index=len(collections),passed=record['passed'])
 except BaseException as error:
  record['capture_diagnostics']={'available':False,'diagnostic_error_types':{'export':_diagnostic_error_type(error)}}
 try:
  collections.append(record)
  payload={'automatic_gc_enabled':gc.isenabled(),'gc':list(gc_events),
           'inference':list(inference),'image_copy':list(image_copy),'collections':collections,
           'inference_scope':'Legacy _sample call intervals: full forward+draw on synchronous paths; draw/validation only after prepared_forward on overlapped paths. Use split stage spans for compute; collector inference timestamps include joined measurement/reward wait.',
           'diagnostic_write_errors':list(diagnostic_errors)}
  if stages is not None:payload['stages']=stages.snapshot(env)
  _atomic_write_diagnostics(run/'runtime-profile.json',payload)
 except BaseException as error:
  # Retain a fixed category for the next successful profile write. A failing
  # filesystem cannot itself guarantee a durable report of its own failure.
  try:diagnostic_errors.append({'collection_index':len(collections)-1,'operation':'runtime_profile_write',
                                'error_type':_diagnostic_error_type(error)})
  except BaseException:pass


def _validate_post_failure_cleanup(manifest, previous_state, resume, old_command, *, new_window):
 """Require fresh, independently collected release/stopped-state evidence.

 This is only an admission check. It issues no input, creates no transport, and
 never rewrites the historical failure or converts worker exit into release
 confirmation. Ordinary environment_closed=true recovery is unchanged.
 """
 now=datetime.datetime.now(datetime.timezone.utc)
 requested=_validate_restart_request(manifest,now) if new_window else None
 _require(previous_state.get('status')=='failed' and (type(previous_state.get('environment_closed')) is bool
          if new_window else previous_state.get('environment_closed') is False),
          'predecessor must retain its failed, unconfirmed-cleanup status')
 _require(not old_command.strip(),'previous trainer PID is still present')
 _require(type(manifest.get('pid')) is int and manifest['pid']>0,'previous trainer PID is invalid')
 try:
  os.kill(manifest['pid'],0)  # Existence probe only; no signal is delivered.
 except ProcessLookupError:
  pass
 except PermissionError:
  raise RuntimeError('Post-failure cleanup evidence rejected: previous trainer PID still exists') from None
 else:
  raise RuntimeError('Post-failure cleanup evidence rejected: previous trainer PID still exists')
 approval=manifest.get('recovery_validation',{})
 evidence_path=Path(approval.get('cleanup_evidence_file','missing'))
 _require(evidence_path.is_file(),'cleanup certificate is missing')
 evidence=json.loads(evidence_path.read_text())
 _require(evidence.get('schema_version')==1 and evidence.get('kind')=='post_failure_cleanup','unsupported certificate')
 for key in ('pid','process_command_marker','window_id','monitor_stop_after_utc'):
  _require(evidence.get(key)==manifest.get(key),'mismatched '+key)
 _require(evidence.get('from_run_dir')==manifest['run_dir'],'mismatched failed run')
 _require(evidence.get('trainer_command_absent') is True,'trainer exit was not verified')
 previous=Path(manifest['run_dir'])
 status_path,error_path=previous/'status.json',previous/'launch-error.json'
 _require(error_path.is_file(),'original launch error is missing')
 _require(evidence.get('status_sha256')==_sha256(status_path),'original status changed')
 _require(evidence.get('launch_error_sha256')==_sha256(error_path),'original launch error changed')
 failure=json.loads(error_path.read_text())
 _require(failure.get('status')=='failed','original launch error is not a failure')
 cleanup=failure.get('cleanup_transport_diagnostics',{})
 _require(all(cleanup.get(k) is expected for k,expected in (
  ('closed',True),('stop_requested',True),('bridge_alive',False),('guardian_alive',False))),
  'original transport workers did not finish cleanup')
 _require(evidence.get('transport_cleanup')==cleanup,'retained transport cleanup differs')
 cutoff=_timestamp(manifest['monitor_stop_after_utc'])
 observed=_timestamp(evidence.get('observed_at_utc'))
 failure_at=datetime.datetime.fromtimestamp(max(status_path.stat().st_mtime,error_path.stat().st_mtime),datetime.timezone.utc)
 if new_window:
  _require(failure_at<=requested<=observed<=now,'restart request or certificate is outside the failed run/request')
 else:
  _require(failure_at<=observed<=now<cutoff,'certificate timestamp is outside the failed run/window')
 _require((now-observed).total_seconds()<=120,'cleanup certificate is stale')
 checkpoint=evidence.get('checkpoint',{})
 checkpoint_path=Path(previous_state['last_checkpoint'])
 _require(Path(checkpoint.get('path','missing')).resolve()==checkpoint_path.resolve(),'checkpoint path differs')
 durable=previous_state.get('durable_checkpoint') or {}
 saved_counters=durable.get('learner_counters') or previous_state['learner_counters']
 _require(checkpoint.get('policy_version')==saved_counters['policy_version'],'checkpoint policy differs')
 if durable.get('sha256') is not None:
  _require(durable['sha256']==_sha256(checkpoint_path),'durable checkpoint identity changed')
 _require(checkpoint.get('sha256')==_sha256(checkpoint_path)==_sha256(resume),'completed checkpoint changed')
 release=evidence.get('release',{})
 configuration=json.loads(Path(manifest['config']).read_text())
 timeout=configuration['transport'].get('rpc_timeout_seconds',0.02)
 _require(type(release.get('rpc_timeout_seconds')) in (int,float) and release['rpc_timeout_seconds']==timeout,
          'release RPC timeout differs from the configured bound')
 _require(release.get('operation')=='release_all' and release.get('contacts')==[0,1,2]
          and type(release.get('pressure')) is int and release['pressure']==0,'release did not target all contacts with zero pressure')
 acknowledgements=release.get('acknowledgements')
 _require(isinstance(acknowledgements,list) and len(acknowledgements)>=3,'three bounded release acknowledgements are required')
 previous_end=max(failure_at,requested) if requested is not None else failure_at
 for acknowledgement in acknowledgements:
  _require(isinstance(acknowledgement,dict) and acknowledgement.get('acknowledged') is True,'release RPC was not acknowledged')
  elapsed=acknowledgement.get('elapsed_seconds')
  _require(type(elapsed) in (int,float) and math.isfinite(elapsed) and 0<=elapsed<=timeout,'release RPC exceeded its bound')
  started=_timestamp(acknowledgement.get('started_at_utc'))
  ended=_timestamp(acknowledgement.get('completed_at_utc'))
  _require(previous_end<=started<=ended<=observed,'release timestamps are stale or out of order')
  previous_end=ended
 stopped=evidence.get('stopped_state',{})
 _require(stopped.get('recognized') is True and stopped.get('state') in {'terminal','paused','ready','menu'},
          'stopped state was not positively recognized')
 captured=_timestamp(stopped.get('captured_at_utc'))
 _require(previous_end<captured<=observed and (observed-captured).total_seconds()<=30,
          'stopped frame is not fresh after release')
 stopped_path=Path(stopped.get('evidence_file','missing'))
 _require(stopped_path.is_file() and stopped.get('evidence_sha256')==_sha256(stopped_path),'stopped-state reference changed or is missing')
 stopped_record=json.loads(stopped_path.read_text())
 _require(all(stopped_record.get(key)==stopped.get(key) for key in ('state','recognized','captured_at_utc')),
          'stopped-state reference disagrees with certificate')
 _require(stopped_record.get('recognized') is True and stopped_record.get('calibration_sha256')==manifest['calibration_sha256'],
          'stopped-state reference uses different calibration')
 image_path=Path(stopped_record.get('image_path','missing'))
 _require(image_path.is_file() and image_path.stat().st_size>0 and stopped_record.get('image_sha256')==_sha256(image_path),
          'stopped-state image changed or is missing')


def _startup_failure_predecessor(manifest, previous, resume, old_command, *, new_window):
 """Validate an untrained startup failure against its original durable learner.

 The returned mapping is internal checkpoint provenance, never a replacement
 status file. The failed startup completed zero updates and produced no learner
 checkpoint. Mechanical recovery still requires the ordinary diagnosis/source
 admission below and must retain this window's original deadline.
 """
 _require(not new_window,'startup failure recovery must retain its original window')
 _require(not old_command.strip(),'startup predecessor PID is still present')
 pid=manifest.get('pid')
 _require(type(pid) is int and pid>0,'startup predecessor PID is invalid')
 try:
  os.kill(pid,0)
 except ProcessLookupError:
  pass
 except PermissionError:
  raise RuntimeError('Startup failure predecessor PID still exists') from None
 else:
  raise RuntimeError('Startup failure predecessor PID still exists')
 for name in ('status.json','events.jsonl','checkpoint-initial.pt','checkpoint-latest.pt'):
  _require(not (previous/name).exists(),'startup failure has training evidence: '+name)
 evidence=manifest.get('recovery_validation',{}).get('startup_failure_checkpoint')
 _require(isinstance(evidence,dict) and evidence.get('schema_version')==1,
          'explicit startup failure checkpoint evidence is missing')
 for key in ('window_id','monitor_stop_after_utc','pid'):
  _require(evidence.get(key)==manifest.get(key),'startup checkpoint evidence differs in '+key)
 _require(evidence.get('from_run_dir')==str(previous),'startup checkpoint evidence is for another run')
 records={}
 for name,key in (('launch-error.json','launch_error_sha256'),('readiness.json','readiness_sha256'),
                  ('configuration.json','configuration_sha256')):
  path=previous/name
  _require(path.is_file() and evidence.get(key)==_sha256(path),'startup evidence changed or missing: '+name)
  records[name]=json.loads(path.read_text())
 failure,readiness,configuration=(records[name] for name in ('launch-error.json','readiness.json','configuration.json'))
 _require(failure.get('status')=='failed' and failure.get('training_started') is False,
          'startup failure does not prove training remained stopped')
 _require((failure.get('collection_failure') or {}).get('halt_confirmed') is True,
          'startup failure lacks confirmed gameplay halt')
 cleanup=failure.get('cleanup_transport_diagnostics') or {}
 _require(cleanup.get('failure_code') is None and all(cleanup.get(key) is expected for key,expected in (
          ('closed',True),('stop_requested',True),('bridge_alive',False),('guardian_alive',False))),
          'startup transport cleanup is not clean and complete')
 learner=readiness.get('learner_configuration') or {}
 _require(readiness.get('training_started') is False and learner.get('resumed') is True
          and learner.get('effective_ppo')==configuration.get('ppo'),
          'startup readiness does not prove resumed untrained learner configuration')
 launch_identity=manifest.get('launch_configuration_identity') or {}
 _require(launch_identity.get('sha256')==evidence['configuration_sha256'],
          'startup configuration differs from the originally launched identity')
 origin=Path(evidence.get('origin_run_dir','missing'))
 _require(origin.resolve()!=previous.resolve(),'startup checkpoint origin cannot be the failed startup')
 origin_path=origin/'status.json'
 _require(origin_path.is_file() and evidence.get('origin_status_sha256')==_sha256(origin_path),
          'original completed learner status changed or missing')
 original=json.loads(origin_path.read_text())
 _require(type(original.get('updates_completed')) is int and original['updates_completed']>0,
          'original learner has no completed update')
 durable=original.get('durable_checkpoint') or {}
 counters=durable.get('learner_counters') or original.get('learner_counters')
 _require(isinstance(counters,dict) and all(type(counters.get(key)) is int and counters[key]>=0 for key in
          ('policy_version','optimizer_steps','rollouts_processed','transitions_processed')),
          'original durable learner counters are incomplete')
 checkpoint=evidence.get('checkpoint') or {}
 original_checkpoint=Path(original.get('last_checkpoint','missing'))
 _require(original_checkpoint.is_file() and Path(checkpoint.get('path','missing')).resolve()==original_checkpoint.resolve(),
          'startup checkpoint does not identify the original last durable learner')
 digest=_sha256(original_checkpoint)
 _require(checkpoint.get('sha256')==digest==_sha256(resume),'startup resume checkpoint bytes differ')
 _require(Path(manifest.get('resume_checkpoint','missing')).is_file()
          and _sha256(Path(manifest['resume_checkpoint']))==digest,'startup manifest resume checkpoint changed')
 _require(checkpoint.get('learner_counters')==counters,'startup checkpoint counters differ from durable origin')
 if durable:
  _require(durable.get('sha256')==digest and Path(durable.get('path','missing')).resolve()==original_checkpoint.resolve(),
           'original durable checkpoint identity disagrees with status')
 return {'status':'failed','environment_closed':True,'updates_completed':0,'transitions_collected':0,
         'training_started':False,'startup_failure':True,'last_checkpoint':str(original_checkpoint),
         'learner_counters':dict(counters),
         'durable_checkpoint':{'path':str(original_checkpoint.resolve()),'sha256':digest,'learner_counters':dict(counters)},
         'checkpoint_provenance':{'origin_run_dir':str(origin),'origin_status_sha256':evidence['origin_status_sha256'],
                                  'scope':'unchanged learner resumed before failed startup validation'}}


def _checkpoint_artifact_path(value, label, *, directory=False):
 """Resolve proof inputs inside this repository's existing artifact tree."""
 _require(isinstance(value,(str,Path)) and str(value).strip(),label+' path is missing')
 path=Path(value)
 _require('..' not in path.parts,label+' path contains traversal')
 root=Path.cwd().resolve();artifacts=root/'artifacts';resolved=path.resolve()
 _require(artifacts.is_dir() and artifacts.resolve()==artifacts
          and resolved!=artifacts and artifacts in resolved.parents,
          label+' must resolve beneath repository artifacts')
 _require(resolved.is_dir() if directory else resolved.is_file(),label+' path is missing')
 return resolved


def _checkpoint_events(path):
 raw=path.read_bytes()
 _require(raw.endswith(b'\n'),'checkpoint provenance contains an unfinished event')
 rows=[json.loads(line) for line in raw.splitlines() if line.strip()]
 _require(rows and all(isinstance(row,dict) for row in rows),'checkpoint provenance contains invalid events')
 return rows


def _validate_completed_update_sequence(state, updates):
 """Reconcile completed PPO attempts without calling zero-step KL stops learning."""
 names=('policy_version','optimizer_steps','rollouts_processed','transitions_processed')
 initial=state.get('initial_counters') or {}
 counters=(state.get('durable_checkpoint') or {}).get('learner_counters') or {}
 count=state.get('updates_completed');total=state.get('transitions_collected')
 _require(type(count) is int and count>0 and len(updates)==count
          and type(total) is int and total>0
          and set(initial)==set(counters)==set(names)
          and all(type(initial[k]) is int and type(counters[k]) is int
                  and 0<=initial[k]<=counters[k] for k in names)
          and counters==state.get('learner_counters'),
          'completed update counters or event count disagree')
 policy,optimizer=initial['policy_version'],initial['optimizer_steps']
 transitions=changed=0
 for event in updates:
  n=event.get('rollout_steps');steps=event.get('total_optimizer_steps');updated=event.get('updated')
  _require(type(n) is int and n>0 and type(steps) is int and steps>=optimizer
           and type(updated) is bool,'completed update lacks valid rows, steps, or update flag')
  delta=steps-optimizer
  _require((updated and delta>0) or (not updated and delta==0),
           'completed update flag disagrees with optimizer progress')
  if 'optimizer_steps' in event:
   _require(type(event['optimizer_steps']) is int and event['optimizer_steps']==delta,
            'completed update optimizer step delta differs')
  if not updated:
   kl=event.get('early_stop_kl')
   _require(event.get('optimizer_steps')==0 and type(kl) in (int,float)
            and math.isfinite(kl) and kl>0,
            'unchanged completed attempt lacks a zero-step KL rejection')
  if event.get('behavior_policy_version') is not None:
   _require(type(event['behavior_policy_version']) is int and event['behavior_policy_version']==policy,
            'completed update behavior policy differs')
  policy+=int(updated);changed+=int(updated);optimizer=steps;transitions+=n
  _require(type(event.get('policy_version')) is int and event['policy_version']==policy,
           'completed update policy progression differs')
 _require(changed>0 and policy==counters['policy_version'] and optimizer==counters['optimizer_steps']
          and counters['rollouts_processed']==initial['rollouts_processed']+count
          and counters['transitions_processed']==initial['transitions_processed']+transitions
          and transitions==total,'completed update sequence differs from durable counters')
 return {'completed_attempts':count,'changed_policies':changed,'zero_step_kl_rejections':count-changed}


def _validate_completed_checkpoint_chain(manifest, previous, previous_state, resume, evidence):
 """Prove a bounded chain of untrained initial checkpoints from completed learning.

 Older edges are reconstructed hash/equality proofs, not invented launch
 telemetry. The final edge is additionally anchored to the current manifest.
 Failed status, partial rows and the completed origin are never rewritten.
 """
 counter_names=('policy_version','optimizer_steps','rollouts_processed','transitions_processed')
 _require(type(evidence.get('schema_version')) is int and evidence['schema_version']==2,
          'unsupported inherited-checkpoint chain schema')
 _require(evidence.get('from_run_dir')==str(previous),'checkpoint chain is for another failure')
 current=_checkpoint_artifact_path(previous,'current failed run',directory=True)
 origin=_checkpoint_artifact_path(evidence.get('origin_run_dir'),'completed origin',directory=True)
 _require(origin!=current,'checkpoint chain origin cannot be its failed successor')
 chain=evidence.get('inheritance_chain')
 _require(isinstance(chain,list) and 1<=len(chain)<=32,'checkpoint chain must contain1..32failed successors')
 bound={}
 def bind(path,digest,label):
  path=_checkpoint_artifact_path(path,label)
  _require(isinstance(digest,str) and len(digest)==64 and digest==_sha256(path),
           'checkpoint chain evidence changed: '+label)
  _require(path not in bound or bound[path]==digest,'conflicting checkpoint evidence hashes')
  bound[path]=digest
  return path
 def record(run,filename,digest):
  value=json.loads(bind(run/filename,digest,str(run/filename)).read_text())
  _require(isinstance(value,dict),'checkpoint record must be an object')
  return value
 def same_counters(value):
  return (isinstance(value,dict) and value.keys()==counters.keys()
          and all(type(value.get(k)) is int and value[k]==counters[k] for k in counter_names))
 original=record(origin,'status.json',evidence.get('origin_status_sha256'))
 origin_events=_checkpoint_events(bind(origin/'events.jsonl',evidence.get('origin_events_sha256'),'origin events'))
 _require(type(original.get('updates_completed')) is int and original['updates_completed']>0,
          'checkpoint chain origin has no completed update')
 origin_durable=original.get('durable_checkpoint') or {}
 counters=origin_durable.get('learner_counters')
 _require(isinstance(counters,dict) and set(counters)==set(counter_names)
          and all(type(counters[k]) is int and counters[k]>=0 for k in counter_names),
          'completed origin counters are incomplete')
 _require(same_counters(original.get('learner_counters')),'completed origin status counters differ')
 origin_checkpoint=bind(original.get('last_checkpoint'),evidence.get('origin_checkpoint_sha256'),'completed origin checkpoint')
 _require(_checkpoint_artifact_path(origin_durable.get('path'),'origin durable checkpoint')==origin_checkpoint
          and origin_durable.get('sha256')==bound[origin_checkpoint],
          'completed origin checkpoint identity disagrees with status')
 updates=[row for row in origin_events if row.get('event')=='update_completed']
 _validate_completed_update_sequence(original,updates)
 _require(origin_events[-1].get('event')=='run_finished'
          and origin_events[-1].get('status')==original.get('status')
          and origin_events[-1].get('updates_completed')==original['updates_completed']
          and origin_events[-1].get('durable_checkpoint')==origin_durable,
          'completed origin lacks a matching final event')
 predecessor,predecessor_checkpoint,predecessor_durable=origin,origin_checkpoint,origin_durable
 seen={origin};nodes=[]
 for index,node in enumerate(chain):
  _require(isinstance(node,dict),'checkpoint chain node must be an object')
  run=_checkpoint_artifact_path(node.get('run_dir'),'chain run',directory=True)
  _require(run not in seen,'checkpoint chain repeats a run or contains a cycle')
  seen.add(run)
  _require(_checkpoint_artifact_path(node.get('predecessor_run_dir'),'chain predecessor',directory=True)==predecessor,
           'checkpoint chain predecessor is out of order')
  loaded=bind(node.get('resumed_checkpoint'),node.get('resumed_checkpoint_sha256'),'resumed predecessor checkpoint')
  _require(bound[loaded]==bound[predecessor_checkpoint],'checkpoint chain edge differs from predecessor durable bytes')
  state=record(run,'status.json',node.get('status_sha256'))
  validation=record(run,'validation.json',node.get('validation_sha256'))
  readiness=record(run,'readiness.json',node.get('readiness_sha256'))
  configuration=record(run,'configuration.json',node.get('configuration_sha256'))
  events=_checkpoint_events(bind(run/'events.jsonl',node.get('events_sha256'),'failed successor events'))
  initial=bind(run/'checkpoint-initial.pt',node.get('initial_checkpoint_sha256'),'failed successor initial checkpoint')
  _require(not (run/'checkpoint-latest.pt').exists(),'untrained successor unexpectedly has a later checkpoint')
  _require(state.get('status')=='failed' and state.get('training_started') is False
           and type(state.get('updates_completed')) is int and state['updates_completed']==0
           and type(state.get('transitions_collected')) is int and state['transitions_collected']==0
           and type(state.get('collection_retries')) is int and state['collection_retries']==0
           and type(state.get('limits',{}).get('max_collection_retries')) is int
           and state['limits']['max_collection_retries']==0,
           'checkpoint chain successor is not an untrained zero-retry failure')
  durable=state.get('durable_checkpoint') or {}
  _require(all(same_counters(value) for value in
               (state.get('initial_counters'),state.get('learner_counters'),durable.get('learner_counters'))),
           'checkpoint chain successor counters differ from completed origin')
  _require(_checkpoint_artifact_path(state.get('last_checkpoint'),'successor last checkpoint')==initial
           and _checkpoint_artifact_path(durable.get('path'),'successor durable checkpoint')==initial
           and durable.get('sha256')==bound[initial],
           'checkpoint chain successor last durable is not its initial checkpoint')
  _require(validation.get('passed') is True and type(validation.get('optimizer_updates')) is int
           and validation['optimizer_updates']==0,'successor lacks passed no-learning startup validation')
  _require(readiness.get('training_started') is False and readiness.get('configuration_complete') is True,
           'successor readiness does not prove untrained configured startup')
  _require(sum(row.get('event')=='run_started' and same_counters(row.get('initial_counters')) for row in events)==1
           and not any(row.get('event') in {'transition','rollout_collected','update_completed'} for row in events),
           'zero-update successor contains completed collection or learning events')
  final=events[-1]
  _require(final.get('event')=='run_finished' and final.get('status')=='failed'
           and type(final.get('updates_completed')) is int and final['updates_completed']==0
           and type(final.get('transitions_collected')) is int and final['transitions_collected']==0
           and final.get('durable_checkpoint')==durable,
           'zero-update successor lacks a matching final durable event')
  _require(_timestamp(predecessor_durable.get('saved_at_utc'))<=_timestamp(state.get('started_at_utc'))
           <=_timestamp(durable.get('saved_at_utc')),'checkpoint chain is not chronological')
  if index==len(chain)-1:
   _require(run==current and state==previous_state,'checkpoint chain does not end at the current failed run')
   _require(_checkpoint_artifact_path(manifest.get('last_predecessor_run'),'manifest predecessor',directory=True)==predecessor,
            'last checkpoint chain edge differs from manifest predecessor')
   _require(_checkpoint_artifact_path(manifest.get('resume_checkpoint'),'manifest resume checkpoint')==loaded,
            'last checkpoint chain edge differs from recorded resume path')
   target=bind(resume,bound[initial],'requested recovery checkpoint')
   _require(bound[target]==durable['sha256'],'recovery checkpoint differs from failed durable initial')
  nodes.append((run,initial,readiness,configuration))
  predecessor,predecessor_checkpoint,predecessor_durable=run,initial,durable
 # Import/read tensors only when this explicit proof is invoked at preflight.
 # No model, optimizer, transport, or RNG restoration is constructed.
 import torch
 def load(path):
  value=torch.load(path,map_location='cpu',weights_only=True)
  _require(isinstance(value,dict) and value.get('format_version')==1
           and value.get('checkpoint_type')=='hud_ppo_learner','unsupported chain checkpoint payload')
  _require(all(type(value.get(k)) is int and value[k]==counters[k] for k in counter_names),
           'actual chain checkpoint counters differ from completed learning')
  for key in ('shuffle_rng_state','torch_cpu_rng_state'):
   state=value.get(key)
   _require(isinstance(state,torch.Tensor) and state.dtype==torch.uint8 and state.ndim==1,
            'invalid chain checkpoint RNG state')
  mps=value.get('torch_mps_rng_state')
  _require(mps is None or (isinstance(mps,torch.Tensor) and mps.dtype==torch.uint8 and mps.ndim==1),
           'invalid chain checkpoint MPS RNG state')
  return value
 def same(left,right):
  if isinstance(left,torch.Tensor):
   return (isinstance(right,torch.Tensor) and left.dtype==right.dtype and left.shape==right.shape
           and torch.equal(left,right) and (not left.is_floating_point() or bool(torch.isfinite(left).all())))
  if type(left) is not type(right):return False
  if isinstance(left,dict):return left.keys()==right.keys() and all(same(left[k],right[k]) for k in left)
  if isinstance(left,(list,tuple)):return len(left)==len(right) and all(same(a,b) for a,b in zip(left,right))
  if isinstance(left,float) and not math.isfinite(left):return False
  return left==right
 def same_optimizer(left,right,allow_learning_rate=False):
  """Compare Adam state exactly, allowing only an explicitly migrated group lr."""
  if not allow_learning_rate:
   return same(left,right)
  if not isinstance(left,dict) or not isinstance(right,dict) or left.keys()!=right.keys():
   return False
  lcopy,lright=copy.deepcopy(left),copy.deepcopy(right)
  for payload in (lcopy,lright):
   groups=payload.get('param_groups')
   if not isinstance(groups,list):return False
   for group in groups:
    if not isinstance(group,dict) or 'lr' not in group:return False
    group['lr']='__explicit_learning_rate_migration__'
  return same(lcopy,lright)
 completed=load(origin_checkpoint);prior=completed;migrations=[]
 invariant_fields=('model_type','model_config','action_names','source_device','model_state','optimizer_state','shuffle_rng_state')
 for run,initial,readiness,configuration in nodes:
  inherited=load(initial)
  _require(completed.keys()==inherited.keys()
           and all(k in completed for k in invariant_fields),
           'actual inherited model, optimizer, or shuffle state is incomplete')
  old_ppo,new_ppo=prior.get('ppo_config'),inherited.get('ppo_config')
  learner=readiness.get('learner_configuration') or {}
  _require(isinstance(old_ppo,dict) and isinstance(new_ppo,dict) and old_ppo.keys()==new_ppo.keys(),
           'checkpoint PPO configuration fields differ')
  changes={k:{'previous':old_ppo[k],'effective':new_ppo[k]} for k in old_ppo if not same(old_ppo[k],new_ppo[k])}
  _require(set(changes)<={'gamma','gae_lambda','learning_rate'},
           'checkpoint chain changed PPO configuration outside approved migration fields')
  _require(all(type(new_ppo.get(k)) in (int,float) and math.isfinite(new_ppo[k]) and 0<=new_ppo[k]<=1
               for k in ('gamma','gae_lambda')),'checkpoint discount is invalid')
  lr_changed='learning_rate' in changes
  _require(learner.get('resumed') is True
           and same(learner.get('checkpoint_ppo'),old_ppo)
           and same(learner.get('effective_ppo'),new_ppo)
           and same(configuration.get('ppo'),new_ppo)
           and same(learner.get('discount_overrides'),{k:v for k,v in changes.items() if k in {'gamma','gae_lambda'}})
           and same(learner.get('learning_rate_override'),changes.get('learning_rate') if lr_changed else None),
           'checkpoint PPO configuration differs from saved configuration or explicit readiness migration')
  _require(type(learner.get('discount_override_requested')) is bool
           and (not ({'gamma','gae_lambda'} & set(changes)) or learner['discount_override_requested'] is True)
           and type(learner.get('learning_rate_override_requested')) is bool
           and (not lr_changed or learner['learning_rate_override_requested'] is True),
           'changed checkpoint discounts lack recorded explicit override')
  _require(same_optimizer(completed['optimizer_state'],inherited['optimizer_state'],allow_learning_rate=lr_changed),
           'actual Adam moments or optimizer state differ from completed origin')
  # A learning-rate migration is only admitted with an unchanged CPU/MPS RNG;
  # discount-only legacy validation retains its documented action-RNG allowance.
  if lr_changed:
   _require(same(completed.get('torch_cpu_rng_state'),inherited.get('torch_cpu_rng_state'))
            and same(completed.get('torch_mps_rng_state'),inherited.get('torch_mps_rng_state')),
            'learning-rate migration changed learner RNG state')
  if changes:migrations.append({'run_dir':str(run.relative_to(Path.cwd().resolve())),
                                'discount_overrides':{k:v for k,v in changes.items() if k in {'gamma','gae_lambda'}},
                                'learning_rate_override':changes.get('learning_rate')})
  prior=inherited
 for path,digest in bound.items():
  _require(_sha256(path)==digest,'checkpoint chain evidence changed during verification: '+str(path))
 return {'schema_version':2,'origin_run_dir':str(origin.relative_to(Path.cwd().resolve())),
         'learner_counters':dict(counters),'origin_checkpoint_sha256':bound[origin_checkpoint],
         'initial_checkpoint_sha256':bound[nodes[-1][1]],'inherited_zero_update_runs':len(nodes),
         'model_optimizer_and_shuffle_state_equal':True,'discount_migrations':migrations,
         'failed_run_completed_updates':0,
         'provenance_scope':'Older edges reconstructed from hash-bound checkpoints and records; final edge additionally matches manifest predecessor and resume path.',
         'rng_scope':'Action RNG may advance during no-learning validation; each saved initial action RNG is retained. Shuffle RNG is unchanged.'}


def _validate_completed_initial_checkpoint(manifest, previous, previous_state, resume):
 """Admit unchanged completed learning inherited before a failed first rollout.

 A post-validation zero-update run is not a startup failure. Its initial
 checkpoint may reserialize the completed predecessor and advance action RNG
 during validation, but must retain exactly the completed model/optimizer.
 This check returns provenance only; no historical counters/status are changed.
 """
 evidence=manifest.get('recovery_validation',{}).get('completed_checkpoint_origin')
 if isinstance(evidence,dict) and evidence.get('schema_version')==2:
  return _validate_completed_checkpoint_chain(manifest,previous,previous_state,resume,evidence)
 _require(isinstance(evidence,dict) and evidence.get('schema_version')==1,
          'zero-update failure needs explicit completed-checkpoint provenance')
 _require(previous_state.get('status')=='failed'
          and type(previous_state.get('updates_completed')) is int and previous_state['updates_completed']==0
          and type(previous_state.get('transitions_collected')) is int and previous_state['transitions_collected']==0,
          'inherited checkpoint admission requires a zero-update failed run')
 _require(previous_state.get('collection_retries')==0
          and previous_state.get('limits',{}).get('max_collection_retries')==0,
          'inherited checkpoint predecessor used collection retries')
 _require(evidence.get('from_run_dir')==str(previous),'completed-checkpoint provenance is for another failure')
 origin=Path(evidence.get('origin_run_dir','missing'))
 _require(origin.resolve()!=previous.resolve()
          and origin.resolve()==Path(manifest.get('last_predecessor_run','missing')).resolve(),
          'completed-checkpoint origin differs from the recorded predecessor')
 initial=previous/'checkpoint-initial.pt'
 paths={
  'failed_status_sha256':previous/'status.json',
  'failed_events_sha256':previous/'events.jsonl',
  'validation_sha256':previous/'validation.json',
  'initial_checkpoint_sha256':initial,
  'origin_status_sha256':origin/'status.json',
  'origin_events_sha256':origin/'events.jsonl',
 }
 for key,path in paths.items():
  _require(path.is_file() and evidence.get(key)==_sha256(path),'completed-checkpoint evidence changed: '+key)
 _require(not (previous/'checkpoint-latest.pt').exists(),'zero-update failure unexpectedly has a later checkpoint')
 original=json.loads(paths['origin_status_sha256'].read_text())
 validation=json.loads(paths['validation_sha256'].read_text())
 _require(validation.get('passed') is True and validation.get('optimizer_updates')==0,
          'zero-update failure lacks successful no-learning startup validation')
 _require(type(original.get('updates_completed')) is int and original['updates_completed']>0,
          'checkpoint origin has no completed update')
 durable=previous_state.get('durable_checkpoint') or {}
 origin_durable=original.get('durable_checkpoint') or {}
 counters=durable.get('learner_counters')
 counter_names=('policy_version','optimizer_steps','rollouts_processed','transitions_processed')
 _require(isinstance(counters,dict) and all(type(counters.get(key)) is int and counters[key]>=0 for key in counter_names),
          'inherited durable learner counters are incomplete')
 _require(counters==previous_state.get('initial_counters')==previous_state.get('learner_counters')
          ==origin_durable.get('learner_counters'),
          'inherited counters differ from the completed predecessor')
 _require(Path(previous_state.get('last_checkpoint','missing')).resolve()==initial.resolve()
          ==Path(durable.get('path','missing')).resolve(),
          'zero-update last durable checkpoint is not its original initial checkpoint')
 _require(durable.get('sha256')==evidence['initial_checkpoint_sha256']==_sha256(resume),
          'resume differs from the preserved durable initial checkpoint')
 origin_checkpoint=Path(original.get('last_checkpoint','missing'))
 _require(origin_checkpoint.is_file()
          and origin_checkpoint.resolve()==Path(origin_durable.get('path','missing')).resolve(),
          'completed origin durable checkpoint is missing or inconsistent')
 paths['origin_checkpoint_sha256']=origin_checkpoint
 _require(evidence.get('origin_checkpoint_sha256')==origin_durable.get('sha256')==_sha256(origin_checkpoint),
          'completed origin checkpoint identity changed')
 loaded_from=Path(manifest.get('resume_checkpoint','missing'))
 _require(loaded_from.is_file() and _sha256(loaded_from)==evidence['origin_checkpoint_sha256'],
          'failed run was not recorded as resuming the completed origin checkpoint')
 _require(_timestamp(origin_durable.get('saved_at_utc'))<=_timestamp(previous_state.get('started_at_utc'))
          <=_timestamp(durable.get('saved_at_utc')),
          'completed checkpoint provenance is not chronological')
 def events(path):
  raw=path.read_bytes()
  _require(raw.endswith(b'\n'),'checkpoint provenance contains an unfinished event')
  rows=[json.loads(line) for line in raw.splitlines() if line.strip()]
  _require(all(isinstance(row,dict) for row in rows),'checkpoint provenance contains invalid events')
  return rows
 failed_events=events(paths['failed_events_sha256'])
 origin_events=events(paths['origin_events_sha256'])
 _require(sum(row.get('event')=='run_started' and row.get('initial_counters')==counters for row in failed_events)==1
          and not any(row.get('event') in {'transition','rollout_collected','update_completed'} for row in failed_events),
          'zero-update failure contains completed collection or learning evidence')
 _require(failed_events and failed_events[-1].get('event')=='run_finished'
          and failed_events[-1].get('status')=='failed'
          and failed_events[-1].get('updates_completed')==0
          and failed_events[-1].get('transitions_collected')==0
          and failed_events[-1].get('durable_checkpoint')==durable,
          'zero-update failure lacks a matching final durable record')
 updates=[row for row in origin_events if row.get('event')=='update_completed']
 _validate_completed_update_sequence(original,updates)
 _require(origin_events and origin_events[-1].get('event')=='run_finished'
          and origin_events[-1].get('durable_checkpoint')==origin_durable,
          'completed origin lacks a matching final durable record')
 # Restricted deserialization reads tensors/primitive containers only. No model,
 # optimizer, native transport, device interface, or RNG restoration is created.
 import torch
 inherited=torch.load(initial,map_location='cpu',weights_only=True)
 completed=torch.load(origin_checkpoint,map_location='cpu',weights_only=True)
 _require(isinstance(inherited,dict) and isinstance(completed,dict)
          and inherited.get('format_version')==completed.get('format_version')==1
          and inherited.get('checkpoint_type')==completed.get('checkpoint_type')=='hud_ppo_learner',
          'unsupported completed-checkpoint payload')
 _require(all(type(inherited.get(key)) is int and type(completed.get(key)) is int
              and inherited[key]==completed[key]==counters[key] for key in counter_names),
          'actual checkpoint counters differ from retained completed counters')
 def same(left,right):
  if isinstance(left,torch.Tensor):
   return (isinstance(right,torch.Tensor) and left.dtype==right.dtype and left.shape==right.shape
           and torch.equal(left,right)
           and (not left.is_floating_point() or bool(torch.isfinite(left).all())))
  if type(left) is not type(right):return False
  if isinstance(left,dict):return left.keys()==right.keys() and all(same(left[key],right[key]) for key in left)
  if isinstance(left,(list,tuple)):return len(left)==len(right) and all(same(a,b) for a,b in zip(left,right))
  return left==right
 fields=('model_type','model_config','ppo_config','action_names','source_device',
         'model_state','optimizer_state','shuffle_rng_state')
 _require(all(key in inherited and key in completed and same(inherited[key],completed[key]) for key in fields),
          'initial model, optimizer, configuration, or shuffle state differs from completed learning')
 for key,path in paths.items():
  _require(evidence.get(key)==_sha256(path),'checkpoint evidence changed during verification: '+key)
 _require(_sha256(resume)==evidence['initial_checkpoint_sha256'],'resume changed during checkpoint verification')
 return {'origin_run_dir':str(origin),'learner_counters':dict(counters),
         'initial_checkpoint_sha256':evidence['initial_checkpoint_sha256'],
         'origin_checkpoint_sha256':evidence['origin_checkpoint_sha256'],
         'model_optimizer_and_configuration_equal':True,'failed_run_completed_updates':0,
         'rng_scope':'Action RNG may advance during no-learning startup validation; saved initial RNG is preserved.'}


def _validate_boundary_reporting_failure(previous, state, request):
 """A failed post-checkpoint event publication remains failed in all records."""
 if state.get('status')!='failed':return False
 reference=request.get('evidence',{}).get('boundary_reporting_repair',{})
 path=Path(reference.get('path','missing'))
 _require(path.is_file() and reference.get('sha256')==_sha256(path),
          'failed vehicle boundary lacks exact reporting repair evidence')
 report=json.loads(path.read_text())
 _require(report.get('kind')=='boundary_event_keyword_collision_repair' and report.get('passed') is True
          and report.get('from_run_dir')==str(previous), 'boundary reporting repair diagnosis differs')
 required={str(previous/name) for name in ('status.json','events.jsonl','launch-error.json','reward-boundary-consumed.json')}
 evidence=report.get('evidence_sha256',{})
 _require(isinstance(evidence,dict) and required<=evidence.keys()
          and all(Path(p).is_file() and _sha256(Path(p))==h for p,h in evidence.items()),
          'boundary reporting original failure evidence changed')
 sources=report.get('source_sha256',{})
 _require(isinstance(sources,dict) and 'src/dawn_rl/live_training.py' in sources
          and all(Path(p).is_file() and _sha256(Path(p))==h for p,h in sources.items()),
          'boundary reporting repaired source changed')
 focused=report.get('focused_checks',{});focused_path=Path(focused.get('path','missing'))
 _require(focused_path.is_file() and focused.get('sha256')==_sha256(focused_path)
          and json.loads(focused_path.read_text()).get('passed') is True,
          'boundary reporting repair focused checks missing')
 error=json.loads((previous/'launch-error.json').read_text())
 _require(state.get('stop_reason')=='planned_reward_revision'
          and state.get('error',{}).get('type')=='TypeError'
          and state.get('error',{}).get('phase')=='checkpointed'
          and error.get('error_type')=='TypeError' and error.get('collection_failure') is None
          and not state.get('cleanup_error'), 'failure is not the diagnosed post-checkpoint reporting exception')
 return True


def _validate_planned_checkpoint_transition(manifest, previous, state, resume, config_hash, *, new_window, operating=False):
 """Admit an explicitly requested clean reward revision in the SAME window.

 This is separate from failed recovery and completed-canary admission. No
 failed/discarded work can be relabeled a planned stop by this branch.
 """
 _require(not new_window,'planned reward revision must retain the original window')
 approval=manifest.get('recovery_validation',{})
 kind='user_authorized_operating_condition_change' if operating else 'user_authorized_reward_revision'
 request=manifest.get('planned_operating_condition_request' if operating else 'planned_reward_revision_request')
 _require(approval.get('kind')==kind
          and isinstance(request,dict) and request.get('kind')==kind,
          'explicit planned reward revision is missing')
 request_id=request.get('id')
 _require(isinstance(request_id,str) and 8<=len(request_id)<=160
          and request_id.strip()==request_id and request.get('consumed') is False,
          'planned reward revision request is invalid or consumed')
 history=manifest.get('consumed_operating_condition_request_ids' if operating else 'consumed_reward_revision_request_ids',[])
 _require(isinstance(history,list) and all(isinstance(x,str) for x in history) and request_id not in history,
          'planned reward revision request was already used')
 _require(request.get('from_run_dir')==str(previous)
          and request.get('window_id')==manifest.get('window_id')
          and isinstance(request.get('window_id'),str) and bool(request['window_id'])
          and request.get('monitor_stop_after_utc')==manifest.get('monitor_stop_after_utc'),
          'planned reward revision predecessor/window/cutoff mismatch')
 now=datetime.datetime.now(datetime.timezone.utc)
 _require(_timestamp(state.get('started_at_utc'))<=_timestamp(request.get('requested_at_utc'))<=now
          <_timestamp(manifest.get('monitor_stop_after_utc')),'planned reward revision request is expired or predates run')
 reporting_failure=_validate_boundary_reporting_failure(previous,state,request) if operating else False
 expected_status='failed' if reporting_failure else 'stopped'
 allowed_stops={'planned_reward_revision'} if operating else {'cancelled','planned_reward_revision'}
 _require(state.get('status')==expected_status and state.get('stop_reason') in allowed_stops
          and state.get('environment_closed') is True and (reporting_failure or not state.get('error'))
          and not state.get('cleanup_error'),
          'planned reward predecessor did not stop cleanly at a checkpoint boundary')
 for key in ('discarded_rollouts','failed_collection_attempts','discarded_completed_steps','collection_retries'):
  _require(type(state.get(key)) is int and state[key]==0,'planned reward predecessor has '+key)
 _require(state.get('limits',{}).get('max_collection_retries')==0
          and state.get('last_rollout',{}).get('halt_confirmed') is True,
          'planned reward predecessor lacks zero retries or confirmed halt')
 count=state.get('updates_completed')
 _require(type(count) is int and count>0,'planned reward predecessor has no completed update')
 durable=state.get('durable_checkpoint') or {}
 counters=durable.get('learner_counters') or {}
 initial=state.get('initial_counters') or {}
 names=('policy_version','optimizer_steps','rollouts_processed','transitions_processed')
 _require(all(type(counters.get(k)) is int and type(initial.get(k)) is int and counters[k]>initial[k] for k in names)
          and counters==state.get('learner_counters'),'planned reward durable counters did not advance cleanly')
 _require(Path(state.get('last_checkpoint','missing')).resolve()==Path(durable.get('path','missing')).resolve()
          and durable.get('sha256')==_sha256(resume)==request.get('checkpoint_sha256'),
          'planned reward resume differs from final durable checkpoint')
 old_config=previous/'configuration.json'
 _require(request.get('old_config_sha256')==_sha256(old_config)
          and request.get('new_config_sha256')==config_hash
          and approval.get('operating_condition_request_id' if operating else 'reward_revision_request_id')==request_id,
          'planned reward old/new configuration or approval binding mismatch')
 old=json.loads(old_config.read_text());new=json.loads(Path(manifest['config']).read_text())
 if operating:
  _require(old==new and request.get('changed_parameters')==[],
           'vehicle operating condition admission changed pipeline configuration')
 else:
  _require(set(old)==set(new) and all(old[k]==new[k] for k in old if k not in {'reward','visual_reward'}),
           'planned reward revision changed non-reward configuration')
  base_keys={'distance_scale','terminal_penalty'}
  visual_keys={'refuel_bonus','stall_cost_per_second','stall_grace_seconds','stall_episode_cap','near_vertical_degrees'}
  differences=[]
  for group,allowed in (('reward',base_keys),('visual_reward',visual_keys)):
   for key in set(old.get(group,{}))|set(new.get(group,{})):
    if old.get(group,{}).get(key)!=new.get(group,{}).get(key):
     _require(key in allowed or (group=='visual_reward' and key.startswith('topple_')),
              'planned reward revision changed a measurement safeguard: '+group+'.'+key)
     differences.append(group+'.'+key)
  _require(bool(differences) and sorted(request.get('changed_parameters',[]))==sorted(differences),
           'planned reward parameter diff is missing or differs from request')
 for key,name in (('status_sha256','status.json'),('events_sha256','events.jsonl')):
  _require(request.get(key)==_sha256(previous/name),'planned reward predecessor evidence changed: '+key)
 raw=(previous/'events.jsonl').read_bytes()
 _require(raw.endswith(b'\n'),'planned reward predecessor events are incomplete')
 events=[json.loads(line) for line in raw.splitlines() if line.strip()]
 updates=[e for e in events if e.get('event')=='update_completed']
 _validate_completed_update_sequence(state,updates)
 _require(not any(e.get('event') in {'failed_collection','collection_discarded'} for e in events),
          'planned reward predecessor contains failed work or mismatched completed updates')
 _require(updates[-1].get('policy_version')==counters['policy_version']
          and updates[-1].get('total_optimizer_steps')==counters['optimizer_steps']
          and sum(e.get('rollout_steps',0) for e in updates)==state['transitions_collected'],
          'planned reward final update differs from durable checkpoint')
 final=events[-1] if events else {}
 if reporting_failure:
  _require(len(events)>=2 and events[-2].get('event')=='update_completed'
           and not any(e.get('event')=='reward_boundary_consumed' for e in events),
           'reporting failure has intervening collection or unexpected boundary publication')
 _require(final.get('event')=='run_finished' and final.get('status')==expected_status
          and final.get('environment_closed') is True and final.get('durable_checkpoint')==durable
          and final.get('updates_completed')==count and final.get('transitions_collected')==state['transitions_collected']
          and all(final.get(k)==0 for k in ('discarded_rollouts','collection_retries','failed_collection_attempts','discarded_completed_steps')),
          'planned reward final event does not match clean durable status')
 if state['stop_reason']=='planned_reward_revision':
  receipt_path=previous/'reward-boundary-consumed.json'
  _require(receipt_path.is_file(),'planned reward boundary receipt is missing')
  receipt=json.loads(receipt_path.read_text())
  _require(receipt.get('accepted') is True and receipt.get('request_id')==state.get('reward_boundary_request_id')
           ==request.get('boundary_request_id') and receipt.get('durable_checkpoint')==durable
           and receipt.get('window_id')==manifest['window_id']
           and receipt.get('monitor_stop_after_utc')==manifest['monitor_stop_after_utc'],
           'planned reward boundary receipt differs from durable stop')
 evidence=request.get('evidence')
 _require(isinstance(evidence,dict),'planned reward evidence references are missing')
 loaded={}
 for key in (('review','cleanup','native','vehicle') if operating else ('review','cleanup','native')):
  ref=evidence.get(key,{})
  path=Path(ref.get('path','missing'))
  _require(path.is_file() and ref.get('sha256')==_sha256(path),'planned reward evidence missing/changed: '+key)
  loaded[key]=json.loads(path.read_text())
 if operating:
  # The older live trainer uses a reward-named stop protocol. Its immutable
  # request reason is bound to the actual vehicle operation, never relabelled.
  boundary_path=previous/'request-reward-boundary.json'
  boundary=json.loads(boundary_path.read_text())
  _require(receipt.get('request_sha256')==_sha256(boundary_path)
           and boundary.get('id')==request.get('boundary_request_id')
           and boundary.get('reason_evidence')==evidence['review'],
           'vehicle change differs from the requested clean checkpoint boundary')
  vehicle=loaded['vehicle']
  _require(vehicle.get('kind')=='vehicle_upgrade' and vehicle.get('from_run_dir')==str(previous)
           and vehicle.get('vehicle_before')==vehicle.get('vehicle_after')=='Hill Climber'
           and vehicle.get('purchases_currency')=='earned_coins' and vehicle.get('real_money_spent') is False,
           'vehicle change lacks same-car earned-coin evidence')
  _require(_timestamp(request['requested_at_utc'])<=_timestamp(vehicle.get('completed_at_utc'))
           <=_timestamp(loaded['native'].get('started_at_utc'))<=now,
           'vehicle/native evidence ordering differs')
  for key in ('before','after'):
   reference=vehicle.get(key,{})
   path=Path(reference.get('path','missing'))
   _require(path.is_file() and reference.get('sha256')==_sha256(path),
            'vehicle screenshot missing or changed: '+key)
  before,after=vehicle.get('upgrades_before'),vehicle.get('upgrades_after')
  _require(isinstance(before,dict) and isinstance(after,dict) and bool(before)
           and before.keys()==after.keys()
           and all(type(before[k]) is int and type(after[k]) is int and 0<=before[k]<=after[k] for k in before)
           and any(before[k]<after[k] for k in before), 'vehicle upgrade levels did not advance')
  _require(type(vehicle.get('coins_before')) is int and type(vehicle.get('coins_after')) is int
           and 0<=vehicle['coins_after']<vehicle['coins_before'], 'vehicle earned coin evidence differs')
 cleanup=loaded['cleanup'];transport=cleanup.get('cleanup_transport_diagnostics')
 inventory=cleanup.get('worker_exit_inventory')
 retained_transport=(isinstance(transport,dict) and transport.get('failure_code') is None
                     and all(transport.get(k) is v for k,v in (('closed',True),('stop_requested',True),('bridge_alive',False),('guardian_alive',False))))
 observed_inventory=(isinstance(inventory,dict) and inventory.get('scan_succeeded') is True
                     and inventory.get('scope')=='all_python_multiprocessing_spawn_workers_and_trainer_children'
                     and inventory.get('matching_processes')==[]
                     and inventory.get('trainer_pid')==manifest.get('pid')
                     and cleanup.get('process_identity')==manifest.get('process_identity')
                     and _timestamp(inventory.get('observed_at_utc'))>=_timestamp(durable.get('saved_at_utc')))
 _require(cleanup.get('from_run_dir')==str(previous) and cleanup.get('trainer_absent') is True
          and cleanup.get('environment_closed') is True and (retained_transport or observed_inventory),
          'planned reward cleanup lacks absent trainer and directly evidenced exited transport workers')
 native=loaded['native'];episodes=native.get('episodes')
 _require(native.get('passed') is True and native.get('config_sha256')==config_hash
          and native.get('checkpoint_sha256')==request['checkpoint_sha256']
          and native.get('optimizer_updates')==0 and native.get('initial_counters')==native.get('final_counters')
          and native.get('initial_counters')==[counters[k] for k in ('policy_version','optimizer_steps','transitions_processed')],
          'planned reward native validation lacks exact config/checkpoint/no-learning binding')
 _require(isinstance(episodes,list) and len(episodes)>0
          and all(e.get('passed') is True and e.get('metrics',{}).get('halt_confirmed') is True
                  and e.get('metrics',{}).get('transitions',0)>=100 for e in episodes),
          'planned reward native validation lacks complete passed collections')
 native_sources=native.get('source_sha256',{})
 _require(isinstance(native_sources,dict) and set(str(p) for p in Path('src/dawn_rl').glob('*.py'))<=native_sources.keys()
          and all(Path(p).is_file() and _sha256(Path(p))==h for p,h in native_sources.items()),
          'planned reward native validation source identity changed')
 native_cleanup=native.get('cleanup_transport_diagnostics',{})
 _require(native.get('environment_closed') is True and native_cleanup.get('failure_code') is None
          and all(native_cleanup.get(k) is v for k,v in (('closed',True),('stop_requested',True),('bridge_alive',False),('guardian_alive',False))),
          'planned reward native validation cleanup is incomplete')


def _validate_planned_reward_revision(manifest, previous, state, resume, config_hash, *, new_window):
 return _validate_planned_checkpoint_transition(manifest,previous,state,resume,config_hash,new_window=new_window)


def _validate_planned_operating_condition_change(manifest, previous, state, resume, config_hash, *, new_window):
 return _validate_planned_checkpoint_transition(manifest,previous,state,resume,config_hash,
                                              new_window=new_window,operating=True)


def _validate_completed_window_restart(manifest, previous, state, resume, config_hash):
 """Admit one explicitly requested new window from clean completed learning.

 Normal completion has no launch-error artifact. Bind its own final status,
 events and independent normal-completion certificate without inventing one.
 This read-only admission never changes the old window or consumes a request.
 """
 now=datetime.datetime.now(datetime.timezone.utc)
 requested=_validate_restart_request(manifest,now)
 approval=manifest.get('recovery_validation',{})
 _require(approval.get('kind')=='user_requested_completed_window_restart'
          and approval.get('restart_request_id')==manifest['restart_request']['id'],
          'completed restart lacks its explicit request binding')
 _require(state.get('status')=='completed' and state.get('stop_reason') in {'time_limit','update_limit','transition_limit'}
          and state.get('environment_closed') is True and not state.get('error') and not state.get('cleanup_error')
          and not (previous/'launch-error.json').exists(),'completed predecessor is not clean final learning')
 zero_fields=('discarded_rollouts','failed_collection_attempts','discarded_completed_steps','collection_retries')
 _require(all(type(state.get(k)) is int and state[k]==0 for k in zero_fields)
          and state.get('limits',{}).get('max_collection_retries')==0
          and state.get('last_rollout',{}).get('halt_confirmed') is True,
          'completed predecessor contains failed work or lacks confirmed halt')
 count=state.get('updates_completed');total=state.get('transitions_collected')
 _require(type(count) is int and count>0 and type(total) is int and total>0,
          'completed predecessor has no durable learned progress')
 durable=state.get('durable_checkpoint') or {};counters=durable.get('learner_counters') or {}
 initial=state.get('initial_counters') or {}
 names=('policy_version','optimizer_steps','rollouts_processed','transitions_processed')
 _require(set(counters)==set(names) and all(type(counters.get(k)) is int and type(initial.get(k)) is int
          and 0<=initial[k]<counters[k] for k in names) and counters==state.get('learner_counters')
          and counters['rollouts_processed']==initial['rollouts_processed']+count
          and counters['transitions_processed']==initial['transitions_processed']+total,
          'completed predecessor durable counters disagree')
 checkpoint=Path(state.get('last_checkpoint','missing'))
 _require(checkpoint.is_file() and checkpoint.resolve()==Path(durable.get('path','missing')).resolve()
          and durable.get('sha256')==_sha256(checkpoint)==_sha256(resume),
          'completed restart differs from the final durable checkpoint')
 for key,name in (('status_sha256','status.json'),('events_sha256','events.jsonl')):
  _require((previous/name).is_file() and approval.get(key)==_sha256(previous/name),
           'completed predecessor evidence changed: '+key)
 events=_checkpoint_events(previous/'events.jsonl')
 updates=[e for e in events if e.get('event')=='update_completed']
 _validate_completed_update_sequence(state,updates)
 _require(not any(e.get('event') in {'failed_collection','collection_discarded'} for e in events),
          'completed predecessor updates differ from its durable learner')
 final=events[-1]
 _require(len(events)>=2 and events[-2].get('event')=='update_completed'
          and final.get('event')=='run_finished' and final.get('status')=='completed'
          and final.get('stop_reason')==state['stop_reason'] and final.get('environment_closed') is True
          and final.get('durable_checkpoint')==durable and final.get('updates_completed')==count
          and final.get('transitions_collected')==total and all(final.get(k)==0 for k in zero_fields),
          'completed predecessor final event differs from clean status')
 finished=datetime.datetime.fromtimestamp(max((previous/'status.json').stat().st_mtime,
                                              (previous/'events.jsonl').stat().st_mtime),datetime.timezone.utc)
 _require(_timestamp(durable.get('saved_at_utc'))<=finished<=requested<=now,
          'completed restart request predates final completion')
 pid=manifest.get('pid');identity=manifest.get('process_identity') or {}
 _require(type(pid) is int and pid>0 and identity.get('pid')==pid
          and identity.get('command')==manifest.get('process_command_marker')
          and isinstance(identity.get('started_at'),str) and bool(identity['started_at'])
          and identity.get('argv')==shlex.split(identity['command']), 'completed predecessor process identity differs')
 _require(_process_identity(pid) is None,'completed predecessor trainer is still present')
 try:os.kill(pid,0)
 except ProcessLookupError:pass
 except PermissionError:raise RuntimeError('Completed predecessor trainer PID still exists') from None
 else:raise RuntimeError('Completed predecessor trainer PID still exists')
 loaded={}
 for key in ('cleanup_evidence_file','native_report_file'):
  path=Path(approval.get(key,'missing'))
  _require(path.is_file() and approval.get('evidence_sha256',{}).get(key)==_sha256(path),
           'completed restart evidence missing or changed: '+key)
  loaded[key]=json.loads(path.read_text())
 native=loaded['native_report_file'];episodes=native.get('episodes')
 _require(native.get('kind')=='native_pipeline_no_learning' and native.get('passed') is True
          and native.get('config_sha256')==config_hash and native.get('checkpoint_sha256')==durable['sha256']
          and native.get('optimizer_updates')==0 and native.get('initial_counters')==native.get('final_counters')
          and native.get('initial_counters')==[counters[k] for k in ('policy_version','optimizer_steps','transitions_processed')],
          'completed restart native evidence lacks exact no-learning/config/checkpoint binding')
 _require(isinstance(episodes,list) and bool(episodes) and all(e.get('passed') is True
          and e.get('metrics',{}).get('halt_confirmed') is True and e.get('metrics',{}).get('transitions',0)>=100 for e in episodes),
          'completed restart native evidence lacks complete passed collections')
 native_sources=native.get('source_sha256',{})
 _require(isinstance(native_sources,dict) and set(str(p) for p in Path('src/dawn_rl').glob('*.py'))<=native_sources.keys()
          and all(Path(p).is_file() and _sha256(Path(p))==h for p,h in native_sources.items()),
          'completed restart native source identity changed')
 transport=native.get('cleanup_transport_diagnostics',{})
 _require(native.get('environment_closed') is True and transport.get('failure_code') is None
          and all(transport.get(k) is v for k,v in (('closed',True),('stop_requested',True),('bridge_alive',False),('guardian_alive',False))),
          'completed restart native workers did not close cleanly')
 native_end=_timestamp(native.get('completed_at_utc'))
 _require(requested<=_timestamp(native.get('started_at_utc'))<=native_end<=now,
          'completed restart native evidence predates request or is from the future')
 cleanup=loaded['cleanup_evidence_file'];observed=_timestamp(cleanup.get('observed_at_utc'))
 _require(cleanup.get('schema_version')==1 and cleanup.get('kind')=='normal_completion_cleanup'
          and cleanup.get('passed') is True and cleanup.get('verifier_client_closed') is True
          and cleanup.get('status')=='completed' and cleanup.get('trainer_absent') is True
          and cleanup.get('environment_closed') is True and not cleanup.get('verification_error'),
          'normal-completion cleanup certificate did not pass')
 _require(all(cleanup.get(k)==manifest.get(k) for k in ('window_id','monitor_stop_after_utc','process_identity'))
          and cleanup.get('from_run_dir')==str(previous), 'normal-completion certificate identity differs')
 _require(native_end<=observed<=now and (now-observed).total_seconds()<=120,
          'normal-completion cleanup certificate is stale or out of order')
 def bound_reference(ref,label):
  path=Path(ref.get('path','missing'))
  _require(path.is_file() and ref.get('sha256')==_sha256(path),label+' reference missing or changed')
  return path
 references=cleanup.get('evidence')
 _require(isinstance(references,list),'normal-completion evidence references missing')
 paths={bound_reference(ref,'normal-completion evidence').resolve() for ref in references}
 old_configuration=json.loads((previous/'configuration.json').read_text())
 _require({(previous/name).resolve() for name in ('status.json','events.jsonl','configuration.json')}<=paths
          and Path(old_configuration['race_calibration']).resolve() in paths,
          'normal-completion evidence omits final status/events/config/calibration')
 bound_reference(cleanup.get('verifier',{}),'normal-completion verifier')
 recorded_checkpoint=cleanup.get('checkpoint',{})
 _require(bound_reference(recorded_checkpoint,'normal-completion checkpoint').resolve()==checkpoint.resolve()
          and recorded_checkpoint.get('learner_counters')==counters,'normal-completion checkpoint differs')
 inventory=cleanup.get('worker_exit_inventory',{})
 _require(inventory.get('scan_succeeded') is True and inventory.get('scope')=='all_python_multiprocessing_spawn_workers_and_trainer_children'
          and inventory.get('trainer_pid')==pid and inventory.get('matching_processes')==[]
          and native_end<=_timestamp(inventory.get('observed_at_utc'))<=observed,
          'normal-completion worker absence is missing or stale')
 for key in ('process_absence_observation','process_absence_immediately_before_connection'):
  absence=cleanup.get(key,{})
  _require(absence.get('expected_process_identity')==identity and absence.get('returncode')==1
           and absence.get('stdout')=='' and absence.get('stderr')==''
           and native_end<=_timestamp(absence.get('observed_at_utc'))<=observed,
           'normal-completion exact process absence is missing or stale')
 configuration=json.loads(Path(manifest['config']).read_text());release=cleanup.get('release',{})
 timeout=configuration['transport'].get('rpc_timeout_seconds',0.02)
 _require(release.get('operation')=='release_all' and release.get('contacts')==[0,1,2]
          and type(release.get('pressure')) is int and release['pressure']==0
          and type(release.get('rpc_timeout_seconds')) in (int,float) and release['rpc_timeout_seconds']==timeout,
          'normal-completion release operation or timeout differs')
 acknowledgements=release.get('acknowledgements');last=native_end
 _require(isinstance(acknowledgements,list) and len(acknowledgements)>=3,'normal-completion needs three release acknowledgements')
 for ack in acknowledgements:
  elapsed=ack.get('elapsed_seconds');start=_timestamp(ack.get('started_at_utc'));end=_timestamp(ack.get('completed_at_utc'))
  _require(ack.get('acknowledged') is True and type(elapsed) in (int,float) and math.isfinite(elapsed)
           and 0<=elapsed<=timeout and last<=start<=end<=observed,'normal-completion release acknowledgement invalid or stale')
  last=end
 stopped_ref=cleanup.get('stopped_state',{});stopped=json.loads(bound_reference(stopped_ref,'normal-completion stopped state').read_text())
 _require(stopped_ref.get('samples')==30 and stopped_ref.get('recognized') is True and stopped.get('recognized') is True
          and stopped_ref.get('state')==stopped.get('state') and stopped.get('state') in {'terminal','paused','ready','menu'}
          and stopped.get('calibration_sha256')==manifest['calibration_sha256'],
          'normal-completion stopped recognition differs')
 samples=stopped.get('samples');sequence=-1
 _require(isinstance(samples,list) and len(samples)==30,'normal-completion requires thirty fresh stopped frames')
 for sample in samples:
  captured=_timestamp(sample.get('captured_at_utc'));age=sample.get('observed_age_seconds');seq=sample.get('sequence_id')
  _require(sample.get('state') in {'terminal','paused','ready','menu'}
           and sample.get('terminal_reason') not in {'revive_prompt','revive_prompt_obscured'}
           and type(seq) is int and seq>sequence and last<captured<=observed
           and type(age) in (int,float) and math.isfinite(age) and 0<=age<=configuration['timing']['max_frame_age_seconds'],
           'normal-completion stopped frame lacks fresh ordered provenance')
  last=captured;sequence=seq
 _require(stopped.get('captured_at_utc')==samples[-1]['captured_at_utc']
          and (observed-last).total_seconds()<=30,'normal-completion final stopped frame is stale')
 bound_reference(stopped.get('image',{}),'normal-completion stopped image')


def _preflight(manifest, run, resume, *, new_window):
 old_command=subprocess.run(['ps','-p',str(manifest['pid']),'-o','command='],capture_output=True,text=True).stdout
 if manifest['process_command_marker'] in old_command:raise RuntimeError('Existing trainer still active')
 if run.exists():raise RuntimeError('Use a new, absent run directory')
 if not resume.is_file() or resume.stat().st_size<1024:raise RuntimeError('Completed checkpoint is missing')
 previous=Path(manifest['run_dir'])
 if (previous/'status.json').is_file():
  previous_state=json.loads((previous/'status.json').read_text())
 else:
  previous_state=_startup_failure_predecessor(manifest,previous,resume,old_command,new_window=new_window)
 approval=manifest.get('recovery_validation',{})
 planned=approval.get('kind') in {'user_authorized_reward_revision','user_authorized_operating_condition_change'}
 completed_restart=new_window and previous_state.get('status')=='completed'
 if planned:
  _require(not new_window,'planned reward revision cannot open a new window')
  allowed_statuses=({'stopped','failed'} if approval.get('kind')=='user_authorized_operating_condition_change' else {'stopped'})
  _require(previous_state.get('status') in allowed_statuses,'planned transition predecessor status is unsupported')
 elif completed_restart:
  _require(approval.get('kind')=='user_requested_completed_window_restart',
           'completed new window requires explicit completed-restart admission')
 elif previous_state.get('status')=='completed':
  _require(not new_window,'completed canary continuation must retain its original window')
  _require(previous_state.get('environment_closed') is True,'completed canary cleanup was not confirmed')
  _require(previous_state.get('stop_reason')=='update_limit'
           and type(previous_state.get('updates_completed')) is int
           and previous_state['updates_completed']==previous_state.get('limits',{}).get('max_updates'),
           'canary did not complete its bounded update count')
  _require(previous_state.get('failed_collection_attempts',previous_state.get('discarded_rollouts',0))==0,
           'completed canary contains a failed collection')
  _require(approval.get('kind')=='completed_canary_continuation'
           and approval.get('status_sha256')==_sha256(previous/'status.json'),
           'completed canary review is missing or refers to changed status')
 else:
  _require(previous_state.get('status')=='failed','predecessor must be a failed run or reviewed completed canary')
 if not completed_restart and (new_window or not previous_state.get('environment_closed')):
  _validate_post_failure_cleanup(manifest,previous_state,resume,old_command,new_window=new_window)
 if not previous_state.get('updates_completed') and not previous_state.get('startup_failure'):
  _validate_completed_initial_checkpoint(manifest,previous,previous_state,resume)
 if resume.read_bytes()!=Path(previous_state['last_checkpoint']).read_bytes():raise RuntimeError('Resume checkpoint is not the last completed policy')
 expected_calibration=manifest['calibration_sha256']
 config_path=Path(manifest['config'])
 config_bytes=config_path.read_bytes()
 configuration=json.loads(config_bytes)
 if hashlib.sha256(Path(configuration['race_calibration']).read_bytes()).hexdigest()!=expected_calibration:raise RuntimeError('Calibration hash mismatch')
 if approval.get('from_run_dir')!=str(previous):raise RuntimeError('Recovery evidence is not for the current failed run')
 config_hash=hashlib.sha256(config_bytes).hexdigest()
 if completed_restart:
  _validate_completed_window_restart(manifest,previous,previous_state,resume,config_hash)
 if planned:
  validator=(_validate_planned_operating_condition_change if approval.get('kind')=='user_authorized_operating_condition_change'
             else _validate_planned_reward_revision)
  validator(manifest,previous,previous_state,resume,config_hash,new_window=new_window)
 _validate_recovery_evidence(approval,previous,config_hash)
 _runtime_settings(manifest)
 if not new_window:_training_budget(manifest,datetime.datetime.now(datetime.timezone.utc))
 return previous,previous_state,config_hash


def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--run-dir',required=True)
 parser.add_argument('--resume',required=True)
 parser.add_argument('--new-window',action='store_true')
 parser.add_argument('--check',action='store_true')
 options=parser.parse_args()
 manifest_path=Path('artifacts/native-session-002/active-monitor.json')
 manifest=json.loads(manifest_path.read_text())
 run,resume=Path(options.run_dir),Path(options.resume)
 # The narrow inherited-checkpoint check may deserialize tensors during
 # --check, so configure CPU runtime before any possible Torch import.
 os.environ.update(_runtime_settings(manifest)['cpu_runtime_environment'])
 _preflight(manifest,run,resume,new_window=options.new_window)
 if options.check:
  print('Recovery preflight passed; no device connection or training started')
  return 0
 # Configure OpenMP before importing Torch; the admission report records it.
 os.environ.update(_runtime_settings(manifest)['cpu_runtime_environment'])
 import dawn_rl.live_training as training
 from dawn_rl.live_cli import main as live_main
 from dawn_rl.hud_policy import HudImpalaActorCritic
 from dawn_rl.live_env import LiveRaceEnv
 # Serialize actual launches and repeat all checks against the current manifest.
 # --check reaches neither this lock nor any manifest write or trainer creation.
 with manifest_path.with_suffix('.lock').open('a') as lock:
  fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
  manifest=json.loads(manifest_path.read_text())
  previous,previous_state,config_hash=_preflight(manifest,run,resume,new_window=options.new_window)
  now=datetime.datetime.now(datetime.timezone.utc)
  if options.new_window:
   request=manifest['restart_request']
   manifest['previous_monitor_stop_after_utc']=manifest['monitor_stop_after_utc']
   manifest['previous_window_id']=manifest['window_id']
   manifest['window_started_at_utc']=now.isoformat()
   manifest['window_duration_seconds']=request['duration_seconds']
   manifest['monitor_stop_after_utc']=(now+datetime.timedelta(seconds=request['duration_seconds'])).isoformat()
   manifest['window_id']=now.strftime('%Y%m%dT%H%M%S%fZ')
   request.update(consumed=True,consumed_at_utc=now.isoformat(),new_window_id=manifest['window_id'])
   manifest.setdefault('consumed_restart_request_ids',[]).append(request['id'])
  budget=_training_budget(manifest,now)
  saved_counters=(previous_state.get('durable_checkpoint') or {}).get('learner_counters') or previous_state['learner_counters']
  identity=_process_identity(os.getpid())
  _require(identity is not None,'launcher process identity unavailable')
  script_marker=str(Path(__file__).resolve().relative_to(Path.cwd().resolve()))
  manifest.update(run_dir=str(run),pid=os.getpid(),session_id=None,state='profiling_validation',resume_checkpoint=str(resume),checkpoint_policy_version=saved_counters['policy_version'],updates_completed=0,transitions_collected=0,max_training_seconds=budget,last_predecessor_run=str(previous),manual_monitor_active=True,process_command_marker=identity['command'],process_identity=identity,last_verified_at_utc=now.isoformat())
  if previous_state['status']=='failed':manifest['last_failure_run']=str(previous)
  for old_key in ('failure_code','verification_file','process_alive','observed_distance_m'):
   manifest.pop(old_key,None)
  manifest['recovery_validation']['consumed']=True
  if manifest['recovery_validation'].get('kind')=='user_authorized_reward_revision':
   revision=manifest['planned_reward_revision_request']
   revision.update(consumed=True,consumed_at_utc=now.isoformat(),to_run_dir=str(run))
   manifest.setdefault('consumed_reward_revision_request_ids',[]).append(revision['id'])
  elif manifest['recovery_validation'].get('kind')=='user_authorized_operating_condition_change':
   revision=manifest['planned_operating_condition_request']
   revision.update(consumed=True,consumed_at_utc=now.isoformat(),to_run_dir=str(run))
   manifest.setdefault('consumed_operating_condition_request_ids',[]).append(revision['id'])
  manifest['launch_configuration_identity']={'path':manifest['config'],'sha256':config_hash,'validated_at_utc':now.isoformat()}
  _atomic_write_manifest(manifest_path,manifest)
 os.environ['HCR_TRAINING_WINDOW_ID']=manifest['window_id']
 os.environ['HCR_TRAINING_CUTOFF_UTC']=manifest['monitor_stop_after_utc']
 gc_events=deque(maxlen=2000);inference=deque(maxlen=2000);image_copy=deque(maxlen=2000);collections=[]
 diagnostic_errors=deque(maxlen=32)
 stages=_BoundedStageProfile();last_environment=[None]
 gc_starts={}
 def record_gc(phase,info):
  now=time.monotonic();generation=info['generation']
  if phase=='start':gc_starts[generation]=now
  else:gc_events.append({'generation':generation,'start':gc_starts.pop(generation,now),'end':now,'collected':info['collected']})
 original_collect=training.collect_rollout
 def collect(*args,**kwargs):
  before=time.monotonic();passed=False
  stages.active=True
  try:
   result=original_collect(*args,**kwargs);passed=True;return result
  finally:
   stages.active=False
   # Original collector has already attempted halt/release. No I/O in callbacks
   # or in the live action/perception loop.
   try:
    env=args[1] if len(args)>1 else kwargs.get('env')
    last_environment[0]=env
    _record_collection_profile(run,env,{'start':before,'end':time.monotonic(),'passed':passed},
       gc_events=gc_events,inference=inference,image_copy=image_copy,collections=collections,
       diagnostic_errors=diagnostic_errors,stages=stages)
   except BaseException:
    # Last-resort diagnostic failures must not replace the original collector
    # outcome, including an exception raised before halt could be confirmed.
    pass
 restore_stages=_install_collection_stage_hooks(stages,training,HudImpalaActorCritic,LiveRaceEnv,inference,image_copy)
 training.collect_rollout=collect
 gc.callbacks.append(record_gc)
 print('Training with timing observation; budget',budget,'PID',os.getpid(),flush=True)
 settings=_runtime_settings(manifest)
 args=['train','--config',manifest['config'],'--resume',manifest['resume_checkpoint'],'--run-dir',str(run),'--device','cpu','--validation-steps',str(settings['validation_steps']),'--rollout-steps',str(settings['rollout_steps']),'--torch-threads',str(settings['torch_threads']),'--max-updates',str(settings['max_updates']),'--max-transitions',str(settings['max_transitions']),'--max-seconds',str(budget),'--max-collection-retries','0','--authorization-file',manifest['authorization_file'],'--menu-command',manifest['menu_command'],'--dashboard-dir','artifacts/network-dashboard']
 if settings['override_discounts']:args.append('--override-discounts')
 if settings['override_learning_rate']:args.append('--override-learning-rate')
 try:return live_main(args)
 finally:
  stages.active=False
  training.collect_rollout=original_collect
  restore_stages()
  gc.callbacks.remove(record_gc)
  # A failed halt may not permit export at collection exit. Once live_main
  # has closed the environment, retain the same bounded ring independently.
  try:
   env=last_environment[0]
   if env is not None and getattr(env,'_closed',False) is True:
    _record_final_trajectory_evidence(run,env,collections)
    _atomic_write_diagnostics(run/'runtime-profile-stages-final.json',stages.snapshot(env))
  except BaseException:pass

if __name__=='__main__':raise SystemExit(main())
