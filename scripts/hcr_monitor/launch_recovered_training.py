"""Bounded timing observation around the unchanged live training CLI."""
from pathlib import Path
from collections import deque
import argparse,datetime,gc,json,os,subprocess,time,hashlib,math,tempfile,fcntl,shlex,xml.etree.ElementTree as ET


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
 override=manifest.get('override_discounts',False)
 _require(type(override) is bool,'override_discounts must be an explicit boolean')
 settings['override_discounts']=override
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
 _require(type(request.get('duration_seconds')) is int and request['duration_seconds']==7200,
          'restart request must authorize exactly 7200 seconds')
 requested=_timestamp(request.get('requested_at_utc'))
 _require(requested<=now,'restart request timestamp is in the future')
 return requested


def _training_budget(manifest, now):
 budget=min(7200,int((_timestamp(manifest['monitor_stop_after_utc'])-now).total_seconds())-90)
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
 if previous_state.get('status')=='completed':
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
 if new_window or not previous_state.get('environment_closed'):
  _validate_post_failure_cleanup(manifest,previous_state,resume,old_command,new_window=new_window)
 if not previous_state.get('updates_completed') and not previous_state.get('startup_failure'):
  raise RuntimeError('Previous run has no completed update')
 if resume.read_bytes()!=Path(previous_state['last_checkpoint']).read_bytes():raise RuntimeError('Resume checkpoint is not the last completed policy')
 expected_calibration=manifest['calibration_sha256']
 config_path=Path(manifest['config'])
 config_bytes=config_path.read_bytes()
 configuration=json.loads(config_bytes)
 if hashlib.sha256(Path(configuration['race_calibration']).read_bytes()).hexdigest()!=expected_calibration:raise RuntimeError('Calibration hash mismatch')
 if approval.get('from_run_dir')!=str(previous):raise RuntimeError('Recovery evidence is not for the current failed run')
 config_hash=hashlib.sha256(config_bytes).hexdigest()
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
 _preflight(manifest,run,resume,new_window=options.new_window)
 if options.check:
  print('Recovery preflight passed; no device connection or training started')
  return 0
 # Configure OpenMP before importing Torch; the admission report records it.
 os.environ.update(_runtime_settings(manifest)['cpu_runtime_environment'])
 import dawn_rl.live_training as training
 from dawn_rl.live_cli import main as live_main
 # Serialize actual launches and repeat all checks against the current manifest.
 # --check reaches neither this lock nor any manifest write or training import.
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
  manifest['launch_configuration_identity']={'path':manifest['config'],'sha256':config_hash,'validated_at_utc':now.isoformat()}
  _atomic_write_manifest(manifest_path,manifest)
 gc_events=deque(maxlen=2000);inference=deque(maxlen=2000);image_copy=deque(maxlen=2000);collections=[]
 gc_starts={}
 def record_gc(phase,info):
  now=time.monotonic();generation=info['generation']
  if phase=='start':gc_starts[generation]=now
  else:gc_events.append({'generation':generation,'start':gc_starts.pop(generation,now),'end':now,'collected':info['collected']})
 def profile_function(original,rows):
  def measured(*args,**kwargs):
   before=time.monotonic()
   try:return original(*args,**kwargs)
   finally:rows.append((before,time.monotonic()))
  return measured
 original_collect=training.collect_rollout
 def collect(*args,**kwargs):
  before=time.monotonic();passed=False
  try:
   result=original_collect(*args,**kwargs);passed=True;return result
  finally:
   collections.append({'start':before,'end':time.monotonic(),'passed':passed})
   # Original collector has already attempted halt/release. No I/O in callbacks
   # or in the live action/perception loop.
   if run.exists():
    payload={'automatic_gc_enabled':gc.isenabled(),'gc':list(gc_events),'inference':list(inference),'image_copy':list(image_copy),'collections':collections}
    (run/'runtime-profile.json').write_text(json.dumps(payload,separators=(',',':'))+'\n')
 training._sample=profile_function(training._sample,inference)
 training._images=profile_function(training._images,image_copy)
 training.collect_rollout=collect
 gc.callbacks.append(record_gc)
 print('Training with timing observation; budget',budget,'PID',os.getpid(),flush=True)
 settings=_runtime_settings(manifest)
 args=['train','--config',manifest['config'],'--resume',manifest['resume_checkpoint'],'--run-dir',str(run),'--device','cpu','--validation-steps',str(settings['validation_steps']),'--rollout-steps',str(settings['rollout_steps']),'--torch-threads',str(settings['torch_threads']),'--max-updates',str(settings['max_updates']),'--max-transitions',str(settings['max_transitions']),'--max-seconds',str(budget),'--max-collection-retries','0','--authorization-file',manifest['authorization_file'],'--menu-command',manifest['menu_command'],'--dashboard-dir','artifacts/network-dashboard']
 if settings['override_discounts']:args.append('--override-discounts')
 try:return live_main(args)
 finally:gc.callbacks.remove(record_gc)

if __name__=='__main__':raise SystemExit(main())
