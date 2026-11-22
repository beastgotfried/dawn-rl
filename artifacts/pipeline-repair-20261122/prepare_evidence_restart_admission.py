"""Bind native evidence to the explicitly requested policy244 restart; never launch."""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[2]
MANIFEST=Path('artifacts/native-session-002/active-monitor.json')
PREVIOUS=Path('artifacts/hcr-10hz-027')
CONFIG=Path('configs/hcr-live-10hz-visual-v5-evidence.json')
RESUME=PREVIOUS/'checkpoint-preserved-policy-244.pt'
BASE=Path('artifacts/pipeline-repair-20261122')

def require(value, message):
    if not value: raise RuntimeError(message)

def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ref(path): return {'path':str(path),'sha256':sha(path)}

def verify_refs(report):
    references=report.get('evidence')
    require(isinstance(references,list) and references,'independent audit lacks evidence references')
    for item in references:
        require(sha(item['path'])==item['sha256'],'independent evidence changed: '+item['path'])
    return {Path(item['path']).resolve():item['sha256'] for item in references}

def prepare(args, manifest):
    require(manifest['run_dir']==str(PREVIOUS) and manifest['state']=='parked_for_restart','restart predecessor changed')
    request=manifest['restart_request']
    require(request['consumed'] is False and request['duration_seconds']==7200,'explicit fresh request unavailable')
    require(not args.run_dir.exists() and not args.output.exists(),'new run and admission directories must be absent')
    original=read(PREVIOUS/'configuration.json');candidate=read(CONFIG)
    require({k:v for k,v in candidate.items() if k!='trajectory_evidence'}==original,'change exceeds optional recorder')
    require(candidate['trajectory_evidence'].get('enabled') is True,'recorder is disabled')
    state=read(PREVIOUS/'status.json');durable=state['durable_checkpoint'];counters=durable['learner_counters']
    require(counters['policy_version']==244 and sha(RESUME)==durable['sha256']==sha(state['last_checkpoint']),
            'completed policy244 checkpoint changed')
    native_path=args.native/'report.json';native=read(native_path)
    require(native.get('passed') is True and not native.get('error_type') and not native.get('cleanup_error_type'),
            'native canary failed')
    episodes=native.get('episodes',[])
    require(len(episodes)==3 and all(e.get('passed') is True and not e.get('failures')
        and e.get('metrics',{}).get('halt_confirmed') is True and e['metrics'].get('transitions',0)>=100
        for e in episodes),'three passed complete native collections are required')
    total=sum(e['metrics']['transitions'] for e in episodes)
    require(native.get('config_sha256')==sha(CONFIG)==sha(args.native/'configuration.json')
        and native.get('checkpoint_sha256')==sha(RESUME)
        and native.get('calibration_sha256')==sha(candidate['race_calibration']), 'native input identities differ')
    expected=[counters[k] for k in ('policy_version','optimizer_steps','transitions_processed')]
    require(native.get('initial_counters')==native.get('final_counters')==expected and native.get('optimizer_updates')==0,
            'native learner changed')
    require(native.get('torch_threads')==1 and native.get('cpu_runtime_environment')==
        {'OMP_WAIT_POLICY':'PASSIVE','KMP_BLOCKTIME':'0'}
        and native.get('learner_configuration',{}).get('effective_ppo')==candidate['ppo'], 'native runtime/PPO differs')
    native_audit=read(args.native/'independent-native-summary.json')
    require(native_audit.get('passed') is True and native_audit.get('transitions')==total
        and native_audit.get('expected_action_lease_seconds')==.25,'independent native audit failed')
    native_refs=verify_refs(native_audit)
    require(native_refs.get(native_path.resolve())==sha(native_path),'native audit is for another report')
    reward=read(args.native/'independent-reward-audit.json')
    require(reward.get('passed') is True and reward.get('fully_verified') is True
        and reward.get('snapshot_transitions')==total and reward.get('component_audit',{}).get('passed') is True,
        'independent reward audit failed')
    archive=read(args.archive_audit)
    require(archive.get('kind')=='independent_native_trajectory_archive_audit'
        and archive.get('passed') is True and archive.get('acquisition_integrity',{}).get('passed') is True
        and archive.get('native_timing_and_reward',{}).get('passed') is True,'trajectory acquisition audit failed')
    archive_refs=verify_refs(archive)
    require(archive_refs.get(native_path.resolve())==sha(native_path),'trajectory audit is for another report')
    checked_sources={
        'scripts/hcr_monitor/launch_recovered_training.py':'b9b3e80f2d31416e90ac1f711cd66c0a23a59d8774085b1db9809f6cffb86f39',
        'tests/test_completed_window_restart.py':'e58322308197ca73bb0a10f0c7e1dad94d07177b7944ca5e0c0f174a9728e4a8',
        'artifacts/native-session-002/test_recovery_cleanup_evidence.py':'7382690106bf768ca1095f24f278a8a1d73b059962c5ff576206b874e4d913e1'}
    require(sha(args.focused_xml)=='ea5ef2bea6fe90a74390c8f38ddfbf1678008cc331f603d45738af9036ef2721'
        and all(sha(p)==digest for p,digest in checked_sources.items()),'frozen launcher test/source identity changed')
    suites=list(ET.parse(args.focused_xml).getroot().iter('testsuite'))
    require(sum(int(s.get('tests','0')) for s in suites)==187
        and all(not int(s.get('errors','0')) and not int(s.get('failures','0')) for s in suites), 'launcher checks failed')
    helpers=runpy.run_path(str(BASE/'prepare_10hz_admission.py'),run_name='evidence_restart_helpers')
    sources=helpers['source_map'](Path(candidate['race_calibration']))
    for path in (Path(__file__).resolve().relative_to(ROOT),args.focused_xml,
                 Path('tests/test_completed_window_restart.py'),
                 Path('artifacts/native-session-002/test_recovery_cleanup_evidence.py'),
                 Path('artifacts/pipeline-repair-20261122/vehicle-upgrade/verify_normal_completion_cleanup.py'),
                 Path('artifacts/pipeline-repair-20261122/trajectory-evidence-checks/audit_native_trajectory_archive.py')):
        sources[str(path)]=sha(path)
    require(native['source_sha256']=={str(p):sha(p) for p in sorted(Path('src/dawn_rl').glob('*.py'))},
            'native source changed')
    evidence={'native':ref(native_path),'native_audit':ref(args.native/'independent-native-summary.json'),
        'reward_audit':ref(args.native/'independent-reward-audit.json'),'archive_audit':ref(args.archive_audit),
        'focused_checks':ref(args.focused_xml),'cleanup':ref(args.cleanup),'checkpoint':ref(RESUME)}
    common={'schema_version':1,'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'from_run_dir':str(PREVIOUS),'intended_next_run_dir':str(args.run_dir),
        'restart_request_id':request['id'],'evidence':evidence,'native_transitions':total,
        'scope':'Optional diagnostic recording only; same production rewards/model/PPO/timing and completed policy244.',
        'native_canary_is_not_policy_improvement':True,'failed_historical_reports_unchanged':True}
    diagnosis={**common,'kind':'missing_target_pixels_for_hill_reward_diagnosis'}
    repair={**common,'kind':'bounded_optional_source_aligned_trajectory_recording','source_sha256':sources,'config_sha256':sha(CONFIG)}
    checks={**common,'kind':'hash_bound_evidence_recorder_native_admission','source_sha256':sources,'config_sha256':sha(CONFIG),
        'checks':[{'name':name,'status':'passed'} for name in (
            'Only optional evidence configuration differs from completed027',
            'Three complete native no-learning collections preserve policy244 and single-thread runtime',
            'Independent histories clocks leases cadence and reward replay pass on exact native evidence',
            'Independent crop acquisition audit passes with target coverage limitations explicit',
            '187 focused launcher checks pass and sources are frozen')]}
    updated=copy.deepcopy(manifest)
    updated['config']=str(CONFIG)
    approval={'kind':'user_requested_completed_window_restart','from_run_dir':str(PREVIOUS),'consumed':False,
        'restart_request_id':request['id'],'status_sha256':sha(PREVIOUS/'status.json'),
        'events_sha256':sha(PREVIOUS/'events.jsonl'),'config_sha256':sha(CONFIG),'source_sha256':sources,
        'native_report_file':str(native_path),'cleanup_evidence_file':str(args.cleanup),
        'diagnosis_file':str(args.output/'diagnosis.json'),'repair_report':str(args.output/'repair-report.json'),
        'check_report':str(args.output/'checks.json')}
    payloads={args.output/name:value for name,value in [('diagnosis.json',diagnosis),('repair-report.json',repair),('checks.json',checks)]}
    encoded={p:(json.dumps(v,indent=2)+'\n').encode() for p,v in payloads.items()}
    approval['evidence_sha256']={key:hashlib.sha256(encoded[Path(approval[key])]).hexdigest()
        for key in ('diagnosis_file','repair_report','check_report')}
    approval['evidence_sha256'].update(native_report_file=sha(native_path),cleanup_evidence_file=sha(args.cleanup))
    updated['recovery_validation']=approval
    validator=runpy.run_path('scripts/hcr_monitor/launch_recovered_training.py',run_name='completed_restart_validation')
    validator['_validate_completed_window_restart'](updated,PREVIOUS,state,RESUME,sha(CONFIG))
    settings=validator['_runtime_settings'](updated)
    require(settings['max_updates']==1000 and settings['torch_threads']==1 and updated['max_collection_retries']==0,
            'main runtime limits changed')
    return updated,encoded,validator,{'passed':True,'applied':False,'next_run':str(args.run_dir),
        'native_collections':len(episodes),'native_transitions':total,'resume_policy':244,'new_window_consumed':False}

def main():
    os.chdir(ROOT)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path,default=BASE/'native-10hz-evidence-001')
    parser.add_argument('--archive-audit',type=Path,default=BASE/'trajectory-evidence-checks/native-canary-audit-001/report.json')
    parser.add_argument('--focused-xml',type=Path,default=BASE/'completed-window-restart-checks.xml')
    parser.add_argument('--cleanup',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=BASE/'admission-evidence-main028')
    parser.add_argument('--run-dir',type=Path,default=Path('artifacts/hcr-10hz-028'))
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    with MANIFEST.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        before=MANIFEST.read_bytes();updated,payloads,validator,result=prepare(args,json.loads(before))
        require(MANIFEST.read_bytes()==before,'manifest changed during evidence check')
        if args.apply:
            args.output.mkdir(parents=True,exist_ok=False)
            for path,raw in payloads.items():path.write_bytes(raw)
            validator['_preflight'](updated,args.run_dir,RESUME,new_window=True)
            validator['_atomic_write_manifest'](MANIFEST,updated)
            result['applied']=True
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
