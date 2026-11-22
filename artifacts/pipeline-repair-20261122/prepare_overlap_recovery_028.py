"""Hash-bound same-window028→029 mechanical recovery; never starts training."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('artifacts/pipeline-repair-20261122')
RUN = Path('artifacts/hcr-10hz-028')
NEXT = Path('artifacts/hcr-10hz-029')
NATIVE = BASE/'native-overlap-028-002'
OUT = BASE/'admission-overlap-main029'
MANIFEST = Path('artifacts/native-session-002/active-monitor.json')
CHECKPOINT = RUN/'checkpoint-preserved-policy-264.pt'
CONFIG = Path('configs/hcr-live-10hz-visual-v5-evidence.json')
WINDOW = '20261122T141249783082Z'
CUTOFF = '2026-11-22T16:12:49.783082+00:00'


def require(value, reason):
    if not value:
        raise RuntimeError('Overlap recovery rejected: '+reason)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ref(path):
    return {'path':str(path), 'sha256':sha(path)}


def verify_ref(value):
    require(isinstance(value,dict) and sha(value['path'])==value['sha256'], 'evidence reference changed')
    return Path(value['path']).resolve()


def encoded(value):
    return json.dumps(value, indent=2, allow_nan=False)+'\n'


def xml_pass(path, count):
    suites=list(ET.parse(path).getroot().iter('testsuite'))
    require(sum(int(s.get('tests',0)) for s in suites)==count and all(
        int(s.get(k,0))==0 for s in suites for k in ('failures','errors','skipped')), 'focused checks: '+str(path))
    return {**ref(path),'passed_checks':count}


def main():
    os.chdir(ROOT)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cleanup',type=Path,required=True)
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    with MANIFEST.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        manifest=read(MANIFEST)
        require(manifest['run_dir']==str(RUN) and manifest['state']=='failed', 'predecessor differs')
        require(manifest['window_id']==WINDOW and manifest['monitor_stop_after_utc']==CUTOFF
                and datetime.now(timezone.utc)<datetime.fromisoformat(CUTOFF), 'fixed window differs/expired')
        require(not manifest.get('user_stop_requested') and not manifest.get('user_park_requested')
                and manifest.get('recovery_and_relaunch_permitted') is not False, 'user stop/park')
        require(not NEXT.exists() and not OUT.exists(), 'new directories must be absent')
        process=subprocess.run(['ps','-p',str(manifest['pid']),'-o','command='],capture_output=True,text=True)
        require(process.returncode==1 and not process.stdout.strip(), 'old trainer still present')
        state=read(RUN/'status.json');error=read(RUN/'launch-error.json');durable=state['durable_checkpoint']
        require(state['status']=='failed' and state['environment_closed'] is True
                and state['updates_completed']==20 and state['discarded_completed_steps']==126,
                'original failure/counters changed')
        require(durable['learner_counters']['policy_version']==264 and
                sha(CHECKPOINT)==durable['sha256']==sha(state['last_checkpoint']), 'completed checkpoint differs')
        require(manifest['config']==str(CONFIG) and sha(CONFIG)==sha(RUN/'configuration.json'),
                'mechanical recovery changes configuration')
        native=read(NATIVE/'report.json')
        require(native.get('passed') is True and native.get('completed_at_utc')
                and native.get('kind')=='native_pipeline_no_learning'
                and not native.get('error_type') and not native.get('cleanup_error_type')
                and not native.get('collection_failure')
                and native['optimizer_updates']==0 and native['initial_counters']==native['final_counters']
                ==[264,8375,101596] and native['checkpoint_sha256']==sha(CHECKPOINT)
                and native['config_sha256']==sha(CONFIG) and native['environment_closed'] is True,
                'native no-learning checkpoint/config/cleanup evidence differs')
        require(native['calibration_sha256']==sha(read(CONFIG)['race_calibration']), 'native calibration differs')
        require(len(native['episodes'])==3 and all(e['passed'] is True and not e['failures']
                and e['metrics']['halt_confirmed'] is True and e['metrics']['transitions']>=100
                for e in native['episodes']), 'three native collections did not pass')
        native_sources={str(p):sha(p) for p in sorted(Path('src/dawn_rl').glob('*.py'))}
        require(native['source_sha256']==native_sources, 'source map incomplete or changed after native')
        native_process=read(Path(str(NATIVE)+'-launch.json'))
        result=subprocess.run(['ps','-p',str(native_process['pid']),'-o','command='],capture_output=True,text=True)
        require(result.returncode==1 and not result.stdout.strip(), 'native process has not exited')
        transport=native.get('cleanup_transport_diagnostics',{})
        require(transport.get('failure_code') is None and all(transport.get(k) is v for k,v in (
            ('closed',True),('stop_requested',True),('bridge_alive',False),('guardian_alive',False))),
            'native workers did not exit cleanly')
        independent=read(NATIVE/'independent-native-summary.json')
        require(independent['passed'] is True and independent['error_count']==0
                and independent['optimizer_updates']==0 and independent['checkpoint_unchanged'] is True
                and independent['native_source_sha256']==native_sources
                and independent['canary']==str(NATIVE) and independent['expected_action_lease_seconds']==.25
                and independent['initial_counters']==independent['final_counters']==native['initial_counters']
                and independent['environment_closed'] is True and independent['transport_cleanup']==transport
                and independent['transitions']==sum(e['metrics']['transitions'] for e in native['episodes']),
                'independent native audit did not pass')
        bound={verify_ref(v) for v in independent['evidence']}
        require({(NATIVE/'report.json').resolve(),(NATIVE/'configuration.json').resolve(),
                 CHECKPOINT.resolve(),Path(read(CONFIG)['race_calibration']).resolve()}<=bound,
                'independent audit does not bind actual native report/config/checkpoint/calibration')
        require({p.resolve() for p in NATIVE.glob('transitions-*.jsonl')}<=bound
                and len(list(NATIVE.glob('transitions-*.jsonl')))==3, 'native transition evidence incomplete')
        verify_ref(independent['reward_audit'])
        reward_audit=read(independent['reward_audit']['path'])
        require(reward_audit['passed'] is True and reward_audit['fully_verified'] is True
                and reward_audit['snapshot_transitions']==independent['transitions'], 'reward audit incomplete')
        require(independent.get('audit_source_sha256') and all(sha(p)==h for p,h in
                independent['audit_source_sha256'].items()), 'auditor source changed')
        cleanup=read(args.cleanup)
        observed=datetime.fromisoformat(cleanup['observed_at_utc'])
        require(datetime.fromisoformat(native['completed_at_utc'])<=observed<=datetime.now(timezone.utc)
                and (datetime.now(timezone.utc)-observed).total_seconds()<120
                and cleanup['status_sha256']==sha(RUN/'status.json')
                and cleanup['launch_error_sha256']==sha(RUN/'launch-error.json')
                and cleanup['trainer_command_absent'] is True and not cleanup.get('verification_error')
                and len(cleanup['release']['acknowledgements'])==3
                and cleanup['stopped_state']['recognized'] is True, 'fresh release/stopped evidence differs')
        require(cleanup.get('kind')=='post_failure_cleanup' and cleanup.get('from_run_dir')==str(RUN)
                and all(cleanup.get(k)==manifest.get(k) for k in ('pid','process_command_marker','window_id','monitor_stop_after_utc'))
                and cleanup['checkpoint']['sha256']==sha(CHECKPOINT)
                and cleanup['checkpoint']['policy_version']==264
                and cleanup['transport_cleanup']==error['cleanup_transport_diagnostics'], 'cleanup identity differs')
        release=cleanup['release'];timeout=read(CONFIG)['transport'].get('rpc_timeout_seconds',.02)
        require(release['operation']=='release_all' and release['contacts']==[0,1,2]
                and release['pressure']==0 and release['rpc_timeout_seconds']==timeout, 'release operation differs')
        last=datetime.fromisoformat(native['completed_at_utc'])
        for ack in release['acknowledgements']:
            start=datetime.fromisoformat(ack['started_at_utc']);end=datetime.fromisoformat(ack['completed_at_utc'])
            elapsed=ack['elapsed_seconds']
            require(ack['acknowledged'] is True and type(elapsed) in (float,int) and math.isfinite(elapsed)
                    and 0<=elapsed<=timeout and last<=start<=end<=observed, 'release ACK invalid/stale')
            last=end
        stopped_ref=cleanup['stopped_state'];stopped_path=Path(stopped_ref['evidence_file'])
        require(sha(stopped_path)==stopped_ref['evidence_sha256'], 'stopped evidence changed')
        stopped=read(stopped_path)
        require(stopped['recognized'] is True and stopped['state']==stopped_ref['state']
                and stopped['calibration_sha256']==sha(read(CONFIG)['race_calibration'])
                and sha(stopped['image_path'])==stopped['image_sha256'] and len(stopped['samples'])==30,
                'stopped pixels/calibration/samples differ')
        sequence=-1
        for sample in stopped['samples']:
            captured=datetime.fromisoformat(sample['captured_at_utc'])
            require(sample['state'] in ('terminal','paused','ready','menu')
                    and sample.get('terminal_reason') not in ('revive_prompt','revive_prompt_obscured')
                    and sample['sequence_id']>sequence and last<captured<=observed, 'stopped samples invalid')
            last=captured;sequence=sample['sequence_id']
        require((observed-last).total_seconds()<=30, 'final stopped frame stale')
        focused=[xml_pass(BASE/'overlap-028-focused-v2-final.xml',506),
                 xml_pass(BASE/'overlap-028-focused-v2/checks.xml',49)]
        receipt=read(BASE/'overlap-028-focused-v2/receipt.json')
        # The receipt is independently generated; bind every declared source map.
        require(receipt.get('passed') is True and receipt.get('source_unchanged_during_checks') is True,
                'focused receipt failed or source changed during checks')
        require(receipt.get('source_sha256_before') and receipt['source_sha256_before']==receipt['source_sha256_after']
                and {'src/dawn_rl/live_env.py','src/dawn_rl/live_training.py','src/dawn_rl/visual_reward.py',
                     'src/dawn_rl/visual_measurement_worker.py','src/dawn_rl/policy.py'}<=receipt['source_sha256_before'].keys(),
                'focused source coverage missing')
        for item in receipt['artifacts']:verify_ref(item)
        for name in ('source_sha256_before','source_sha256_after'):
            if isinstance(receipt.get(name),dict):
                require(all(sha(p)==h for p,h in receipt[name].items()), 'focused receipt source changed')
        paths=set(Path('src/dawn_rl').rglob('*.py'))|set(Path('scripts/hcr_monitor').glob('*.py'))
        paths.update(Path('artifacts/native-session-002')/(n+'.py') for n in (
            'launch_recovered_training','watch_training_deadline','record_monitor_verification','verify_current_run'))
        paths.update([CONFIG,Path(read(CONFIG)['race_calibration']),Path('scripts/native_pipeline_probe.py'),
                      Path(__file__).relative_to(ROOT)])
        sources={str(p):sha(p) for p in sorted(paths)}
        sources.update(receipt['source_sha256_after'])
        sources.update(independent['audit_source_sha256'])
        # Generic preflight rechecks this map at both --check and launch.
        # Include immutable nested evidence, not just the outer JSON receipts.
        immutable=[*(Path(v['path']) for v in independent['evidence']),
                   Path(independent['reward_audit']['path']),
                   *(Path(v['path']) for v in receipt['artifacts']),
                   BASE/'overlap-028-focused-v2/receipt.json', BASE/'overlap-028-focused-v2-final.xml',
                   BASE/'overlap-028-review-v2.json', NATIVE/'independent-native-summary.json',
                   RUN/'independent-action-slot-audit.json', RUN/'status.json', RUN/'events.jsonl', RUN/'launch-error.json',
                   args.cleanup, stopped_path, Path(stopped['image_path']),
                   BASE/'native-overlap-028-001/report.json', BASE/'native-overlap-028-001/guard-placement-diagnosis.json',
                   BASE/'overlap-028-existing-checks.xml',BASE/'overlap-028-baseline-known-failures.xml']
        sources.update({str(p):sha(p) for p in immutable})
        diagnosis=ref(RUN/'independent-action-slot-audit.json')
        review=ref(BASE/'overlap-028-review-v2.json')
        require(all(sha(p)==h for p,h in read(review['path'])['source_sha256'].items()), 'review source changed')
        repair={'kind':'same_frame_computation_overlap','source_sha256':sources,'config_sha256':sha(CONFIG),
            'diagnosis':diagnosis,'review':review,'focused':focused,'native':ref(NATIVE/'report.json'),
            'independent_native_audit':ref(NATIVE/'independent-native-summary.json'),'cleanup':ref(args.cleanup),
            'changes':['Overlap pure same-frame fuel/pose measurement and model forward; defer reward commit and categorical RNG until join.',
                       'Reuse identical wheel radius/ray products without changing pose outputs.'],
            'limitations':['Upstream latency burst cause remains unproven; this reduces measured sequential processing work, not all host jitter.',
                           'Original028 remains failed;126partial rows untrained. Native canary is not a two-hour success.',
                           'Nativeoverlap001 remains failed: a duplicate post-forward input-age check rejected validly admitted inference;180partial native rows are untrained. Placement corrected without threshold changes.',
                           'Fourteen older assertions fail identically at originalHEAD and candidate; retained separately.'],
            'retained_baseline_reports':[ref(BASE/'overlap-028-existing-checks.xml'),ref(BASE/'overlap-028-baseline-known-failures.xml')]}
        checks={'config_sha256':sha(CONFIG),'source_sha256':sources,'focused':focused,
                'checks':[{'name':n,'status':'passed'} for n in (
                    '506 focused existing/policy/pose/profile checks, with14 proven pre-existing failures excluded explicitly',
                    '49 source/worker/reward/RNG/truncation overlap regressions',
                    'three same-config no-learning native collections and independent timing/reward audit',
                    'exact completed264checkpoint and fresh stopped-state release')],
                'native':repair['native'],'independent_native_audit':repair['independent_native_audit'],
                'limitations':repair['limitations'],'retained_baseline_reports':repair['retained_baseline_reports']}
        contents={'diagnosis.json':encoded({'original':diagnosis,'immediate_cause':'Serialized visual measurement and forward exceeded remaining next-action slot; see exact retained timeline.'}),
                  'repair-report.json':encoded(repair),'checks.json':encoded(checks)}
        approval={'kind':'same_frame_computation_overlap','from_run_dir':str(RUN),'consumed':False,
                  'config_sha256':sha(CONFIG),'source_sha256':sources,'cleanup_evidence_file':str(args.cleanup),
                  'native_report_file':str(NATIVE/'report.json')}
        mapping={'diagnosis_file':'diagnosis.json','repair_report':'repair-report.json','check_report':'checks.json'}
        approval.update({k:str(OUT/v) for k,v in mapping.items()})
        approval['evidence_sha256']={k:hashlib.sha256(contents[v].encode()).hexdigest() for k,v in mapping.items()}
        if args.apply:
            OUT.mkdir()
            for name,content in contents.items():(OUT/name).write_text(content)
            (OUT/'previous-approval.json').write_text(encoded(manifest.get('recovery_validation',{})))
            manifest['recovery_validation']=approval
            manifest['mechanical_repair_in_progress'].update(phase='validated_ready_for_generic_recovery')
            fd,name=tempfile.mkstemp(dir=MANIFEST.parent,prefix=MANIFEST.name+'.')
            with os.fdopen(fd,'w') as output:
                output.write(encoded(manifest));output.flush();os.fsync(output.fileno())
            os.replace(name,MANIFEST)
        print(encoded({'passed':True,'applied':args.apply,'next_run':str(NEXT),'checkpoint':str(CHECKPOINT),
                       'fixed_cutoff':CUTOFF,'remaining_seconds':(datetime.fromisoformat(CUTOFF)-datetime.now(timezone.utc)).total_seconds()}))


if __name__=='__main__':
    main()
