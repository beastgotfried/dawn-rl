"""Persist evidence-bound review work; never signal, train, tune, or use a device.

State edits by the supervising agent must hold reward-loop-state.lock too.
A pending review requires an explicit evidence-bound disposition. Candidate
admission, completed learning and measured benefit are separate states.
"""
import copy
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'artifacts/pipeline-repair-20261122'
MANIFEST=ROOT/'artifacts/native-session-002/active-monitor.json'
STATE=BASE/'reward-loop-state.json'
NEGATIVE={'descriptive_decline_in_disjoint_cohorts','descriptive_stagnation_in_disjoint_cohorts'}
FAILED={'failed','startup_validation_failed','failed_recovery_blocked','failed_startup_validation'}
PARKED={'parked','parked_user_stop','parked_for_analysis','parked_for_restart','user_stopped','stopped_by_user'}
DISPOSITIONS={'diagnosis_completed_candidate_linked','no_change_after_diagnosis','deferred_until_window_end'}
TERMINAL_CANDIDATES={'applied','rejected','stale'}


def sha(raw): return hashlib.sha256(raw).hexdigest()

def canonical(value): return json.dumps(value,sort_keys=True,separators=(',',':')).encode()

def parse_time(value):
    result=datetime.datetime.fromisoformat(value)
    if result.tzinfo is None or result.utcoffset() is None: raise ValueError('Timezone required')
    return result


def reference(path):
    path=Path(path);path=path if path.is_absolute() else ROOT/path
    if not path.is_file(): raise ValueError('Evidence file absent')
    raw=path.read_bytes()
    if not raw: raise ValueError('Evidence file empty')
    try: label=str(path.relative_to(ROOT))
    except ValueError: label=str(path)
    return {'path':label,'sha256':sha(raw)}


def verify_references(refs):
    if not isinstance(refs,list) or not refs: return False
    try: return all(isinstance(ref,dict) and reference(ref['path'])['sha256']==ref.get('sha256') for ref in refs)
    except (OSError,KeyError,TypeError,ValueError): return False


def atomic_write(path,contents):
    path.parent.mkdir(parents=True,exist_ok=True)
    descriptor,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(descriptor,'w') as output:
            output.write(contents);output.flush();os.fsync(output.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name): os.unlink(name)


def review_id(window,fingerprint,count,cohort=None):
    # Keep historical IDs unchanged; new reviews additionally bind physics.
    return sha(canonical([window,fingerprint,count] if cohort is None else [window,fingerprint,cohort,count]))[:24]


def review_cohort(record):
    return record.get('cohort_fingerprint') or 'legacy-config:'+str(record.get('configuration_fingerprint'))


def user_stop(manifest):
    status=manifest.get('state','unknown')
    return (status in PARKED or status.startswith('parked_')
            or manifest.get('user_stop_requested') is True or manifest.get('user_park_requested') is True
            or manifest.get('recovery_and_relaunch_permitted') is False
            or (isinstance(manifest.get('user_stop'),dict)
                and manifest['user_stop'].get('recovery_and_relaunch_permitted') is False))


def reconcile_candidate(state,manifest,summary,now):
    candidate=state.get('pending_candidate')
    if not isinstance(candidate,dict) or not candidate: return None
    candidate=copy.deepcopy(candidate)
    previous_fingerprint=state.get('current_configuration_fingerprint')
    candidate.setdefault('source_configuration_fingerprint',previous_fingerprint)
    candidate.setdefault('source_run',state.get('current_run'))
    candidate.setdefault('source_operating_condition_id',state.get('current_operating_condition_id'))
    candidate.setdefault('source_cohort_fingerprint',state.get('current_cohort_fingerprint'))
    candidate.setdefault('window_id',manifest['window_id'])
    active=summary['cohort_comparison']['configuration_fingerprint']
    active_condition=summary['cohort_comparison'].get('operating_condition_id')
    if candidate.get('source_operating_condition_id') not in (None,active_condition):
        candidate.update(status='stale',disposition_reason='Operating condition changed after reward candidate binding')
    if candidate.get('window_id')!=manifest['window_id']:
        candidate.update(status='stale',disposition_reason='Candidate belongs to another fixed window')
    if candidate.get('status') not in {'rejected','stale'}:
        try:
            path=Path(candidate['config']);path=path if path.is_absolute() else ROOT/path
            raw=path.read_bytes();fingerprint=sha(canonical(json.loads(raw)))
            if candidate.get('configuration_sha256') not in (None,sha(raw)):
                candidate.update(status='stale',disposition_reason='Candidate configuration changed after binding')
            else:
                candidate.setdefault('configuration_sha256',sha(raw))
                candidate.setdefault('configuration_fingerprint',fingerprint)
        except (OSError,KeyError,ValueError,TypeError):
            candidate.update(status='stale',disposition_reason='Candidate configuration is unavailable/invalid')
    if candidate.get('status') not in {'rejected','stale'}:
        target=candidate['configuration_fingerprint'];origin=candidate.get('source_configuration_fingerprint')
        if active==target and manifest['run_dir']!=candidate.get('source_run'):
            completed=[e for e in summary['episodes'] if e['run']==manifest['run_dir']
                       and e['configuration_fingerprint']==target and e.get('checkpointed_update') is True]
            candidate['admitted_run']=manifest['run_dir']
            candidate['admitted_configuration_identity']=summary.get('active_configuration')
            if completed:
                candidate.update(status='applied',applied_at_utc=now.isoformat(),applied_run=manifest['run_dir'],
                                 completed_checkpointed_updates=len(completed),
                                 application_scope='At least one checkpointed update uses this reward version; no performance-benefit claim')
            elif manifest.get('state') in FAILED:
                candidate.update(status='admitted_startup_failed',application_scope='Configuration admitted; zero completed updates and mechanical failure requires separate diagnosis')
            else:
                candidate.update(status='admitted_no_updates',application_scope='Configuration admitted; no completed update yet')
        elif active is not None and active not in (origin,target):
            candidate.update(status='stale',disposition_reason='Active configuration matches neither candidate source nor target')
    if candidate.get('status') in TERMINAL_CANDIDATES:
        archive=state.setdefault('candidate_history',[])
        if not any(c.get('revision_id')==candidate.get('revision_id') and c.get('status')==candidate['status'] for c in archive):
            archive.append(candidate)
        state['pending_candidate']=None
    else:
        state['pending_candidate']=candidate
    return candidate


def evaluate(manifest,summary,previous,now,*,verify_refs=verify_references):
    """Pure state transition except supplied evidence-reference validation."""
    state=copy.deepcopy(previous);snapshots=[]
    window=manifest['window_id']
    if state.get('window_id') not in (None,window): raise ValueError('Reward loop belongs to another fixed window')
    if summary.get('window_id')!=window or summary.get('active_run')!=manifest['run_dir']:
        raise ValueError('Watcher snapshot is for another manifest run/window')
    cutoff=parse_time(manifest['monitor_stop_after_utc']);remaining=(cutoff-now).total_seconds()
    comparison=summary['cohort_comparison'];fingerprint=comparison['configuration_fingerprint'];count=comparison['terminal_count']
    cohort=review_cohort(comparison);condition=comparison.get('operating_condition_id')
    reviews=state.setdefault('reviews',[]);dispositions=state.setdefault('review_dispositions',[])
    candidate=reconcile_candidate(state,manifest,summary,now)
    resolved={item.get('review_id') for item in dispositions}
    pending=state.get('pending_review')
    # Migrate retained review history without claiming an unperformed diagnosis.
    if not pending:
        for old in reviews:
            rid=old.get('review_id') or review_id(window,old['configuration_fingerprint'],old['terminal_count'])
            if rid not in resolved:
                pending={**copy.deepcopy(old),'review_id':rid,'window_id':window,'status':'pending',
                         'restored_from_retained_review':True}
                break
    if (pending and candidate and pending.get('configuration_fingerprint')==candidate.get('source_configuration_fingerprint')
            and review_cohort(pending)==(candidate.get('source_cohort_fingerprint') or 'legacy-config:'+str(candidate.get('source_configuration_fingerprint')))):
        pending['status']='linked_candidate';pending['linked_candidate_revision_id']=candidate.get('revision_id')
        pending['linked_candidate_status']=candidate.get('status')
        if not pending.get('diagnosis_evidence'):
            refs=[]
            for path in candidate.get('source_evidence',[]):
                try: refs.append(reference(path))
                except (OSError,ValueError,TypeError): pass
            pending['diagnosis_evidence']=refs
    if pending and pending.get('disposition'):
        disposition=pending['disposition']
        valid=(isinstance(disposition,dict) and disposition.get('kind') in DISPOSITIONS
               and verify_refs(disposition.get('evidence')))
        try: valid=valid and parse_time(disposition['recorded_at_utc'])<=now
        except (KeyError,TypeError,ValueError): valid=False
        if valid and disposition['kind']=='diagnosis_completed_candidate_linked':
            candidates=[c for c in [candidate,*state.get('candidate_history',[])] if isinstance(c,dict)]
            valid=any(c.get('revision_id')==disposition.get('candidate_revision_id')
                      and c.get('source_configuration_fingerprint')==pending['configuration_fingerprint']
                      and (c.get('source_cohort_fingerprint') or 'legacy-config:'+str(c.get('source_configuration_fingerprint')))==review_cohort(pending) for c in candidates)
        if valid:
            dispositions.append({'review_id':pending['review_id'],'configuration_fingerprint':pending['configuration_fingerprint'],
                                 'terminal_count':pending['terminal_count'],'cohort_fingerprint':pending.get('cohort_fingerprint'),
                                 'operating_condition_id':pending.get('operating_condition_id'),'disposition':copy.deepcopy(disposition),
                                 'acknowledged_at_utc':now.isoformat()})
            pending=None
        else: pending['disposition_error']='Invalid/unbound disposition; review remains pending'
    current_reviews=[r for r in reviews if r.get('configuration_fingerprint')==fingerprint and review_cohort(r)==cohort]
    last_count=max((r['terminal_count'] for r in current_reviews),default=0)
    since=count-last_count
    review_due=bool(fingerprint) and count>=10 and since>=10
    if review_due:
        rid=review_id(window,fingerprint,count,cohort)
        relative=Path('artifacts/pipeline-repair-20261122/learning-watch/reviews')/(rid+'.json')
        payload={'review_id':rid,'reviewed_at_utc':now.isoformat(),'window_id':window,
                 'configuration_fingerprint':fingerprint,'operating_condition_id':condition,
                 'cohort_fingerprint':comparison.get('cohort_fingerprint'),'terminal_count':count,'comparison':comparison,
                 'adversarial_diagnostics':summary['adversarial_diagnostics'],
                 'episodes':[e for e in summary['episodes'] if e['configuration_fingerprint']==fingerprint and review_cohort(e)==cohort],
                 'source_snapshots':summary.get('runs',[]),
                 'decision':'red_team_stagnation' if comparison['status'] in NEGATIVE else 'review_distance_gain_and_recurrent_failures'}
        content=json.dumps(payload,indent=2)+'\n'
        record={k:payload[k] for k in ('review_id','reviewed_at_utc','configuration_fingerprint','operating_condition_id','cohort_fingerprint','terminal_count','decision')}
        record.update(comparison_status=comparison['status'],file=str(relative),sha256=sha(content.encode()))
        reviews.append(record);snapshots.append((relative,content))
        if not pending: pending={**record,'window_id':window,'status':'pending'}
        since=0
    # Older outstanding reviews queue behind the current one; acknowledgement
    # never silently discards review work created while validation was underway.
    state['pending_review']=pending
    status=manifest.get('state','unknown');active_pending=state.get('pending_candidate')
    candidate_inflight=isinstance(active_pending,dict) and bool(active_pending)
    review_old=pending and (pending.get('configuration_fingerprint')!=fingerprint or review_cohort(pending)!=cohort)
    clean_stopped=(status=='stopped' and isinstance(active_pending,dict)
                   and active_pending.get('status') not in {'stale','rejected','admitted_startup_failed'})
    boundary_started=False
    if isinstance(active_pending,dict):
        try:
            started=parse_time(active_pending['boundary_started_at_utc'])
            boundary_started=started<=cutoff-datetime.timedelta(seconds=900)
        except (KeyError,TypeError,ValueError): pass
        # A consumed request is retained proof of already-initiated admission;
        # it is not permission to start another behavior revision late.
        request=manifest.get('planned_reward_revision_request') or {}
        boundary_started=boundary_started or (request.get('consumed') is True
            and request.get('window_id')==window
            and request.get('new_config_sha256')==active_pending.get('configuration_sha256'))
    if user_stop(manifest): action='respect_user_stop_no_relaunch'
    elif remaining<=0: action='finalize_window'
    elif status in FAILED or (isinstance(active_pending,dict) and active_pending.get('status')=='admitted_startup_failed'):
        action='diagnose_mechanical_failure'
    elif status in ('completed',): action='finalize_completed_run_no_automatic_behavior_revision'
    elif remaining<900:
        action='finish_pending_clean_validation_within_fixed_cutoff' if candidate_inflight and boundary_started and (clean_stopped or active_pending.get('admitted_run')) else 'measure_final_cohort_no_new_behavior_revision'
    elif candidate_inflight:
        action='monitor_admitted_candidate_startup' if active_pending.get('status')=='admitted_no_updates' else 'validate_pending_candidate_at_checkpoint_boundary'
    elif status=='stopped': action='inspect_stopped_state_no_automatic_relaunch'
    elif pending:
        action='acknowledge_previous_version_review' if review_old else ('red_team_stagnation' if pending.get('decision')=='red_team_stagnation' else 'review_distance_gain_and_recurrent_failures')
    elif fingerprint is None: action='await_active_configuration_evidence'
    else: action='continue_healthy_training_collect_more_evidence'
    state.update(schema_version=3,window_id=window,fixed_cutoff_utc=cutoff.isoformat(),updated_at_utc=now.isoformat(),
                 current_run=manifest['run_dir'],current_configuration_fingerprint=fingerprint,
                 current_operating_condition_id=condition,current_cohort_fingerprint=comparison.get('cohort_fingerprint'),
                 terminal_count=count,configuration_terminal_count=comparison.get('configuration_terminal_count',count),
                 checkpointed_updates=len(summary['episodes']),next_review_after_terminal_count=max(10,count-since+10),
                 current_action=action,remaining_seconds=remaining,
                 latest_evidence={'cohort_comparison':comparison,'boundary_counts':summary['boundary_counts']},
                 policy={'review_interval_terminal_episodes':10,'minimum_terminal_episodes_for_decline':20,
                         'no_new_behavior_revision_within_final_seconds':900,
                         'pending_clean_validation_may_finish_within_original_cutoff':True,
                         'review_requires_explicit_hash_bound_disposition':True,
                         'no_parameter_search_from_return_alone':True,
                         'admission_is_not_successful_learning_or_performance_improvement':True,
                         'script_controls_device_or_trainer':False})
    return state,snapshots


def main():
    BASE.mkdir(parents=True,exist_ok=True)
    # Manual and scheduled invocations share this lock. Keep publication paths
    # unique and atomic; watcher uses its own lock, always acquired after this.
    with STATE.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        for attempt in range(2):
            manifest=json.loads(MANIFEST.read_text())
            subprocess.run([sys.executable,str(BASE/'learning_watch.py')],check=True,cwd=ROOT,stdout=subprocess.DEVNULL)
            summary_path=BASE/'learning-watch/summary.json';raw=summary_path.read_bytes();summary=json.loads(raw)
            after=json.loads(MANIFEST.read_text())
            keys=('window_id','run_dir','monitor_stop_after_utc','state')
            if all(manifest.get(k)==after.get(k) for k in keys) and summary.get('window_id')==after['window_id'] and summary.get('active_run')==after['run_dir']:
                manifest=after;break
        else: raise RuntimeError('Manifest changed during watcher snapshot; no loop action published')
        old=json.loads(STATE.read_text()) if STATE.exists() else {}
        now=datetime.datetime.now(datetime.timezone.utc)
        state,snapshots=evaluate(manifest,summary,old,now)
        for relative,content in snapshots:
            path=ROOT/relative
            if path.exists():
                if path.read_text()!=content: raise RuntimeError('Immutable review snapshot conflict')
            else: atomic_write(path,content)
        state['latest_evidence'].update(file=str(summary_path.relative_to(ROOT)),sha256=sha(raw))
        atomic_write(STATE,json.dumps(state,indent=2)+'\n')
        print(json.dumps({'action':state['current_action'],'terminal_count':state['terminal_count'],
                          'checkpointed_updates':state['checkpointed_updates'],
                          'pending_review_id':(state.get('pending_review') or {}).get('review_id'),
                          'pending_candidate_status':(state.get('pending_candidate') or {}).get('status'),
                          'remaining_minutes':round(state['remaining_seconds']/60,1),'state':str(STATE.relative_to(ROOT))}))


if __name__=='__main__': main()
