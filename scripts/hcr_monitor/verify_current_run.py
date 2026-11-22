"""Read-only low-cost monitoring report; no model import or device actions."""
import json,pathlib,datetime,subprocess,collections,math,runpy
m=json.loads(pathlib.Path('artifacts/native-session-002/active-monitor.json').read_text());r=pathlib.Path(m['run_dir']);now=datetime.datetime.now(datetime.timezone.utc)
cmd=subprocess.run(['ps','-p',str(m['pid']),'-o','pid=,etime=,stat=,%cpu=,rss=,command='],capture_output=True,text=True).stdout.strip()
out={'verified_at_utc':now.isoformat(),'run_dir':str(r),'pid':m['pid'],'process_matches':runpy.run_path(str(pathlib.Path(__file__).with_name('watch_training_deadline.py')))['matches'](m)[0],'process':cmd,'absolute_stop':m['monitor_stop_after_utc']}
for name in ('status.json','validation.json','launch-error.json'):
 p=r/name
 if not p.exists():continue
 d=json.loads(p.read_text())
 if name=='status.json':out.update(status=d['status'],updates_completed=d.get('updates_completed'),transitions_collected=d.get('transitions_collected'),learner_counters=d.get('learner_counters'),last_rollout=d.get('last_rollout'),last_update=d.get('last_update'),status_age_seconds=(now-datetime.datetime.fromtimestamp(p.stat().st_mtime,datetime.timezone.utc)).total_seconds())
 if name=='validation.json':out['validation']={k:d[k] for k in ('passed','failures','measurements')}
 if name=='launch-error.json':out['error']={k:v for k,v in d.items() if k!='environment_diagnostics'};out['environment_failure']={k:v for k,v in d.get('environment_diagnostics',{}).items() if k!='recent_frames'}
p=r/'events.jsonl'
if p.exists():
 events=[json.loads(line) for line in p.read_text().splitlines() if line];ts=[x for x in events if x['event']=='transition'];updates=[x for x in events if x['event']=='update_completed'];out['event_counts']=dict(collections.Counter(x['event'] for x in events))
 out['audit']={'transitions':len(ts),'invalid_decision_histories':sum(t.get('decision_history_valid_frames')!=4 for t in ts),'invalid_nonterminal_outcomes':sum(t.get('outcome_history_valid_frames')!=4 for t in ts if not t['terminated']),'max_lease_expirations':max((t.get('lease_expirations') or 0 for t in ts),default=0),'crossed_stream_epochs':sum(t.get('decision_stream_epoch')!=t.get('outcome_stream_epoch') for t in ts),'stream_epochs':sorted(set(t['decision_stream_epoch'] for t in ts if 'decision_stream_epoch' in t)),'terminal_transitions':sum(t['terminated'] for t in ts),'rewards_finite':all(math.isfinite(t['reward']) for t in ts),'measured_rewards':sum(t['reward'] for t in ts),'max_measured_distance':max((t['distance_m'] for t in ts if t.get('distance_m') is not None),default=None)}
 out['recent_updates']=[{k:x.get(k) for k in ('policy_version','rollout_steps','episode_return','termination_reason','stream_epoch','approx_kl','entropy')} for x in updates[-3:]]
p=r/'checkpoint-latest.pt'
if p.exists():out['checkpoint']={'path':str(p),'bytes':p.stat().st_size,'mtime_utc':datetime.datetime.fromtimestamp(p.stat().st_mtime,datetime.timezone.utc).isoformat()}
print(json.dumps(out,indent=2))
