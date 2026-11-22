"""Replay new shaping against retained scalar evidence; no new pixel inference."""
import json, hashlib, sys
from pathlib import Path
from dawn_rl.visual_reward import VisualRewardConfig, VisualRewardShaper
ROOT=Path(__file__).resolve().parents[3]
config=json.loads((ROOT/'configs/hcr-live-10hz-visual-v3.json').read_text())
paths=list((ROOT/'artifacts/pipeline-repair-20261122/native-10hz-stability-001').glob('transitions-*.jsonl'))
paths+=list((ROOT/'artifacts/pipeline-repair-20261122/native-10hz-trace-001').glob('transitions-*.jsonl'))
paths+=list((ROOT/'artifacts/pipeline-repair-20261122/native-10hz-trace-002').glob('transitions-*.jsonl'))
class EmptyRefuel:
 def reset(self): pass
 def update(self,*args,**kwargs): return None
results=[]
for path in sorted(paths):
 rows=[json.loads(line) for line in path.read_text().splitlines()]
 current={}
 s=VisualRewardShaper(VisualRewardConfig(**config['visual_reward']),fuel_estimator=lambda *_args,**_kw:{'accepted':False},pose_estimator=lambda *_args,**_kw:{'pose_accepted':current.get('body_angle_deg') is not None,'body_angle_deg':current.get('body_angle_deg')},refuel_tracker=EmptyRefuel())
 costs=[]
 for row in rows:
  current.clear();current.update(row.get('pre_terminal_visual_reward_evidence') or row)
  t=current.get('outcome_observation_captured_at');d=current.get('distance_m')
  late=row.get('late_terminal') is True
  s.observe(True,state='gameplay' if not row.get('terminated') or late else 'terminal',timestamp=t,sequence_id=current.get('outcome_source_sequence_id'),episode_id=0,stream_epoch=current.get('outcome_stream_epoch'),generation=current.get('outcome_observation_generation'),invalidations=current.get('outcome_history_invalidations'),distance_m=d,progress_deferred=row.get('pre_terminal_reward_deferred') if late else row.get('reward_deferred'),state_confident=current.get('visual_reward_suppressed')!='ineligible_frame')
  i=s.last_info
  if i['reward_topple_risk']<0: costs.append({'index':row['index'],'distance_m':d,'timestamp':t,'angle':current.get('body_angle_deg'),'cost':i['reward_topple_risk'],'confirmed':i['topple_risk_confirmed']})
 maxdist=max((r['distance_m'] for r in rows if isinstance(r.get('distance_m'),(int,float))),default=None)
 results.append({'file':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rows':len(rows),'maximum_measured_distance_m':maxdist,'total_new_cost':sum(x['cost'] for x in costs),'charges':costs,'crossing_390_430_cost':sum(x['cost'] for x in costs if x['distance_m'] is not None and 390<=x['distance_m']<=430)})
result={'kind':'offline_new_reward_scalar_replay','config_sha256':hashlib.sha256((ROOT/'configs/hcr-live-10hz-visual-v3.json').read_bytes()).hexdigest(),'visual_reward_sha256':hashlib.sha256((ROOT/'src/dawn_rl/visual_reward.py').read_bytes()).hexdigest(),'scope':'Retained accepted scalar angles/timestamps only; no independent pixel validation, no learning or native controls. Hypothetical new costs do not alter recorded old returns.','results':results}
(Path(__file__).parent/'topple-replay.json').write_text(json.dumps(result,indent=2)+'\n')
for r in results: print(r['file'],r['maximum_measured_distance_m'],round(r['total_new_cost'],5),len(r['charges']),'crossing',round(r['crossing_390_430_cost'],5))
