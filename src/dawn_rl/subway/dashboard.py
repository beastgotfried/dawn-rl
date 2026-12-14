"""Read-only host dashboard for a Subway Surfers run: metrics and the agent's vision picture.

    python -m dawn_rl.subway.dashboard --run-dir artifacts/subway-dawn-ppo-005 --port 8777

It only reads files that the pipeline writes (events.jsonl, BC progress, test summaries,
the vision picture). Objective A mode reads native capture and perception progress instead.
It never talks to the emulator.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import time
from typing import Any

_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Dawn-RL Subway</title>
<style>
body{margin:0;background:#0c101c;color:#d2def5;font:14px ui-monospace,Menlo,monospace}
.wrap{display:flex;gap:16px;padding:16px;align-items:flex-start;flex-wrap:wrap}
.col{flex:1;min-width:420px}
img{width:360px;border:1px solid #33415a;border-radius:8px;background:#000;display:block}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-bottom:12px}
.tile{background:#182034;border:1px solid #33415a;border-radius:8px;padding:8px}
.tile b{display:block;font-size:20px;color:#fff;margin-top:2px}
.tile.wide{grid-column:span 4}.tile.wide b{font-size:15px}
h3{margin:14px 0 6px;font-size:13px;color:#8fa3c8;font-weight:600}
canvas{width:100%;height:190px;background:#111827;border:1px solid #33415a;border-radius:8px;display:block}
pre{background:#111827;border:1px solid #33415a;border-radius:8px;padding:8px;margin:0;white-space:pre-wrap;max-height:130px;overflow:auto}
.key span{margin-right:14px}.dot{display:inline-block;width:10px;height:10px;border-radius:5px;margin-right:4px}
small{color:#8fa3c8}
</style></head><body><div class="wrap">
<div><h3>WHAT THE AGENT SEES <small id="age"></small></h3><img id="vision" alt="no vision picture yet">
<div class="key" style="margin-top:8px"><span><i class="dot" style="background:#3cdc78"></i>open</span>
<span><i class="dot" style="background:#ff4646"></i>train</span><span><i class="dot" style="background:#ffd700"></i>J jump</span>
<span><i class="dot" style="background:#00dcff"></i>R roll</span><span><i class="dot" style="border:2px solid #ffaa00;width:6px;height:6px"></i>coins</span></div>
<small>White line: the lane the agent thinks it is in. Corner picture: the low-resolution input of the network.<br>The agent gets 60 frames per second and decides 10 times per second. This picture shows one frame per decision at most.</small></div>
<div class="col"><div class="tiles" id="tiles"></div>
<h3>SURVIVAL PER EPISODE (seconds) <small id="survkey"></small></h3><canvas id="surv"></canvas>
<h3>PPO UPDATES <small>entropy (green), explained variance (blue), KL x10 (orange)</small></h3><canvas id="ppo"></canvas>
<h3>BEHAVIOUR CLONING <small>validation accuracy (blue), accuracy on swipes only (yellow)</small></h3><canvas id="bc"></canvas>
<h3>PIPELINE LOG</h3><pre id="log"></pre></div></div>
<script>
const $=id=>document.getElementById(id);
function prep(c){const r=window.devicePixelRatio||1;c.width=c.clientWidth*r;c.height=c.clientHeight*r;const g=c.getContext('2d');g.scale(r,r);g.clearRect(0,0,c.clientWidth,c.clientHeight);g.font='11px ui-monospace,Menlo';return g}
function axes(g,c,lo,hi){const W=c.clientWidth,H=c.clientHeight;g.strokeStyle='#263248';g.fillStyle='#8fa3c8';for(let i=0;i<=4;i++){const y=10+(H-30)*i/4;g.beginPath();g.moveTo(40,y);g.lineTo(W-8,y);g.stroke();g.fillText((hi-(hi-lo)*i/4).toFixed(hi-lo<5?2:0),4,y+4)}
 return{x:(i,n)=>40+(W-48)*(n<=1?0.5:i/(n-1)),y:v=>10+(H-30)*(1-(Math.min(hi,Math.max(lo,v))-lo)/(hi-lo||1))}}
function line(g,m,vals,col,n){g.strokeStyle=col;g.lineWidth=2;g.beginPath();vals.forEach((v,i)=>{const X=m.x(i,n||vals.length),Y=m.y(v);i?g.lineTo(X,Y):g.moveTo(X,Y)});g.stroke();g.lineWidth=1}
function hline(g,c,m,v,col,label){g.strokeStyle=col;g.setLineDash([6,5]);g.beginPath();g.moveTo(40,m.y(v));g.lineTo(c.clientWidth-8,m.y(v));g.stroke();g.setLineDash([]);g.fillStyle=col;g.fillText(label+' '+v.toFixed(1),c.clientWidth-150,m.y(v)-4)}
function med(a){if(!a.length)return null;const s=[...a].sort((x,y)=>x-y),k=s.length>>1;return s.length%2?s[k]:(s[k-1]+s[k])/2}
function tile(k,v){return `<div class="tile">${k}<b>${v??'-'}</b></div>`}
async function tick(){let s;try{s=await (await fetch('/api/state')).json()}catch(e){return}
 const eps=s.ppo.episodes,src=eps.length?eps:s.test.episodes,sv=src.map(e=>e.survival_seconds),last=src[src.length-1]||{},up=s.ppo.updates,lu=up[up.length-1]||{};
 $('tiles').innerHTML=`<div class="tile wide">now<b>${s.phase}</b></div>`+tile(eps.length?'PPO episodes':'test episodes',src.length)+tile('mean survival',sv.length?(sv.reduce((a,b)=>a+b,0)/sv.length).toFixed(2)+' s':'-')+tile('best',sv.length?Math.max(...sv).toFixed(1)+' s':'-')
  +tile('policy version',lu.policy_version!=null?'v'+lu.policy_version:'-')+tile('env steps',src.reduce((a,e)=>a+e.steps,0))+tile('last score',last.score)+tile('last coins',last.coins);
 let c=$('surv'),g=prep(c),hi=Math.max(20,...sv,...s.baselines.map(b=>b.median))*1.1,m=axes(g,c,0,hi);
 s.baselines.forEach((b,i)=>hline(g,c,m,b.median,i?'#a78bfa':'#f87171',b.label+' median'));
 g.fillStyle='#5eead4';sv.forEach((v,i)=>{g.beginPath();g.arc(m.x(i,sv.length),m.y(v),2.5,0,7);g.fill()});
 line(g,m,sv.map((_,i)=>med(sv.slice(Math.max(0,i-19),i+1))),'#facc15');
 $('survkey').textContent=(eps.length?'PPO run':'checkpoint test')+' - dots: episodes, yellow: median of last 20';
 c=$('ppo');g=prep(c);m=axes(g,c,-0.2,1);if(up.length){line(g,m,up.map(u=>u.entropy),'#4ade80');line(g,m,up.map(u=>u.explained_variance_before),'#60a5fa');line(g,m,up.map(u=>10*(u.epoch_exact_kls.slice(-1)[0]||0)),'#fb923c')}else{g.fillStyle='#8fa3c8';g.fillText('no PPO update yet',60,40)}
 c=$('bc');g=prep(c);m=axes(g,c,0,1);const bc=s.bc;if(bc.length){const n=bc[0].epochs;line(g,m,bc.map(e=>e.val_accuracy),'#60a5fa',n);if(bc[0].val_non_noop_accuracy!=null)line(g,m,bc.map(e=>e.val_non_noop_accuracy),'#facc15',n);const e=bc[bc.length-1];g.fillStyle='#d2def5';g.fillText(`epoch ${e.epoch}/${e.epochs}  train loss ${e.train_loss}  val loss ${e.val_loss}  acc ${e.val_accuracy}  swipes ${e.val_non_noop_accuracy??'untested'}`,48,c.clientHeight-6)}else{g.fillStyle='#8fa3c8';g.fillText('no BC epoch finished yet',60,40)}
 $('log').textContent=s.pipeline_log.join('\\n');hasVision=s.vision_age_seconds!=null;$('age').textContent=s.vision_age_seconds==null?'(no picture yet)':s.vision_age_seconds>3?`(stale ${Math.round(s.vision_age_seconds)} s - no live run)`:'(live)'}
let hasVision=false;setInterval(tick,2000);tick();setInterval(()=>{if(hasVision)$('vision').src='/vision.jpg?'+Date.now()},100);
</script></body></html>"""


_PERCEPTION_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Objective A · Dawn-RL</title>
<style>
:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#0c101c;color:#d2def5;font:14px ui-monospace,Menlo,monospace}
main{max-width:1280px;margin:auto;padding:20px}header{display:flex;gap:16px;align-items:center;justify-content:space-between;flex-wrap:wrap}
h1{font-size:22px;margin:0 0 6px;color:#fff}h2{font-size:14px;color:#8fa3c8;margin:0 0 12px}p{line-height:1.5}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:14px;margin:14px 0}
.card{background:#141c2d;border:1px solid #33415a;border-radius:10px;padding:16px;margin-bottom:14px}.grid .card{margin:0}
.badge{border:1px solid #52617d;border-radius:999px;padding:8px 12px;font-weight:700}.badge.ok{color:#5eead4;border-color:#5eead4}.badge.stale{color:#facc15;border-color:#facc15}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:8px}.metric{background:#101726;padding:9px;border-radius:7px;color:#8fa3c8}
.metric b{display:block;color:#fff;font-size:18px;margin-top:4px}.notice{color:#a9bad8}.notice strong{color:#facc15}small{color:#8fa3c8;line-height:1.5}
canvas{width:100%;height:190px;background:#101726;border-radius:7px;display:block;margin-top:12px}.key{color:#8fa3c8;margin:6px 0}
.blue{color:#60a5fa}.green{color:#4ade80}img:not([hidden]){display:block;width:min(100%,480px);max-height:360px;object-fit:contain;background:#000;border-radius:7px}
.tablewrap{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:690px}th,td{text-align:right;padding:9px;border-bottom:1px solid #29364e}th:first-child,td:first-child{text-align:left}th{color:#8fa3c8}
pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:190px;overflow:auto;margin:0;color:#a9bad8}.empty{color:#8fa3c8}
@media(max-width:560px){main{padding:12px}.card{padding:12px}.metric b{font-size:16px}}
</style></head><body><main>
<header><div><h1>Objective A · Perception</h1><small>Android capture · Supervised visual model</small></div><div id="phaseKind" class="badge">WAITING</div></header>
<section class="card"><h2>ACTUAL PIPELINE PHASE</h2><div id="phaseText">No pipeline phase reported.</div><small id="phaseAge">No pipeline log available.</small></section>
<div class="grid"><section class="card"><h2>NATIVE CAPTURE</h2><div class="metrics">
<div class="metric">Kept episodes<b id="kept">0</b></div><div class="metric">Target episodes<b id="target">—</b></div>
<div class="metric">Frame-stack samples<b id="samples">0</b></div></div>
<p id="captureEmpty" class="empty">No kept episodes reported yet.</p><small id="captureAge"></small></section>
<section class="card"><h2>LATEST VISION JPEG</h2><p class="notice">Rule detector view — <strong>NOT learned output</strong>.</p>
<img id="vision" alt="Latest rule detector frame" hidden><p id="visionEmpty" class="empty">No vision JPEG is available.</p>
<small id="visionAge">No vision file available.</small></section></div>
<section class="card"><h2>TRAINING AGAINST TEACHER LABELS</h2>
<p class="notice">Comparisons to heuristic teacher labels on separate episodes — <strong>NOT gameplay improvement</strong>.</p>
<div class="metrics"><div class="metric">Model device<b id="device">—</b></div><div class="metric">Weight updates<b id="updates">—</b></div><div class="metric">Epoch<b id="epoch">—</b></div><div class="metric">Train loss<b id="trainLoss">—</b></div>
<div class="metric">Validation loss<b id="valLoss">—</b></div><div class="metric">Lane agreement<b id="lane">untested</b></div>
<div class="metric">Wall seconds<b id="wall">—</b></div></div>
<canvas id="loss"></canvas><div class="key"><span class="blue">Blue: train loss</span> · <span class="green">Green: validation loss</span></div>
<small id="trainingAge"></small></section>
<section class="card"><h2>LATEST PER-TASK VALIDATION</h2><div class="tablewrap"><table><thead><tr><th>Task</th><th>Precision</th><th>Recall</th><th>F1</th><th>Teacher positives</th><th>Model predictions</th></tr></thead>
<tbody id="taskRows"><tr><td colspan="6">No completed training epoch.</td></tr></tbody></table></div></section>
<section class="card"><h2>PIPELINE LOG TAIL</h2><pre id="log">No pipeline log available.</pre></section>
</main><script>
const $=id=>document.getElementById(id);let latestHistory=[];
function setText(id,value){$(id).textContent=value}
function percent(value){return value==null?'untested':(100*value).toFixed(1)+'%'}
function count(value){return value==null?'untested':String(value)}
function age(file){if(!file.available)return 'No file available.';return `Updated ${new Date(file.modified_at*1000).toLocaleString()} · ${Math.round(file.age_seconds)} s ago${file.stale?' · STALE':''}`}
function cell(row,value){const c=document.createElement('td');c.textContent=value;row.appendChild(c)}
function tasks(row){const body=$('taskRows');body.replaceChildren();if(!row){const r=document.createElement('tr');cell(r,'No completed training epoch.');r.firstChild.colSpan=6;body.appendChild(r);return}
 for(const name of ['blocked','jump','roll','coin','roof','ramp']){const m=row.metrics[name],r=document.createElement('tr');cell(r,name);for(const key of ['precision','recall','f1'])cell(r,m?percent(m[key]):'untested');cell(r,m?count(m.positives):'untested');cell(r,m?count(m.predictions):'untested');body.appendChild(r)}}
function drawLoss(history){const c=$('loss'),r=window.devicePixelRatio||1;c.width=c.clientWidth*r;c.height=c.clientHeight*r;const g=c.getContext('2d');g.scale(r,r);const W=c.clientWidth,H=c.clientHeight;g.font='11px ui-monospace,Menlo';g.fillStyle='#8fa3c8';if(!history.length){g.fillText('No completed training epoch.',20,35);return}
 const hi=Math.max(0.001,...history.flatMap(e=>[e.train_loss,e.val_loss]))*1.1,x=(i,n)=>42+(W-52)*(n<=1?0.5:i/(n-1)),y=v=>10+(H-34)*(1-v/hi);
 for(let i=0;i<=4;i++){const Y=10+(H-34)*i/4;g.strokeStyle='#29364e';g.beginPath();g.moveTo(42,Y);g.lineTo(W-10,Y);g.stroke();g.fillStyle='#8fa3c8';g.fillText((hi*(4-i)/4).toFixed(2),3,Y+4)}
 for(const [key,color] of [['train_loss','#60a5fa'],['val_loss','#4ade80']]){g.strokeStyle=color;g.lineWidth=2;g.beginPath();history.forEach((e,i)=>{const X=x(i,history.length),Y=y(e[key]);i?g.lineTo(X,Y):g.moveTo(X,Y)});g.stroke()}}
function visionState(v){setText('visionAge',age(v));const img=$('vision');if(!v.available){img.hidden=true;img.removeAttribute('src');$('visionEmpty').hidden=false;setText('visionEmpty','No vision JPEG is available.');return}
 $('visionEmpty').hidden=true;img.hidden=false;if(!img.hasAttribute('src')||!v.stale)img.src='/vision.jpg?'+Date.now()}
async function tick(){let s;try{s=await (await fetch('/api/state')).json()}catch(e){setText('phaseKind','OFFLINE');$('phaseKind').className='badge stale';setText('phaseText','Dashboard state is unavailable.');return}const p=s.perception,phase=p.phase;
 const labels={capture:'CAPTURE',training:'TRAINING',completed:'COMPLETED',stopped:'STOPPED',idle:'WAITING'};let label=labels[phase.kind]||'WAITING';
 if(phase.active)label+=' · ACTIVE';else if(['capture','training'].includes(phase.kind))label+=phase.stale?' · STALE':' · NOT LIVE';
 setText('phaseKind',label);$('phaseKind').className='badge '+(phase.active?'ok':phase.stale?'stale':'');setText('phaseText',phase.text);setText('phaseAge',age(phase));
 setText('kept',p.capture.kept_episodes);setText('target',p.capture.target_episodes??'—');setText('samples',p.capture.frame_stack_samples);setText('captureAge',age(p.capture));
 setText('captureEmpty',!p.capture.kept_episodes?'No kept episodes reported yet.':p.capture.completed?'Final native summary. Dropped runs are excluded.':'Distinct kept native records. Dropped runs are excluded.');visionState(p.vision);
 latestHistory=p.training.history;const e=latestHistory[latestHistory.length-1];setText('epoch',e?`${e.epoch}/${e.epochs}`:'—');setText('trainLoss',e?e.train_loss.toFixed(4):'—');setText('valLoss',e?e.val_loss.toFixed(4):'—');
 setText('device',e?.device?.startsWith('mps')?'Apple GPU':(e?.device??'—'));setText('updates',e?.optimizer_steps??'—');setText('lane',e?percent(e.lane_accuracy):'untested');setText('wall',e&&e.wall_seconds!=null?e.wall_seconds.toFixed(1):'untested');setText('trainingAge',age(p.training));tasks(e);drawLoss(latestHistory);setText('log',s.pipeline_log.length?s.pipeline_log.join('\\n'):'No pipeline log available.')}
$('vision').onerror=()=>{const img=$('vision');img.hidden=true;img.removeAttribute('src');$('visionEmpty').hidden=false;setText('visionEmpty','Vision JPEG could not be read.')};
window.addEventListener('resize',()=>drawLoss(latestHistory));setInterval(tick,2000);tick();
</script></body></html>"""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("{"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a line that is still being written
    return rows


_TAIL_BYTES = 1_000_000
_FILE_STALE_SECONDS = 60.0
_VISION_STALE_SECONDS = 5.0
_TASKS = ("blocked", "jump", "roll", "coin", "roof", "ramp")
_RECORD_LINE = re.compile(
    r"^\[record ep\s+(\d+)/(\d+)\]\s+steps=\s*(\d+)\s+surv=\s*[0-9.]+s "
    r"start_score=\S+ route=\S* actions=\{.*\}$"
)


def _read_tail(path: Path) -> str:
    """Read complete lines from a bounded file tail without loading a large log."""
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            size = stream.tell()
            stream.seek(max(0, size - _TAIL_BYTES))
            data = stream.read(_TAIL_BYTES)
        if size > _TAIL_BYTES:
            newline = data.find(b"\n")
            data = data[newline + 1:] if newline >= 0 else b""
        return data.decode("utf-8", errors="replace")
    except OSError:
        return ""


def _file_state(path: Path, now: float, stale_after: float = _FILE_STALE_SECONDS) -> dict[str, Any]:
    try:
        modified_at = path.stat().st_mtime if path.is_file() else None
    except OSError:
        modified_at = None
    if modified_at is None:
        return {"available": False, "modified_at": None, "age_seconds": None, "stale": False}
    age = max(0.0, now - modified_at)
    return {
        "available": True,
        "modified_at": round(modified_at, 3),
        "age_seconds": round(age, 1),
        "stale": age > stale_after,
    }


def _number(value: Any, *, maximum: float | None = None) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    if value < 0 or (maximum is not None and value > maximum):
        return None
    return float(value)


def _count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _metric(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    return {
        **{key: _number(value.get(key), maximum=1.0) for key in ("precision", "recall", "f1")},
        **{key: _count(value.get(key)) for key in ("positives", "predictions")},
    }


def _training_history(path: Path) -> list[dict[str, Any]]:
    history = []
    for line in _read_tail(path).splitlines():
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        epoch, epochs = _count(row.get("epoch")), _count(row.get("epochs"))
        train_loss, val_loss = _number(row.get("train_loss")), _number(row.get("val_loss"))
        if not epoch or not epochs or epoch > epochs or train_loss is None or val_loss is None:
            continue
        source_metrics = row.get("metrics")
        source_metrics = source_metrics if isinstance(source_metrics, dict) else {}
        history.append({
            "epoch": epoch,
            "epochs": epochs,
            "device": row.get("device") if isinstance(row.get("device"), str) else None,
            "optimizer_steps": _count(row.get("optimizer_steps")),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lane_accuracy": _number(row.get("lane_accuracy"), maximum=1.0),
            "metrics": {task: _metric(source_metrics.get(task)) for task in _TASKS},
            "wall_seconds": _number(row.get("wall_seconds")),
        })
    return history


def _valid_capture_summary(value: Any) -> dict[str, int] | None:
    if not isinstance(value, dict):
        return None
    kept, samples = _count(value.get("kept_episodes")), _count(value.get("total_transitions"))
    if kept is None or samples is None:
        return None
    return {"kept_episodes": kept, "total_transitions": samples}


def _capture_progress(path: Path, now: float) -> dict[str, Any]:
    text = _read_tail(path)
    records = []
    for line in dict.fromkeys(text.splitlines()):
        match = _RECORD_LINE.fullmatch(line)
        if match:
            records.append(tuple(int(value) for value in match.groups()))
    summary = None
    decoder = json.JSONDecoder()
    for match in re.finditer(r"(?m)^\{", text):
        try:
            candidate = _valid_capture_summary(decoder.raw_decode(text, match.start())[0])
        except json.JSONDecodeError:
            continue
        if candidate is not None:
            summary = candidate
    kept = summary["kept_episodes"] if summary else len(records)
    samples = summary["total_transitions"] if summary else sum(record[2] for record in records)
    return {
        **_file_state(path, now),
        "kept_episodes": kept,
        "target_episodes": records[-1][1] if records else None,
        "frame_stack_samples": samples,
        "completed": summary is not None,
    }


def _phase_kind(text: str) -> str:
    lowered = text.lower()
    if any(word in lowered for word in ("stop", "fail", "error", "interrupt", "cancel")):
        return "stopped"
    if any(word in lowered for word in ("complete", "finished", "saved", "done", "success")):
        return "completed"
    if any(word in lowered for word in ("capture", "record", "collect")):
        return "capture"
    if "train" in lowered:
        return "training"
    return "idle"


def _perception_state(
    *, run_dir: Path, pipeline_log: Path, vision_path: Path, progress: Path, phase: str, now: float,
) -> dict[str, Any]:
    capture = _capture_progress(run_dir / "record.log", now)
    training = {**_file_state(progress, now), "history": _training_history(progress)}
    vision = _file_state(vision_path, now, _VISION_STALE_SECONDS)
    pipeline = _file_state(pipeline_log, now)
    kind = _phase_kind(phase)
    source = capture if kind == "capture" else training if kind == "training" else None
    # The log records phase changes, not heartbeats. Use only evidence from this phase.
    signals = [source] if source else []
    if kind == "capture":
        signals.append(vision)
    fresh = [f for f in signals if f["available"] and f["modified_at"] >= (pipeline["modified_at"] or 0)]
    latest = max(fresh, key=lambda f: f["modified_at"], default=pipeline)
    activity = {key: latest[key] for key in pipeline}
    active = bool(fresh and not activity["stale"] and not (kind == "capture" and capture["completed"]))
    return {
        "phase": {**activity, "kind": kind, "text": phase, "active": active,
                  "stale": bool(source and activity["stale"])},
        "capture": capture,
        "training": training,
        "vision": vision,
    }


def collect_state(
    *,
    run_dir: Path,
    bc_progress: Path,
    pipeline_log: Path,
    test_dir: Path,
    baselines: list[tuple[str, Path]],
    vision_path: Path,
    now: float,
    perception_progress: Path | None = None,
) -> dict[str, Any]:
    """Gather everything the selected page shows from files on disk."""
    if pipeline_log.is_file():
        log_text = pipeline_log.read_text(encoding="utf-8", errors="replace") if perception_progress is None else _read_tail(pipeline_log)
        log_lines = log_text.splitlines()[-12:]
    else:
        log_lines = []
    phase = "idle"
    if log_lines:
        phase = log_lines[-1].split("] ", 1)[-1][:90]
    if perception_progress is not None:
        return {
            "phase": phase,
            "pipeline_log": log_lines,
            "perception": _perception_state(
                run_dir=run_dir, pipeline_log=pipeline_log, vision_path=vision_path,
                progress=perception_progress, phase=phase, now=now,
            ),
        }
    events = _read_jsonl(run_dir / "events.jsonl")
    baseline_rows = []
    for label, directory in baselines:
        summary_file = directory / "summary.json"
        if summary_file.is_file():
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
            baseline_rows.append({"label": label, "median": float(summary["median_survival_seconds"]), "episodes": int(summary["episodes"])})
    return {
        "phase": phase,
        "pipeline_log": log_lines,
        "bc": _read_jsonl(bc_progress),
        "test": {"episodes": [row for row in _read_jsonl(test_dir / "run.log") if "survival_seconds" in row]},
        "ppo": {
            "episodes": [row for row in events if row.get("event") == "episode"],
            "updates": [row for row in events if row.get("event") == "ppo_update"],
        },
        "baselines": baseline_rows,
        "vision_age_seconds": round(now - vision_path.stat().st_mtime, 1) if vision_path.is_file() else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--bc-progress", default="artifacts/subway-dawn-bc/checkpoint-bc.progress.jsonl")
    parser.add_argument("--pipeline-log", default="artifacts/subway-pipeline/run.log")
    parser.add_argument("--test-dir", default="artifacts/subway-ablate/latest-test")
    parser.add_argument("--baseline", action="append", default=[], metavar="LABEL=DIR",
                        help="a subway_ablate.py output directory drawn as a reference line; repeatable")
    parser.add_argument("--vision-path", default="artifacts/subway-live/vision.jpg")
    parser.add_argument("--perception-progress", metavar="PATH",
                        help="show the dedicated Objective A dashboard from this training JSONL")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8777)
    args = parser.parse_args(argv)
    baselines = [(item.split("=", 1)[0], Path(item.split("=", 1)[1])) for item in args.baseline]
    vision_path = Path(args.vision_path)
    perception_progress = Path(args.perception_progress) if args.perception_progress else None
    page = _PERCEPTION_PAGE if perception_progress is not None else _PAGE

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *log_args: Any) -> None:
            return

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            route = self.path.split("?", 1)[0]
            if route == "/":
                self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
            elif route == "/api/state":
                state = collect_state(
                    run_dir=Path(args.run_dir), bc_progress=Path(args.bc_progress), pipeline_log=Path(args.pipeline_log),
                    test_dir=Path(args.test_dir), baselines=baselines, vision_path=vision_path, now=time.time(),
                    perception_progress=perception_progress,
                )
                self._send(200, json.dumps(state).encode("utf-8"), "application/json")
            elif route == "/vision.jpg" and vision_path.is_file():
                self._send(200, vision_path.read_bytes(), "image/jpeg")
            else:
                self._send(404, b"not found", "text/plain")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"dashboard on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
