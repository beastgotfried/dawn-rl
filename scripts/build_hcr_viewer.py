"""Build a self-contained HCR1 run viewer from one stored report and video."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HCR1 Trophy Truck Run Viewer</title>
<style>
:root{color-scheme:dark;--bg:#0b1118;--panel:#121c27;--panel2:#172534;--line:#294052;--text:#e9f1f7;--muted:#91a7b8;--good:#69e0a1;--warn:#ffd166;--bad:#ff7785;--blue:#6dc7ff}*{box-sizing:border-box}body{margin:0;background:linear-gradient(145deg,#091018,#132331 70%,#071018);color:var(--text);font:14px/1.45 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}main{max-width:1500px;margin:auto;padding:24px}h1,h2{margin:0 0 12px}h1{font-size:clamp(24px,4vw,42px)}h2{font-size:18px}.sub{color:var(--muted);margin:0 0 20px}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:14px 0}.card,.panel{background:rgba(18,28,39,.92);border:1px solid var(--line);border-radius:12px;padding:14px;box-shadow:0 8px 26px #0005}.metric strong{display:block;font-size:26px;margin-top:3px}.metric span,.label{color:var(--muted);font-size:12px}.good{color:var(--good)}.warn{color:var(--warn)}.bad{color:var(--bad)}.panel{margin-top:14px}.video{width:100%;max-height:70vh;background:#000;border-radius:8px;display:block}.toolbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:10px}.toolbar button,.toolbar select{background:var(--panel2);border:1px solid var(--line);border-radius:7px;color:var(--text);padding:7px 10px}.toolbar input[type=range]{flex:1;min-width:220px}.timeline{height:150px;overflow:auto;background:#0a1118;border:1px solid var(--line);border-radius:8px;padding:6px}.timeline canvas{width:100%;height:130px;display:block}.columns{display:grid;grid-template-columns:1fr 1fr;gap:14px}.tablewrap{overflow:auto;max-height:390px;border:1px solid var(--line);border-radius:8px}table{width:100%;border-collapse:collapse;font-size:12px}th,td{padding:7px;border-bottom:1px solid #223443;text-align:left;white-space:nowrap}th{position:sticky;top:0;background:#1a2a3a;color:var(--muted)}tr:hover{background:#203244}.pill{display:inline-block;border:1px solid var(--line);border-radius:999px;padding:2px 7px;margin:2px;color:var(--muted)}.legend{display:flex;gap:14px;flex-wrap:wrap;color:var(--muted);font-size:12px}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px}.foot{color:var(--muted);font-size:12px;margin-top:18px}pre{white-space:pre-wrap;word-break:break-word;color:var(--muted)}@media(max-width:850px){main{padding:12px}.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.columns{grid-template-columns:1fr}.metric strong{font-size:21px}}
</style></head><body><main>
<h1>HCR1 Trophy Truck Run Viewer</h1><p class="sub" id="subtitle">Loading run data…</p>
<section class="grid" id="metrics"></section>
<section class="panel"><h2>Screen recording</h2><video id="video" class="video" controls preload="metadata"></video><div class="toolbar"><button id="back">−1s</button><button id="forward">+1s</button><button id="jumpResult">Jump to result</button><input id="scrub" type="range" min="0" max="1000" value="0"><span id="time">0:00 / 0:00</span></div></section>
<section class="panel"><h2>Run timeline</h2><div class="timeline"><canvas id="chart" width="1400" height="130"></canvas></div><div class="legend"><span><i class="dot" style="background:#69e0a1"></i>Trusted distance</span><span><i class="dot" style="background:#6dc7ff"></i>Inference</span><span><i class="dot" style="background:#ffd166"></i>Unknown frame</span><span><i class="dot" style="background:#ff7785"></i>Source gap</span></div></section>
<div class="columns"><section class="panel"><h2>Inference decisions</h2><div class="tablewrap"><table id="inference"><thead><tr><th>Seq</th><th>Time</th><th>Distance</th><th>Action</th><th>Confidence</th><th>History</th></tr></thead><tbody></tbody></table></div></section><section class="panel"><h2>Input records</h2><div class="tablewrap"><table id="actions"><thead><tr><th>Seq</th><th>Action</th><th>Age</th><th>Expiry</th><th>Accepted</th></tr></thead><tbody></tbody></table></div></section></div>
<div class="columns"><section class="panel"><h2>Frame and transport data</h2><pre id="details"></pre></section><section class="panel"><h2>Result and limitations</h2><pre id="limitations"></pre></section></div>
<p class="foot">Data comes from the native report. Unknown screens never enter the inference table.</p>
</main><script>
const D=window.RUN_DATA;const $=s=>document.querySelector(s);const fmt=n=>n==null?'—':Number(n).toFixed(1);const sec=n=>{n=Number(n||0);return `${Math.floor(n/60)}:${String(Math.floor(n%60)).padStart(2,'0')}`};
const inf=D.viewer_inferences||D.inferences||[],acts=D.viewer_actions||D.actions||[],trace=D.trace?.entries||[],video=$('#video');
function metric(label,value,cls=''){return `<div class="card metric"><span>${label}</span><strong class="${cls}">${value}</strong></div>`}
const activeUnknown=trace.filter(x=>x.state==='unknown'&&inf.length&&x.sequence_id>=inf[0].sequence&&x.sequence_id<=inf[inf.length-1].sequence).length;
$('#subtitle').textContent=`Policy ${D.policy_version} · ${D.result||'unknown'} · generated from ${D.report_path||'native report'}`;
$('#metrics').innerHTML=[metric('Maximum trusted distance',`${fmt(D.maximum_m)} m`,D.maximum_m>=1088?'good':'warn'),metric('Inference calls',inf.length),metric('Input records',acts.length),metric('Unknown inputs',activeUnknown,activeUnknown?'bad':'good'),metric('Result',D.stopped||D.result),metric('Clean halt',D.halt&&D.closed?'yes':'no',D.halt&&D.closed?'good':'bad'),metric('Source gaps',D.metrics?.transport_source_sequence_gaps??'—'),metric('Action p95',`${fmt(D.metrics?.action_interval_p95_ms)} ms`) ].join('');
const base=inf[0]?.sequence||0;const bySeq=new Map(inf.map(x=>[x.sequence,x]));const actionBySeq=new Map(acts.map(x=>[x.sequence,x]));
function fill(id,html){$(`#${id} tbody`).innerHTML=html}fill('inference',inf.map(x=>`<tr data-seq="${x.sequence}"><td>${x.sequence}</td><td>${sec((x.sequence-base)/60)}</td><td>${x.distance_m??'—'}</td><td>${['COAST','ACCELERATE','BRAKE'][x.action??x.policy]||x.action||x.policy}</td><td>${fmt(x.confidence)}</td><td>${(x.history||[]).join(', ')}</td></tr>`).join(''));fill('actions',acts.map(x=>`<tr data-seq="${x.sequence}"><td>${x.sequence}</td><td>${['COAST','ACCELERATE','BRAKE'][x.action]||x.action}</td><td>${fmt(x.age_ms)} ms</td><td>${x.expirations??'—'}</td><td>${x.expirations===0?'yes':'no'}</td></tr>`).join(''));
const dist=trace.filter(x=>x.state==='gameplay'&&x.distance_m!=null);const unknown=trace.filter(x=>x.state==='unknown');const first=trace[0]?.captured_at||0;const last=trace.at(-1)?.captured_at||first;const dur=Math.max(0,last-first);const canvas=$('#chart'),ctx=canvas.getContext('2d');function draw(){const w=canvas.width,h=canvas.height;ctx.clearRect(0,0,w,h);ctx.strokeStyle='#294052';ctx.beginPath();ctx.moveTo(0,h-24);ctx.lineTo(w,h-24);ctx.stroke();const max=Math.max(...dist.map(x=>x.distance_m||0),1);ctx.strokeStyle='#69e0a1';ctx.lineWidth=2;ctx.beginPath();dist.forEach((x,i)=>{const xx=(x.captured_at-first)/Math.max(dur,.001)*w,yy=h-24-(x.distance_m/max)*(h-35);i?ctx.lineTo(xx,yy):ctx.moveTo(xx,yy)});ctx.stroke();ctx.fillStyle='#6dc7ff';inf.forEach(x=>{const t=trace.find(y=>y.sequence_id===x.sequence);if(t){const xx=(t.captured_at-first)/Math.max(dur,.001)*w;ctx.fillRect(xx,h-15,2,7)}});ctx.fillStyle='#ffd166';unknown.forEach(x=>{const xx=(x.captured_at-first)/Math.max(dur,.001)*w;ctx.fillRect(xx,10,2,10)});}
draw();const duration=()=>video.duration||0;function update(){const t=video.currentTime||0;$('#time').textContent=`${sec(t)} / ${sec(duration())}`;$('#scrub').value=duration()?t/duration()*1000:0}video.addEventListener('timeupdate',update);video.addEventListener('loadedmetadata',update);$('#scrub').addEventListener('input',e=>video.currentTime=Number(e.target.value)/1000*duration());$('#back').onclick=()=>video.currentTime=Math.max(0,video.currentTime-1);$('#forward').onclick=()=>video.currentTime+=1;$('#jumpResult').onclick=()=>video.currentTime=Math.max(0,duration()-3);document.querySelectorAll('tr[data-seq]').forEach(row=>row.onclick=()=>{const seq=Number(row.dataset.seq);const t=trace.find(x=>x.sequence_id===seq);if(t&&dur)video.currentTime=(t.captured_at-first)/dur*duration()});
$('#details').textContent=JSON.stringify({metrics:D.metrics,trace:{total_recorded:D.trace?.total_recorded,overwritten:D.trace?.overwritten},transport:D.transport},null,2);$('#limitations').textContent=JSON.stringify({result:D.result,episode_outcome:D.episode_outcome,stopped:D.stopped,maximum_m:D.maximum_m,halt:D.halt,closed:D.closed,source_interruptions:D.source_interruptions||[],unknown_trace_frames:unknown.length,active_unknown_frames:activeUnknown},null,2);if(D.video_path)video.src=D.video_path;
</script></body></html>'''


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    report = json.loads((args.run / 'report.json').read_text())
    report['report_path'] = str(args.run / 'report.json')
    trace = report.get('trace', {}).get('entries', [])
    trace_by_sequence = {row.get('sequence_id'): row for row in trace}
    actions_by_sequence = {row.get('sequence'): row for row in report.get('actions', [])}
    report['viewer_inferences'] = []
    for row in report.get('inferences', []):
        sequence = row.get('sequence')
        frame = trace_by_sequence.get(sequence, {})
        action = actions_by_sequence.get(sequence, {})
        report['viewer_inferences'].append({**row, 'distance_m': frame.get('distance_m'),
                                            'captured_at': frame.get('captured_at'),
                                            'action': action.get('action'),
                                            'age_ms': action.get('age_ms'),
                                            'expirations': action.get('expirations')})
    report['viewer_actions'] = report.get('actions', [])
    video = args.run / 'hcr1-trophy-truck.mp4'
    if video.exists():
        report['video_path'] = video.name
    page = HTML.replace('window.RUN_DATA', 'window.RUN_DATA=' + json.dumps(report, separators=(',', ':')))
    args.output.write_text(page)
    print(args.output)


if __name__ == '__main__':
    main()
