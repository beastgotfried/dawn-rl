"""Read-only host dashboard for a Subway Surfers run: metrics and the agent's vision picture.

    python -m dawn_rl.subway.dashboard --run-dir artifacts/subway-dawn-ppo-005 --port 8777

It only reads files that the pipeline writes (events.jsonl, BC progress, test summaries,
the vision picture). It never talks to the emulator.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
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
 const eps=s.ppo.episodes,src=eps.length?eps:s.test.episodes,sv=src.map(e=>e.survival_seconds),last=eps[eps.length-1]||{},up=s.ppo.updates,lu=up[up.length-1]||{};
 $('tiles').innerHTML=`<div class="tile wide">now<b>${s.phase}</b></div>`+tile(eps.length?'PPO episodes':'test episodes',src.length)+tile('median last 20',(med(sv.slice(-20))??0).toFixed(1)+' s')+tile('best',sv.length?Math.max(...sv).toFixed(1)+' s':'-')
  +tile('policy version',lu.policy_version!=null?'v'+lu.policy_version:'-')+tile('env steps',eps.reduce((a,e)=>a+e.steps,0))+tile('last score',last.score)+tile('last coins',last.coins);
 let c=$('surv'),g=prep(c),hi=Math.max(20,...sv,...s.baselines.map(b=>b.median))*1.1,m=axes(g,c,0,hi);
 s.baselines.forEach((b,i)=>hline(g,c,m,b.median,i?'#a78bfa':'#f87171',b.label));
 g.fillStyle='#5eead4';sv.forEach((v,i)=>{g.beginPath();g.arc(m.x(i,sv.length),m.y(v),2.5,0,7);g.fill()});
 line(g,m,sv.map((_,i)=>med(sv.slice(Math.max(0,i-19),i+1))),'#facc15');
 $('survkey').textContent=(eps.length?'PPO run':'checkpoint test')+' - dots: episodes, yellow: median of last 20';
 c=$('ppo');g=prep(c);m=axes(g,c,-0.2,1);if(up.length){line(g,m,up.map(u=>u.entropy),'#4ade80');line(g,m,up.map(u=>u.explained_variance_before),'#60a5fa');line(g,m,up.map(u=>10*(u.epoch_exact_kls.slice(-1)[0]||0)),'#fb923c')}else{g.fillStyle='#8fa3c8';g.fillText('no PPO update yet',60,40)}
 c=$('bc');g=prep(c);m=axes(g,c,0,1);const bc=s.bc;if(bc.length){const n=bc[0].epochs;line(g,m,bc.map(e=>e.val_accuracy),'#60a5fa',n);if(bc[0].val_non_noop_accuracy!=null)line(g,m,bc.map(e=>e.val_non_noop_accuracy),'#facc15',n);const e=bc[bc.length-1];g.fillStyle='#d2def5';g.fillText(`epoch ${e.epoch}/${e.epochs}  train loss ${e.train_loss}  val loss ${e.val_loss}  acc ${e.val_accuracy}  swipes ${e.val_non_noop_accuracy??'untested'}`,48,c.clientHeight-6)}else{g.fillStyle='#8fa3c8';g.fillText('no BC epoch finished yet',60,40)}
 $('log').textContent=s.pipeline_log.join('\\n');hasVision=s.vision_age_seconds!=null;$('age').textContent=s.vision_age_seconds==null?'(no picture yet)':s.vision_age_seconds>3?`(stale ${Math.round(s.vision_age_seconds)} s - no live run)`:'(live)'}
let hasVision=false;setInterval(tick,2000);tick();setInterval(()=>{if(hasVision)$('vision').src='/vision.jpg?'+Date.now()},100);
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


def collect_state(
    *,
    run_dir: Path,
    bc_progress: Path,
    pipeline_log: Path,
    test_dir: Path,
    baselines: list[tuple[str, Path]],
    vision_path: Path,
    now: float,
) -> dict[str, Any]:
    """Gather everything the page shows from files on disk."""
    events = _read_jsonl(run_dir / "events.jsonl")
    log_lines = pipeline_log.read_text(encoding="utf-8", errors="replace").splitlines()[-12:] if pipeline_log.is_file() else []
    baseline_rows = []
    for label, directory in baselines:
        summary_file = directory / "summary.json"
        if summary_file.is_file():
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
            baseline_rows.append({"label": label, "median": float(summary["median_survival_seconds"]), "episodes": int(summary["episodes"])})
    phase = "idle"
    if log_lines:
        phase = log_lines[-1].split("] ", 1)[-1][:90]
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
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8777)
    args = parser.parse_args(argv)
    baselines = [(item.split("=", 1)[0], Path(item.split("=", 1)[1])) for item in args.baseline]
    vision_path = Path(args.vision_path)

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
                self._send(200, _PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif route == "/api/state":
                state = collect_state(
                    run_dir=Path(args.run_dir), bc_progress=Path(args.bc_progress), pipeline_log=Path(args.pipeline_log),
                    test_dir=Path(args.test_dir), baselines=baselines, vision_path=vision_path, now=time.time(),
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
