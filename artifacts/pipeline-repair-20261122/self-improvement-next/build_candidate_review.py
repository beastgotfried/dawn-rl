"""Publish a compact, hash-bound review of an offline warning screen."""
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parent
SOURCE = BASE / "candidate-screen-002"
OUTPUT = BASE / "candidate-review-003"


def reference(path):
    raw = path.read_bytes()
    return {"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def group(episodes):
    distances = [e["maximum_trusted_metres"] for e in episodes if e["terminal"]]
    return {"terminal_episodes": len(distances), "distances_m": distances,
            "mean_m": statistics.fmean(distances), "median_m": statistics.median(distances),
            "best_m": max(distances), "at_least517m": sum(d >= 517 for d in distances),
            "at_least520m": sum(d >= 520 for d in distances), "at_least530m": sum(d >= 530 for d in distances)}


def main():
    if OUTPUT.exists():
        raise ValueError("Use an absent review output directory")
    report = json.loads((SOURCE / "report.json").read_text())
    traces = json.loads((SOURCE / "traces.json").read_text())
    for item in report["source_evidence"]:
        if reference(ROOT / item["path"])["sha256"] != item["sha256"]:
            raise ValueError("Screen source changed: " + item["path"])
    episodes = report["episodes"]
    selected = []
    for run, index, role in [("026", 11, "original517m_failure"), ("027", 5, "upgraded 518 m_failure"),
                              ("027", 11, "upgraded538m_local_crossing_control"),
                              ("027", 8, "upgraded435m_early_recovery_control"),
                              ("023", 14, "original 537 m_local_crossing_control")]:
        path = "artifacts/hcr-10hz-" + run
        episode = next(e for e in episodes if e["run"] == path and e["rollout_index"] == index)
        selected.append({"role": role, **episode})
    before = [e for e in episodes if e["run"].endswith("026")]
    after = [e for e in episodes if e["run"].endswith("027")]
    terminals = [e for e in after if e["terminal"]]
    controls = [e for e in terminals if e["maximum_trusted_metres"] > 180]
    compact = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Stopped-run diagnostic replay; no device operations, production reward edits or live learning",
        "source_evidence": [reference(SOURCE / "report.json"), reference(SOURCE / "traces.json"),
                            reference(Path(__file__)), *report["source_evidence"]],
        "hypothesis": report["hypothesis"], "screen_summary": report["summary"],
        "original_reward_audits_fully_verified": all(a["fully_verified"] for a in report["original_reward_audits"]),
        "synthetic_contract_controls_passed": len(report["synthetic_contract_controls"]),
        "vehicle_comparison": {"level1_run026": group(before), "level5_run027": group(after),
                               "level5_first10": group(terminals[:10]), "level5_second10": group(terminals[10:])},
        "selected_cases": selected,
        "early_corridor_crossing_controls": {"band_m": [120, 180], "episodes": len(controls),
             "warning_free_episodes": sum(next(r["warning_rows"] for r in e["regions"] if r["band_m"] == [120, 180]) == 0
                                          for e in controls)},
        "decision": {
            "candidate_id": "rate-aware-early-topple-warning-screen-20261122",
            "status": "not_admitted_failed_required_recovery_control",
            "production_reward_changed": False, "native_admission_performed": False,
            "training_started": False, "learning_improvement_demonstrated": False,
            "reason": "Warning also triggers during the only post-upgrade 538 m passage at 517 m; car recovers below 45 degrees in 0.417 s without reaching 90 degrees in the following contiguous evidence. The upgraded 518 m nose-down warning starts only at 98 degrees after the existing detector already confirms risk.",
            "supported_finding": "Earlier evidence exists on some rapid rotations, but this fixed scalar warning does not reliably distinguish harmful rotation from successful recovery at the hill.",
            "next_step": "Validate local terrain/body-relative pitch or wheel/contact and recovery evidence on saved real frames before designing another bounded cost; collect a fixed-policy same-car evaluation for causal vehicle/reward claims.",
            "do_not_do": ["No threshold sweep to fit these same examples", "No blanket stronger topple or generic stagnation cost",
                          "No action-identity penalty or upright/speed bonus", "No new experiment inferred from the expired cutoff"]},
        "limitations": report["limitations"],
    }
    lines = ["# Upgraded car and 517 m reward review", "",
             "The upgrade allows a 538 m passage but does not establish a reliable hill fix. The earlier-pitch warning candidate failed a required local-recovery control and is not admitted to production.", "",
             "## Measured distance", "", "Terminal episodes only; clock/time truncations are excluded. Maximum trusted HUD metres per terminal episode are used because terminal overlays can hide the final HUD.", "",
             "| Cohort | Terminals | Mean | Median | Best | ≥517 m | ≥520 m | ≥530 m |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, key in [("Before upgrade, run 026", "level1_run026"), ("After upgrade, run 027", "level5_run027")]:
        g = compact["vehicle_comparison"][key]
        lines.append(f"| {name} | {g['terminal_episodes']} | {g['mean_m']:.2f} | {g['median_m']:.1f} | {g['best_m']:.0f} | {g['at_least517m']} | {g['at_least520m']} | {g['at_least530m']} |")
    lines += ["", "All four Hill Climber categories are level 5, previously level 1; 216,000 earned coins were spent. These are changing-policy training cohorts; vehicle effect, continued learning and sampled actions are confounded. The post-upgrade first/second 10 means are 239.8/281.9 m and medians 163/186.5 m. This local increase does not establish sustained or causal improvement.", "",
              "## Fixed warning hypothesis and replay", "",
              "Latest accepted absolute pitch ≥45°, two consecutive outward rates ≥120°/s, and a 100 ms projection using the smaller of those two rates reaching 75°. Existing evidence continuity, missing/deferred abstention, 45° wrapped-step and 360°/s ambiguity limits are retained. This is onset screening only: candidate costs and returns were not computed or applied.", "",
              f"The screen includes {report['summary']['checkpointed_rows']} checkpointed rows from {report['summary']['checkpointed_episodes']} completed updates across 023/025/026/027, with 70 terminal episodes and 7 truncations. Run 024 has no completed update. All four original component audits fully verify; 15 synthetic contract controls pass. Failed partial collections are excluded.", "",
              "| Diagnostic case | Hypothetical first warning | Existing first cost | What follows |", "|---|---|---|---|",
              "| Pre-upgrade 517 m failure, behavior policy 222 | +57.71° | +116.45°, 0.384 s later | Continues outward past 90° |",
              "| Upgraded 518 m failure, behavior policy 228 | −98.06° | −108.55°, 0.100 s later | Already past 90° and already confirmed by current detector |",
              "| Upgraded 538 m local crossing, behavior policy 234 | +61.71° at 517 m | No cost in 480–530 m | Peaks at73.42°, returns to32.98° in 0.417 s, later passes 530 m |",
              "| Upgraded 435 m early recovery, behavior policy 231 | +81.16° at 9 m | +90.87°, 0.200 s later | Recovers below 45° within 1.184 s and continues |", "",
              "Nine post-upgrade terminal episodes crossing the 120–180 m corridor have zero hypothetical warnings in that corridor. The original 537 m crossing also has zero warnings in 480–530 m. Those useful negatives do not cancel the failed 538 m recovery control. A warning is not proof that a crash is inevitable, and no candidate cost was evaluated; this failure blocks admission rather than proving every possible bounded shaping variant harmful.", "",
              "## Disposition", "", compact["decision"]["reason"], "",
              "Keep the production reward unchanged. Body angle and its linear projection omit the terrain, contact and recovery context needed to tell a useful pitch excursion from a toppling trajectory. Validate those measurements on saved real frames before another reward design; retain the cost/cap and evidence guards. Do not infer accelerator causality, lack of torque or airborne state from scalar logs.", "",
              "The fixed window is closed at 12:58:05 UTC (18:28:05 IST), policy 244 remains preserved, and the monitoring schedule is disabled. This review performs no native admission or launch. The preview stream remains under the user's control.", ""]
    OUTPUT.mkdir(parents=True)
    (OUTPUT / "evidence.json").write_text(json.dumps(compact, indent=2, allow_nan=False) + "\n")
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n")
    # Data-sized vector chart: fixed source measurements, no remote scripts.
    bars = []
    for i, (label, key) in enumerate((("Mean", "mean_m"), ("Median", "median_m"), ("Best", "best_m"))):
        y = 28 + i * 69
        bars.append(f'<text x="5" y="{y+15}" class="label">{label}</text>')
        for j, (cohort, color) in enumerate((("level1_run026", "--chart-1"), ("level5_run027", "--chart-2"))):
            value = compact["vehicle_comparison"][cohort][key]
            width = value / 550 * 440
            bars.append(f'<rect x="85" y="{y+j*25}" width="{width:.2f}" height="18" rx="3" fill="var({color})"/><text x="{94+width:.2f}" y="{y+j*25+14}" class="label">{value:.1f} m</text>')
    series = []
    labels = [("artifacts/hcr-10hz-026:11", "Original 517 m failure", "--chart-3"),
              ("artifacts/hcr-10hz-027:5", "Upgraded 518 m failure", "--chart-4"),
              ("artifacts/hcr-10hz-027:11", "Successful 517 m crossing → 538 m", "--chart-2")]
    # Align at the first hypothetical warning within 480–530 m, not episode start.
    for key, label, color in labels:
        trace = traces[key]
        warning = next(r for r in trace if r["warning"] and 480 <= r["distance_m"] <= 530)
        origin = warning["source_seconds"]
        segments, points = [], []
        for row in trace:
            t = row["source_seconds"] - origin
            if not -.4 <= t <= 1.2:
                continue
            if not row["eligible"] or not row["contiguous"]:
                if points: segments.append(points)
                points = []
                continue
            points.append(f'{60+(t+.4)/1.6*550:.2f},{235-abs(row["angle_deg"])/180*200:.2f}')
        if points: segments.append(points)
        for points in segments:
            series.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="var({color})" stroke-width="3"/>')
        series.append(f'<circle cx="197.5" cy="{235-abs(warning["angle_deg"])/180*200:.2f}" r="5" fill="var({color})"/>')
    grid = []
    for value in (0, 45, 90, 135, 180):
        y = 235 - value / 180 * 200
        grid.append(f'<line x1="60" y1="{y}" x2="610" y2="{y}" stroke="var(--border)"/><text x="7" y="{y+5}" class="label">{value}°</text>')
    for t in (-.4, 0, .4, .8, 1.2):
        x = 60 + (t + .4) / 1.6 * 550
        grid.append(f'<text x="{x}" y="259" text-anchor="middle" class="label">{t:+.1f}s</text>')
    legend = ''.join(f'<span><i style="background:var({color})"></i>{html.escape(label)}</span>' for _,label,color in labels)
    page = f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
    :root{{font-family:var(--font-sans)}}*{{box-sizing:border-box}}body{{margin:0;color:var(--foreground)}}h2{{font-size:18px;margin:18px 0 8px}}p{{font-size:13px;line-height:1.5;margin:6px 0;color:var(--muted-foreground)}}svg{{width:100%;display:block}}.label{{fill:var(--foreground);font-size:12px}}.legend{{display:flex;gap:14px;flex-wrap:wrap;font-size:12px}}.legend span{{display:flex;align-items:center;gap:6px}}i{{width:11px;height:11px;border-radius:3px;display:inline-block}}.note{{padding:12px 16px;background:var(--secondary);border-radius:var(--radius);margin-top:10px;font-size:13px;line-height:1.5}}
    </style></head><body><h2>After the upgrade: higher best, lower typical distance</h2><div class="legend"><span><i style="background:var(--chart-1)"></i>Level 1 · 11 terminal episodes</span><span><i style="background:var(--chart-2)"></i>Level 5 · 20 terminal episodes</span></div><svg viewBox="0 0 670 235" height="235" role="img" aria-label="Mean before 388.9 after 260.9 m, median before 361 after 167.5 m, best before 518 after 538 m">{''.join(bars)}</svg><p>Changing-policy training cohorts. Vehicle effect and learning are confounded; clock/time truncations are excluded.</p><h2>The earlier warning also fires during a successful recovery</h2><div class="legend">{legend}</div><svg viewBox="0 0 670 285" height="285" role="img" aria-label="Absolute car pitch near 517 m, aligned at hypothetical warning. Successful crossing recovers while failures continue outward.">{''.join(grid)}<line x1="197.5" y1="25" x2="197.5" y2="235" stroke="var(--foreground)" stroke-dasharray="4 5"/>{''.join(series)}<text x="220" y="18" class="label">t=0: hypothetical warning</text></svg><p>Accepted image pitch, absolute degrees; dots mark hypothetical warnings. Lines break on missing/ineligible evidence. The successful crossing recovers below 45° in 0.417 s and eventually reaches 538 m.</p><div class="note"><strong>Candidate not admitted.</strong> Earlier onset on one failure does not establish a better reward. Replay covered 30,404 checkpointed rows; production rewards and the preserved policy 244 checkpoint remain unchanged.</div></body></html>'''
    (OUTPUT / "comparison.html").write_text(page)
    print(json.dumps({"output": str(OUTPUT.relative_to(ROOT)), "decision": compact["decision"]["status"]}))


if __name__ == "__main__":
    main()
