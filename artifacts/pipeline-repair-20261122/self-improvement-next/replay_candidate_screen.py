"""Screen a fixed early-pitch-warning hypothesis on stopped, checkpointed data.

This is an offline onset detector, not a production reward implementation. It
does not train, change a configuration, or touch a device. Native admission is
not implied by detecting a warning earlier on an already recorded trajectory.
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONTEXT = ("outcome_stream_epoch", "outcome_observation_generation", "outcome_history_invalidations")
SPEC = {
    "minimum_abs_angle_deg": 45.0,
    "minimum_outward_rate_deg_s": 120.0,
    "consecutive_source_intervals": 2,
    "projection_horizon_seconds": 0.1,
    "minimum_projected_abs_angle_deg": 75.0,
    "maximum_wrapped_step_deg": 45.0,
    "maximum_wrapped_rate_deg_s": 360.0,
    "maximum_sample_gap_seconds": 0.25,
    "projection_rate": "minimum of the last two outward rates; not their maximum",
    "tilt_gate": "latest accepted pose; preceding poses may be below45degrees",
    "charging": "Screen onset only; no candidate cost or return is manufactured",
    "candidate_cost_if_later_admitted": "Retain0.25/s and shared0.5incident/1.0episode caps; no backfill or double charging",
}


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ref(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return {"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def measurement(row):
    if not row.get("late_terminal"):
        return row
    prior = row.get("pre_terminal_visual_reward_evidence")
    require(isinstance(prior, dict), "Late terminal lacks its retained gameplay evidence")
    return {**row, **prior, "terminated": False,
            "reward_deferred": row.get("pre_terminal_reward_deferred", False)}


class EarlyWarning:
    def __init__(self):
        self.samples = deque(maxlen=3)

    def update(self, angle, timestamp, *, contiguous, eligible):
        if not contiguous or not eligible:
            self.samples.clear()
        if not eligible:
            return {"warning": False, "rates_deg_s": [], "projected_abs_angle_deg": None}
        if self.samples:
            previous_time, previous_angle = self.samples[-1]
            dt = timestamp - previous_time
            wrapped = (angle - previous_angle + 180.0) % 360.0 - 180.0
            if (dt <= 0 or dt > SPEC["maximum_sample_gap_seconds"]
                    or abs(wrapped) > SPEC["maximum_wrapped_step_deg"]
                    or abs(wrapped) / dt > SPEC["maximum_wrapped_rate_deg_s"]):
                self.samples.clear()
        self.samples.append((timestamp, angle))
        rates = [(abs(b[1]) - abs(a[1])) / (b[0] - a[0])
                 for a, b in zip(self.samples, list(self.samples)[1:])]
        projected = abs(angle) + min(rates) * SPEC["projection_horizon_seconds"] if len(rates) == 2 else None
        warning = (len(rates) == 2 and abs(angle) >= SPEC["minimum_abs_angle_deg"]
                   and min(rates) >= SPEC["minimum_outward_rate_deg_s"]
                   and projected >= SPEC["minimum_projected_abs_angle_deg"])
        return {"warning": warning, "rates_deg_s": rates, "projected_abs_angle_deg": projected}


def eligible(row, config):
    return (number(row.get("body_angle_deg")) and -180 <= row["body_angle_deg"] <= 180
            and number(row.get("outcome_observation_captured_at"))
            and row["outcome_observation_captured_at"] >= 0
            and type(row.get("outcome_source_sequence_id")) is int
            and all(type(row.get(k)) is int for k in CONTEXT)
            and number(row.get("distance_m"))
            and number(row.get("distance_confidence"))
            and row["distance_confidence"] >= config["reward"]["min_confidence"]
            and row.get("reward_deferred") is False and row.get("terminated") is False
            and row.get("visual_reward_suppressed") is None)


def contiguous(previous, row):
    if previous is None:
        return False
    a, b = previous.get("outcome_observation_captured_at"), row.get("outcome_observation_captured_at")
    return (number(a) and number(b) and 0 < b - a <= SPEC["maximum_sample_gap_seconds"]
            and all(previous.get(k) == row.get(k) for k in CONTEXT)
            and type(previous.get("outcome_source_sequence_id")) is int
            and type(row.get("outcome_source_sequence_id")) is int
            and row["outcome_source_sequence_id"] > previous["outcome_source_sequence_id"])


def controls():
    """Contract controls are synthetic and explicitly separate from game data."""
    cases = []
    def check(name, angles, *, times=None, missing=(), breaks=(), expected=False):
        tracker = EarlyWarning()
        values = [tracker.update(angle, times[i] if times else i * .1,
                  contiguous=i > 0 and i not in breaks, eligible=i not in missing)
                  for i, angle in enumerate(angles)]
        actual = values[-1]["warning"]
        require(actual is expected, "Screen contract failed: " + name)
        cases.append({"name": name, "expected": expected, "actual": actual, "synthetic": True})
    check("outward_warning_positive", [35, 55, 75], expected=True)
    check("outward_warning_negative", [-35, -55, -75], expected=True)
    check("steady_steep_climb", [65, 65, 65])
    check("slow_hill_rotation", [50, 55, 60])
    check("inward_recovery", [90, 70, 50])
    check("one_interval_spike", [35, 35, 70])
    check("projection_below_threshold", [20, 35, 50])
    check("low_tilt_even_if_fast", [0, 20, 40])
    check("ambiguous_large_jump", [0, 60, 80])
    check("ambiguous_high_rate", [35, 55, 75], times=[0, .02, .04])
    check("ambiguous_wrap", [170, -170, -150])
    check("missing_pose_break", [35, 55, 75], missing=(1,))
    check("history_context_break", [35, 55, 75], breaks=(2,))
    check("source_gap_break", [35, 55, 75], times=[0, .1, .5])
    check("nonmonotonic_source_time", [35, 55, 75], times=[0, .1, .1])
    return cases


def load_run(run, monitor):
    status = json.loads((run / "status.json").read_text())
    require(status.get("environment_closed") is True and status.get("status") in ("failed", "completed", "stopped"),
            "Run must be stopped with environment closed")
    raw = (run / "events.jsonl").read_bytes()
    require(raw.endswith(b"\n"), "Incomplete final event line")
    events = [json.loads(line) for line in raw.splitlines()]
    require(events[-1].get("event") == "run_finished", "Run lacks final publication")
    config = json.loads((run / "configuration.json").read_text())
    audit = monitor.audit_rewards(events, config)
    require(audit.get("fully_verified") is True, "Original component audit is not fully verified")
    groups, collections, completed = {}, {}, []
    active = None
    for event in events:
        kind = event.get("event")
        if kind == "transition":
            active = event["rollout_index"]
            groups.setdefault(active, []).append(event)
        elif kind == "rollout_collected":
            collections[event.get("rollout_index", active)] = event
        elif kind == "update_completed":
            index = event.get("rollout_index", active)
            rows, collection = groups.pop(index, []), collections.pop(index, {})
            require(event.get("updated") is True and rows
                    and len(rows) == event.get("rollout_steps") == collection.get("collected_steps")
                    and collection.get("halt_confirmed") is True
                    and all(row["index"] == i for i, row in enumerate(rows)), "Ambiguous completed update")
            completed.append((rows, event))
    require(len(completed) == status["updates_completed"], "Completed counters differ")
    return config, completed, audit


def first(scope, key):
    return next(({k: r[k] for k in ("index", "source_seconds", "distance_m", "angle_deg")}
                 for r in scope if r[key]), None)


def summarize_region(trace, lower, upper):
    region = [r for r in trace if number(r["distance_m"]) and lower <= r["distance_m"] <= upper]
    return {"band_m": [lower, upper], "rows": len(region),
            "warning_rows": sum(r["warning"] for r in region),
            "first_warning": first(region, "warning"),
            "first_recorded_confirmation": first(region, "recorded_confirmed"),
            "first_recorded_charge": first(region, "recorded_charged")}


def replay(run, config, rows, publication):
    warning, previous, trace = EarlyWarning(), None, []
    origin = rows[0]["outcome_observation_captured_at"]
    for event in rows:
        row = measurement(event)
        value = warning.update(row.get("body_angle_deg"), row.get("outcome_observation_captured_at"),
                               eligible=eligible(row, config), contiguous=contiguous(previous, row))
        trace.append({"index": row["index"], "source_seconds": row["outcome_observation_captured_at"] - origin,
                      "distance_m": row.get("distance_m"), "angle_deg": row.get("body_angle_deg"),
                      "eligible": eligible(row, config), "contiguous": contiguous(previous, row),
                      "recorded_confirmed": row.get("topple_risk_confirmed") is True,
                      "recorded_charged": row.get("reward_topple_risk", 0) < 0, **value})
        previous = row
    maximum = max((r["distance_m"] for r in trace if number(r["distance_m"])), default=None)
    region = [summarize_region(trace, *band) for band in ((0, 30), (120, 180), (390, 430), (480, 530))]
    starts, prior = [], False
    for i, row in enumerate(trace):
        if row["warning"] and not prior:
            # Describe subsequent accepted evidence without assigning contact,
            # airborne state or causal action labels. Stop at evidence breaks.
            following = []
            for later in trace[i + 1:]:
                if later["source_seconds"] - row["source_seconds"] > 2.0:
                    break
                if not later["eligible"] or not later["contiguous"]:
                    break
                following.append(later)
            crossing90 = next((x for x in following if abs(x["angle_deg"]) >= 90), None)
            recovered45 = next((x for x in following if abs(x["angle_deg"]) < 45), None)
            old = next((x for x in following if x["recorded_charged"]), None)
            starts.append({**{k: row[k] for k in ("index", "source_seconds", "distance_m", "angle_deg", "rates_deg_s")},
                "already_recorded_confirmed": row["recorded_confirmed"],
                "already_recorded_charged": row["recorded_charged"],
                "next_recorded_charge_seconds": old["source_seconds"] - row["source_seconds"] if old else None,
                "crosses_abs90_within2s": crossing90 is not None,
                "recovers_below45_within2s": recovered45 is not None,
                "following_contiguous_seconds": following[-1]["source_seconds"] - row["source_seconds"] if following else 0.0})
        prior = row["warning"]
    summary = {"run": str(run.relative_to(ROOT)), "rollout_index": rows[0]["rollout_index"],
               "behavior_policy": rows[0]["policy_version"], "result_policy": publication["policy_version"],
               "rows": len(rows), "terminal": rows[-1]["terminated"], "truncated": rows[-1]["truncated"],
               "maximum_trusted_metres": maximum, "warning_rows": sum(r["warning"] for r in trace),
               "warning_bouts": starts, "regions": region}
    return summary, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=["artifacts/hcr-10hz-026", "artifacts/hcr-10hz-027"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = ROOT / args.output
    require(not out.exists(), "Use a new absent output directory")
    module_path = ROOT / "scripts/hcr_monitor/record_monitor_verification.py"
    spec = importlib.util.spec_from_file_location("candidate_monitor", module_path)
    monitor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(monitor)
    results, traces, audits, refs = [], {}, [], [ref(__file__), ref(module_path)]
    for name in args.runs:
        run = ROOT / name
        config, completed, audit = load_run(run, monitor)
        audits.append({"run": name, "fully_verified": audit["fully_verified"], "audit": audit})
        refs.extend(ref(run / file) for file in ("events.jsonl", "status.json", "configuration.json"))
        for rows, publication in completed:
            summary, trace = replay(run, config, rows, publication)
            results.append(summary)
            traces[f"{name}:{summary['rollout_index']}"] = trace
    report = {"schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "kind": "fixed_hypothesis_offline_onset_screen", "hypothesis": SPEC,
              "source_evidence": refs, "original_reward_audits": audits, "synthetic_contract_controls": controls(),
              "episodes": results, "summary": {
                  "checkpointed_episodes": len(results), "checkpointed_rows": sum(r["rows"] for r in results),
                  "terminal_episodes": sum(r["terminal"] for r in results),
                  "truncations_excluded_from_terminal_claims": sum(r["truncated"] for r in results)},
              "limitations": ["Screen only: no implemented reward, no native admission, no optimizer update and no learned benefit.",
                  "Historical changing-policy trajectories are diagnostic examples, not held-out causal evaluation.",
                  "A local crossing can contain recoverable risk; a warning does not prove an inevitable crash.",
                  "No terrain/contact/airborne measurement; source-time projection is a heuristic, not a dynamics model.",
                  "Reported returns, measurements, completed checkpoints and closed window remain unchanged."]}
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (out / "traces.json").write_text(json.dumps(traces, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps({"report": str((out / 'report.json').relative_to(ROOT)), **report["summary"],
                      "warning_bouts": sum(len(r["warning_bouts"]) for r in results),
                      "contract_controls_passed": len(report["synthetic_contract_controls"])}))


if __name__ == "__main__":
    main()
