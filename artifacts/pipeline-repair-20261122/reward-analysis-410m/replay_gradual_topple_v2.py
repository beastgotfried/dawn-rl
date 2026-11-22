"""Replay implemented v1/v2 topple semantics on immutable stopped-run records.

This script neither trains nor edits source/configuration. It refuses a main
event file without a final run_finished record. Invoke only after the operator
confirms the live trainer has stopped. Outputs are hypothetical reward evidence,
never replacements for recorded returns or completed learner publications.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parent


def require(value, message):
    if not value:
        raise RuntimeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def load_json(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), {"path": relative(path), "sha256": digest(raw), "bytes": len(raw)}


def load_rows(path):
    raw = Path(path).read_bytes()
    require(raw.endswith(b"\n"), "Event/transition file has an unfinished row")
    return [json.loads(line) for line in raw.splitlines() if line.strip()], {
        "path": relative(path), "sha256": digest(raw), "bytes": len(raw)}


def measurement(event):
    if not event.get("late_terminal"):
        return event
    before = event.get("pre_terminal_visual_reward_evidence")
    require(isinstance(before, dict), "Late terminal lacks original gameplay evidence")
    return {**event, **before, "terminated": False,
            "reward_deferred": event.get("pre_terminal_reward_deferred", False)}


def replay_case(label, role, rows, config, monitor, tracker_class, config_class, publication=None):
    cfg1 = config_class(**{**config["visual_reward"], "topple_detector_version": 1})
    cfg2 = replace(cfg1, topple_detector_version=2)
    trackers = {1: tracker_class(cfg1), 2: tracker_class(cfg2)}
    independent = {1: monitor._ToppleEvidence(), 2: monitor._ToppleEvidenceV2()}
    configs = {1: vars(cfg1), 2: vars(cfg2)}
    previous = None
    compared = []
    mismatches = []
    for event in rows:
        record = measurement(event)
        stamp, sequence = record.get("outcome_observation_captured_at"), record.get("outcome_source_sequence_id")
        context = tuple(record.get(key) for key in monitor.STREAM_FIELDS)
        prior_stamp = previous.get("outcome_observation_captured_at") if previous else None
        dt = stamp-prior_stamp if number(stamp) and number(prior_stamp) else None
        contiguous = (previous is not None and context == tuple(previous.get(k) for k in monitor.STREAM_FIELDS)
            and number(dt) and 0 < dt <= cfg1.max_sample_gap_seconds
            and monitor._integer(sequence) and monitor._integer(previous.get("outcome_source_sequence_id"))
            and sequence > previous["outcome_source_sequence_id"])
        angle = record.get("body_angle_deg")
        eligible = (number(angle) and -180 <= angle <= 180 and number(stamp) and stamp >= 0
            and monitor._integer(sequence) and all(monitor._integer(v) for v in context)
            and number(record.get("distance_m")) and not record.get("reward_deferred")
            and not record.get("terminated") and record.get("visual_reward_suppressed") is None)
        values = {}
        for version in (1, 2):
            value = trackers[version].observe(angle, stamp, contiguous=contiguous, eligible=eligible)
            check = independent[version].update(record, contiguous, configs[version])
            for key, expected in check.items():
                actual = value.get(key)
                equal = (actual is expected if type(expected) is bool
                         else number(actual) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-8))
                if not equal:
                    mismatches.append({"index": event["index"], "version": version, "field": key,
                                       "actual": actual, "independent": expected})
            values[version] = value
        old = values[1]
        for key in ("reward_topple_risk", "topple_risk_confirmed", *monitor.TOPPLE_FIELDS):
            actual, expected = record.get(key), old[key]
            equal = (actual is expected if type(expected) is bool
                     else number(actual) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-8))
            if not equal:
                mismatches.append({"index": event["index"], "version": "recorded_v1", "field": key,
                                   "recorded": actual, "replayed": expected})
        compared.append({"index": event["index"], "rollout_index": event.get("rollout_index"),
            "behavior_policy_version": event.get("policy_version"), "source_timestamp": stamp,
            "source_sequence_id": sequence, "stream_context": context, "distance_m": record.get("distance_m"),
            "body_angle_deg": angle, "action": event.get("action"), "eligible": eligible,
            "contiguous": contiguous, "recorded_reward_topple_risk": event.get("reward_topple_risk"),
            "v1": values[1], "v2": values[2]})
        previous = record
    region = [row for row in compared if number(row["distance_m"]) and 390 <= row["distance_m"] <= 430]
    # Include the approach for policies whose first charge precedes390m.
    approach = [row for row in compared if number(row["distance_m"]) and 360 <= row["distance_m"] <= 430]
    def occurrence(scope, version, charge):
        key = "v" + str(version)
        found = next((row for row in scope if (row[key]["reward_topple_risk"] < 0 if charge
                                              else row[key]["topple_risk_confirmed"])), None)
        return ({"index": found["index"], "timestamp": found["source_timestamp"],
                 "distance_m": found["distance_m"], "angle_deg": found["body_angle_deg"],
                 "reward_topple_risk": found[key]["reward_topple_risk"]} if found else None)
    metrics = {}
    for version in (1, 2):
        key = "v" + str(version)
        metrics[key] = {"episode_cost": sum(row[key]["reward_topple_risk"] for row in compared),
            "region_cost": sum(row[key]["reward_topple_risk"] for row in region),
            "region_confirmed_rows": sum(row[key]["topple_risk_confirmed"] for row in region),
            "region_charged_rows": sum(row[key]["reward_topple_risk"] < 0 for row in region),
            "first_confirmation_approach_360_430m": occurrence(approach, version, False),
            "first_charge_approach_360_430m": occurrence(approach, version, True)}
    summary = {"label": label, "role": role, "completed_update_publication": publication,
        "transitions": len(rows), "maximum_measured_distance_m": max(
            (r["distance_m"] for r in compared if number(r["distance_m"])), default=None),
        "region_rows": len(region), "region_max_abs_angle_deg": max(
            (abs(r["body_angle_deg"]) for r in region if number(r["body_angle_deg"])), default=None),
        "region_ineligible_rows": sum(not r["eligible"] for r in region),
        "v1": metrics["v1"], "v2": metrics["v2"],
        "independent_replay_mismatches": len(mismatches), "mismatch_examples": mismatches[:20]}
    return summary, compared


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="artifacts/hcr-10hz-023")
    parser.add_argument("--canary", default="artifacts/pipeline-repair-20261122/native-10hz-topple-003")
    parser.add_argument("--output", default=str(BASE / "implemented-v2-replay"))
    args = parser.parse_args()
    run, canary, output = Path(args.run), Path(args.canary), Path(args.output)
    require(not output.exists(), "Use a new absent replay output directory")
    status, status_ref = load_json(run / "status.json")
    require(status.get("status") not in {"collecting", "optimizing", "starting", "validating", "running"},
            "Refusing replay preparation work while the main trainer is active")
    events, events_ref = load_rows(run / "events.jsonl")
    require(events[-1].get("event") == "run_finished", "Main run has not published its final stopped record")
    config, config_ref = load_json(run / "configuration.json")
    require(config.get("visual_reward", {}).get("topple_detector_version", 1) == 1,
            "This replay requires the original v1 main configuration")
    # Imports occur only after the stopped-artifact checks, never at script load.
    from dawn_rl.visual_reward import ToppleRiskTracker, VisualRewardConfig
    monitor_path = Path("scripts/hcr_monitor/record_monitor_verification.py")
    spec = importlib.util.spec_from_file_location("topple_replay_monitor", monitor_path)
    monitor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(monitor)
    original_audit = monitor.audit_rewards(events, config)
    require(original_audit.get("fully_verified") is True, "Original v1 reward audit failed or coverage incomplete")
    groups = defaultdict(list)
    for event in events:
        if event.get("event") == "transition":
            groups[event["policy_version"]].append(event)
    publications = {e["policy_version"]-1: e for e in events
                    if e.get("event") == "update_completed" and e.get("updated") is True}
    selected = ((175, "recorded_gradual_outward_example"), (179, "recorded_gradual_outward_example"),
                (180, "recorded_gradual_outward_example"), (176, "successful_390_430m_crossing"),
                (181, "successful_390_430m_crossing"))
    summaries, traces = [], {}
    for policy, role in selected:
        require(policy in groups and policy in publications, "Selected behavior policy lacks completed update")
        rows, publication = groups[policy], publications[policy]
        require(len(rows) == publication["collected_steps"], "Completed update transition count differs")
        info = {k: publication[k] for k in ("policy_version", "updated", "collected_steps", "total_optimizer_steps")}
        label = "main_behavior_" + str(policy)
        summary, trace = replay_case(label, role, rows, config, monitor, ToppleRiskTracker, VisualRewardConfig, info)
        summaries.append(summary)
        traces[label] = trace
    canary_report, canary_report_ref = load_json(canary / "report.json")
    require(canary_report.get("passed") is True, "Selected canary is not a passed no-learning canary")
    control_rows, control_ref = load_rows(canary / "transitions-00.jsonl")
    control_config, control_config_ref = load_json(canary / "configuration.json")
    summary, trace = replay_case("canary003_episode0", "recovered_high_tilt_crossing_negative_control",
        control_rows, control_config, monitor, ToppleRiskTracker, VisualRewardConfig)
    summaries.append(summary)
    traces[summary["label"]] = trace
    sources = {relative(path): digest(Path(path).read_bytes()) for path in (
        "src/dawn_rl/visual_reward.py", "scripts/hcr_monitor/record_monitor_verification.py", __file__)}
    result = {"schema_version": 1, "kind": "implemented_v1_v2_archived_scalar_trajectory_replay",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_evidence": [events_ref, config_ref, status_ref, canary_report_ref, control_ref, control_config_ref],
        "implementation_sha256": sources,
        "candidate_visual_reward_configuration": {**config["visual_reward"], "topple_detector_version": 2},
        "original_v1_audit": original_audit, "cases": summaries,
        "all_production_independent_and_original_v1_comparisons_passed": all(
            s["independent_replay_mismatches"] == 0 for s in summaries),
        "negative_control_region_zero_cost": all(s["v2"]["region_cost"] == 0 for s in summaries
            if "crossing" in s["role"]),
        "scope": "Hypothetical candidate reward on already recorded accepted scalar poses/actions. No pixel inference, no retraining, no native operations; original returns are unchanged.",
        "limitations": ["These are selected diagnostic examples and crossing controls, not a held-out performance evaluation.",
            "A confirmed row is not necessarily charged: v2 charges only intervals after prior confirmation and applies caps.",
            "No contact, terrain, airborne, landing, action causality or guaranteed policy improvement is established.",
            "A successful crossing is local390–430m behavior, not a claim that the full episode succeeded.",
            "The earlier bounded-window predicate replay is superseded; these outputs use the implemented constant-memory v2 semantics."]}
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (output / "trajectory-comparison.jsonl").write_text("".join(
        json.dumps({"case": label, **row}, separators=(",", ":"), allow_nan=False) + "\n"
        for label, rows in traces.items() for row in rows))
    lines = ["# Implemented topple v1/v2: retained trajectory replay", "", result["scope"], "",
        "| Case | Max measured m | Region max tilt | v1 region cost | v2 region cost | v2 confirmed / charged rows |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in summaries:
        angle = row['region_max_abs_angle_deg']
        lines.append(f"| {row['label']} | {row['maximum_measured_distance_m']} | {angle:.2f}° | "
                     f"{row['v1']['region_cost']:.6f} | {row['v2']['region_cost']:.6f} | "
                     f"{row['v2']['region_confirmed_rows']} / {row['v2']['region_charged_rows']} |")
    lines += ["", "Region:390–430m. JSON separately records first confirmation and first actual charge over the360–430m approach.",
              "", "Original v1 audit fully verified: " + str(original_audit['fully_verified']) + ".",
              "Production versus independent replay comparisons passed: " + str(result['all_production_independent_and_original_v1_comparisons_passed']) + ".", ""]
    lines += ["- " + value for value in result['limitations']]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"report": relative(output / "report.json"),
        "comparison_passed": result['all_production_independent_and_original_v1_comparisons_passed'],
        "negative_controls_zero": result['negative_control_region_zero_cost'],
        "cases": [{"label": r['label'], "v1_region_cost": r['v1']['region_cost'],
                   "v2_region_cost": r['v2']['region_cost']} for r in summaries]}, indent=2))
    return 0 if result['all_production_independent_and_original_v1_comparisons_passed'] else 1


if __name__ == "__main__":
    raise SystemExit(main())
