"""Independent retained-evidence audit; run only after native probe exit.

Uses Python's standard library and the monitor's independent reward replay.
No Torch, NumPy, policy inference, device connection, training or signal calls.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def close(a, b, tolerance=1e-7):
    return number(a) and number(b) and abs(a-b) <= tolerance


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference(path):
    path = Path(path)
    return {"path": str(path.resolve().relative_to(ROOT)), "sha256": sha(path), "bytes": path.stat().st_size}


def percentile(values, fraction):
    ordered = sorted(values)
    point = (len(ordered)-1)*fraction
    low = int(point)
    high = min(low+1, len(ordered)-1)
    return ordered[low]+(ordered[high]-ordered[low])*(point-low)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canary", default="artifacts/pipeline-repair-20261122/native-10hz-topple-v2-001")
    parser.add_argument("--minimum-episodes", type=int, default=3)
    parser.add_argument("--expected-action-lease-seconds", type=float, choices=(.2, .25), default=.2)
    args = parser.parse_args()
    run = Path(args.canary)
    report_path, config_path = run / "report.json", run / "configuration.json"
    report, config = json.loads(report_path.read_text()), json.loads(config_path.read_text())
    if not report.get("completed_at_utc") or "final_counters" not in report:
        raise RuntimeError("Native probe has not published its final report; wait for confirmed process exit")
    errors, examples = Counter(), []
    def check(value, label, row=None):
        if not value:
            errors[label] += 1
            if len(examples) < 30:
                examples.append({"check": label, "rollout_index": row.get("rollout_index") if row else None,
                                 "index": row.get("index") if row else None})
    check(report.get("passed") is True and report.get("kind") == "native_pipeline_no_learning", "native_passed")
    check(not report.get("error_type") and not report.get("cleanup_error_type")
          and not report.get("collection_failure"), "no_native_failure")
    check(config.get("visual_reward", {}).get("topple_detector_version") == 2, "version2_configuration")
    check(sha(config_path) == report.get("config_sha256") == sha(report["config"]), "exact_configuration_hash")
    check(report.get("calibration") == config.get("race_calibration")
          and sha(config["race_calibration"]) == report.get("calibration_sha256"), "exact_calibration_hash")
    source_hashes = {str(p): sha(p) for p in sorted(Path("src/dawn_rl").glob("*.py"))}
    check(source_hashes == report.get("source_sha256"), "exact_native_source_hashes")
    check(sha(report["checkpoint"]) == report.get("checkpoint_sha256"), "unchanged_checkpoint_bytes")
    check(report.get("optimizer_updates") == 0 and report.get("initial_counters")
          == report.get("final_counters") and isinstance(report.get("initial_counters"), list)
          and len(report["initial_counters"]) == 3, "unchanged_no_learning_counters")
    check(report.get("torch_threads") == 1 and report.get("cpu_runtime_environment")
          == {"OMP_WAIT_POLICY": "PASSIVE", "KMP_BLOCKTIME": "0"}, "single_thread_passive_runtime")
    cleanup = report.get("cleanup_transport_diagnostics", {})
    check(report.get("environment_closed") is True and cleanup.get("failure_code") is None
          and all(cleanup.get(k) is v for k, v in {"closed": True, "stop_requested": True,
                                                "bridge_alive": False, "guardian_alive": False}.items()),
          "closed_environment_and_worker_exit")
    episodes = report.get("episodes", [])
    check(len(episodes) >= args.minimum_episodes, "minimum_completed_episodes")
    timing, environment = config["timing"], config["environment"]
    check(timing.get("capture_hz") == 60 and timing.get("history_hz") == 30
          and timing.get("control_hz") == 10 and timing.get("max_frame_age_seconds") == .08
          and timing.get("max_action_age_seconds") == args.expected_action_lease_seconds
          and config["transport"].get("max_action_age_seconds") == args.expected_action_lease_seconds
          and timing.get("max_history_gap_seconds") == .075
          and environment.get("max_visual_selection_age_seconds") == .04
          and config["transport"].get("source_uncertainty_seconds") == .002, "unchanged_timing_profile")
    source_refs = [reference(report_path), reference(config_path), reference(report["checkpoint"]),
                   reference(config["race_calibration"])]
    all_rows, summaries, epochs = [], [], []
    files = sorted(run.glob("transitions-*.jsonl"))
    check(len(files) == len(episodes), "exact_episode_transition_file_count")
    for episode in episodes:
        index, metrics = episode["index"], episode.get("metrics", {})
        path = run / f"transitions-{index:02d}.jsonl"
        raw = path.read_bytes()
        check(raw.endswith(b"\n"), "complete_transition_file")
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        source_refs.append(reference(path))
        all_rows.extend(rows)
        check(episode.get("passed") is True and episode.get("failures") == [], "episode_admission_passed")
        check(len(rows) == metrics.get("transitions") and len(rows) >= 100, "episode_transition_count")
        check(metrics.get("halt_confirmed") is True, "episode_halt_confirmed")
        for name, target in (("observed_source_hz", 60), ("scheduled_action_hz", 10)):
            value = metrics.get(name)
            check(number(value) and target*.9 <= value <= target*1.1, "measured_" + name)
        for name, limit in (("source_age_at_schedule_p95_ms", 100), ("action_interval_p95_ms", 120)):
            value = metrics.get(name)
            check(number(value) and value < limit, "native_" + name)
        schedules, source_ages, inference_ages, selection_ages, history_errors = [], [], [], [], []
        epoch_values = set()
        previous = None
        for row_index, row in enumerate(rows):
            check(row.get("event") == "transition" and row.get("rollout_index") == index
                  and row.get("index") == row_index, "chronological_episode_transition", row)
            check(row.get("action_accepted") is True and row.get("lease_expirations") == 0, "accepted_action_zero_lease_expiry", row)
            check(row.get("topple_detector_version") == 2, "explicit_v2_transition", row)
            decision = row.get("decision_observation_captured_at")
            inference_start, inference_end = row.get("inference_started_at"), row.get("inference_completed_at")
            dispatched, scheduled = row.get("action_dispatched_at"), row.get("scheduled_at")
            expiry, outcome = row.get("action_lease_expires_at"), row.get("outcome_observation_captured_at")
            chronological = all(number(v) for v in (decision, inference_start, inference_end, dispatched, scheduled, expiry, outcome))
            check(chronological, "finite_action_source_times", row)
            if chronological:
                check(decision <= inference_start <= inference_end <= dispatched <= scheduled < expiry,
                      "action_pipeline_order_and_lease", row)
                check(0 <= inference_start-decision <= timing["max_frame_age_seconds"]+1e-8,
                      "preinference_freshness", row)
                check(close(expiry, decision+timing["max_action_age_seconds"]), "source_bound_lease_identity", row)
                check(outcome > scheduled and (row.get("action") == 0 or outcome < expiry), "post_action_outcome_inside_lease", row)
                check(close((scheduled-decision)*1000, row.get("source_age_at_schedule_ms"), 1e-6), "schedule_age_arithmetic", row)
                if previous and previous.get("action") != 0:
                    check(scheduled < previous["action_lease_expires_at"], "prior_held_lease_replaced_in_time", row)
                schedules.append(scheduled)
                source_ages.append((scheduled-decision)*1000)
                inference_ages.append((inference_start-decision)*1000)
            check(row.get("decision_stream_epoch") == row.get("outcome_stream_epoch"), "same_stream_epoch", row)
            epoch_values.add(row.get("decision_stream_epoch"))
            check(row.get("decision_history_invalidations") == row.get("outcome_history_invalidations"), "same_history_context", row)
            if not row.get("terminated"):
                check(row.get("decision_observation_generation") == row.get("outcome_observation_generation"), "same_gameplay_generation", row)
            for prefix in ("decision", "outcome"):
                if prefix == "outcome" and row.get("terminated"):
                    continue
                stamps, sequences = row.get(prefix+"_history_frame_timestamps"), row.get(prefix+"_history_frame_sequence_ids")
                valid = (row.get(prefix+"_history_valid_frames") == 4 and isinstance(stamps, list)
                    and isinstance(sequences, list) and len(stamps) == len(sequences) == 4
                    and all(number(t) for t in stamps)
                    and all(type(s) is int and s >= 0 for s in sequences))
                check(valid, "four_genuine_history_frames", row)
                if valid:
                    check(all(b > a for a, b in zip(stamps, stamps[1:]))
                          and all(b > a for a, b in zip(sequences, sequences[1:]))
                          and stamps[-1] == row.get(prefix+"_observation_captured_at")
                          and sequences[-1] == row.get(prefix+"_source_sequence_id"), "history_chronology_and_head", row)
                    errors_at_targets = [abs(t-(stamps[-1]-(3-i)/30)) for i, t in enumerate(stamps)]
                    history_errors.extend(errors_at_targets)
                    check(max(errors_at_targets) <= .54/30+1e-8, "history_30hz_target_tolerance", row)
                    check(max(b-a for a, b in zip(stamps, stamps[1:])) <= timing["max_history_gap_seconds"], "history_gap_limit", row)
            age = row.get("outcome_age_at_selection_ms")
            if not row.get("terminated"):
                check(number(age) and 0 <= age < environment["max_visual_selection_age_seconds"]*1000, "outcome_selection_freshness", row)
            if number(age):
                selection_ages.append(age)
            if previous:
                check(row.get("decision_source_sequence_id") == previous.get("outcome_source_sequence_id")
                      and row.get("decision_observation_captured_at") == previous.get("outcome_observation_captured_at"),
                      "previous_outcome_used_for_next_decision", row)
            previous = row
        check(len(epoch_values) == 1 and next(iter(epoch_values), None) == metrics.get("stream_epoch"), "one_epoch_per_collection")
        epochs.extend(epoch_values)
        intervals = [(b-a)*1000 for a, b in zip(schedules, schedules[1:])]
        actual_hz = (len(schedules)-1)/(schedules[-1]-schedules[0]) if len(schedules) > 1 else None
        check(number(actual_hz) and 9 <= actual_hz <= 11, "independent_action_cadence")
        check(intervals and min(intervals) > 0 and percentile(intervals, .95) < 120, "independent_action_intervals")
        check(source_ages and percentile(source_ages, .95) < 100, "independent_schedule_age")
        summaries.append({"index": index, "transitions": len(rows), "stream_epochs": sorted(epoch_values),
            "observed_source_hz": metrics.get("observed_source_hz"), "reported_action_hz": metrics.get("scheduled_action_hz"),
            "independent_action_hz": actual_hz, "action_interval_p95_ms": percentile(intervals, .95) if intervals else None,
            "action_interval_max_ms": max(intervals, default=None),
            "preinference_age_max_ms": max(inference_ages, default=None),
            "source_age_at_schedule_p95_ms": percentile(source_ages, .95) if source_ages else None,
            "outcome_selection_age_max_ms": max(selection_ages, default=None),
            "history_target_error_max_ms": max(history_errors, default=0)*1000,
            "halt_confirmed": metrics.get("halt_confirmed"), "termination_reason": metrics.get("termination_reason"),
            "maximum_measured_distance_m": max((r["distance_m"] for r in rows if number(r.get("distance_m"))), default=None),
            "source_sequence_gaps": metrics.get("transport_source_sequence_gaps"),
            "consumer_overwritten_frames": metrics.get("transport_consumer_overwritten_frames")})
    check(len(set(epochs)) == len(episodes), "fresh_epoch_between_collections")
    monitor_path = Path("scripts/hcr_monitor/record_monitor_verification.py")
    spec = importlib.util.spec_from_file_location("independent_native_reward_monitor", monitor_path)
    monitor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(monitor)
    audit = monitor.audit_rewards(all_rows, config)
    check(audit.get("passed") is True and audit.get("fully_verified") is True, "independent_reward_fully_verified")
    audit_path = run / "independent-reward-audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    summary = {"schema_version": 1, "kind": "independent_native_v2_canary_audit", "passed": not errors,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(), "canary": str(run),
        "expected_action_lease_seconds": args.expected_action_lease_seconds,
        "episodes": summaries, "transitions": len(all_rows), "optimizer_updates": report.get("optimizer_updates"),
        "initial_counters": report.get("initial_counters"), "final_counters": report.get("final_counters"),
        "checkpoint_unchanged": sha(report["checkpoint"]) == report.get("checkpoint_sha256"),
        "environment_closed": report.get("environment_closed"), "transport_cleanup": cleanup,
        "evidence": source_refs, "reward_audit": reference(audit_path), "native_source_sha256": source_hashes,
        "audit_source_sha256": {str(monitor_path): sha(monitor_path), str(Path(__file__).resolve().relative_to(ROOT)): sha(__file__)},
        "error_count": sum(errors.values()), "error_counts": dict(errors), "error_examples": examples,
        "scope": "Completed native no-learning collections only. Reported source60Hz corroborated by source telemetry; action cadence independently computed from retained ACK times. No optimizer learning or effective game-input latency measurement is claimed.",
        "limitations": ["Scalar/history provenance audit is not independent pixel ground truth.",
            "Post-exit report and file integrity are checked here; root independently confirms exact process exit.",
            "Canary success does not guarantee full-window stability or policy improvement."]}
    summary_path = run / "independent-native-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": not errors, "episodes": len(episodes), "transitions": len(all_rows),
        "reward_fully_verified": audit.get("fully_verified"), "error_counts": dict(errors),
        "summary": str(summary_path), "reward_audit": str(audit_path)}, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
