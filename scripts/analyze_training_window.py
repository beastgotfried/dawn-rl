#!/usr/bin/env python3
"""Export descriptive retained-run comparisons without Torch or device access.

Example:
  python scripts/analyze_training_window.py --runs artifacts/<canary> artifacts/<continuation> --output artifacts/window-analysis

Exports remain INTERIM unless --final is supplied after every selected run has
a matching terminal status and run_finished event, or retained evidence proves
an ended startup validation failure before training records were created.
Failed partial trajectories are counted, never invented or included as
completed distance observations.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASELINE = [ROOT / f"artifacts/hcr-long-10hz-{number:03}" for number in (17, 18, 19)]
TERMINAL_STATUSES = {"completed", "failed", "stopped"}
LEGACY_COMPONENTS = ("reward_progress", "reward_terminal", "reward_refuel", "reward_stall")
COMPONENTS = (*LEGACY_COMPONENTS, "reward_topple_risk")
TIMINGS = (
    "source_age_at_schedule_ms", "inference_duration_ms", "inference_completed_to_dispatch_ms",
    "inference_completed_to_ack_ms", "action_dispatch_to_ack_ms", "outcome_age_at_selection_ms",
    "outcome_selection_to_reward_ms", "action_interval_ms",
)


def finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    index = fraction * (len(values)-1)
    low, high = math.floor(index), math.ceil(index)
    return values[low] + (values[high]-values[low]) * (index-low)


def distribution(values: list[float]) -> dict:
    return {"samples": len(values), "p50": percentile(values, .5), "p95": percentile(values, .95),
            "p99": percentile(values, .99), "max": max(values) if values else None}


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def timestamp(value: Any) -> float | None:
    try:
        parsed = datetime.fromisoformat(value)
        return parsed.timestamp() if parsed.tzinfo is not None else None
    except (TypeError, ValueError):
        return None


def load_json(path: Path, *, required: bool = False) -> tuple[dict, str | None]:
    if not path.is_file():
        if required:
            raise ValueError(f"Required retained file is missing: {path}")
        return {}, None
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value, hashlib.sha256(raw).hexdigest()


def label(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def empty_rollout(run: Path, index: int, episode_index: int = 0) -> dict:
    return {"run": label(run), "rollout_index": index, "batch_episode_index": episode_index,
            "accepted_rows": 0, "batch_row_indices": [],
            "behavior_policy": None, "max_trusted_distance_m": None, "last_trusted_distance_m": None,
            "trusted_distance_samples": 0, "last_trusted_distance_captured_at": None,
            "terminal_distance_m": None, "terminal_blind_seconds": None,
            "episode_return": 0., "reward_components": {name: 0. for name in COMPONENTS},
            "component_rows": 0, "terminal": False, "truncated": False,
            "collection_completed": False, "submitted_to_ppo": False, "checkpointed_update": False,
            "optimizer_exposures": None, "unique_rows_optimized": None, "epochs_completed": None,
            "result_policy": None, "update_metrics_source": None}


def record_transition(rollout: dict, row: dict, confidence_minimum: float, samples: dict) -> None:
    rollout["accepted_rows"] += 1
    rollout["batch_row_indices"].append(row.get("index"))
    if rollout["behavior_policy"] is None:
        rollout["behavior_policy"] = row.get("policy_version")
    elif row.get("policy_version") != rollout["behavior_policy"]:
        raise ValueError("Behavior policy changed within one retained episode")
    if finite(row.get("reward")):
        rollout["episode_return"] += row["reward"]
    components = {name: row.get(name) for name in LEGACY_COMPONENTS}
    components["reward_topple_risk"] = row.get("reward_topple_risk", 0.0)
    if all(finite(value) for value in components.values()):
        rollout["component_rows"] += 1
        for name in COMPONENTS:
            rollout["reward_components"][name] += components[name]
    # A late terminal extends an existing action row. Its unreadable screen
    # must not erase the preceding trusted outcome measurement, and the extra
    # evidence must not duplicate action/reward counts. Legacy visual evidence
    # without its own confidence is deliberately not substituted here.
    pre_terminal = row.get("pre_terminal_distance_evidence")
    pre_eligible = (isinstance(pre_terminal, dict) and row.get("late_terminal") is True
                    and row.get("terminated") is True and pre_terminal.get("reward_deferred") is False
                    and finite(pre_terminal.get("outcome_observation_captured_at"))
                    and all(type(pre_terminal.get(key)) is int and pre_terminal[key] >= 0
                            for key in ("outcome_source_sequence_id", "outcome_stream_epoch")))
    if pre_eligible:
        prior_time = pre_terminal["outcome_observation_captured_at"]
        terminal_time = row.get("outcome_observation_captured_at")
        terminal_sequence = row.get("outcome_source_sequence_id")
        terminal_epoch = row.get("outcome_stream_epoch")
        pre_eligible = (finite(terminal_time) and prior_time < terminal_time
                        and (terminal_sequence is None or (type(terminal_sequence) is int
                             and pre_terminal["outcome_source_sequence_id"] < terminal_sequence))
                        and (terminal_epoch is None or terminal_epoch == pre_terminal["outcome_stream_epoch"]))
    measurements = ([pre_terminal] if pre_eligible else []) + [row]
    for measurement in measurements:
        distance, confidence = measurement.get("distance_m"), measurement.get("distance_confidence")
        if (finite(distance) and distance >= 0 and finite(confidence) and confidence >= confidence_minimum
                and measurement.get("reward_deferred") is not True):
            prior = rollout["max_trusted_distance_m"]
            rollout["max_trusted_distance_m"] = distance if prior is None else max(prior, distance)
            rollout["last_trusted_distance_m"] = distance
            rollout["last_trusted_distance_captured_at"] = measurement.get("outcome_observation_captured_at")
            rollout["trusted_distance_samples"] += 1
            if measurement is row and row.get("terminated") is True:
                rollout["terminal_distance_m"] = distance
    rollout["terminal"] = row.get("terminated") is True
    rollout["truncated"] = row.get("truncated") is True
    if rollout["terminal"]:
        last_time = rollout["last_trusted_distance_captured_at"]
        terminal_time = row.get("outcome_observation_captured_at")
        if finite(last_time) and finite(terminal_time) and terminal_time >= last_time:
            rollout["terminal_blind_seconds"] = terminal_time-last_time
    inferred = {}
    start, end = row.get("inference_started_at"), row.get("inference_completed_at")
    if finite(start) and finite(end):
        inferred["inference_duration_ms"] = (end-start)*1000
    for name, point in (("inference_completed_to_dispatch_ms", "action_dispatched_at"),
                        ("inference_completed_to_ack_ms", "scheduled_at")):
        if finite(end) and finite(row.get(point)):
            inferred[name] = (row[point]-end)*1000
    for name in TIMINGS:
        value = row.get(name, inferred.get(name))
        if value is None:
            value = inferred.get(name)
        if finite(value):
            samples[name].append(float(value))


def attach_update(rollout: dict, event: dict, minibatch_size: int, *, checkpointed: bool, source: str) -> None:
    n, steps = event.get("rollout_steps"), event.get("optimizer_steps")
    if type(n) is not int or n <= 0 or type(steps) is not int or steps < 0:
        raise ValueError("Update lacks a valid rollout size or optimizer step count")
    full, partial = divmod(steps, math.ceil(n/minibatch_size))
    exposures = full*n + partial*minibatch_size
    unique = n if full else partial*minibatch_size
    rollout.update(submitted_to_ppo=True, checkpointed_update=checkpointed,
                   submitted_rows=n, optimizer_exposures=event.get("optimizer_exposures", exposures),
                   unique_rows_optimized=event.get("unique_rows_optimized", unique),
                   epochs_completed=event.get("epochs_completed", full), epochs_started=event.get("epochs_started"),
                   result_policy=event.get("policy_version"), optimizer_steps=steps,
                   early_stop_kl=event.get("early_stop_kl"), final_full_batch_approx_kl=event.get("final_full_batch_approx_kl"),
                   final_full_batch_exact_categorical_kl=event.get("final_full_batch_exact_categorical_kl"),
                   behavior_checkpoint=event.get("behavior_checkpoint"), completed_checkpoint=event.get("completed_checkpoint"),
                   update_metrics_source=source,
                   exposure_source="explicit" if "optimizer_exposures" in event else "reconstructed_from_legacy_minibatch_counts")
    if (any(type(rollout[name]) is not int or rollout[name] < 0 for name in
            ("optimizer_exposures", "unique_rows_optimized", "epochs_completed"))
            or rollout["unique_rows_optimized"] > n
            or rollout["optimizer_exposures"] < rollout["unique_rows_optimized"]):
        raise ValueError("Invalid aggregate optimizer exposure evidence")
    if rollout["accepted_rows"] != n:
        rollout["row_count_mismatch"] = True


COLLECTION_FIELDS = (
    "collected_steps", "collection_seconds", "episode_seconds", "halt_seconds", "termination_reason",
    "observations_processed", "observed_source_hz", "scheduled_action_hz", "action_schedule_span_seconds",
    "inference_p95_ms", "inference_p99_ms", "publication_age_p50_ms", "publication_age_p95_ms",
    "publication_age_p99_ms", "action_selection_mode", "behavior_policy_version",
)


def attach_collection(episode: dict, event: dict) -> None:
    metrics = {key: event.get(key) for key in COLLECTION_FIELDS}
    if episode["collection_completed"] and episode["collection_metrics"] != metrics:
        raise ValueError("Conflicting collection summaries for one retained episode")
    episode.update(collection_completed=True, collection_metrics=metrics)
    if event.get("collected_steps") != episode["accepted_rows"]:
        episode["row_count_mismatch"] = True
    if "terminal" in episode and episode["accepted_rows"] and not (episode["terminal"] or episode["truncated"]):
        raise ValueError("Completed collection summary lacks a retained episode boundary")


def attach_batch_update(batch: dict, episodes: list[dict], event: dict,
                        minibatch_size: int, *, checkpointed: bool, source: str) -> None:
    """Keep one optimizer update separate from the races that supplied its rows."""
    if batch["submitted_to_ppo"]:
        raise ValueError("Duplicate optimizer update for one retained batch")
    policies = {episode["behavior_policy"] for episode in episodes if episode["behavior_policy"] is not None}
    if len(policies) > 1:
        raise ValueError("Optimizer batch contains different episode behavior policies")
    batch["behavior_policy"] = next(iter(policies), None)
    if (event.get("behavior_policy_version") is not None
            and event["behavior_policy_version"] != batch["behavior_policy"]):
        raise ValueError("Update summary disagrees with retained behavior policy")
    attach_update(batch, event, minibatch_size, checkpointed=checkpointed, source=source)
    exposures = event.get("optimizer_row_exposures")
    if exposures is not None:
        if (not isinstance(exposures, list) or len(exposures) != batch["submitted_rows"]
                or any(type(value) is not int or value < 0 for value in exposures)
                or sum(exposures) != batch["optimizer_exposures"]
                or sum(value > 0 for value in exposures) != batch["unique_rows_optimized"]):
            raise ValueError("Invalid per-row optimizer exposure evidence")
        indices = [index for episode in episodes for index in episode["batch_row_indices"]]
        if (any(type(index) is not int for index in indices)
                or sorted(indices) != list(range(batch["submitted_rows"]))):
            raise ValueError("Episode rows do not partition the optimizer batch")
    for episode in episodes:
        episode.update(submitted_to_ppo=True, checkpointed_update=checkpointed,
                       submitted_rows=episode["accepted_rows"], result_policy=batch["result_policy"],
                       update_metrics_source=source)
        if exposures is not None:
            visits = [exposures[index] for index in episode["batch_row_indices"]]
            episode.update(optimizer_exposures=sum(visits), unique_rows_optimized=sum(value > 0 for value in visits),
                           exposure_source="explicit_per_row")
        elif len(episodes) == 1:
            for name in ("optimizer_exposures", "unique_rows_optimized", "exposure_source"):
                episode[name] = batch.get(name)
        else:
            # A total cannot establish which race supplied the visited rows.
            # Preserve the measured batch total without multiplying it by races.
            episode["exposure_source"] = "unavailable_per_episode; retained_on_optimizer_batch"
        if len(episodes) == 1:
            for name in ("epochs_completed", "epochs_started", "optimizer_steps", "early_stop_kl",
                         "final_full_batch_approx_kl"):
                episode[name] = batch.get(name)


def startup_failure_record(run: Path, launch_error: dict, error_hash: str | None,
                           config_hash: str | None) -> dict | None:
    """Recognize an ended startup from bound evidence, without creating status.

    training_started=false alone is insufficient: a validated main collection
    may fail before its first optimizer update. Existing training artifacts
    therefore exclude this branch even when that flag is false.
    """
    absent = ("status.json", "events.jsonl", "checkpoint-initial.pt", "checkpoint-latest.pt")
    if (any((run/name).exists() for name in absent) or launch_error.get("status") != "failed"
            or launch_error.get("training_started") is not False):
        return None
    readiness, readiness_hash = load_json(run/"readiness.json")
    monitor, monitor_hash = load_json(run/"monitor-verification.json")
    provenance_paths = sorted(run.glob("recovery-*/startup-checkpoint-provenance.json"))
    if len(provenance_paths) != 1:
        return None
    provenance_path = provenance_paths[0]
    provenance, provenance_hash = load_json(provenance_path)
    identity = monitor.get("run_identity") or {}
    process = identity.get("process_identity") or {}
    cleanup = launch_error.get("cleanup_transport_diagnostics") or {}
    failure = launch_error.get("collection_failure") or {}
    if not all((
        readiness.get("training_started") is False,
        readiness.get("live_validated") is False,
        monitor.get("run_dir") == label(run),
        identity.get("run_dir") == label(run),
        monitor.get("status") == "startup_validation_failed",
        monitor.get("status_available") is False,
        monitor.get("events_available") is False,
        monitor.get("process_matches") is False,
        monitor.get("process") == "",
        monitor.get("process_identity_recorded") is True,
        type(process.get("pid")) is int and process["pid"] > 0,
        process.get("pid") == monitor.get("pid") == provenance.get("pid"),
        isinstance(process.get("started_at"), str) and bool(process["started_at"]),
        isinstance(process.get("argv"), list) and bool(process["argv"]),
        timestamp(monitor.get("verified_at_utc")) is not None,
        provenance.get("schema_version") == 1,
        provenance.get("from_run_dir") == label(run),
        bool(provenance.get("window_id")),
        provenance.get("window_id") == monitor.get("window_id") == identity.get("window_id"),
        provenance.get("monitor_stop_after_utc") == identity.get("monitor_stop_after_utc"),
        provenance.get("launch_error_sha256") == error_hash,
        provenance.get("readiness_sha256") == readiness_hash,
        provenance.get("configuration_sha256") == config_hash,
        (identity.get("launch_configuration_identity") or {}).get("sha256") == config_hash,
        monitor.get("error", {}).get("collection_failure") == failure,
        monitor.get("error", {}).get("cleanup_transport_diagnostics") == cleanup,
        failure.get("halt_confirmed") is True,
        cleanup.get("failure_code") is None,
        cleanup.get("closed") is True,
        cleanup.get("stop_requested") is True,
        cleanup.get("bridge_alive") is False,
        cleanup.get("guardian_alive") is False,
    )):
        return None
    hashes = {"configuration.json": config_hash, "launch-error.json": error_hash,
              "readiness.json": readiness_hash, "monitor-verification.json": monitor_hash,
              str(provenance_path.relative_to(run)): provenance_hash}
    if (any((run/name).exists() for name in absent)
            or any(load_json(run/name)[1] != digest for name, digest in hashes.items())):
        return None
    count = failure.get("completed_partial_steps")
    return {"evidence": "Hash-bound startup failure, readiness, and retained process-absence verification",
            "process_absence_verified_at_utc": monitor["verified_at_utc"],
            "window_id": provenance["window_id"], "phase": failure.get("phase"),
            "reason": launch_error.get("diagnostic"),
            "validated_partial_steps": count if type(count) is int and count >= 0 else None,
            "halt_confirmed": True, "transport_cleanup_verified": True,
            "source_sha256": hashes}


def read_run(run: Path) -> dict:
    status, status_hash = load_json(run/"status.json")
    config, config_hash = load_json(run/"configuration.json", required=True)
    launch_error, error_hash = load_json(run/"launch-error.json")
    minimum = config.get("reward", {}).get("min_confidence", .9)
    minibatch = config.get("ppo", {}).get("minibatch_size", 32)
    if not finite(minimum) or type(minibatch) is not int or minibatch <= 0:
        raise ValueError(f"Invalid retained reward/PPO configuration: {run}")
    rollouts, batches, failures, compatibility = {}, {}, [], []
    timings = {name: [] for name in TIMINGS}
    active_index = None
    finished = None
    warnings = []

    def batch_record(index):
        if type(index) is not int or index < 0:
            raise ValueError(f"Event lacks a valid optimizer batch index: {run}")
        if index not in batches:
            batches[index] = {"run": label(run), "rollout_index": index, "metric_scope": "optimizer_batch",
                              "accepted_rows": 0, "collection_completed": False, "submitted_to_ppo": False,
                              "checkpointed_update": False}
        return batches[index]

    def episode_record(index, episode_index=0):
        batch_record(index)
        if type(episode_index) is not int or episode_index < 0:
            raise ValueError(f"Event lacks a valid batch episode index: {run}")
        return rollouts.setdefault((index, episode_index), empty_rollout(run, index, episode_index))

    def batch_episodes(index):
        return [row for (batch_index, _), row in sorted(rollouts.items()) if batch_index == index]
    digest = hashlib.sha256()
    events_path = run/"events.jsonl"
    if events_path.is_file():
        with events_path.open("rb") as stream:
            for line_number, raw in enumerate(stream, 1):
                digest.update(raw)
                if not raw.strip():
                    continue
                if not raw.endswith(b"\n"):
                    warnings.append(f"Ignored unfinished event line {line_number}; snapshot is interim.")
                    break
                try:
                    event = json.loads(raw)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid complete event line {run}:{line_number}") from error
                kind = event.get("event")
                if kind == "transition":
                    active_index = event.get("rollout_index")
                    batch = batch_record(active_index)
                    rollout = episode_record(active_index, event.get("batch_episode_index", 0))
                    if batch["collection_completed"] or rollout["terminal"] or rollout["truncated"]:
                        raise ValueError(f"Transition follows a closed collection or episode boundary: {run}:{line_number}")
                    record_transition(rollout, event, minimum, timings)
                    batch["accepted_rows"] += 1
                    if "batch_episode_index" in event:
                        batch["multi_episode_evidence"] = True
                elif kind == "episode_collected":
                    index = event.get("rollout_index", active_index)
                    batch = batch_record(index)
                    batch["multi_episode_evidence"] = True
                    if "batch_episode_index" not in event:
                        raise ValueError("Per-episode collection summary lacks explicit episode identity")
                    attach_collection(episode_record(index, event["batch_episode_index"]), event)
                elif kind == "rollout_collected":
                    index = event.get("rollout_index", active_index)
                    if index is None:
                        warnings.append("Collection summary has no retained transition group.")
                        continue
                    batch = batch_record(index)
                    attach_collection(batch, event)
                    if event.get("metric_scope") == "multi_episode_batch":
                        batch["multi_episode_evidence"] = True
                        summaries = event.get("episode_metrics")
                        if not isinstance(summaries, list) or not summaries:
                            raise ValueError("Multi-episode batch lacks separate episode summaries")
                        identities = [summary.get("batch_episode_index") for summary in summaries
                                      if isinstance(summary, dict)]
                        if (len(identities) != len(summaries) or any(type(value) is not int for value in identities)
                                or sorted(identities) != list(range(len(summaries)))):
                            raise ValueError("Multi-episode batch has invalid or duplicate episode identities")
                        for summary in summaries:
                            attach_collection(episode_record(index, summary["batch_episode_index"]), summary)
                        if len(batch_episodes(index)) != len(summaries):
                            raise ValueError("Multi-episode summaries do not match retained episode groups")
                        batch["episodes_collected"] = len(summaries)
                    elif batch.get("multi_episode_evidence"):
                        raise ValueError("Per-episode rows require an explicitly scoped multi-episode batch summary")
                    else:
                        attach_collection(episode_record(index), event)
                elif kind == "update_completed":
                    index = event.get("rollout_index", active_index)
                    if index is None:
                        warnings.append("Update summary has no retained transition group.")
                        continue
                    batch = batch_record(index)
                    attach_batch_update(batch, batch_episodes(index), event, minibatch,
                                        checkpointed=True, source="update_completed event")
                elif kind == "failed_collection":
                    failures.append(event)
                elif kind == "collection_discarded":
                    compatibility.append(event)
                elif kind == "run_finished":
                    finished = event
    # Status can retain a committed in-memory update whose subsequent checkpoint
    # write failed. Preserve this distinction rather than losing its exposure.
    committed = sum(row["submitted_to_ppo"] for row in batches.values())
    if status.get("updates_completed", 0) > committed and isinstance(status.get("last_update"), dict):
        pending = [row for row in batches.values() if row["collection_completed"] and not row["submitted_to_ppo"]]
        if len(pending) == 1 and status["updates_completed"] == committed+1:
            attach_batch_update(pending[0], batch_episodes(pending[0]["rollout_index"]),
                                status["last_update"], minibatch, checkpointed=False,
                                source="status.last_update; checkpoint publication not confirmed")
        else:
            warnings.append("Status reports additional updates that cannot be paired to retained transition groups.")
    records = failures or compatibility  # Do not add the compatibility duplicate.
    failure_records = []
    for record in records:
        count = record.get("completed_partial_steps", record.get("discarded_steps"))
        failure_records.append({"completed_partial_steps": count if type(count) is int and count >= 0 else None,
                                "reason": record.get("reason"), "phase": record.get("phase"),
                                "evidence": "failed_collection" if failures else "collection_discarded"})
    if status.get("error", {}).get("phase") == "collecting" and launch_error:
        context = launch_error.get("collection_failure") or {}
        count = context.get("completed_partial_steps")
        failure_records.append({"completed_partial_steps": count if type(count) is int and count >= 0 else None,
                                "reason": "historical_unlogged_collection_failure", "phase": context.get("phase"),
                                "evidence": "status.error.phase + launch-error; count unknown unless explicitly retained"})
    failure_count = max(len(failure_records), status.get("failed_collection_attempts", status.get("discarded_rollouts", 0)))
    known = sum(row["completed_partial_steps"] for row in failure_records if row["completed_partial_steps"] is not None)
    if type(status.get("discarded_completed_steps")) is int:
        known = status["discarded_completed_steps"]
    unknown = max(0, failure_count-sum(row["completed_partial_steps"] is not None for row in failure_records))
    if type(status.get("discarded_attempts_unknown_steps")) is int:
        unknown = status["discarded_attempts_unknown_steps"]
    current_status, current_hash = load_json(run/"status.json")
    if any(row.get("row_count_mismatch") for row in [*rollouts.values(), *batches.values()]):
        warnings.append("At least one collection or update size differs from its retained transition rows.")
    if any(row["submitted_to_ppo"] and not row["collection_completed"] for row in rollouts.values()):
        warnings.append("A submitted episode lacks its own completed collection summary.")
    if any(row["submitted_to_ppo"] and row["component_rows"] != row["accepted_rows"] for row in rollouts.values()):
        warnings.append("Reward component totals require the four original explicit values; optional topple-risk cost defaults to zero on historical rows. Other missing components were not inferred.")
    changed = current_hash != status_hash
    if changed:
        warnings.append("Status changed during export; snapshot is interim and should be refreshed.")
    recorded_finished = (finished is not None and status.get("status") in TERMINAL_STATUSES
                         and finished.get("status") == status.get("status") and not changed
                         and not any("unfinished event" in value for value in warnings))
    startup_failure = startup_failure_record(run, launch_error, error_hash, config_hash) if not status_hash else None
    if startup_failure is not None:
        recorded_finished = True
    started = timestamp(status.get("started_at_utc"))
    elapsed = finished.get("elapsed_seconds") if finished else status.get("elapsed_seconds")
    elapsed = float(elapsed) if finite(elapsed) and elapsed >= 0 else None
    result = {"run": label(run), "status": "startup_validation_failed" if startup_failure else current_status.get("status", "not_yet_recorded"),
              "recorded_finished": recorded_finished, "started_timestamp": started, "elapsed_seconds": elapsed,
              "status_available": status_hash is not None, "events_available": events_path.is_file(),
              "learner_counters": status.get("learner_counters"),
              "startup_validation_failures": int(startup_failure is not None), "startup_failure": startup_failure,
              "finished_timestamp": started+elapsed if recorded_finished and started is not None and elapsed is not None else None,
              "environment_closed": status.get("environment_closed"), "failed_collection_attempts": failure_count,
              "discarded_completed_steps_known": known, "failed_attempts_with_unknown_step_count": unknown,
              "failure_records": failure_records, "collection_retries": status.get("collection_retries"),
              "rollouts": sorted(rollouts.values(), key=lambda row: (row["rollout_index"], row["batch_episode_index"])),
              "optimizer_batches": sorted(batches.values(), key=lambda row: row["rollout_index"]),
              "timing_samples": timings, "warnings": warnings,
              "configuration": {key: config.get(key) for key in ("timing", "ppo", "reward", "visual_reward", "training_batch")},
              "source_sha256": {"status.json": status_hash, "configuration.json": config_hash,
                                "events.jsonl": digest.hexdigest() if events_path.is_file() else None,
                                "launch-error.json": error_hash}}
    if startup_failure is not None:
        result["source_sha256"].update(startup_failure["source_sha256"])
    return result


def distance_statistics(rows: list[dict]) -> dict:
    values = [row["max_trusted_distance_m"] for row in rows if finite(row["max_trusted_distance_m"])]
    return {"episodes": len(rows), "samples": len(values), "missing_trusted_distance": len(rows)-len(values),
            "mean_m": mean(values), "median_m": percentile(values, .5), "p10_m": percentile(values, .1),
            "best_m": max(values) if values else None,
            "crossings": {str(threshold): {"count": sum(value >= threshold for value in values),
                                          "known_distance_denominator": len(values),
                                          "rate": sum(value >= threshold for value in values)/len(values) if values else None}
                          for threshold in (410, 500, 520, 550)}}


def summarize(runs: list[dict]) -> dict:
    rollouts = [row for run in runs for row in run["rollouts"]]
    submitted = [row for row in rollouts if row["submitted_to_ppo"]]
    updates = [row for run in runs for row in run.get("optimizer_batches", run["rollouts"])
               if row["submitted_to_ppo"]]
    terminal_races = [row for row in submitted if row["collection_completed"] and row["terminal"] and not row["truncated"]]
    censored = [row for row in submitted if row["truncated"]]
    # Nonoverlapping groups use chronological terminal races, including ones
    # with missing distance, so OCR gaps cannot silently change batch membership.
    complete_batches = []
    for start in range(0, len(terminal_races)-9, 10):
        batch_rows = terminal_races[start:start+10]
        complete_batches.append({"batch_index": start//10, "first_terminal_race_number": start+1,
                                 "last_terminal_race_number": start+10,
                                 **distance_statistics(batch_rows),
                                 "race_identities": [{key: row[key] for key in ("run", "rollout_index", "batch_episode_index")}
                                                     for row in batch_rows]})
    remainder = terminal_races[len(complete_batches)*10:]
    first_batch = complete_batches[0] if complete_batches else None
    last_batch = complete_batches[-1] if len(complete_batches) >= 2 else None
    elapsed_runs = [run for run in runs if run["elapsed_seconds"] is not None]
    wall = sum(run["elapsed_seconds"] for run in elapsed_runs)
    starts = [run["started_timestamp"] for run in runs if run["started_timestamp"] is not None]
    ends = [run["started_timestamp"]+run["elapsed_seconds"] for run in runs
            if run["started_timestamp"] is not None and run["elapsed_seconds"] is not None]
    span = max(ends)-min(starts) if starts and ends else None
    total_rows = sum(row["submitted_rows"] for row in updates)
    exposures = sum(row["optimizer_exposures"] for row in updates)
    unique = sum(row["unique_rows_optimized"] for row in updates)
    components = {name: sum(row["reward_components"][name] for row in submitted) for name in COMPONENTS}
    collections = [row["collection_metrics"] for row in rollouts if row["collection_completed"]]
    rates = {}
    for name in ("observed_source_hz", "scheduled_action_hz"):
        values = [row[name] for row in collections if finite(row.get(name))]
        rates[name] = {"completed_rollout_samples": len(values), "mean_over_rollouts": mean(values),
                       "min": min(values) if values else None, "max": max(values) if values else None}
    timing = {name: distribution([value for run in runs for value in run["timing_samples"][name]]) for name in TIMINGS}
    summary = {
        "runs": len(runs), "all_records_finished": all(run["recorded_finished"] for run in runs),
        "completed_collections": len(collections), "submitted_rollouts": len(updates),
        "submitted_optimizer_batches": len(updates), "submitted_episode_segments": len(submitted),
        "checkpointed_updates": sum(row["checkpointed_update"] for row in updates),
        "accepted_transition_rows": sum(row["accepted_rows"] for row in rollouts),
        "submitted_rows": total_rows, "optimizer_exposures": exposures, "unique_rows_optimized": unique,
        "unoptimized_submitted_rows": total_rows-unique,
        "unique_row_coverage": unique/total_rows if total_rows else None,
        "mean_exposures_per_submitted_row": exposures/total_rows if total_rows else None,
        "epochs_completed": sum(row["epochs_completed"] for row in updates),
        "kl_stopped_updates": sum(row.get("early_stop_kl") is not None for row in updates),
        "distance": {**distance_statistics(terminal_races),
                     "scope": "Primary: completed terminal races only; excludes all censored truncations.",
                     "first10_samples": first_batch["samples"] if first_batch else 0,
                     "first10_mean_m": first_batch["mean_m"] if first_batch and first_batch["samples"] == 10 else None,
                     "last10_samples": last_batch["samples"] if last_batch else 0,
                     "last10_mean_m": last_batch["mean_m"] if last_batch and last_batch["samples"] == 10 else None,
                     "terminal_rollouts": len(terminal_races), "truncated_rollouts": len(censored),
                     "disjoint_terminal_batches": complete_batches,
                     "terminal_remainder": {"scope": "Descriptive remainder; excluded from full-batch trend comparisons.",
                                            **distance_statistics(remainder)},
                     "disjoint_comparison_available": bool(first_batch and last_batch
                                                             and first_batch["samples"] == last_batch["samples"] == 10),
                     "measured_terminal_distances": sum(row["terminal_distance_m"] is not None for row in terminal_races),
                     "terminal_blind_seconds": distribution([row["terminal_blind_seconds"] for row in terminal_races
                                                             if row["terminal_blind_seconds"] is not None])},
        "censored_distance": {"scope": "Truncated segments only; excluded from primary completed-race distance and trend groups.",
                              **distance_statistics(censored),
                              "by_termination_reason": {
                                  reason: distance_statistics([row for row in censored
                                      if (row.get("collection_metrics", {}).get("termination_reason") or "unknown") == reason])
                                  for reason in sorted({row.get("collection_metrics", {}).get("termination_reason") or "unknown"
                                                        for row in censored})}},
        "legacy_all_segment_distance": {"scope": "Compatibility descriptive metric mixing terminal and censored segments; not the primary driving-performance statistic.",
                                        **distance_statistics(submitted)},
        "failed_collection_attempts": sum(run["failed_collection_attempts"] for run in runs),
        "startup_validation_failures": sum(run["startup_validation_failures"] for run in runs),
        "discarded_completed_steps_known": sum(run["discarded_completed_steps_known"] for run in runs),
        "failed_attempts_with_unknown_step_count": sum(run["failed_attempts_with_unknown_step_count"] for run in runs),
        "collection_retries": sum(run["collection_retries"] for run in runs)
                              if all(type(run["collection_retries"]) is int for run in runs) else None,
        "known_collection_retries": sum(run["collection_retries"] for run in runs if type(run["collection_retries"]) is int),
        "collection_retry_counter_runs": sum(type(run["collection_retries"]) is int for run in runs),
        "reward_components": components, "reward_component_rows": sum(row["component_rows"] for row in submitted),
        "total_return": sum(row["episode_return"] for row in submitted),
        "wall": {"summed_run_elapsed_seconds": wall, "observed_span_seconds": span,
                 "elapsed_runs": len(elapsed_runs), "missing_elapsed_runs": len(runs)-len(elapsed_runs),
                 "elapsed_coverage_complete": len(elapsed_runs) == len(runs),
                 "submitted_rows_per_run_wall_second": total_rows/wall if wall else None,
                 "optimizer_exposures_per_run_wall_second": exposures/wall if wall else None,
                 "submitted_rows_per_observed_span_second": total_rows/span if span else None,
                 "definition": "Known summed run elapsed includes recorded collection, optimization and run overhead; runs without elapsed evidence are excluded, not measured as zero. Observed span uses available status timestamps and adds intervening gaps. Neither includes all startup/recovery/blocked time nor represents the authorized or actual monitored window duration."},
        "rates": rates, "timing_ms": timing,
        "accounting_scope": "Optimizer totals count each batch once; distances and rewards retain separate race/segment identities. submitted_rollouts is the legacy alias for submitted_optimizer_batches.",
        "legacy_rollout_inference_percentiles_ms": {
            key: {"samples": len(values := [row[key] for row in collections if finite(row.get(key))]),
                  "mean_of_rollout_percentiles": mean(values)} for key in ("inference_p95_ms", "inference_p99_ms")},
    }
    return summary


def number(value: Any, places: int = 1) -> str:
    return f"{value:,.{places}f}" if finite(value) else "—"


def markdown(report: dict) -> str:
    baseline, selected = report["baseline"]["summary"], report["selected"]["summary"]
    rows = [
        ("Submitted optimizer batches", baseline["submitted_optimizer_batches"], selected["submitted_optimizer_batches"], 0),
        ("Submitted race/episode segments", baseline["submitted_episode_segments"], selected["submitted_episode_segments"], 0),
        ("Completed-race mean maximum trusted distance (m)", baseline["distance"]["mean_m"], selected["distance"]["mean_m"], 1),
        ("Completed-race best maximum trusted distance (m)", baseline["distance"]["best_m"], selected["distance"]["best_m"], 1),
        ("First disjoint 10-race batch mean (m)", baseline["distance"]["first10_mean_m"], selected["distance"]["first10_mean_m"], 1),
        ("Last distinct full 10-race batch mean (m)", baseline["distance"]["last10_mean_m"], selected["distance"]["last10_mean_m"], 1),
        ("Censored segment count (separate)", baseline["censored_distance"]["episodes"], selected["censored_distance"]["episodes"], 0),
        ("Censored segment mean (m; excluded from primary)", baseline["censored_distance"]["mean_m"], selected["censored_distance"]["mean_m"], 1),
        ("Rows submitted to PPO", baseline["submitted_rows"], selected["submitted_rows"], 0),
        ("Optimizer sample exposures", baseline["optimizer_exposures"], selected["optimizer_exposures"], 0),
        ("Unique directly optimized rows", baseline["unique_rows_optimized"], selected["unique_rows_optimized"], 0),
        ("Startup validation failures", baseline["startup_validation_failures"], selected["startup_validation_failures"], 0),
        ("Failed collection attempts", baseline["failed_collection_attempts"], selected["failed_collection_attempts"], 0),
        ("Known discarded completed rows", baseline["discarded_completed_steps_known"], selected["discarded_completed_steps_known"], 0),
        ("Failed attempts with unknown row count", baseline["failed_attempts_with_unknown_step_count"], selected["failed_attempts_with_unknown_step_count"], 0),
    ]
    text = [f"# {report['export_stage']} — descriptive training records", "",
            "The primary distance chart uses maximum accepted trusted measured metres from completed terminal races only. Clock/time/rollout truncations are excluded and reported separately. A batch can contain several separate races; optimizer totals count each batch once. It does not plot shaped reward or invent the distance at death.", "",
            "| Measure | Baseline017–019 | Selected runs |", "|---|---:|---:|"]
    text.extend(f"| {name} | {number(old, places)} | {number(new, places)} |" for name, old, new, places in rows)
    text += ["", "These are evolving sequential training policies, not matched fixed-policy evaluations. Differences cannot establish causal policy improvement or isolate reward, action-rate, pipeline, or training-age effects.", "",
             "Trend groups are nonoverlapping chronological batches of 10 completed terminal races. First/last comparison requires at least two distinct full groups with all 10 trusted distances; an incomplete remainder is descriptive only. These training groups are not matched frozen-policy evaluations.", "",
             f"Known selected-run elapsed totals {number(selected['wall']['summed_run_elapsed_seconds'], 3)} seconds, covering {selected['wall']['elapsed_runs']}/{selected['runs']} runs. Missing durations are unavailable, not zero; this sum is not the authorized or actual monitored window duration.", "",
             "An evidenced startup failure has no invented status, run_finished event, learner counters, elapsed time, completed rollout, or reward audit. Startup validation failures are separate from main collection failures.", "",
             "Reward components, wall throughput, timing percentiles, source/action rates, exact run status, limitations and evidence identities are in comparison.json and index.html.", ""]
    text.extend("- "+warning for warning in report["warnings"])
    return "\n".join(text)+"\n"


def html_document(report: dict) -> str:
    encoded = json.dumps(report, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return HTML.replace("__DATA__", encoded).replace("__STAGE__", html.escape(report["export_stage"]))


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Training window — measured distance</title><style>
:root{color-scheme:light dark;--ink:var(--foreground,#172337);--muted:var(--muted-foreground,#536178);--surface:var(--card,#fff);--line:var(--border,#dce2ec);--old:var(--chart-1,#5865c6);--new:var(--chart-2,#b76123)}
*{box-sizing:border-box}html,body{margin:0;background:transparent;color:var(--ink);font:15px/1.55 var(--font-sans,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif)}
main{margin:0;padding:0;background:transparent}.panel{background:var(--surface);border:1px solid var(--line);border-radius:var(--radius,14px);padding:24px;margin:16px 0}
h1{font-size:clamp(25px,4vw,38px);line-height:1.12;letter-spacing:-.035em;margin:9px 0 14px}h2{font-size:21px;letter-spacing:-.02em;margin:0 0 8px}p{margin:8px 0;color:var(--muted)}
.eyebrow{font-size:12px;font-weight:750;letter-spacing:.09em;text-transform:uppercase;color:var(--muted)}.stage{display:inline-block;background:color-mix(in srgb,var(--new) 12%,var(--surface));color:var(--ink);border:1px solid var(--line);border-radius:var(--radius,5px);padding:3px 9px;font-weight:700;font-size:12px}.stage.final{background:color-mix(in srgb,var(--old) 12%,var(--surface))}
.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin-top:22px}.metric{padding-top:14px;border-top:1px solid var(--line)}.metric strong{display:block;font-size:27px;letter-spacing:-.04em}.metric span{color:var(--muted);font-size:13px}.metric small{display:block;color:var(--muted)}
.legend{display:flex;flex-wrap:wrap;gap:18px;font-size:13px;align-items:center;margin:14px 0}.swatch{display:inline-block;width:18px;height:3px;vertical-align:middle;margin-right:7px}.old{background:var(--old)}.new{background:var(--new)}
.chart{width:100%;height:360px;display:block;overflow:visible}.chart text{font-family:inherit;font-size:12px;fill:var(--muted)}.chart circle{cursor:pointer;outline:none}.chart circle:focus{stroke-width:4}.selection{background:color-mix(in srgb,var(--ink) 5%,var(--surface));border-radius:var(--radius,6px);padding:9px 12px;min-height:42px;font-size:13px}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px;margin-top:12px}th,td{padding:10px 11px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}th:first-child,td:first-child{text-align:left}thead th{font-weight:650;color:var(--muted);background:color-mix(in srgb,var(--ink) 4%,var(--surface))}td:first-child{white-space:normal;min-width:170px}.subtle{font-size:12px;color:var(--muted)}
.two{display:grid;grid-template-columns:1fr 1fr;gap:16px}.two>.panel{margin:0}details{margin-top:12px}summary{cursor:pointer;font-weight:650}button{font:inherit;border:1px solid var(--line);background:var(--surface);color:var(--ink);border-radius:var(--radius,6px);padding:7px 12px;cursor:pointer}button:hover{background:color-mix(in srgb,var(--ink) 8%,var(--surface))}a{color:var(--old)}ul{padding-left:21px;color:var(--muted)}li+li{margin-top:7px}
@media(max-width:760px){.panel{padding:17px}.metrics{grid-template-columns:1fr 1fr}.two{grid-template-columns:1fr}.chart text{font-size:13px}th,td{padding:9px 8px}.metric strong{font-size:25px}}
@media print{main{max-width:none;padding:0}.panel{break-inside:avoid}button{display:none}}
</style></head><body><main>
<section><span id="stage" class="stage">__STAGE__</span><p id="description"></p><div id="metrics" class="metrics"></div></section>
<section class="panel"><h2>Maximum trusted measured distance per completed terminal race</h2><p>Each point is one completed terminal race in its own cohort; several races can share one optimizer batch. Censored clock/time/rollout truncations are excluded and reported separately below. This is not a matched-policy comparison.</p>
<div class="legend"><span><i class="swatch old"></i>Baseline · runs017–019</span><span><i class="swatch new"></i>Selected runs</span><label><input type="checkbox" id="rolling"> Show disjoint 10-race batch means</label></div>
<svg id="distance-chart" class="chart" viewBox="0 0 1100 360" role="img" aria-label="Maximum trusted measured distance per completed terminal race in metres"></svg><div id="selection" class="selection">Select or focus a point to inspect its measured distance and policy.</div><p class="subtle">Vertical axis: measured metres, never shaped reward. The maximum/last readable distance can precede death; unreadable terminal distance remains unknown.</p></section>
<section class="panel"><h2>Observed driving and optimizer exposure</h2><div class="scroll" id="summary-table"></div><p class="subtle">Submitted rows can influence GAE without entering a direct optimizer minibatch. Exposure counts include repeated epoch visits. First/last comparison uses distinct full batches of 10 terminal races with trusted distance for every race. Incomplete remainders are descriptive only.</p></section>
<div class="two"><section class="panel"><h2>Reward components</h2><p>These totals describe submitted rollout rewards. They are separate from the metre chart.</p><div class="scroll" id="reward-table"></div></section><section class="panel"><h2>Wall throughput and rates</h2><div class="scroll" id="throughput-table"></div><p class="subtle">Known run elapsed includes recorded optimization and overhead. Missing durations remain unavailable. Observed span uses available status timestamps; neither equals the authorized or actual monitored window. Rates describe completed rollouts, not all failed attempts.</p></section></div>
<section class="panel"><h2>Retained transition timing</h2><p>Interpolated p50/p95/p99 in milliseconds. Missing historical timestamp fields remain missing; rollout-level percentile averages are not substituted for pooled transition percentiles.</p><div class="scroll" id="timing-table"></div><p class="subtle">ACK means accepted native scheduling, not measured game-effective input time.</p></section>
<section class="panel"><h2>Run records and interpretation</h2><div class="scroll" id="run-table"></div><ul id="limitations"></ul><details><summary>Per-race / episode-segment data</summary><div class="scroll" id="rollout-table"></div></details><p><button id="download">Download complete comparison JSON</button></p></section>
</main><script type="application/json" id="comparison-data">__DATA__</script><script>
const D=JSON.parse(document.getElementById('comparison-data').textContent),B=D.baseline.summary,N=D.selected.summary;
const fmt=(x,p=1)=>typeof x==='number'&&Number.isFinite(x)?x.toLocaleString(undefined,{minimumFractionDigits:p,maximumFractionDigits:p}):'—';
const pct=x=>typeof x==='number'?fmt(x*100,1)+'%':'—';
const minutes=x=>typeof x==='number'?x/60:null;
const el=(tag,text)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n};
function table(id,headers,rows){const t=el('table'),h=el('thead'),r=el('tr');headers.forEach(x=>r.append(el('th',x)));h.append(r);t.append(h);const b=el('tbody');rows.forEach(row=>{const tr=el('tr');row.forEach(x=>tr.append(el('td',x)));b.append(tr)});t.append(b);document.getElementById(id).append(t)}
document.getElementById('stage').classList.toggle('final',D.export_stage==='FINAL RECORD EXPORT');
document.getElementById('description').textContent=D.export_stage==='FINAL RECORD EXPORT'?'All supplied run records have ended. This is a descriptive training record, not a fixed-policy evaluation or a causal improvement claim.':'INTERIM export: results are provisional. Completed supplied records do not establish that the larger window has finished; refresh after the final run and export with --final.';
[['Completed-race mean',fmt(N.distance.mean_m)+' m','Baseline '+fmt(B.distance.mean_m)+' m'],['Completed-race best',fmt(N.distance.best_m)+' m','Maximum available trusted measurement'],['Submitted rows',fmt(N.submitted_rows,0),'Directly optimized '+pct(N.unique_row_coverage)],['Failed collections',fmt(N.failed_collection_attempts,0),fmt(N.discarded_completed_steps_known,0)+' known discarded rows; '+N.failed_attempts_with_unknown_step_count+' unknown-count attempts']].forEach(([name,value,note])=>{const d=el('div');d.className='metric';d.append(el('span',name),el('strong',value),el('small',note));document.getElementById('metrics').append(d)});
const summaryRows=[['Submitted optimizer batches','submitted_optimizer_batches'],['Submitted race/episode segments','submitted_episode_segments'],['Rows submitted to PPO','submitted_rows'],['Optimizer sample exposures','optimizer_exposures'],['Unique directly optimized rows','unique_rows_optimized'],['Rows without direct optimizer inclusion','unoptimized_submitted_rows'],['Completed epochs','epochs_completed'],['KL-stopped updates','kl_stopped_updates'],['Startup validation failures','startup_validation_failures'],['Failed collection attempts','failed_collection_attempts'],['Known discarded completed rows','discarded_completed_steps_known'],['Unknown-count failed attempts','failed_attempts_with_unknown_step_count']].map(([name,key])=>[name,fmt(B[key],0),fmt(N[key],0)]);
for(const [name,key] of [['Completed-race mean (m)','mean_m'],['Completed-race median (m)','median_m'],['Completed-race p10 (m)','p10_m'],['Completed-race best (m)','best_m'],['First full 10-race batch mean (m)','first10_mean_m'],['Last distinct full 10-race batch mean (m)','last10_mean_m']])summaryRows.push([name,fmt(B.distance[key]),fmt(N.distance[key])]);
summaryRows.push(['Unique row coverage',pct(B.unique_row_coverage),pct(N.unique_row_coverage)],['Mean exposures / submitted row',fmt(B.mean_exposures_per_submitted_row,3),fmt(N.mean_exposures_per_submitted_row,3)],['Terminal / truncated rollouts',B.distance.terminal_rollouts+' / '+B.distance.truncated_rollouts,N.distance.terminal_rollouts+' / '+N.distance.truncated_rollouts],['Actually measured terminal distances',fmt(B.distance.measured_terminal_distances,0),fmt(N.distance.measured_terminal_distances,0)]);
summaryRows.push(['Censored segment mean (m; separate)',fmt(B.censored_distance.mean_m),fmt(N.censored_distance.mean_m)],['Censored segment best (m; separate)',fmt(B.censored_distance.best_m),fmt(N.censored_distance.best_m)],['Full disjoint 10-race groups',fmt(B.distance.disjoint_terminal_batches.length,0),fmt(N.distance.disjoint_terminal_batches.length,0)],['Terminal remainder (descriptive only)',fmt(B.distance.terminal_remainder.episodes,0),fmt(N.distance.terminal_remainder.episodes,0)]);
table('summary-table',['Measure','Baseline017–019','Selected'],summaryRows);
table('reward-table',['Component','Baseline','Selected'],[['Measured progress','reward_progress'],['Verified terminal','reward_terminal'],['Confirmed refuel','reward_refuel'],['Sustained stall','reward_stall'],['Topple risk','reward_topple_risk']].map(([name,key])=>[name,fmt(B.reward_components[key],3),fmt(N.reward_components[key],3)]).concat([['Total return',fmt(B.total_return,3),fmt(N.total_return,3)],['Rows with all components',fmt(B.reward_component_rows,0),fmt(N.reward_component_rows,0)]]));
table('throughput-table',['Measure','Baseline','Selected'],[['Known summed run elapsed (minutes)',fmt(minutes(B.wall.summed_run_elapsed_seconds)),fmt(minutes(N.wall.summed_run_elapsed_seconds))],['Runs with elapsed evidence',B.wall.elapsed_runs+' / '+B.runs,N.wall.elapsed_runs+' / '+N.runs],['Observed status span (minutes)',fmt(minutes(B.wall.observed_span_seconds)),fmt(minutes(N.wall.observed_span_seconds))],['Submitted rows / known run-wall second',fmt(B.wall.submitted_rows_per_run_wall_second,3),fmt(N.wall.submitted_rows_per_run_wall_second,3)],['Optimizer exposures / known run-wall second',fmt(B.wall.optimizer_exposures_per_run_wall_second,3),fmt(N.wall.optimizer_exposures_per_run_wall_second,3)],['Source Hz · mean over rollouts',fmt(B.rates.observed_source_hz.mean_over_rollouts,3),fmt(N.rates.observed_source_hz.mean_over_rollouts,3)],['Action ACK Hz · mean over rollouts',fmt(B.rates.scheduled_action_hz.mean_over_rollouts,3),fmt(N.rates.scheduled_action_hz.mean_over_rollouts,3)]]);
const timingNames={source_age_at_schedule_ms:'Source age at ACK',inference_duration_ms:'Inference duration',inference_completed_to_dispatch_ms:'Inference end → dispatch',inference_completed_to_ack_ms:'Inference end → ACK',action_dispatch_to_ack_ms:'Dispatch → ACK',outcome_age_at_selection_ms:'Outcome age at selection',outcome_selection_to_reward_ms:'Outcome selection → reward',action_interval_ms:'Action ACK interval'};
table('timing-table',['Measurement / cohort','Samples','p50 ms','p95 ms','p99 ms'],Object.entries(timingNames).flatMap(([key,name])=>[['Baseline',B],['Selected',N]].map(([cohort,s])=>[name+' · '+cohort,fmt(s.timing_ms[key].samples,0),fmt(s.timing_ms[key].p50,3),fmt(s.timing_ms[key].p95,3),fmt(s.timing_ms[key].p99,3)])));
table('run-table',['Cohort / run','Recorded state','Elapsed min','Submitted batches / episodes','Startup failures','Collection failures','Discarded known / unknown attempts'],[['Baseline',D.baseline],['Selected',D.selected]].flatMap(([name,c])=>c.runs.map(r=>[name+' · '+r.run,r.status+(r.recorded_finished?' · ended':' · interim'),fmt(minutes(r.elapsed_seconds)),fmt(r.optimizer_batches.filter(x=>x.submitted_to_ppo).length,0)+' / '+fmt(r.rollouts.filter(x=>x.submitted_to_ppo).length,0),fmt(r.startup_validation_failures,0),fmt(r.failed_collection_attempts,0),fmt(r.discarded_completed_steps_known,0)+' / '+r.failed_attempts_with_unknown_step_count])));
for(const note of [...D.limitations,...D.warnings])document.getElementById('limitations').append(el('li',note));
table('rollout-table',['Cohort / run : batch : episode','Behavior → result policy','Max trusted m','Last trusted m','End','Submitted rows','Exposure / unique','Checkpointed'],[['Baseline',D.baseline],['Selected',D.selected]].flatMap(([name,c])=>c.runs.flatMap(r=>r.rollouts.map(x=>[name+' · '+r.run+' : '+x.rollout_index+' : '+x.batch_episode_index,x.behavior_policy+' → '+(x.result_policy??'—'),fmt(x.max_trusted_distance_m),fmt(x.last_trusted_distance_m),x.terminal?'terminal':x.truncated?'truncated':'incomplete',fmt(x.submitted_rows,0),fmt(x.optimizer_exposures,0)+' / '+fmt(x.unique_rows_optimized,0),x.checkpointed_update?'yes':x.submitted_to_ppo?'unconfirmed':'not submitted']))));
const series=[{name:'Baseline',color:'var(--old)',rows:D.baseline.runs.flatMap(r=>r.rollouts).filter(r=>r.submitted_to_ppo&&r.collection_completed&&r.terminal&&!r.truncated)},{name:'Selected',color:'var(--new)',rows:D.selected.runs.flatMap(r=>r.rollouts).filter(r=>r.submitted_to_ppo&&r.collection_completed&&r.terminal&&!r.truncated)}],svg=document.getElementById('distance-chart'),NS='http://www.w3.org/2000/svg';
function shape(tag,attrs,text){const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;svg.append(n);return n}
function draw(){svg.replaceChildren();const left=68,right=1075,top=22,bottom=304,maxX=Math.max(2,...series.map(s=>s.rows.length)),values=series.flatMap(s=>s.rows.map(r=>r.max_trusted_distance_m).filter(v=>typeof v==='number')),maxY=Math.max(100,Math.ceil(Math.max(0,...values)/100)*100),x=i=>left+(i-1)/(maxX-1)*(right-left),y=v=>bottom-v/maxY*(bottom-top);
for(let i=0;i<=5;i++){const value=maxY*i/5;shape('line',{x1:left,y1:y(value),x2:right,y2:y(value),stroke:'var(--line)'});shape('text',{x:left-11,y:y(value)+4,'text-anchor':'end'},fmt(value,0))}for(let i=0;i<=5;i++){const index=1+(maxX-1)*i/5;shape('text',{x:x(index),y:bottom+24,'text-anchor':'middle'},fmt(index,0))}shape('text',{x:16,y:19},'Metres');shape('text',{x:(left+right)/2,y:352,'text-anchor':'middle'},'Completed terminal race number within each cohort');
for(const s of series){let path='',move=true;s.rows.forEach((r,i)=>{if(typeof r.max_trusted_distance_m!=='number'){move=true;return}path+=(move?' M':' L')+x(i+1)+' '+y(r.max_trusted_distance_m);move=false});if(path.trim())shape('path',{d:path,fill:'none',stroke:s.color,'stroke-width':1.5,opacity:.48});
s.rows.forEach((r,i)=>{if(typeof r.max_trusted_distance_m!=='number')return;const c=shape('circle',{cx:x(i+1),cy:y(r.max_trusted_distance_m),r:4,fill:r.truncated?'var(--surface)':s.color,stroke:s.color,'stroke-width':1.6,tabindex:0});const detail=s.name+' completed race '+(i+1)+' · '+fmt(r.max_trusted_distance_m)+' measured m · behavior policy '+r.behavior_policy+' · '+(r.terminal?'verified terminal; death distance '+(r.terminal_distance_m===null?'unknown':fmt(r.terminal_distance_m)+' m'):'truncated rollout')+' · '+r.run;const title=document.createElementNS(NS,'title');title.textContent=detail;c.append(title);for(const kind of ['focus','pointerenter','click'])c.addEventListener(kind,()=>document.getElementById('selection').textContent=detail)});
if(document.getElementById('rolling').checked){for(let start=0;start+10<=s.rows.length;start+=10){const a=s.rows.slice(start,start+10).map(v=>v.max_trusted_distance_m);if(a.every(v=>typeof v==='number')){const average=a.reduce((sum,v)=>sum+v,0)/10;shape('line',{x1:x(start+1),x2:x(start+10),y1:y(average),y2:y(average),stroke:s.color,'stroke-width':3,'stroke-dasharray':'7 5','pointer-events':'none'})}}}}
if(!values.length)shape('text',{x:550,y:160,'text-anchor':'middle'},'No completed terminal race has a retained trusted distance yet.');}
document.getElementById('rolling').addEventListener('change',draw);draw();
document.getElementById('download').addEventListener('click',()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(D,null,2)],{type:'application/json'})),a=el('a');a.href=url;a.download='comparison.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),500)});
</script></body></html>'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, type=Path, help="New-window run directories in chronological order")
    parser.add_argument("--output", required=True, type=Path, help="Separate directory for comparison JSON/CSV/HTML/Markdown")
    parser.add_argument("--final", action="store_true", help="Explicitly label final only when all supplied records have ended")
    args = parser.parse_args()
    selected_paths = [path.expanduser().resolve() for path in args.runs]
    if len(set(selected_paths)) != len(selected_paths):
        parser.error("--runs contains a duplicate directory")
    output = args.output.expanduser().resolve()
    for path in [*BASELINE, *selected_paths]:
        if output == path or path in output.parents or output in path.parents:
            parser.error("--output must be separate from all original run directories")
    baseline_runs = [read_run(path) for path in BASELINE]
    selected_runs = [read_run(path) for path in selected_paths]
    warnings = [f"{run['run']}: {warning}" for run in baseline_runs+selected_runs for warning in run["warnings"]]
    if set(BASELINE) & set(selected_paths):
        warnings.append("Selected runs overlap the baseline; this export reuses observations and is not a new-window comparison.")
    starts = [run["started_timestamp"] for run in selected_runs if run["started_timestamp"] is not None]
    if starts != sorted(starts):
        parser.error("Supply --runs in chronological order")
    if args.final and (warnings or not all(run["recorded_finished"] for run in baseline_runs+selected_runs)):
        parser.error("--final requires unchanged, complete terminal records without export warnings; use an interim export")
    report = {"schema_version": 2, "export_stage": "FINAL RECORD EXPORT" if args.final else "INTERIM EXPORT",
              "generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "baseline": {"label": "Baseline runs017–019", "runs": baseline_runs, "summary": summarize(baseline_runs)},
              "selected": {"label": "Selected run records", "runs": selected_runs, "summary": summarize(selected_runs)},
              "warnings": warnings,
              "limitations": [
                  "Sequential evolving training policies are not matched fixed-policy evaluations. These descriptive records cannot establish causal policy improvement or isolate reward, frequency, pipeline, or training-age effects.",
                  "The distance chart uses maximum accepted distance_m with configured minimum confidence, never raw OCR or shaped reward. Unreadable terminal distance remains unknown; earlier available distance can underestimate distance at death.",
                  "Primary distance statistics and plots use completed terminal races only. Censored clock/time/rollout segments have a separate distribution; the explicitly labelled legacy all-segment statistic is not the primary measure. Nonoverlapping groups of 10 terminal races exclude the incomplete remainder from trend comparisons. Failed partial attempts contribute only retained failure counts.",
                  "Optimizer update totals count batches once; rollouts.csv retains separate race/episode segment identities, including batch_episode_index. Per-episode exposure allocation is unavailable when only a batch total was recorded. Existing transitions_processed counts complete rollout submissions. Direct optimizer exposures and unique coverage are separate. Legacy exposures are reconstructed from shuffled epoch/minibatch counts.",
                  "Transition timing percentiles cover retained accepted rows. Missing historical timings remain absent. Scheduling ACK is not measured game-effective input time.",
                  "Startup validation failures are separately evidenced by hash-bound launch/readiness records and retained process-absence verification; absent trainer status/events/counters/timestamps remain absent. They add no completed rollouts or reward-audit passes.",
                  "Run elapsed and retry counters may be unavailable for startup failures. Known sums include only recorded values, with run coverage reported; missing durations are not measured zero. Authorized and actual monitored window durations require separate window evidence.",
                  "A final export means all explicitly supplied run records have ended, including separately evidenced startup failures; the operator must supply the full intended window. It does not imply the full authorized duration was used or establish a completed fixed-policy evaluation of the final checkpoint.",
              ]}
    # Avoid copying all raw timing samples into the public artifact; exact pooled
    # summaries above retain counts and percentile definitions.
    for run in baseline_runs+selected_runs:
        run["timing_ms"] = {name: distribution(values) for name, values in run.pop("timing_samples").items()}
    output.mkdir(parents=True, exist_ok=True)
    (output/"comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    (output/"report.md").write_text(markdown(report))
    (output/"index.html").write_text(html_document(report))
    columns = ["cohort", "run", "rollout_index", "batch_episode_index", "behavior_policy", "result_policy", "accepted_rows", "submitted_rows",
               "submitted_to_ppo", "checkpointed_update", "max_trusted_distance_m", "last_trusted_distance_m", "terminal_distance_m",
               "terminal", "truncated", "terminal_blind_seconds", "optimizer_exposures", "unique_rows_optimized", "epochs_completed",
               "episode_return", *COMPONENTS]
    with (output/"rollouts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for cohort in ("baseline", "selected"):
            for run in report[cohort]["runs"]:
                for row in run["rollouts"]:
                    writer.writerow({key: ({"cohort": cohort, **row, **row["reward_components"]}).get(key) for key in columns})
    batch_columns = ["cohort", "run", "rollout_index", "accepted_rows", "submitted_rows",
                     "submitted_to_ppo", "checkpointed_update", "result_policy", "optimizer_steps",
                     "optimizer_exposures", "unique_rows_optimized", "epochs_completed", "epochs_started",
                     "early_stop_kl", "final_full_batch_approx_kl", "final_full_batch_exact_categorical_kl",
                     "update_metrics_source", "exposure_source"]
    with (output/"optimizer-batches.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=batch_columns)
        writer.writeheader()
        for cohort in ("baseline", "selected"):
            for run in report[cohort]["runs"]:
                for batch in run["optimizer_batches"]:
                    writer.writerow({key: ({"cohort": cohort, **batch}).get(key) for key in batch_columns})
    print(json.dumps({"stage": report["export_stage"], "output": str(output),
                      "selected_submitted_rollouts": report["selected"]["summary"]["submitted_rollouts"],
                      "selected_mean_measured_distance_m": report["selected"]["summary"]["distance"]["mean_m"],
                      "warnings": warnings}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as error:
        print(f"Analysis could not produce a complete export: {error}", file=sys.stderr)
        raise SystemExit(2)
