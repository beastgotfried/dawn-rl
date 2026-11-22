"""Prepare hash-bound admission from completed policy 167, without launching.

Default execution validates retained evidence and prints a compact plan only.
--apply writes admission artifacts and the narrowly selected manifest fields.
The generic launcher's later --check repeats tensor-level checkpoint validation
and requires a fresh cleanup certificate; this script never opens a device,
imports Torch, consumes a restart request, changes a run/PID, or starts a run.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]
BASE = Path("artifacts/pipeline-repair-20261122")
MANIFEST = Path("artifacts/native-session-002/active-monitor.json")
FAILED = Path("artifacts/hcr-20hz-022")
ORIGIN = Path("artifacts/hcr-20hz-021")
CONFIG = Path("configs/hcr-live-10hz-visual-v3.json")
AUTHORIZATION = BASE / "run022-latency/native-stability-authorization.txt"
RUNTIME = {"OMP_WAIT_POLICY": "PASSIVE", "KMP_BLOCKTIME": "0"}
XML_REPORTS = (
    (BASE / "timing-headroom/topple-visual-integration-review-fixed-checks.xml", 260),
    (BASE / "topple-monitor-audit-checks.xml", 37),
    (BASE / "timing-headroom/authorized-80ms-headroom-checks.xml", 16),
)
PROOF_REPORT = BASE / "checkpoint-chain-proof/focused-checks.json"
EXPORT_REPORT = BASE / "timing-headroom/main-capture-export-checks.json"


def require(condition, message):
    if not condition:
        raise RuntimeError("Admission preparation rejected: " + message)


def relative(value):
    path = Path(value)
    require(".." not in path.parts, "path traversal is not permitted")
    try:
        return path.resolve().relative_to(ROOT)
    except ValueError:
        raise RuntimeError("Admission preparation rejected: path outside repository") from None


def sha(path):
    path = Path(path)
    require(path.is_file() and path.stat().st_size > 0, "missing evidence: " + str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def event_rows(path):
    data = Path(path).read_bytes()
    require(data.endswith(b"\n"), "unfinished event record: " + str(path))
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    require(rows and all(isinstance(row, dict) for row in rows), "invalid event evidence")
    return rows


def reference(path):
    return {"path": str(relative(path)), "sha256": sha(path)}


def source_map(calibration):
    paths = set(Path("src").rglob("*.py"))
    paths.update(Path("scripts/hcr_monitor").glob("*.py"))
    paths.update(Path("artifacts/native-session-002") / (name + ".py") for name in (
        "launch_recovered_training", "watch_training_deadline",
        "record_monitor_verification", "verify_current_run"))
    paths.update((Path("scripts/native_pipeline_probe.py"),
                  Path("scripts/hcr_host_activity.py"), calibration,
                  relative(__file__)))
    return {str(relative(path)): sha(path) for path in sorted(paths)}


def verify_json_checks(path, expected_count):
    report = read(path)
    rows = report.get("checks")
    require(isinstance(rows, list) and len(rows) == expected_count,
            "unexpected check count: " + str(path))
    require(report.get("passed", True) is True and all(
        isinstance(row, dict) and row.get("status") == "passed" for row in rows),
        "failed checks: " + str(path))
    for name, digest in report.get("source_sha256", {}).items():
        require(sha(name) == digest, "checked source changed: " + name)
    return report


def completed_origin(manifest, resume, proof_report):
    require(manifest.get("run_dir") == str(FAILED), "manifest predecessor is no longer run022")
    require(relative(manifest.get("last_predecessor_run", "missing")) == ORIGIN,
            "run022 completed-origin edge changed")
    failed, original = read(FAILED / "status.json"), read(ORIGIN / "status.json")
    validation = read(FAILED / "validation.json")
    require(failed.get("status") == "failed" and failed.get("updates_completed") == 0
            and failed.get("transitions_collected") == 0 and failed.get("collection_retries") == 0
            and failed.get("limits", {}).get("max_collection_retries") == 0,
            "run022 is not the original zero-update, zero-retry failure")
    require(not (FAILED / "checkpoint-latest.pt").exists(), "run022 has a later checkpoint")
    require(validation.get("passed") is True and validation.get("optimizer_updates") == 0,
            "run022 startup validation is not successful no-learning validation")
    require(type(original.get("updates_completed")) is int and original["updates_completed"] > 0,
            "run021 has no completed update")
    durable = failed.get("durable_checkpoint", {})
    original_durable = original.get("durable_checkpoint", {})
    counters = durable.get("learner_counters")
    require(isinstance(counters, dict) and all(type(counters.get(k)) is int and counters[k] >= 0
            for k in ("policy_version", "optimizer_steps", "rollouts_processed", "transitions_processed")),
            "durable completed counters are missing")
    require(counters == failed.get("initial_counters") == failed.get("learner_counters")
            == original_durable.get("learner_counters"), "inherited completed counters changed")
    initial = FAILED / "checkpoint-initial.pt"
    require(relative(failed["last_checkpoint"]) == relative(durable["path"]) == initial,
            "run022 durable checkpoint is not its initial checkpoint")
    original_checkpoint = relative(original["last_checkpoint"])
    require(original_checkpoint == relative(original_durable["path"]), "origin durable path mismatch")
    require(sha(resume) == sha(initial) == durable.get("sha256"), "preserved inherited checkpoint mismatch")
    require(sha(original_checkpoint) == original_durable.get("sha256")
            == sha(manifest["resume_checkpoint"]), "run021 resume edge bytes changed")
    evidence = {"schema_version": 1, "from_run_dir": str(FAILED), "origin_run_dir": str(ORIGIN)}
    for key, path in {
        "failed_status_sha256": FAILED / "status.json",
        "failed_events_sha256": FAILED / "events.jsonl",
        "validation_sha256": FAILED / "validation.json",
        "initial_checkpoint_sha256": initial,
        "origin_status_sha256": ORIGIN / "status.json",
        "origin_events_sha256": ORIGIN / "events.jsonl",
        "origin_checkpoint_sha256": original_checkpoint,
    }.items():
        evidence[key] = sha(path)
    failed_events, origin_events = event_rows(FAILED / "events.jsonl"), event_rows(ORIGIN / "events.jsonl")
    require(not any(row.get("event") in {"transition", "rollout_collected", "update_completed"}
                    for row in failed_events), "failed run contains completed collection or learning")
    require(sum(row.get("event") == "run_started" and row.get("initial_counters") == counters
                for row in failed_events) == 1, "failed run initial counters mismatch")
    require(failed_events[-1].get("event") == "run_finished"
            and failed_events[-1].get("status") == "failed"
            and failed_events[-1].get("durable_checkpoint") == durable, "failed final publication mismatch")
    updates = [row for row in origin_events if row.get("event") == "update_completed"]
    require(len(updates) == original["updates_completed"] and updates[-1].get("updated") is True
            and updates[-1].get("policy_version") == counters["policy_version"]
            and updates[-1].get("total_optimizer_steps") == counters["optimizer_steps"],
            "completed origin update publication mismatch")
    require(origin_events[-1].get("durable_checkpoint") == original_durable,
            "origin final durable publication mismatch")
    legacy = [row for row in proof_report["checks"] if row.get("name") == "actual_021_022_legacy_schema1"]
    require(len(legacy) == 1, "actual schema1 checkpoint equality proof missing")
    actual = legacy[0].get("result", {})
    require(actual.get("model_optimizer_and_configuration_equal") is True
            and actual.get("learner_counters") == counters
            and actual.get("initial_checkpoint_sha256") == evidence["initial_checkpoint_sha256"]
            and actual.get("origin_checkpoint_sha256") == evidence["origin_checkpoint_sha256"],
            "existing tensor equality proof does not bind these exact checkpoint bytes")
    return evidence, counters


def prepare(args, manifest):
    canary = relative(args.canary)
    output, next_run = relative(args.output), relative(args.run_dir)
    require(not output.exists(), "use a new absent admission artifact directory")
    require(not next_run.exists(), "intended main directory already exists")
    require(manifest.get("state") in {"parked_for_analysis", "parked_for_restart"}, "manifest is not parked")
    request = manifest.get("restart_request", {})
    require(request.get("consumed") is False and request.get("duration_seconds") == 7200
            and request.get("id") not in manifest.get("consumed_restart_request_ids", []),
            "fresh two-hour request is absent or already consumed")
    require(manifest.get("max_collection_retries") == 0, "retry policy changed")
    require(AUTHORIZATION.is_file() and AUTHORIZATION.stat().st_size > 0,
            "existing stability authorization file is missing")
    config = read(CONFIG)
    calibration = relative(config["race_calibration"])
    require(calibration == Path("configs/calibrations/hcr1-1200x540-v5.json"), "candidate is not calibration v5")
    timing = config["timing"]
    for key, expected in {"capture_hz": 60, "history_hz": 30, "control_hz": 10,
                          "max_frame_age_seconds": .08, "max_action_age_seconds": .2,
                          "max_history_gap_seconds": .075}.items():
        require(timing.get(key) == expected, "unexpected timing setting: " + key)
    require(config["environment"].get("max_visual_selection_age_seconds") == .04
            and config["transport"].get("source_uncertainty_seconds") == .002,
            "selection or source-clock budget differs")
    require(config["ppo"].get("gamma") == .9801 and config["ppo"].get("gae_lambda") == .9025,
            "10Hz physical-time discounts differ")
    require(config.get("visual_reward", {}).get("topple_cost_per_second") == .25,
            "authorized topple reward is absent")
    resume = relative(manifest["preserved_checkpoint"]["path"])
    require(resume == FAILED / "checkpoint-preserved-policy-167.pt", "unexpected preserved checkpoint")
    require(sha(resume) == manifest["preserved_checkpoint"]["sha256"], "preserved checkpoint hash changed")
    sources, config_hash = source_map(calibration), sha(CONFIG)
    native = read(canary / "report.json")
    require(native.get("kind") == "native_pipeline_no_learning" and native.get("passed") is True,
            "native canary did not pass")
    require(not native.get("error_type") and not native.get("cleanup_error_type")
            and not native.get("collection_failure"), "native canary contains a failure")
    require(relative(native["config"]) == CONFIG and native.get("config_sha256") == config_hash
            and sha(canary / "configuration.json") == config_hash, "native configuration differs")
    require(relative(native["calibration"]) == calibration and native.get("calibration_sha256") == sha(calibration),
            "native calibration differs")
    require(relative(native["checkpoint"]) == resume and native.get("checkpoint_sha256") == sha(resume),
            "native checkpoint differs")
    expected_native_sources = {str(p): sha(p) for p in sorted(Path("src/dawn_rl").glob("*.py"))}
    require(native.get("source_sha256") == expected_native_sources, "native source hashes differ")
    require(native.get("torch_threads") == 1 and native.get("cpu_runtime_environment") == RUNTIME,
            "native CPU runtime differs")
    learner = native.get("learner_configuration", {})
    require(learner.get("resumed") is True and learner.get("discount_override_requested") is True
            and learner.get("effective_ppo") == config["ppo"], "native resumed PPO configuration differs")
    episodes = native.get("episodes")
    require(isinstance(episodes, list) and len(episodes) >= 3, "at least three completed native collections required")
    for index, episode in enumerate(episodes):
        require(episode.get("index") == index and episode.get("passed") is True
                and episode.get("failures") == [], "native episode admission did not pass")
        metrics = episode.get("metrics", {})
        require(type(metrics.get("transitions")) is int and metrics["transitions"] >= 100
                and metrics.get("halt_confirmed") is True, "episode has too few valid transitions or unconfirmed halt")
    require(native.get("optimizer_updates") == 0 and native.get("initial_counters")
            and native["final_counters"] == native["initial_counters"], "native canary changed learner counters")
    cleanup = native.get("cleanup_transport_diagnostics", {})
    require(native.get("environment_closed") is True and cleanup.get("failure_code") is None
            and all(cleanup.get(k) is v for k, v in {"closed": True, "stop_requested": True,
                                                   "bridge_alive": False, "guardian_alive": False}.items()),
            "native cleanup did not confirm closed transport and exited workers")
    audit = read(canary / "independent-reward-audit.json")
    total = sum(e["metrics"]["transitions"] for e in episodes)
    require(audit.get("passed") is True and audit.get("fully_verified") is True
            and audit.get("snapshot_transitions") == total
            and audit.get("component_audit", {}).get("passed") is True,
            "independent full reward audit is absent, failed, or has different coverage")
    focused = []
    for path, expected in XML_REPORTS:
        root = ET.parse(path).getroot()
        suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
        count = sum(int(suite.get("tests", "0")) for suite in suites)
        require(count == expected and all(not int(suite.get(key, "0")) for suite in suites
                for key in ("failures", "errors", "skipped")), "focused XML checks did not pass: " + str(path))
        focused.append({**reference(path), "passed_checks": count,
                        "scope": "retained focused report; not rerun by this admission builder"})
    proof_report = verify_json_checks(PROOF_REPORT, 30)
    verify_json_checks(EXPORT_REPORT, 10)
    origin, counters = completed_origin(manifest, resume, proof_report)
    require(native["initial_counters"] == [counters[k] for k in
            ("policy_version", "optimizer_steps", "transitions_processed")], "native initial counters differ from completed origin")
    focused += [{**reference(PROOF_REPORT), "passed_checks": 30},
                {**reference(EXPORT_REPORT), "passed_checks": 10}]
    failures = [{**reference(FAILED / "launch-error.json"), "retained_status": "failed",
                 "known_discarded_partial_steps": 1130, "learning_updates": 0}]
    for path in sorted(BASE.glob("native-*/report.json")):
        report = read(path)
        if report.get("passed") is False:
            failure = report.get("collection_failure") or {}
            failures.append({**reference(path), "retained_status": "failed",
                             "known_discarded_partial_steps": failure.get("completed_partial_steps"),
                             "optimizer_updates": report.get("optimizer_updates")})
    stamp = datetime.now(timezone.utc).isoformat()
    diagnosis = {"schema_version": 1, "created_at_utc": stamp,
        "kind": "historical_failures_and_current_10hz_admission",
        "from_run_dir": str(FAILED), "intended_next_run_dir": str(next_run),
        "historical_failures": failures,
        "interpretation": "Historical failed native reports remain failed. Failed partial collections were not learned; this new passed canary is separate evidence.",
        "latency_evidence": [reference(BASE / "native-10hz-topple-001/control-budget-arithmetic.json")],
        "measured_mechanism": "The 60ms input gate was exceeded after synchronous visual processing on a 26.53ms-old selected outcome; original slot and lease still had time. Older transport-receive stalls are separate failures with unresolved underlying cause.",
        "attribution_limit": "Elapsed time minus calling-thread CPU is not a diagnosis of source, host scheduler, GIL, GPU, or preview cause."}
    repair = {"schema_version": 1, "created_at_utc": stamp,
        "kind": "user_steered_10hz_visual_v5_and_input_headroom",
        "config_sha256": config_hash, "source_sha256": sources,
        "native_evidence": reference(canary / "report.json"),
        "independent_reward_audit": reference(canary / "independent-reward-audit.json"),
        "completed_checkpoint_origin": origin, "focused_evidence": focused,
        "historical_failures": failures,
        "changes": ["10Hz action timing with gamma .9801 / lambda .9025 physical-time conversion",
                    "80ms input freshness and 40ms outcome selection, within unchanged 100ms slots and 200ms leases",
                    "v5 results recognition and reviewed OCR glyph addition",
                    "Bounded visual topple term and independent component audit",
                    "Main capture-path diagnostics and inherited checkpoint provenance"],
        "retained": "60Hz source / 30Hz history, 75ms history gap, 2ms source uncertainty, zero retries, preserved completed policy167, preview open",
        "limitations": ["Native canary success does not establish a successful two-hour run or eliminate future latency faults.",
                        "Synthetic and recorded checks are not additional native collections.",
                        "Fresh cleanup certificate and generic tensor-level preflight are still required before launch."]}
    checks = {"schema_version": 1, "kind": "hash_bound_native_and_retained_evidence_admission",
        "created_at_utc": stamp, "source_sha256": sources, "config_sha256": config_hash,
        "native_multi_episode_passed": True, "native_collections": len(episodes),
        "native_transitions": total, "optimizer_updates": 0,
        "native_evidence": reference(canary / "report.json"), "focused_evidence": focused,
        "checks": [{"name": name, "status": "passed"} for name in (
            "current native source, configuration, calibration and completed checkpoint identities",
            "at least three admitted native collections with at least100 genuine transitions each",
            "unchanged learner counters and zero native optimizer updates",
            "confirmed native halt, environment closure and transport worker exit",
            "independent reward audit fully verifies every completed native transition",
            "retained focused XML reports:260 plus37 plus16 passed checks",
            "retained30 checkpoint-proof checks bind exact021/022 durable bytes",
            "retained10 main capture-export checks match current launcher",
            "failed historical reports remain failed and partial collections excluded",
            "one-use fresh two-hour request remains unconsumed and main directory absent")]}
    payloads = {output / "diagnosis.json": diagnosis, output / "repair-report.json": repair,
                output / "checks.json": checks}
    encoded = {path: (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
               for path, value in payloads.items()}
    approval = {"kind": "native_validated_10hz_visual_v5_input_headroom", "from_run_dir": str(FAILED),
        "consumed": False, "config_sha256": config_hash, "source_sha256": sources,
        "completed_checkpoint_origin": origin,
        "diagnosis_file": str(output / "diagnosis.json"), "repair_report": str(output / "repair-report.json"),
        "check_report": str(output / "checks.json"),
        "cleanup_evidence_file": "", "cleanup_evidence_pending": True}
    approval["evidence_sha256"] = {key: hashlib.sha256(encoded[Path(approval[key])]).hexdigest()
                                   for key in ("diagnosis_file", "repair_report", "check_report")}
    updated = copy.deepcopy(manifest)
    updated.update(config=str(CONFIG), calibration_sha256=sha(calibration),
        authorization_file=str(AUTHORIZATION), torch_threads=1, cpu_runtime_environment=RUNTIME,
        override_discounts=True, max_updates=1000, rollout_steps=2048,
        recovery_validation=approval)
    updated["restart_request"]["reason"] = (
        "User explicitly steered the fresh two-hour request to10Hz current pipeline, permitted modest timing headroom, "
        "approved bounded topple reward and preview remaining open; smaller native canaries and independent audits passed. "
        "Only the generic initial main launch may consume this request; later recovery retains its cutoff.")
    for key in ("run_dir", "pid", "session_id", "process_identity", "process_command_marker",
                "last_predecessor_run", "resume_checkpoint", "window_id", "monitor_stop_after_utc"):
        require(updated.get(key) == manifest.get(key), "protected manifest field changed: " + key)
    require(updated["restart_request"]["consumed"] is False, "restart request was consumed")
    return encoded, updated, {"passed": True, "applied": False, "native_collections": len(episodes),
        "native_transitions": total, "config_sha256": config_hash, "source_files": len(sources),
        "next_run_dir": str(next_run), "resume": str(resume), "output": str(output),
        "cleanup_certificate": "pending; root must collect fresh evidence and replace cleanup_evidence_file",
        "new_window_consumed": False, "training_launched": False}


def atomic_bytes(path, data):
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canary", required=True, help="Completed native canary artifact directory")
    parser.add_argument("--run-dir", default="artifacts/hcr-long-10hz-023")
    parser.add_argument("--output", default=str(BASE / "admission-10hz-main023"))
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.apply:
        with MANIFEST.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            payloads, updated, result = prepare(args, read(MANIFEST))
            Path(args.output).mkdir(parents=True, exist_ok=False)
            for path, data in payloads.items():
                atomic_bytes(path, data)
            atomic_bytes(MANIFEST, (json.dumps(updated, indent=2, allow_nan=False) + "\n").encode())
            result["applied"] = True
    else:
        _, _, result = prepare(args, read(MANIFEST))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
