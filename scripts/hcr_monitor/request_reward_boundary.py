"""Request a clean stop after a future trainer's next durable PPO checkpoint.

No signals, native actions, configuration edits, or manifest changes. Older
loaded trainers do not consume this request; never mistake file creation for
an observed stop. The stopped status and consumption receipt are authoritative.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("hcr_training_boundary", ROOT / "src/dawn_rl/training_boundary.py")
boundary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(boundary)


def prepare_request(manifest, status, *, evidence, now, observed_identity):
    run = Path(manifest["run_dir"]).resolve()
    expected = manifest.get("process_identity")
    if not expected or observed_identity != expected or expected.get("pid") != manifest.get("pid"):
        raise RuntimeError("Exact trainer PID/start/command/argv does not match")
    if status.get("status") not in {"collecting", "updating", "checkpointed"}:
        raise RuntimeError("Trainer is not in an active main-training phase")
    if not boundary.parse_time(status["started_at_utc"]) <= now < boundary.parse_time(manifest["monitor_stop_after_utc"]):
        raise RuntimeError("Request is outside the active fixed window")
    if not isinstance(manifest.get("window_id"), str) or not manifest["window_id"]:
        raise RuntimeError("Manifest window identity is missing")
    counters = status.get("learner_counters") or {}
    policy = counters.get("policy_version")
    if type(policy) is not int or policy < 0:
        raise RuntimeError("Current policy counter is unavailable")
    evidence = Path(evidence).resolve()
    if not evidence.is_file() or not evidence.stat().st_size:
        raise RuntimeError("Concrete reward-review evidence is missing")
    return {"schema_version": 1, "kind": "user_authorized_reward_revision", "id": str(uuid.uuid4()),
            "consumed": False, "from_run_dir": str(run), "started_at_utc": status["started_at_utc"],
            "process_identity": expected, "window_id": manifest["window_id"],
            "monitor_stop_after_utc": manifest["monitor_stop_after_utc"], "requested_at_utc": now.isoformat(),
            "minimum_completed_policy_version": policy + 1,
            "configuration_sha256": hashlib.sha256((run / "configuration.json").read_bytes()).hexdigest(),
            "reason_evidence": {"path": str(evidence), "sha256": hashlib.sha256(evidence.read_bytes()).hexdigest()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "artifacts/native-session-002/active-monitor.json")
    parser.add_argument("--evidence", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--request", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    # Serialize with launcher manifest replacement. Request publication is
    # exclusive and the identity/manifest are rechecked immediately beforehand.
    with args.manifest.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        raw_manifest = args.manifest.read_bytes()
        manifest = json.loads(raw_manifest)
        run = Path(manifest["run_dir"]).resolve()
        status = json.loads((run / "status.json").read_text())
        request = prepare_request(manifest, status, evidence=args.evidence,
                                  now=datetime.now(timezone.utc),
                                  observed_identity=boundary.process_identity(manifest["pid"]))
        path = run / boundary.REQUEST_NAME
        if path.exists() or (run / boundary.RECEIPT_NAME).exists():
            raise RuntimeError("Boundary request or consumption receipt already exists; do not overwrite it")
        if args.manifest.read_bytes() != raw_manifest or boundary.process_identity(manifest["pid"]) != manifest["process_identity"]:
            raise RuntimeError("Manifest/process changed before request publication")
        if args.request:
            descriptor, temporary = tempfile.mkstemp(prefix=".reward-request-", dir=run)
            try:
                with os.fdopen(descriptor, "w") as output:
                    json.dump(request, output, indent=2, allow_nan=False)
                    output.write("\n"); output.flush(); os.fsync(output.fileno())
                os.link(temporary, path)
            finally:
                os.unlink(temporary)
        print(json.dumps({"request_written": args.request, "path": str(path), "request_id": request["id"],
                          "minimum_completed_policy_version": request["minimum_completed_policy_version"],
                          "window_id": request["window_id"], "signal_sent": False,
                          "stop_observed": False, "requires_boundary_aware_trainer": True}, indent=2))


if __name__ == "__main__":
    main()
