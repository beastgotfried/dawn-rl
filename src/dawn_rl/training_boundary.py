"""Small, explicit stop requests consumed only at durable training boundaries.

This module has no Torch or device dependency. A request never interrupts an
active collection or update, and an invalid request cannot fail training.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

REQUEST_NAME = "request-reward-boundary.json"
RECEIPT_NAME = "reward-boundary-consumed.json"
MAX_REQUEST_BYTES = 16384


def process_identity(pid):
    result = subprocess.run(["ps", "-p", str(pid), "-o", "lstart=", "-o", "command="],
                            capture_output=True, text=True, check=False, timeout=1.0)
    parts = result.stdout.strip().split(None, 5)
    if result.returncode or len(parts) != 6:
        return None
    return {"pid": pid, "started_at": " ".join(parts[:5]), "command": parts[5],
            "argv": shlex.split(parts[5])}


def parse_time(value):
    result = datetime.fromisoformat(value)
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError("timestamp requires timezone")
    return result


def validate_request(request, *, directory, state, identity, config_sha256,
                     window_id, cutoff_utc, now):
    """Validate scalars only; returns a fixed rejection category or None."""
    if not isinstance(request, dict) or request.get("schema_version") != 1:
        return "invalid_schema"
    if request.get("kind") != "user_authorized_reward_revision" or request.get("consumed") is not False:
        return "invalid_kind_or_consumption"
    request_id = request.get("id")
    if not isinstance(request_id, str) or not 8 <= len(request_id) <= 160 or request_id.strip() != request_id:
        return "invalid_request_id"
    if request.get("from_run_dir") != str(Path(directory).resolve()):
        return "run_mismatch"
    if request.get("started_at_utc") != state.get("started_at_utc"):
        return "run_start_mismatch"
    if not identity or request.get("process_identity") != identity:
        return "process_identity_mismatch"
    if request.get("configuration_sha256") != config_sha256:
        return "configuration_mismatch"
    if not window_id or not cutoff_utc or request.get("window_id") != window_id or request.get("monitor_stop_after_utc") != cutoff_utc:
        return "window_mismatch"
    try:
        if not parse_time(state["started_at_utc"]) <= parse_time(request["requested_at_utc"]) <= now < parse_time(cutoff_utc):
            return "expired_or_invalid_request_time"
    except (KeyError, TypeError, ValueError):
        return "invalid_timestamp"
    minimum = request.get("minimum_completed_policy_version")
    counters = (state.get("durable_checkpoint") or {}).get("learner_counters") or {}
    if type(minimum) is not int or minimum < 1:
        return "invalid_minimum_policy"
    if type(counters.get("policy_version")) is not int or counters["policy_version"] < minimum:
        return "minimum_policy_pending"
    if counters != state.get("learner_counters"):
        return "durable_counters_mismatch"
    if state.get("last_rollout", {}).get("halt_confirmed") is not True or state.get("status") != "checkpointed":
        return "not_confirmed_checkpoint_boundary"
    evidence = request.get("reason_evidence")
    if not isinstance(evidence, dict) or not isinstance(evidence.get("path"), str) or not isinstance(evidence.get("sha256"), str) or len(evidence["sha256"]) != 64:
        return "missing_evidence_binding"
    return None


def consume_reward_boundary(directory, state, *, identity=None, now=None):
    """Check the fixed small request file after update/checkpoint/halt only.

    Failure to validate or publish a receipt leaves training unaffected. The
    immutable original request is retained; the receipt makes consumption
    one-use. This cannot stop an already-running older trainer implementation.
    """
    directory = Path(directory)
    path, receipt_path = directory / REQUEST_NAME, directory / RECEIPT_NAME
    if not path.is_file() or receipt_path.exists():
        return None
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_REQUEST_BYTES + 1)
        if len(raw) > MAX_REQUEST_BYTES:
            return {"accepted": False, "reason": "request_too_large"}
        request = json.loads(raw)
        config_hash = hashlib.sha256((directory / "configuration.json").read_bytes()).hexdigest()
        observed = identity if identity is not None else process_identity(os.getpid())
        observed_now = now or datetime.now(timezone.utc)
        reason = validate_request(request, directory=directory, state=state, identity=observed,
                                  config_sha256=config_hash,
                                  window_id=os.environ.get("HCR_TRAINING_WINDOW_ID"),
                                  cutoff_utc=os.environ.get("HCR_TRAINING_CUTOFF_UTC"), now=observed_now)
        if reason:
            return {"accepted": False, "reason": reason}
        receipt = {"schema_version": 1, "accepted": True, "kind": request["kind"],
                   "request_id": request["id"], "request_sha256": hashlib.sha256(raw).hexdigest(),
                   "from_run_dir": str(directory.resolve()), "window_id": request["window_id"],
                   "monitor_stop_after_utc": request["monitor_stop_after_utc"],
                   "configuration_sha256": config_hash, "process_identity": observed,
                   "consumed_at_utc": observed_now.isoformat(),
                   "updates_completed": state["updates_completed"],
                   "durable_checkpoint": state["durable_checkpoint"],
                   "halt_confirmed": True}
        # Exclusive publication cannot overwrite a prior consumption receipt.
        descriptor, temporary = tempfile.mkstemp(prefix=".reward-boundary-", dir=directory)
        try:
            with os.fdopen(descriptor, "w") as output:
                json.dump(receipt, output, indent=2, allow_nan=False)
                output.write("\n"); output.flush(); os.fsync(output.fileno())
            os.link(temporary, receipt_path)
        finally:
            os.unlink(temporary)
        return receipt
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
        return {"accepted": False, "reason": "request_read_or_receipt_failure"}
