"""Predeclared frozen-policy trials with fail-closed, append-only evidence.

No device is opened by this module. The owning integration supplies a bounded
environment and attests its evaluation identity. Synthetic tests validate this
contract; they are not native readiness or evidence of improved driving.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import tempfile
import time
from typing import Any, Callable


class EvaluationError(RuntimeError):
    """An evaluation contract failed; never continue by silently dropping it."""


COUNTERS = ("policy_version", "optimizer_steps", "rollouts_processed", "transitions_processed")
MODES = ("stochastic", "deterministic")
THRESHOLDS = (410, 500, 520, 550)
DEFAULT_CRITERIA = {
    "minimum_planned_attempts": 30,
    "minimum_terminal_episodes": 20,
    "minimum_terminal_fraction": .8,
    "maximum_censored_fraction": .2,
    "maximum_mechanical_failures": 0,
    "minimum_median_gain_m": 25.,
    "maximum_p10_regression_m": 25.,
    "maximum_crossing_rate_regression": .1,
    "maximum_censoring_rate_regression": .05,
    "confidence": .95,
    "bootstrap_resamples": 5000,
}


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def file_identity(path: str | Path) -> dict:
    target = Path(path).expanduser().resolve(strict=True)
    if not target.is_file():
        raise ValueError("identity path must be a regular file")
    with target.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(target), "sha256": sha}


def _integer(value, name, minimum=1, maximum=100000):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _number(value, name, minimum=0, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} outside supported range")
    return float(value)


def _resource(value):
    if (not isinstance(value, dict) or set(value) != {"path", "sha256"}
            or not isinstance(value["path"], str) or not Path(value["path"]).is_absolute()
            or not isinstance(value["sha256"], str) or len(value["sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in value["sha256"])):
        raise ValueError("invalid hash-bound file identity")


def make_identity(*, configuration: str | Path, calibration: str | Path,
                  source_files: list[str | Path], course: str, vehicle: str,
                  settings: dict) -> dict:
    """Shared evaluation conditions, distinct from each model's training history."""
    result = {"configuration": file_identity(configuration), "calibration": file_identity(calibration),
              "source_files": [file_identity(p) for p in source_files],
              "course": course, "vehicle": vehicle, "settings": settings}
    _validate_identity(result)
    return json.loads(canonical(result))


def _validate_identity(value):
    if not isinstance(value, dict) or set(value) != {
        "configuration", "calibration", "source_files", "course", "vehicle", "settings"
    }:
        raise ValueError("evaluation identity requires configuration/calibration/source/course/vehicle/settings")
    _resource(value["configuration"])
    _resource(value["calibration"])
    if not isinstance(value["source_files"], list) or not value["source_files"]:
        raise ValueError("source identity must be nonempty")
    for source in value["source_files"]:
        _resource(source)
    paths = [r["path"] for r in value["source_files"]]
    if len(set(paths)) != len(paths):
        raise ValueError("source identity paths are duplicated")
    if any(not isinstance(value[k], str) or not value[k].strip() for k in ("course", "vehicle")):
        raise ValueError("course and vehicle identities are required")
    if not isinstance(value["settings"], dict) or not value["settings"]:
        raise ValueError("operating settings must be explicit")
    canonical(value)


def _schedule(candidates, modes, attempts, seed):
    rng = random.Random(seed)
    schedule = []
    for round_index in range(attempts):
        mode_order = list(modes)
        rng.shuffle(mode_order)
        for mode in mode_order:
            order = [c["id"] for c in candidates]
            rng.shuffle(order)
            # Same action RNG seed per candidate within a round/mode is not a
            # claim that emulator randomness or physical reset states match.
            action_seed = rng.randrange(2**31)
            for candidate in order:
                schedule.append({"index": len(schedule), "round": round_index,
                                 "candidate_id": candidate, "mode": mode, "action_seed": action_seed})
    return schedule


def make_plan(candidates: list[dict], identity: dict, *, modes=("stochastic", "deterministic"),
              attempts_per_candidate=30, seed=74021, max_seconds=7200.,
              max_episode_seconds=180., max_steps=2048, criteria: dict | None = None) -> dict:
    """Build a reproducible plan. It does not open a device or run inference."""
    parsed = []
    for candidate in candidates:
        if not isinstance(candidate, dict) or set(candidate)-{"id", "checkpoint", "training_intervention"}:
            raise ValueError("candidate needs id/checkpoint and optional training_intervention")
        parsed.append({"id": candidate.get("id"), "checkpoint": file_identity(candidate["checkpoint"]),
                       "training_intervention": candidate.get("training_intervention", {})})
    _integer(attempts_per_candidate, "attempts_per_candidate", maximum=10000)
    _integer(seed, "seed", minimum=0, maximum=2**31-1)
    plan = {"schema_version": 1, "kind": "frozen_policy_evaluation_plan",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "candidates": parsed, "identity": json.loads(canonical(identity)), "modes": list(modes),
            "attempts_per_candidate": attempts_per_candidate, "seed": seed,
            "max_seconds": max_seconds, "max_episode_seconds": max_episode_seconds, "max_steps": max_steps,
            "criteria": {**DEFAULT_CRITERIA, **(criteria or {})}}
    plan["schedule"] = _schedule(parsed, plan["modes"], attempts_per_candidate, seed)
    plan["plan_sha256"] = digest(plan)
    validate_plan(plan)
    return plan


def validate_plan(plan: dict, *, verify_files=False) -> None:
    keys = {"schema_version", "kind", "created_at_utc", "candidates", "identity", "modes",
            "attempts_per_candidate", "seed", "max_seconds", "max_episode_seconds", "max_steps",
            "criteria", "schedule", "plan_sha256"}
    if not isinstance(plan, dict) or set(plan) != keys or type(plan["schema_version"]) is not int or plan["schema_version"] != 1 or plan["kind"] != "frozen_policy_evaluation_plan":
        raise ValueError("invalid evaluation plan schema")
    if digest({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]:
        raise EvaluationError("evaluation plan digest mismatch")
    _validate_identity(plan["identity"])
    try:
        if datetime.fromisoformat(plan["created_at_utc"]).utcoffset() is None:
            raise ValueError("timezone required")
    except (TypeError, ValueError) as exc:
        raise ValueError("plan creation timestamp must have a timezone") from exc
    _integer(plan["attempts_per_candidate"], "attempts_per_candidate", maximum=10000)
    _integer(plan["seed"], "seed", minimum=0, maximum=2**31-1)
    _integer(plan["max_steps"], "max_steps", maximum=16384)
    _number(plan["max_seconds"], "max_seconds", minimum=.001, maximum=86400)
    _number(plan["max_episode_seconds"], "max_episode_seconds", minimum=.001, maximum=3600)
    if (not isinstance(plan["modes"], list) or not plan["modes"] or len(set(plan["modes"])) != len(plan["modes"])
            or any(m not in MODES for m in plan["modes"])):
        raise ValueError("evaluation modes must be unique and explicit")
    if not isinstance(plan["candidates"], list) or not 1 <= len(plan["candidates"]) <= 20:
        raise ValueError("one to twenty candidates are supported")
    ids, checkpoints = [], []
    for candidate in plan["candidates"]:
        if not isinstance(candidate, dict) or set(candidate) != {"id", "checkpoint", "training_intervention"}:
            raise ValueError("invalid candidate")
        name = candidate["id"]
        if (not isinstance(name, str) or not 1 <= len(name) <= 80
                or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name)):
            raise ValueError("candidate id must be a short portable identifier")
        _resource(candidate["checkpoint"])
        if not isinstance(candidate["training_intervention"], dict):
            raise ValueError("training_intervention must be explicit JSON metadata")
        ids.append(name)
        checkpoints.append(candidate["checkpoint"]["sha256"])
    if len(set(ids)) != len(ids) or len(set(checkpoints)) != len(checkpoints):
        raise ValueError("candidate ids/checkpoint hashes must be unique")
    if canonical(plan["schedule"]) != canonical(_schedule(plan["candidates"], plan["modes"], plan["attempts_per_candidate"], plan["seed"])):
        raise EvaluationError("attempt schedule differs from predeclared balanced order")
    c = plan["criteria"]
    if not isinstance(c, dict) or set(c) != set(DEFAULT_CRITERIA):
        raise ValueError("invalid selection criteria")
    _integer(c["minimum_planned_attempts"], "minimum_planned_attempts", minimum=30)
    _integer(c["minimum_terminal_episodes"], "minimum_terminal_episodes", minimum=20)
    _integer(c["bootstrap_resamples"], "bootstrap_resamples", minimum=1000, maximum=50000)
    if type(c["maximum_mechanical_failures"]) is not int or c["maximum_mechanical_failures"] != 0:
        raise ValueError("promotion requires zero mechanical failures")
    for key in ("minimum_terminal_fraction", "maximum_censored_fraction", "maximum_crossing_rate_regression", "maximum_censoring_rate_regression"):
        _number(c[key], key, maximum=1)
    for key in ("minimum_median_gain_m", "maximum_p10_regression_m"):
        _number(c[key], key)
    _number(c["confidence"], "confidence", minimum=.90, maximum=.999)
    canonical(plan)
    if verify_files:
        resources = [candidate["checkpoint"] for candidate in plan["candidates"]]
        resources += [plan["identity"]["configuration"], plan["identity"]["calibration"], *plan["identity"]["source_files"]]
        for resource in resources:
            if file_identity(resource["path"]) != resource:
                raise EvaluationError("hash-bound evaluation resource changed")


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def read_json(path: str | Path):
    def reject(value):
        raise ValueError("nonfinite JSON value")
    return json.loads(Path(path).read_text(), object_pairs_hook=_unique_pairs, parse_constant=reject)


def load_plan(path: str | Path, *, verify_files=False) -> dict:
    plan = read_json(path)
    validate_plan(plan, verify_files=verify_files)
    return plan


def publish_once(path: str | Path, value: Any) -> None:
    """Atomic publication with no replacement; fsync file and directory."""
    path = Path(path)
    data = canonical(value) + b"\n"
    fd, temporary = tempfile.mkstemp(prefix=".evaluation-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # Atomic no-clobber publication, unlike replace.
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


@dataclass(frozen=True)
class EnvironmentBinding:
    environment: Any
    identity: dict
    environment_seed_applied: bool = False


def _state_fingerprint(trainer) -> str:
    """Detect value mutation as well as counter changes; RNG for acting is separate."""
    import torch
    h = hashlib.sha256()

    def visit(value):
        if isinstance(value, torch.Tensor):
            h.update(canonical([str(value.dtype), list(value.shape)]))
            h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value, dict):
            for key in sorted(value, key=lambda x: (type(x).__name__, str(x))):
                h.update(canonical([type(key).__name__, key]))
                visit(value[key])
        elif isinstance(value, (tuple, list)):
            h.update(canonical([type(value).__name__, len(value)]))
            for child in value:
                visit(child)
        else:
            h.update(canonical(value))
    visit(trainer.model.state_dict())
    visit(trainer.optimizer.state_dict())
    visit(trainer.shuffle_generator.get_state())
    visit({name: getattr(trainer, name) for name in COUNTERS})
    return h.hexdigest()


def summarize_rollout(rollout, policy_version: int) -> dict:
    """Use accepted trusted-distance observations; never substitute reward/raw OCR."""
    rows = rollout.transitions
    if not rows or len(rows) != rollout.batch.size or rollout.metrics.get("halt_confirmed") is not True:
        raise EvaluationError("evaluation rollout lacks complete stopped transition evidence")
    distances, evidence = [], []
    for index, row in enumerate(rows):
        if (type(row.get("index")) is not int or row.get("index") != index
                or type(row.get("policy_version")) is not int or row.get("policy_version") != policy_version
                or row.get("action_accepted") is not True
                or type(row.get("terminated")) is not bool or type(row.get("truncated")) is not bool
                or (index < len(rows)-1 and (row["terminated"] or row["truncated"]))):
            raise EvaluationError("evaluation transition provenance is inconsistent")
        samples = []
        pre_terminal = row.get("pre_terminal_distance_evidence")
        if pre_terminal is not None:
            if (not isinstance(pre_terminal, dict) or row.get("late_terminal") is not True
                    or not row["terminated"] or row["truncated"]):
                raise EvaluationError("pre-terminal distance lacks late-terminal evidence")
            samples.append(("pre_terminal", pre_terminal))
        else:
            # Older visual-reward traces retained some pre-terminal fields.
            # They are usable only when the measurement's own confidence and
            # source provenance survive; terminal-overlay fields cannot fill
            # holes in an earlier gameplay measurement.
            legacy = row.get("pre_terminal_visual_reward_evidence")
            required = ("distance_confidence", "outcome_source_sequence_id",
                        "outcome_stream_epoch", "outcome_observation_captured_at")
            if (isinstance(legacy, dict) and legacy.get("distance_m") is not None
                    and all(legacy.get(key) is not None for key in required)
                    and row.get("pre_terminal_reward_deferred") is False
                    and row.get("late_terminal") is True and row["terminated"] and not row["truncated"]):
                samples.append(("pre_terminal", {**legacy, "reward_deferred": False}))
        samples.append(("outcome", row))
        for phase, sample in samples:
            distance = sample.get("distance_m")
            if distance is None:
                continue
            distance = _number(distance, "trusted distance", maximum=1e9)
            if sample.get("reward_deferred", False) is not False:
                raise EvaluationError("deferred distance cannot be a trusted measurement")
            if phase == "pre_terminal" and sample.get("reward_deferred") is not False:
                raise EvaluationError("pre-terminal distance lacks nondeferred evidence")
            _validate_distance_source(sample)
            if phase == "pre_terminal":
                terminal_sequence = _integer(row.get("outcome_source_sequence_id"), "terminal source sequence", minimum=0, maximum=2**63-1)
                terminal_epoch = _integer(row.get("outcome_stream_epoch"), "terminal source epoch", minimum=0, maximum=2**63-1)
                terminal_time = _number(row.get("outcome_observation_captured_at"), "terminal timestamp")
                if (sample["outcome_stream_epoch"] != terminal_epoch
                        or sample["outcome_source_sequence_id"] >= terminal_sequence
                        or sample["outcome_observation_captured_at"] >= terminal_time):
                    raise EvaluationError("pre-terminal distance must precede its terminal in the same epoch")
            distances.append(distance)
            evidence.append({"index": index, "measurement_phase": phase,
                             **{k: sample.get(k) for k in (
                                 "distance_m", "distance_confidence", "outcome_source_sequence_id",
                                 "outcome_observation_captured_at", "outcome_stream_epoch")}})
    last = rows[-1]
    terminal = last["terminated"] and not last["truncated"]
    if last["terminated"] and last["truncated"]:
        raise EvaluationError("terminal and censored flags cannot both be true")
    if not terminal and not last["truncated"]:
        raise EvaluationError("evaluation episode has no terminal/censor boundary")
    if terminal != (rollout.metrics.get("episode_complete") is True):
        raise EvaluationError("terminal evidence disagrees with episode metrics")
    _validate_distance_order(evidence)
    return {"outcome": "terminal" if terminal else "censored",
            "reason": "terminal" if terminal else (last.get("truncation_reason") or rollout.metrics.get("termination_reason")),
            "trusted_max_distance_m": max(distances) if distances else None,
            "trusted_distance_samples": len(distances), "accepted_steps": len(rows),
            "distance_evidence": evidence,
            "episode_seconds": _number(rollout.metrics["episode_seconds"], "episode_seconds"),
            "halt_confirmed": True}


def _validate_distance_source(row):
    """A collector-accepted numeric value still needs traceable image provenance."""
    for key in ("outcome_source_sequence_id", "outcome_stream_epoch"):
        _integer(row.get(key), key, minimum=0, maximum=2**63-1)
    _number(row.get("outcome_observation_captured_at"), "outcome observation timestamp")
    _number(row.get("distance_confidence"), "distance confidence", maximum=1)


def _validate_distance_order(evidence):
    for row in evidence:
        _validate_distance_source(row)
    for before, after in zip(evidence, evidence[1:]):
        if (before["outcome_stream_epoch"] != after["outcome_stream_epoch"]
                or before["outcome_source_sequence_id"] >= after["outcome_source_sequence_id"]
                or before["outcome_observation_captured_at"] >= after["outcome_observation_captured_at"]):
            raise EvaluationError("distance observations require one epoch and increasing sequence/time")


def _timestamp(value, name):
    try:
        result=datetime.fromisoformat(value)
        if result.utcoffset() is None:
            raise ValueError()
        return result
    except (TypeError, ValueError) as exc:
        raise EvaluationError(f"{name} requires an ISO timestamp with timezone") from exc


def _schema(value, required, optional=(), *, name):
    if (not isinstance(value, dict) or not set(required) <= set(value)
            or set(value)-set(required)-set(optional)
            or type(value.get("schema_version")) is not int or value["schema_version"] != 1):
        raise EvaluationError(f"invalid {name} schema")


def _execution_record(plan, context=None, execution_type="generic"):
    if context is not None and not isinstance(context, dict):
        raise TypeError("execution_context must be a nonsecret JSON dictionary")
    result={"schema_version":1,"plan_sha256":plan["plan_sha256"],
            "execution_type":execution_type,"context":context or {}}
    result["execution_sha256"]=digest(result)
    _validate_execution(result,plan)
    return result


def _validate_execution(execution, plan):
    _schema(execution, {"schema_version","plan_sha256","execution_type","context","execution_sha256"}, name="execution")
    if (execution["plan_sha256"] != plan["plan_sha256"] or execution["execution_type"] not in ("generic","native")
            or not isinstance(execution["context"],dict)
            or execution["execution_sha256"] != digest({k:v for k,v in execution.items() if k!="execution_sha256"})):
        raise EvaluationError("execution identity/digest mismatch")
    setup=execution["context"].get("native_setup")
    if execution["execution_type"]=="generic":
        if setup is not None:
            raise EvaluationError("native setup cannot be relabeled generic execution")
        return
    if (not isinstance(setup,dict) or setup.get("plan_sha256") != plan["plan_sha256"]
            or setup.get("configuration_complete") is not True):
        raise EvaluationError("native execution lacks bound complete setup")
    _resource(setup.get("menu_command"))
    _number(setup.get("distance_min_confidence"),"native distance minimum confidence",maximum=1)
    conditions=setup.get("conditions")
    if not isinstance(conditions,dict):
        raise EvaluationError("native execution lacks condition receipt")
    _resource(conditions.get("receipt"))
    _timestamp(conditions.get("observed_at_utc"),"condition observation")
    _integer(conditions.get("screenshot_count"),"condition screenshot count",maximum=20)
    if conditions.get("attestation_only") is not True or conditions.get("automatic_course_vehicle_detection") is not False:
        raise EvaluationError("native conditions have unsupported attestation semantics")
    guards=setup.get("configuration_check",{}).get("timing_guards",{})
    for key in ("capture_hz","control_hz","max_frame_age_seconds"):
        _number(guards.get(key),key,minimum=.000001)


def run_evaluation(plan: dict, output_dir: str | Path, env_factory: Callable,
                   *, stop_event=None, trainer_loader=None, collector=None,
                   clock: Callable[[], float] = time.monotonic,
                   execution_context: dict | None = None, execution_type="generic") -> dict:
    """Run each predeclared attempt once, never call PPO.update, stop on faults.

    env_factory(attempt, candidate) returns EnvironmentBinding. Its constructor
    must not leak resources when it raises. All environment methods must have
    finite timeouts/independent control expiry; this function cannot preempt a
    blocking third-party Python method. No automatic resume or retries exist.
    """
    import torch
    from .live_training import CollectorConfig, CollectionCancelled, collect_rollout, sanitize_collection_failure
    from .ppo import PPOTrainer

    validate_plan(plan, verify_files=True)
    plan = json.loads(canonical(plan))
    execution=_execution_record(plan,execution_context,execution_type)
    execution_binding={key:execution[key] for key in ("execution_type","execution_sha256")}
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    publish_once(directory / "plan.json", plan)
    publish_once(directory/"execution.json", execution)
    loader = trainer_loader or (lambda path: PPOTrainer.load_checkpoint(path, device="cpu", restore_rng=False))
    collect = collector or collect_rollout
    started = clock()
    deadline = started + plan["max_seconds"]
    candidates = {c["id"]: c for c in plan["candidates"]}
    stop_reason = "schedule_complete"
    records = []
    for attempt in plan["schedule"]:
        if stop_event is not None and stop_event.is_set():
            stop_reason = "cancelled_before_attempt"
            break
        if clock() >= deadline:
            stop_reason = "wall_time_budget"
            break
        candidate = candidates[attempt["candidate_id"]]
        base = {"schema_version": 1, "plan_sha256": plan["plan_sha256"], **attempt, **execution_binding,
                "checkpoint_sha256": candidate["checkpoint"]["sha256"],
                "evaluation_identity_sha256": digest(plan["identity"]),
                "started_at_utc": datetime.now(timezone.utc).isoformat()}
        prefix = directory / f"attempt-{attempt['index']:06d}"
        publish_once(prefix.with_suffix(".started.json"), base)
        record = {**base, "outcome": "mechanical_failure", "reason": "evaluation_contract",
                  "trusted_max_distance_m": None, "trusted_distance_samples": 0,
                  "accepted_steps": 0, "distance_evidence": [], "episode_seconds": None,
                  "halt_confirmed": False, "environment_closed": False,
                  "environment_seed_applied": False, "learner_unchanged": False}
        binding = None
        trainer = None
        fingerprint = None
        original_error = None
        try:
            validate_plan(plan, verify_files=True)
            trainer = loader(candidate["checkpoint"]["path"])
            if not isinstance(trainer, PPOTrainer) or trainer.device != "cpu":
                raise EvaluationError("evaluation loader must return a CPU PPOTrainer")
            trainer.model.eval()
            fingerprint = _state_fingerprint(trainer)
            record["learner_counters"] = {key: getattr(trainer, key) for key in COUNTERS}

            def forbid_update(*args, **kwargs):
                raise EvaluationError("optimizer updates are forbidden during frozen evaluation")
            trainer.update = forbid_update
            if (stop_event is not None and stop_event.is_set()) or clock() >= deadline:
                raise CollectionCancelled("evaluation stopped before environment creation")
            binding = env_factory(dict(attempt), json.loads(canonical(candidate)))
            if not isinstance(binding, EnvironmentBinding):
                raise EvaluationError("environment factory must return an explicit binding")
            if binding.identity != plan["identity"] or type(binding.environment_seed_applied) is not bool:
                raise EvaluationError("environment does not match the predeclared evaluation identity")
            record["environment_seed_applied"] = binding.environment_seed_applied
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(attempt["action_seed"])
                rollout = collect(trainer, binding.environment,
                                  CollectorConfig(plan["max_steps"], plan["max_episode_seconds"]),
                                  deadline=deadline, stop_event=stop_event, clock=clock,
                                  deterministic=attempt["mode"] == "deterministic")
            if rollout.metrics.get("action_selection_mode") != attempt["mode"]:
                raise EvaluationError("collector action mode differs from evaluation plan")
            if "native_evaluation_validation" in rollout.metrics:
                record["native_validation"] = _native_validation(rollout.metrics["native_evaluation_validation"])
                if record["native_validation"]["passed"] is not True:
                    raise EvaluationError("native measurement validation failed")
            record.update(summarize_rollout(rollout, trainer.policy_version))
            _validate_native_record(record,execution)
        except BaseException as exc:
            original_error = exc
            context = sanitize_collection_failure(getattr(exc, "collection_failure", None))
            record["failure_context"] = context
            record["reason"] = "cancelled" if isinstance(exc, (CollectionCancelled, KeyboardInterrupt)) else "evaluation_contract"
            record["error_type"] = type(exc).__name__ if type(exc).__module__.startswith("dawn_rl") else "ExternalError"
            record["outcome"] = "cancelled" if record["reason"] == "cancelled" else "mechanical_failure"
            if context:
                record["halt_confirmed"] = context["halt_confirmed"]
            validation = getattr(exc,"native_evaluation_validation",None)
            if validation is not None:
                record["native_validation"] = _native_validation(validation)
        finally:
            if isinstance(binding, EnvironmentBinding):
                if record["halt_confirmed"] is not True:
                    try:
                        binding.environment.halt()
                        record["halt_confirmed"] = True
                    except BaseException:
                        record["cleanup_error"] = "halt_unconfirmed"
                try:
                    binding.environment.close()
                    record["environment_closed"] = True
                except BaseException:
                    record["cleanup_error"] = "close_unconfirmed"
                if not record["halt_confirmed"] or not record["environment_closed"]:
                    record["outcome"], record["reason"] = "mechanical_failure", "cleanup_unconfirmed"
                diagnostics = getattr(binding.environment, "evaluation_diagnostics", None)
                if callable(diagnostics):
                    try:
                        # The owned adapter returns an allowlisted structure.
                        record["native_diagnostics"] = diagnostics()
                        canonical(record["native_diagnostics"])
                    except Exception:
                        record["native_diagnostics"] = {"available":False}
            else:
                record["environment_not_created"] = True
            try:
                validate_plan(plan, verify_files=True)
                if trainer is None or fingerprint is None or _state_fingerprint(trainer) != fingerprint or trainer.model.training:
                    raise EvaluationError("frozen learner state changed or was not verified")
                record["learner_unchanged"] = True
            except BaseException:
                record["outcome"], record["reason"] = "mechanical_failure", "immutable_identity_unverified"
            record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            record["elapsed_seconds"] = max(0., clock()-started)
            record["record_sha256"] = digest(record)
            publish_once(prefix.with_suffix(".json"), record)
            records.append(record)
        if record["outcome"] in ("mechanical_failure", "cancelled"):
            stop_reason = record["reason"]
            break
        if original_error is not None:
            stop_reason = "evaluation_contract"
            break
    completion = {"schema_version": 1, "plan_sha256": plan["plan_sha256"],
                  **execution_binding,
                  "stop_reason": stop_reason, "attempts_recorded": len(records),
                  "planned_attempts": len(plan["schedule"]),
                  "schedule_complete": len(records) == len(plan["schedule"]),
                  "new_training": False, "optimizer_updates": 0}
    publish_once(directory / "completion.json", completion)
    report = analyze_evaluation(directory)
    publish_once(directory / "report.json", report)
    return report


def _native_validation(value):
    """Keep only fixed validation fields; never export arbitrary exception text."""
    keys = ("observed_source_hz", "scheduled_action_hz", "source_age_at_schedule_p95_ms",
            "action_interval_p95_ms", "transitions")
    if not isinstance(value,dict) or type(value.get("passed")) is not bool:
        raise EvaluationError("invalid native measurement validation")
    if type(value.get("cadence_estimable")) is not bool:
        raise EvaluationError("native validation lacks cadence estimability")
    unavailable=value.get("unavailable")
    if (not isinstance(unavailable,list) or len(unavailable)!=len(set(unavailable))
            or any(key not in keys for key in unavailable)):
        raise EvaluationError("invalid unavailable native measurements")
    result={"passed":value["passed"],"cadence_estimable":value["cadence_estimable"],
            "unavailable":list(unavailable),"measurements":{}}
    source=value.get("measurements",{})
    if not isinstance(source,dict):
        raise EvaluationError("native measurements must be a dictionary")
    for key in keys:
        try:
            result["measurements"][key]=_number(source.get(key),key)
        except ValueError:
            result["measurements"][key]=None
    result["reason"]="passed" if value["passed"] else "native_measurements_failed"
    return result


def _validate_native_record(record, execution):
    validation=record.get("native_validation")
    if execution["execution_type"]=="native" and record["outcome"] in ("terminal","censored") and validation is None:
        raise EvaluationError("completed native attempt lacks measurement validation")
    if validation is None:
        return
    if (not isinstance(validation,dict) or set(validation)!={"passed","cadence_estimable","unavailable","measurements","reason"}
            or canonical(_native_validation(validation)) != canonical(validation)):
        raise EvaluationError("invalid sanitized native validation schema")
    if record["outcome"] not in ("terminal","censored"):
        return
    if validation["passed"] is not True:
        raise EvaluationError("completed attempt has failed native measurements")
    if execution["execution_type"] != "native":
        raise EvaluationError("native validation requires bound native execution")
    measured=validation["measurements"]
    required={"observed_source_hz","scheduled_action_hz","source_age_at_schedule_p95_ms",
              "action_interval_p95_ms","transitions"}
    if set(measured)!=required:
        raise EvaluationError("native validation lacks required measurements")
    if type(measured["transitions"]) not in (int,float) or measured["transitions"]!=record["accepted_steps"]:
        raise EvaluationError("native transition count disagrees with accepted actions")
    unavailable=set(validation["unavailable"])
    missing={key for key,value in measured.items() if value is None}
    if missing!=unavailable:
        raise EvaluationError("unavailable native measurements disagree with missing fields")
    cadence={"scheduled_action_hz","action_interval_p95_ms"}
    if validation["cadence_estimable"]:
        if unavailable or record["accepted_steps"] < 2:
            raise EvaluationError("estimable cadence needs at least two accepted actions and complete measurements")
    elif (record["outcome"]!="terminal" or record["accepted_steps"]!=1
          or unavailable!=cadence):
        raise EvaluationError("unestimable cadence is only valid for a one-action completed race")
    guards=execution["context"]["native_setup"]["configuration_check"]["timing_guards"]
    for key,target in (("observed_source_hz",guards["capture_hz"]),("scheduled_action_hz",guards["control_hz"])):
        if key not in unavailable:
            value=_number(measured[key],key)
            if not .9*target<=value<=1.1*target:
                raise EvaluationError("native measured rate is outside configured bounds")
    for key,bound in (("source_age_at_schedule_p95_ms",100.),
                      ("action_interval_p95_ms",1200./guards["control_hz"])):
        if key not in unavailable and _number(measured[key],key)>=bound:
            raise EvaluationError("native measured age/interval is outside validation bounds")
    if measured["source_age_at_schedule_p95_ms"] > 1000*guards["max_frame_age_seconds"]:
        raise EvaluationError("native measured input age exceeds configured frame age")
    minimum=execution["context"]["native_setup"]["distance_min_confidence"]
    if any(_number(row.get("distance_confidence"),"native distance confidence",maximum=1)<minimum
           for row in record["distance_evidence"]):
        raise EvaluationError("native distance confidence is below the configured acceptance bound")


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    position = (len(values)-1)*q
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo]+(values[hi]-values[lo])*(position-lo)


def wilson(successes: int, count: int, confidence=.95):
    if count == 0:
        return None
    z = statistics.NormalDist().inv_cdf((1+confidence)/2)
    p = successes/count
    scale = 1+z*z/count
    center = (p+z*z/(2*count))/scale
    spread = z*math.sqrt(p*(1-p)/count+z*z/(4*count*count))/scale
    return [max(0., center-spread), min(1., center+spread)]


def _difference_interval(left, right, q, *, confidence, resamples, seed):
    rng = random.Random(seed)
    differences = [percentile(rng.choices(left, k=len(left)), q)-percentile(rng.choices(right, k=len(right)), q)
                   for _ in range(resamples)]
    alpha = (1-confidence)/2
    return [percentile(differences, alpha), percentile(differences, 1-alpha)]


def _validate_start(start, attempt, plan, execution):
    candidate = next(c for c in plan["candidates"] if c["id"] == attempt["candidate_id"])
    expected = {"schema_version":1,"plan_sha256": plan["plan_sha256"], **attempt,
                "execution_type":execution["execution_type"],"execution_sha256":execution["execution_sha256"],
                "checkpoint_sha256": candidate["checkpoint"]["sha256"],
                "evaluation_identity_sha256": digest(plan["identity"])}
    _schema(start,set(expected)|{"started_at_utc"},name="attempt start")
    if any(canonical(start.get(k)) != canonical(v) for k,v in expected.items()):
        raise EvaluationError("attempt start identity/order does not match plan")
    observed=_timestamp(start["started_at_utc"],"attempt start")
    if execution["execution_type"]=="native" and observed < _timestamp(
            execution["context"]["native_setup"]["conditions"]["observed_at_utc"],"condition observation"):
        raise EvaluationError("attempt predates native condition observation")
    return {**expected,"started_at_utc":start["started_at_utc"]}


def _validate_record(record, start, attempt, plan, execution):
    if not isinstance(record, dict) or record.get("record_sha256") != digest({k: v for k, v in record.items() if k != "record_sha256"}):
        raise EvaluationError("attempt record digest mismatch")
    expected = _validate_start(start, attempt, plan,execution)
    _schema(record,set(expected)|{"outcome","reason","trusted_max_distance_m","trusted_distance_samples",
            "accepted_steps","distance_evidence","episode_seconds","halt_confirmed","environment_closed",
            "environment_seed_applied","learner_unchanged","finished_at_utc","elapsed_seconds","record_sha256"},
            {"learner_counters","failure_context","error_type","native_validation","cleanup_error",
             "native_diagnostics","environment_not_created"},name="attempt result")
    if any(canonical(record.get(k)) != canonical(v) for k, v in expected.items()):
        raise EvaluationError("attempt identity/order does not match plan")
    if record.get("outcome") not in ("terminal", "censored", "mechanical_failure", "cancelled"):
        raise EvaluationError("unknown attempt outcome")
    if _timestamp(record["finished_at_utc"],"attempt finish") < _timestamp(record["started_at_utc"],"attempt start"):
        raise EvaluationError("attempt finishes before it starts")
    _number(record["elapsed_seconds"],"attempt elapsed seconds")
    for key in ("halt_confirmed","environment_closed","environment_seed_applied","learner_unchanged"):
        if type(record[key]) is not bool:
            raise EvaluationError("attempt status flags must be explicit booleans")
    if "environment_not_created" in record and record["environment_not_created"] is not True:
        raise EvaluationError("invalid absent-environment flag")
    if record.get("environment_not_created") and record["environment_closed"]:
        raise EvaluationError("absent environment cannot have confirmed close")
    if record["episode_seconds"] is not None:
        _number(record["episode_seconds"],"episode seconds")
    if not isinstance(record["reason"],str) or not record["reason"]:
        raise EvaluationError("attempt requires a reason")
    if (record["outcome"]=="terminal" and record["reason"]!="terminal"
            or record["outcome"]=="censored" and record["reason"] in ("terminal","cancelled","evaluation_contract")
            or record["outcome"]=="cancelled" and record["reason"]!="cancelled"):
        raise EvaluationError("attempt outcome/reason disagree")
    counters=record.get("learner_counters")
    if counters is not None:
        if not isinstance(counters,dict) or set(counters)!=set(COUNTERS):
            raise EvaluationError("invalid learner counters schema")
        for key in COUNTERS:
            _integer(counters[key],key,minimum=0,maximum=2**63-1)
    _integer(record["accepted_steps"],"accepted_steps",minimum=0,maximum=plan["max_steps"])
    _integer(record["trusted_distance_samples"],"trusted_distance_samples",minimum=0,maximum=2*plan["max_steps"])
    _validate_native_record(record,execution)
    if record["outcome"] in ("terminal", "censored"):
        if counters is None or record["episode_seconds"] is None or "cleanup_error" in record or "error_type" in record or record.get("failure_context") is not None:
            raise EvaluationError("completed evaluation lacks clean learner/episode evidence")
        if not all(record.get(k) is True for k in ("halt_confirmed", "environment_closed", "learner_unchanged")):
            raise EvaluationError("completed evaluation lacks cleanup/immutability evidence")
        distance = record.get("trusted_max_distance_m")
        if distance is not None:
            _number(distance, "trusted max distance", maximum=1e9)
        evidence = record.get("distance_evidence")
        if not isinstance(evidence, list) or len(evidence) != record.get("trusted_distance_samples"):
            raise EvaluationError("distance evidence count mismatch")
        distance_fields={"index","distance_m","distance_confidence","outcome_source_sequence_id",
                         "outcome_stream_epoch","outcome_observation_captured_at"}
        if any(not isinstance(row,dict) or not distance_fields<=set(row)
               or set(row)-distance_fields-{"measurement_phase"} for row in evidence):
            raise EvaluationError("invalid distance evidence schema")
        steps = _integer(record.get("accepted_steps"), "accepted_steps", maximum=16384)
        indices = [row.get("index") for row in evidence]
        phases = [row.get("measurement_phase", "outcome") for row in evidence]
        if (len(indices) > 2*steps or any(type(i) is not int or not 0 <= i < steps for i in indices)
                or any(phase not in ("pre_terminal", "outcome") for phase in phases)):
            raise EvaluationError("trusted distance evidence indices/phases are invalid")
        if any(phase == "pre_terminal" and (record["outcome"] != "terminal" or index != steps-1)
               for index, phase in zip(indices, phases)):
            raise EvaluationError("pre-terminal distance must belong to final completed transition")
        keys = [(index, 0 if phase == "pre_terminal" else 1) for index, phase in zip(indices, phases)]
        if keys != sorted(set(keys)):
            raise EvaluationError("trusted distance evidence indices/phases are duplicated or unordered")
        values = [_number(row["distance_m"], "trusted distance", maximum=1e9) for row in evidence]
        _validate_distance_order(evidence)
        if distance != (max(values) if values else None):
            raise EvaluationError("distance maximum does not match its evidence")


def analyze_evaluation(output_dir: str | Path) -> dict:
    """Offline analysis fails closed on tampering, missing attempts, or low evidence."""
    directory = Path(output_dir)
    plan = load_plan(directory / "plan.json")
    if not (directory/"execution.json").is_file():
        raise EvaluationError("evaluation lacks its mandatory execution record")
    execution=read_json(directory/"execution.json")
    _validate_execution(execution,plan)
    records, pending = [], []
    allowed = {"plan.json", "execution.json", "completion.json", "report.json"}
    gap = False
    for attempt in plan["schedule"]:
        prefix = f"attempt-{attempt['index']:06d}"
        start_path, result_path = directory/(prefix+".started.json"), directory/(prefix+".json")
        allowed.update((start_path.name, result_path.name))
        if result_path.exists() and not start_path.exists():
            raise EvaluationError("attempt result has no durable start")
        if not start_path.exists():
            gap = True
            continue
        if gap:
            raise EvaluationError("attempt schedule has a missing earlier attempt")
        start = read_json(start_path)
        _validate_start(start, attempt, plan,execution)
        if records and (records[-1]["outcome"] in ("mechanical_failure","cancelled")
                        or _timestamp(start["started_at_utc"],"attempt start") < _timestamp(records[-1]["finished_at_utc"],"prior attempt finish")):
            raise EvaluationError("attempt continued after failure or overlaps prior attempt")
        if not result_path.exists():
            pending.append(attempt["index"])
            gap = True
            continue
        record = read_json(result_path)
        _validate_record(record, start, attempt, plan,execution)
        if records and record["elapsed_seconds"] < records[-1]["elapsed_seconds"]:
            raise EvaluationError("attempt elapsed time moves backwards")
        records.append(record)
    unknown = [p.name for p in directory.iterdir() if p.name.startswith("attempt-") and p.name not in allowed]
    if unknown:
        raise EvaluationError("unplanned or duplicated attempt record")
    complete = False
    if (directory/"completion.json").exists():
        completion = read_json(directory/"completion.json")
        _schema(completion,{"schema_version","plan_sha256","execution_type","execution_sha256","stop_reason",
                "attempts_recorded","planned_attempts","schedule_complete","new_training","optimizer_updates"},name="completion")
        if (completion.get("plan_sha256") != plan["plan_sha256"]
                or completion["execution_type"]!=execution["execution_type"]
                or completion["execution_sha256"]!=execution["execution_sha256"]
                or completion.get("attempts_recorded") != len(records)
                or completion.get("planned_attempts") != len(plan["schedule"])
                or type(completion["schedule_complete"]) is not bool
                or completion["schedule_complete"]!=(len(records)==len(plan["schedule"]))
                or completion["new_training"] is not False
                or type(completion["optimizer_updates"]) is not int or completion["optimizer_updates"]!=0):
            raise EvaluationError("completion receipt does not match attempt records")
        _integer(completion["attempts_recorded"],"completion attempt count",minimum=0,maximum=len(plan["schedule"]))
        _integer(completion["planned_attempts"],"completion planned count",minimum=1,maximum=len(plan["schedule"]))
        if pending or not isinstance(completion["stop_reason"],str) or not completion["stop_reason"]:
            raise EvaluationError("completion cannot omit a started result or stop reason")
        failure=records[-1] if records and records[-1]["outcome"] in ("mechanical_failure","cancelled") else None
        if (failure and completion["stop_reason"]!=failure["reason"]
                or completion["stop_reason"]=="schedule_complete" and (failure or not completion["schedule_complete"])):
            raise EvaluationError("completion stop reason disagrees with final attempt")
        complete = (completion.get("schedule_complete") is True
                    and completion.get("stop_reason") == "schedule_complete"
                    and len(records) == len(plan["schedule"]) and not pending)
    criteria = plan["criteria"]
    modes = {}
    for mode in plan["modes"]:
        summaries = {}
        for candidate in plan["candidates"]:
            group = [r for r in records if r["candidate_id"] == candidate["id"] and r["mode"] == mode]
            terminal = [r["trusted_max_distance_m"] for r in group if r["outcome"] == "terminal" and r["trusted_max_distance_m"] is not None]
            censored = [r for r in group if r["outcome"] == "censored"]
            failures = sum(r["outcome"] == "mechanical_failure" for r in group)
            n = len(group)
            gates = {
                "complete_predeclared_schedule": complete,
                "planned_sample_floor": plan["attempts_per_candidate"] >= criteria["minimum_planned_attempts"],
                "terminal_sample_floor": len(terminal) >= criteria["minimum_terminal_episodes"],
                "terminal_fraction": bool(n) and len(terminal)/n >= criteria["minimum_terminal_fraction"],
                "censoring_limit": bool(n) and len(censored)/n <= criteria["maximum_censored_fraction"],
                "zero_mechanical_failures": failures == 0,
                "no_cancelled_attempts": not any(r["outcome"] == "cancelled" for r in group),
                "native_measurements_complete": execution["execution_type"]!="native" or all(
                    r.get("native_validation",{}).get("cadence_estimable") is True for r in group
                    if r["outcome"] in ("terminal","censored")),
                "no_unmeasured_terminal_episodes": not any(
                    r["outcome"] == "terminal" and r["trusted_max_distance_m"] is None for r in group),
            }
            summaries[candidate["id"]] = {
                "attempts": n, "terminal_episodes_with_distance": len(terminal),
                "terminal_episodes_without_distance": sum(r["outcome"] == "terminal" and r["trusted_max_distance_m"] is None for r in group),
                "censored_attempts": len(censored), "mechanical_failures": failures,
                "censoring_reasons": {reason: sum(r["reason"] == reason for r in censored)
                                      for reason in sorted({str(r["reason"]) for r in censored})},
                "cancelled_attempts": sum(r["outcome"] == "cancelled" for r in group),
                "native_cadence_unestimable_attempts": sum(r.get("native_validation",{}).get("cadence_estimable") is False for r in group),
                "median_distance_m": percentile(terminal, .5), "p10_distance_m": percentile(terminal, .1),
                "maximum_distance_m": max(terminal) if terminal else None,
                "crossings": {str(t): {"count": sum(d >= t for d in terminal), "denominator":len(terminal),
                                       "rate":sum(d >= t for d in terminal)/len(terminal) if terminal else None,
                                       "wilson_interval":wilson(sum(d >= t for d in terminal), len(terminal), criteria["confidence"])}
                              for t in THRESHOLDS},
                "censored_crossings": {str(t): {"count":sum(r["trusted_max_distance_m"] is not None and r["trusted_max_distance_m"] >= t for r in censored),
                                                "denominator":len(censored)} for t in THRESHOLDS},
                "mechanical_failure_rate_interval":wilson(failures, n, criteria["confidence"]),
                "selection_gates":gates, "eligible":all(gates.values()),
            }
        decision = {"status":"inconclusive", "winner":None, "comparisons":[],
                    "reason":"incomplete schedule or insufficient eligible candidates"}
        if len(summaries) >= 2 and all(s["eligible"] for s in summaries.values()):
            ranked = sorted(summaries, key=lambda key: (-summaries[key]["median_distance_m"], key))
            best = ranked[0]
            left = [r["trusted_max_distance_m"] for r in records if r["candidate_id"] == best and r["mode"] == mode and r["outcome"] == "terminal" and r["trusted_max_distance_m"] is not None]
            # Protect pairwise median and p10 intervals against selecting the
            # leading candidate after looking at all candidates in all modes.
            contrasts = len(summaries)*(len(summaries)-1)//2*len(plan["modes"])*2
            confidence = 1-(1-criteria["confidence"])/contrasts
            passing = True
            for other in ranked[1:]:
                right = [r["trusted_max_distance_m"] for r in records if r["candidate_id"] == other and r["mode"] == mode and r["outcome"] == "terminal" and r["trusted_max_distance_m"] is not None]
                seed = int(hashlib.sha256(f"{plan['plan_sha256']}:{mode}:{best}:{other}".encode()).hexdigest()[:16],16)
                median_ci = _difference_interval(left,right,.5,confidence=confidence,resamples=criteria["bootstrap_resamples"],seed=seed)
                p10_ci = _difference_interval(left,right,.1,confidence=confidence,resamples=criteria["bootstrap_resamples"],seed=seed+1)
                checks = {
                    "median_gain_lower_bound":median_ci[0] >= criteria["minimum_median_gain_m"],
                    "lower_tail_nonregression":p10_ci[0] >= -criteria["maximum_p10_regression_m"],
                    "crossing_rate_nonregression":all(summaries[best]["crossings"][str(t)]["rate"] >= summaries[other]["crossings"][str(t)]["rate"]-criteria["maximum_crossing_rate_regression"] for t in THRESHOLDS),
                    "censoring_nonregression":summaries[best]["censored_attempts"]/summaries[best]["attempts"] <= summaries[other]["censored_attempts"]/summaries[other]["attempts"]+criteria["maximum_censoring_rate_regression"],
                }
                passing &= all(checks.values())
                decision["comparisons"].append({"candidate":best,"reference":other,
                    "median_difference_m":percentile(left,.5)-percentile(right,.5),
                    "median_difference_interval_m":median_ci,"p10_difference_interval_m":p10_ci,
                    "adjusted_interval_confidence":confidence,"checks":checks})
            decision.update(status="selected" if passing else "inconclusive",winner=best if passing else None,
                            reason="all predeclared promotion gates passed" if passing else "practical gain or nonregression not established")
        modes[mode] = {"candidates":summaries,"decision":decision}
    return {"schema_version":1,"kind":"frozen_policy_evaluation_report","plan_sha256":plan["plan_sha256"],
            "execution_type":execution["execution_type"],"execution_sha256":execution["execution_sha256"],
            "schedule_complete":complete,"attempts_recorded":len(records),"pending_attempts":pending,
            "planned_attempts":len(plan["schedule"]),"modes":modes,
            "primary_metric":"median of maximum trusted distance reached during each uncensored terminal episode",
            "limitations":["Separate mode decisions; no pooling stochastic and deterministic races.",
                "Intervals use independent episode bootstrap, not a claim of matched emulator random seeds.",
                "Finite screening cannot guarantee future reliability or superiority across independent training seeds.",
                "Maximum record distance and additive reward never select the winner."]}
