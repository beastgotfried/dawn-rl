"""Preview or explore four actions from one prepared Subway snapshot.

Execution requires three matching no-input controls. It never updates a policy.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Callable, Sequence

from dawn_rl.subway.config import SubwayEnvConfig
from scripts.subway_branch import (
    SERIAL, Plan, _find_grpc_info, load_plan, run, verify_restore,
)

ACTIONS = ("left", "right", "jump", "roll")
MAX_FAILURE_SPREAD_SECONDS = 0.5
RELEASE_TIMEOUT_SECONDS = 8.0
Trial = Callable[[Path, Plan, SubwayEnvConfig, Path, bool], dict]


def _wait_for_lab_release() -> None:
    """Wait only for our serial and port. Never stop ADB or another process."""
    deadline = time.monotonic() + RELEASE_TIMEOUT_SECONDS
    while True:
        devices = subprocess.check_output(["adb", "devices"], text=True, timeout=5)
        serial_busy = any(
            line.split() and line.split()[0] == SERIAL
            for line in devices.splitlines() if not line.startswith("List of devices")
        )
        if not serial_busy and _find_grpc_info(5562) is None:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("Our lab serial or port did not release")
        time.sleep(0.1)


def _trial_plan(plan: Plan, action: str) -> Plan:
    gates = plan.gates[:3]
    return Plan(plan.snapshot, (*gates[:2], replace(gates[2], action=action)))


def _preview(plan: Plan, plan_path: Path, output: Path) -> dict:
    specs = [(f"control-{i}", "noop", False) for i in range(1, 4)]
    specs += [(action, action, True) for action in ACTIONS]
    return {
        "schema_version": 1,
        "case": {"plan": str(plan_path.resolve()), "snapshot": plan.snapshot},
        "output": str(output.resolve()),
        "status": "preview",
        "stop_reason": None,
        "automatic_promotion": False,
        "failure_spread_limit_seconds": MAX_FAILURE_SPREAD_SECONDS,
        "trials": [
            {"name": name, "action": action, "execute": execute, "gates": 3,
             "output": str((output / name).resolve()), "status": "planned", "stop_reason": None}
            for name, action, execute in specs
        ],
    }


def _write_summary(output: Path, summary: dict) -> None:
    pending = output / "summary.tmp"
    pending.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    pending.replace(output / "summary.json")


def _message(exc: Exception) -> str:
    return str(exc) if type(exc) in (ValueError, RuntimeError) else type(exc).__name__


def _stop(output: Path, summary: dict, record: dict, reason: str) -> dict:
    record["status"] = "stopped"
    record["stop_reason"] = reason
    summary["status"] = "stopped"
    summary["stop_reason"] = reason
    _write_summary(output, summary)
    return summary


def _number(row: dict, key: str) -> float:
    value = row.get(key)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise RuntimeError(f"Trace has invalid {key}")
    return float(value)


def _validated_matches(result: dict, plan: Plan, output: Path, action: str) -> tuple[list[dict], list[dict]]:
    if result.get("snapshot") != plan.snapshot:
        raise RuntimeError("Trial returned a different snapshot")
    expected_mode = "control" if action == "noop" else "execute"
    if result.get("mode") != expected_mode:
        raise RuntimeError("Trial returned the wrong mode")
    verify_restore((output / "emulator.log").read_text(errors="replace"), plan.snapshot)
    try:
        frames = [json.loads(line) for line in (output / "frames.jsonl").read_text().splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError):
        raise RuntimeError("Missing or invalid frames.jsonl") from None
    if not frames or any(not isinstance(row, dict) for row in frames):
        raise RuntimeError("Empty or invalid frames.jsonl")
    previous = -math.inf
    for index, row in enumerate(frames):
        elapsed = _number(row, "elapsed")
        if row.get("index") != index or elapsed < previous or not isinstance(row.get("state"), str):
            raise RuntimeError("Frames are incomplete or out of order")
        previous = elapsed
    if result.get("frames") != len(frames):
        raise RuntimeError("Result and trace frame counts disagree")
    matches = [row for row in frames if "checkpoint" in row]
    if result.get("matches") != matches or len(matches) != 3:
        raise RuntimeError("Result and trace visual matches disagree")
    for checkpoint, (row, gate) in enumerate(zip(matches, plan.gates), 1):
        elapsed = _number(row, "elapsed")
        error = _number(row, "mae")
        if row.get("checkpoint") != checkpoint or not gate.start <= elapsed <= gate.stop:
            raise RuntimeError("Visual checkpoints are missing or out of order")
        if not 0 <= error <= gate.tolerance:
            raise RuntimeError("Visual checkpoint exceeds tolerance")
    if any(row.get("state") != "gameplay" for row in matches):
        raise RuntimeError("Visual match outside gameplay")
    decision = matches[-1]
    if [row for row in frames if "request" in row] != [decision] or decision.get("request") != action:
        raise RuntimeError("Expected exactly the planned request at the decision")
    sent = _number(decision, "sent")
    if not 0 <= sent - decision["elapsed"] < 0.055 or _number(decision, "ack") < sent:
        raise RuntimeError("Stale or unacknowledged decision")
    return frames, matches


def _elapsed_evidence(frames: list[dict], matches: list[dict], plan: Plan) -> dict:
    decision = matches[-1]
    decision_elapsed = _number(decision, "elapsed")
    after = [row for row in frames if _number(row, "elapsed") > decision_elapsed]
    failures = [row for row in after if row["state"] in ("revive", "results")]
    gameplay = [row for row in after if row["state"] == "gameplay"]
    evidence = {
        "status": "unknown",
        "reason": "No post-decision frames",
        "decision_elapsed": decision_elapsed,
        "failure_elapsed": None,
        "observed_elapsed": (_number(gameplay[-1], "elapsed") - decision_elapsed) if gameplay else None,
        "horizon_elapsed": _number(frames[-1], "elapsed") - decision_elapsed,
        "post_decision_frames": len(after),
        "failure_frames": len(failures),
    }
    if not after:
        return evidence
    if _number(frames[-1], "elapsed") < plan.gates[-1].stop + 2.5:
        evidence["reason"] = "Post-decision capture horizon is incomplete"
        return evidence
    if failures:
        first = failures[0]
        first_index = after.index(first)
        repeated = any(
            row["state"] in ("revive", "results") and next_row["state"] in ("revive", "results")
            and 0 < next_row["elapsed"] - row["elapsed"] <= 0.2
            for row, next_row in zip(after, after[1:])
        )
        resumed = any(row["state"] == "gameplay" for row in after[first_index + 1:])
        if repeated and not resumed:
            evidence.update(
                status="confirmed_failure",
                reason="Repeated revive/results frames followed the decision",
                failure_elapsed=_number(first, "elapsed") - decision_elapsed,
            )
        else:
            evidence["reason"] = "Failure evidence was not repeated or gameplay resumed"
        return evidence
    if gameplay and frames[-1]["state"] == "gameplay":
        evidence.update(status="censored", reason="Gameplay remained observed at the capture horizon")
    elif gameplay:
        evidence.update(status="still_observed", reason="Gameplay was observed before a non-gameplay final frame")
    else:
        evidence["reason"] = "No gameplay or confirmed failure followed the decision"
    return evidence


def _validate_output(lab: Path, output: Path) -> None:
    if os.path.lexists(output):
        raise ValueError("Output must be a new path")
    if output.resolve().is_relative_to((lab.resolve() / "avd")):
        raise ValueError("Keep sweep output outside the disposable AVD")


def sweep(
    lab: Path, plan_path: Path, config_path: Path, output: Path, execute: bool = False,
    *, trial: Trial = run, release: Callable[[], None] = _wait_for_lab_release,
) -> dict:
    """Run at most seven sequential trials. The two hooks isolate tests from hardware."""
    _validate_output(lab, output)
    plan = load_plan(plan_path)
    config = SubwayEnvConfig.from_file(config_path)
    summary = _preview(plan, plan_path, output)
    if not execute:
        return summary
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    summary["status"] = "running"
    _write_summary(output, summary)
    controls: list[dict] = []
    for index, record in enumerate(summary["trials"]):
        action = record["action"]
        is_control = index < 3
        trial_output = output / record["name"]
        trial_plan = _trial_plan(plan, action)
        record["status"] = "running"
        _write_summary(output, summary)
        result = None
        error = None
        try:
            result = trial(lab, trial_plan, config, trial_output, not is_control)
        except Exception as exc:
            error = exc
        try:
            release()
        except Exception as exc:
            error = RuntimeError(f"{_message(error)}; release failed: {_message(exc)}") if error else exc
        if error is not None:
            return _stop(output, summary, record, _message(error))
        try:
            frames, matches = _validated_matches(result, trial_plan, trial_output, action)
            evidence = _elapsed_evidence(frames, matches, trial_plan)
            record["evidence"] = evidence
            if is_control and evidence["status"] != "confirmed_failure":
                raise RuntimeError(f"Control lacked a confirmed failure: {evidence['status']}")
            if not is_control and evidence["status"] not in ("confirmed_failure", "censored"):
                raise RuntimeError(f"Uncertain post-decision evidence: {evidence['status']}")
        except Exception as exc:
            return _stop(output, summary, record, _message(exc))
        record["status"] = "completed"
        _write_summary(output, summary)
        if is_control:
            controls.append(evidence)
            if len(controls) == 3:
                times = [item["failure_elapsed"] for item in controls]
                spread = max(times) - min(times)
                summary["control_failure_spread_seconds"] = spread
                if spread > MAX_FAILURE_SPREAD_SECONDS:
                    return _stop(output, summary, record,
                                 f"Control failure timing disagreement: {spread:.3f} seconds")
                _write_summary(output, summary)
    summary["status"] = "completed"
    _write_summary(output, summary)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lab", "plan", "config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="Run the gated seven-trial hardware sweep")
    args = parser.parse_args(argv)
    try:
        result = sweep(args.lab, args.plan, args.config, args.output, args.execute)
    except Exception as exc:
        parser.exit(1, f"Stopped: {_message(exc)}\n")
    print(json.dumps(result, allow_nan=False))
    if result["status"] == "stopped":
        parser.exit(1)


if __name__ == "__main__":
    main()
