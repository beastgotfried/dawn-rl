"""Read-only offline Subway promotion gate; no device or training access.

The gate compares individual natural survival trials with separately collected,
paired held-out encounter outcomes. It never writes a checkpoint or changes training.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

from .evaluation import wilson


class PromotionGateError(ValueError):
    """Input does not satisfy the promotion-gate contract."""


def _object(value, keys, name, *, exact=True):
    if not isinstance(value, dict):
        raise PromotionGateError(f"{name} must be a JSON object")
    keys = set(keys)
    valid = set(value) == keys if exact else keys <= set(value)
    if not valid:
        raise PromotionGateError(f"invalid {name} schema")
    return value


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise PromotionGateError(f"{name} must be a nonempty string")
    return value


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise PromotionGateError(f"{name} must be an integer >= {minimum}")
    return value


def _number(value, name, minimum=0.0, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PromotionGateError(f"{name} must be a number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise PromotionGateError(f"{name} exceeds numeric range") from exc
    if not math.isfinite(value) or value < minimum:
        raise PromotionGateError(f"{name} must be finite and >= {minimum}")
    if maximum is not None and value > maximum:
        raise PromotionGateError(f"{name} must be <= {maximum}")
    return value


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise PromotionGateError("duplicate JSON key")
        result[key] = value
    return result


def _finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise PromotionGateError("nonfinite JSON number")
    return result


def _reject_constant(_value):
    raise PromotionGateError("nonfinite JSON number")


def read_json(path):
    """Read strict JSON without duplicate keys or nonfinite numbers."""
    path = Path(path)
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_float=_finite_float,
            parse_constant=_reject_constant,
        )
    except json.JSONDecodeError as exc:
        raise PromotionGateError(
            f"{path}: invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc


def validate_plan(plan):
    keys = {
        "schema_version", "baseline_checkpoint", "candidate_checkpoint", "confidence",
        "minimum_survival_episodes", "maximum_median_survival_loss_seconds", "mechanics",
    }
    _object(plan, keys, "plan")
    if type(plan["schema_version"]) is not int or plan["schema_version"] != 1:
        raise PromotionGateError("plan schema_version must be 1")
    baseline = _text(plan["baseline_checkpoint"], "baseline checkpoint")
    candidate = _text(plan["candidate_checkpoint"], "candidate checkpoint")
    if baseline == candidate:
        raise PromotionGateError("baseline and candidate checkpoints must be distinct")
    _number(plan["confidence"], "confidence", 0.9, 0.999)
    _integer(plan["minimum_survival_episodes"], "minimum_survival_episodes", 1)
    _number(plan["maximum_median_survival_loss_seconds"],
            "maximum_median_survival_loss_seconds")
    mechanics = plan["mechanics"]
    if not isinstance(mechanics, list) or not mechanics:
        raise PromotionGateError("mechanics must be a nonempty list")
    if len(mechanics) > 100:
        raise PromotionGateError("a plan supports at most 100 mechanics")

    names = set()
    case_ids = set()
    roles = []
    for mechanic in mechanics:
        if not isinstance(mechanic, dict):
            raise PromotionGateError("each mechanic must be a JSON object")
        role = mechanic.get("role")
        if role not in ("protected", "target"):
            raise PromotionGateError("mechanic role must be protected or target")
        common = {"name", "role", "case_ids", "minimum_cases"}
        thresholds = (
            {"minimum_success_rate", "maximum_regression"}
            if role == "protected" else {"minimum_improvement"}
        )
        _object(mechanic, common | thresholds, f"{role} mechanic")
        name = _text(mechanic["name"], "mechanic name")
        if name in names:
            raise PromotionGateError("mechanic names must be unique")
        names.add(name)
        roles.append(role)
        identifiers = mechanic["case_ids"]
        if not isinstance(identifiers, list) or not identifiers:
            raise PromotionGateError(f"{name} case_ids must be a nonempty list")
        for case_id in identifiers:
            _text(case_id, f"{name} case ID")
            if case_id in case_ids:
                raise PromotionGateError("case IDs must be globally unique")
            case_ids.add(case_id)
        minimum_cases = _integer(mechanic["minimum_cases"], f"{name} minimum_cases", 1)
        if minimum_cases > len(identifiers):
            raise PromotionGateError(f"{name} minimum_cases exceeds declared case IDs")
        if role == "protected":
            _number(mechanic["minimum_success_rate"],
                    f"{name} minimum_success_rate", 0.0, 1.0)
            _number(mechanic["maximum_regression"],
                    f"{name} maximum_regression", 0.0, 1.0)
        else:
            _number(mechanic["minimum_improvement"],
                    f"{name} minimum_improvement", 0.0, 1.0)
            if mechanic["minimum_improvement"] <= 0:
                raise PromotionGateError(f"{name} minimum_improvement must be positive")
    if "protected" not in roles:
        raise PromotionGateError("plan requires at least one protected mechanic")
    if "target" not in roles:
        raise PromotionGateError("plan requires at least one target mechanic")


def _summary(value, arm, expected_checkpoint):
    required = {
        "policy", "checkpoint", "deterministic", "refractory_steps", "control_hz",
        "episodes", "survivals",
    }
    _object(value, required, f"{arm} summary", exact=False)
    checkpoint = _text(value["checkpoint"], f"{arm} checkpoint")
    if checkpoint != expected_checkpoint:
        raise PromotionGateError(f"{arm} checkpoint does not match the plan")
    if value["policy"] != "ckpt":
        raise PromotionGateError(f"{arm} policy must be ckpt")
    if type(value["deterministic"]) is not bool:
        raise PromotionGateError(f"{arm} deterministic must be a boolean")
    refractory = _integer(value["refractory_steps"], f"{arm} refractory_steps")
    control_hz = _number(value["control_hz"], f"{arm} control_hz", 0.0)
    if control_hz <= 0:
        raise PromotionGateError(f"{arm} control_hz must be positive")
    episodes = _integer(value["episodes"], f"{arm} episodes")
    survivals = value["survivals"]
    if not isinstance(survivals, list) or episodes != len(survivals):
        raise PromotionGateError(f"{arm} episodes must equal individual survival times")
    survivals = [
        _number(item, f"{arm} survival time") for item in survivals
    ]
    return {
        "deterministic": value["deterministic"],
        "refractory_steps": refractory,
        "control_hz": control_hz,
        "survivals": survivals,
    }


def _check_summary_conditions(baseline, candidate):
    for key in ("refractory_steps", "control_hz"):
        if baseline[key] != candidate[key]:
            raise PromotionGateError(f"summaries must use the same {key}")
    if baseline["deterministic"] != candidate["deterministic"]:
        raise PromotionGateError("summaries must use the same mode")


def _evidence(value, plan):
    keys = {"schema_version", "baseline_checkpoint", "candidate_checkpoint", "cases"}
    _object(value, keys, "encounter evidence")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise PromotionGateError("evidence schema_version must be 1")
    for arm in ("baseline", "candidate"):
        checkpoint = _text(value[f"{arm}_checkpoint"], f"evidence {arm} checkpoint")
        if checkpoint != plan[f"{arm}_checkpoint"]:
            raise PromotionGateError(f"evidence {arm} checkpoint does not match the plan")
    if not isinstance(value["cases"], list):
        raise PromotionGateError("evidence cases must be a list")

    planned = {
        case_id: mechanic["name"]
        for mechanic in plan["mechanics"] for case_id in mechanic["case_ids"]
    }
    checkpoints = {plan["baseline_checkpoint"], plan["candidate_checkpoint"]}
    result = {}
    for case in value["cases"]:
        _object(case, {"mechanic", "case_id", "outcomes"}, "evidence case")
        mechanic = _text(case["mechanic"], "evidence mechanic")
        case_id = _text(case["case_id"], "evidence case ID")
        if planned.get(case_id) != mechanic:
            raise PromotionGateError(f"unplanned mechanic/case evidence: {mechanic}/{case_id}")
        if case_id in result:
            raise PromotionGateError(f"duplicate case evidence: {case_id}")
        outcomes = case["outcomes"]
        if not isinstance(outcomes, dict) or set(outcomes) != checkpoints:
            raise PromotionGateError("outcome checkpoints must exactly match the plan")
        observed = []
        for arm in ("baseline", "candidate"):
            outcome = outcomes[plan[f"{arm}_checkpoint"]]
            if outcome is not None and type(outcome) is not bool:
                raise PromotionGateError("case outcomes must be true, false, or null")
            observed.append(outcome)
        result[case_id] = tuple(observed)
    return result


def _median_interval(values, confidence):
    """Exact equal-tail order-statistic interval for an independent sample median."""
    ordered = sorted(values)
    count = len(ordered)
    alpha = 1 - confidence
    denominator = 2 ** count
    tail = 0
    best_rank = 0
    ways = 1
    for rank in range(1, count // 2 + 1):
        tail += ways
        if 2 * tail / denominator > alpha:
            break
        best_rank = rank
        ways = ways * (count - rank + 1) // rank
    if best_rank == 0:
        return [None, None]
    return [ordered[best_rank - 1], ordered[count - best_rank]]


def _difference(candidate, baseline):
    if candidate is None or baseline is None:
        return None
    return candidate - baseline


def _difference_interval(candidate, baseline):
    if any(bound is None for bound in (*candidate, *baseline)):
        return [None, None]
    return [candidate[0] - baseline[1], candidate[1] - baseline[0]]


def _skill_result(mechanic, evidence, confidence):
    name = mechanic["name"]
    rows = [evidence.get(case_id, (None, None)) for case_id in mechanic["case_ids"]]
    paired = [pair for pair in rows if None not in pair]
    absent = sum(case_id not in evidence for case_id in mechanic["case_ids"])
    unknown = sum(outcome is None for pair in rows for outcome in pair)
    baseline_successes = sum(outcomes[0] for outcomes in paired)
    candidate_successes = sum(outcomes[1] for outcomes in paired)
    count = len(paired)
    baseline_interval = wilson(baseline_successes, count, confidence) or [None, None]
    candidate_interval = wilson(candidate_successes, count, confidence) or [None, None]
    difference_interval = _difference_interval(candidate_interval, baseline_interval)
    baseline_rate = baseline_successes / count if count else None
    candidate_rate = candidate_successes / count if count else None
    complete = unknown == 0
    enough = count >= mechanic["minimum_cases"]
    checks = {
        "complete": complete,
        "minimum_cases": enough,
    }
    reasons = []
    failed_competency = False
    regression = False

    if not complete or not enough:
        # Missing trials can be systematically harder than completed trials.
        checks["demonstrated_regression"] = False
    elif mechanic["role"] == "protected":
        minimum = mechanic["minimum_success_rate"]
        margin = mechanic["maximum_regression"]
        competency = candidate_interval[0] is not None and candidate_interval[0] >= minimum
        non_regression = (
            difference_interval[0] is not None and difference_interval[0] >= -margin
        )
        failed_competency = candidate_interval[1] is not None and candidate_interval[1] < minimum
        regression = difference_interval[1] is not None and difference_interval[1] < -margin
        checks.update(
            candidate_competency=competency,
            non_regression=non_regression,
            demonstrated_regression=regression,
        )
        if failed_competency:
            reasons.append("candidate_competency_below_minimum")
        if not competency and not failed_competency:
            reasons.append("candidate_competency_not_established")
        if not non_regression and not regression:
            reasons.append("non_regression_not_established")
    else:
        minimum = mechanic["minimum_improvement"]
        improvement = difference_interval[0] is not None and difference_interval[0] >= minimum
        regression = difference_interval[1] is not None and difference_interval[1] < 0
        checks.update(improvement=improvement, demonstrated_regression=regression)
        if not improvement and not regression:
            reasons.append("improvement_not_established")

    if regression:
        reasons.append("demonstrated_regression")
    if not complete:
        reasons.append("untested_or_unknown_cases")
    if not enough:
        reasons.append("insufficient_paired_cases")
    status = "REJECT" if failed_competency or regression else "HOLD" if reasons else "PASS"
    return {
        "name": name,
        "role": mechanic["role"],
        "status": status,
        "reasons": reasons,
        "declared_cases": len(rows),
        "observed_cases": len(rows) - absent,
        "paired_cases": count,
        "absent_cases": absent,
        "unknown_or_absent_outcomes": unknown,
        "minimum_cases": mechanic["minimum_cases"],
        "paired_counts": {
            "both_success": sum(a and b for a, b in paired),
            "baseline_only_success": sum(a and not b for a, b in paired),
            "candidate_only_success": sum(not a and b for a, b in paired),
            "both_failure": sum(not a and not b for a, b in paired),
        },
        "baseline": {
            "successes": baseline_successes,
            "rate": baseline_rate,
            "wilson_interval": baseline_interval,
        },
        "candidate": {
            "successes": candidate_successes,
            "rate": candidate_rate,
            "wilson_interval": candidate_interval,
        },
        "difference": {
            "point": _difference(candidate_rate, baseline_rate),
            "interval": difference_interval,
        },
        "checks": checks,
    }


def _survival_arm(summary, confidence):
    values = summary["survivals"]
    return {
        "episodes": len(values),
        "median_seconds": statistics.median(values) if values else None,
        "median_interval": _median_interval(values, confidence),
    }


def _survival_result(plan, baseline, candidate, confidence):
    baseline_result = _survival_arm(baseline, confidence)
    candidate_result = _survival_arm(candidate, confidence)
    interval = _difference_interval(
        candidate_result["median_interval"], baseline_result["median_interval"]
    )
    allowed_loss = plan["maximum_median_survival_loss_seconds"]
    enough = all(
        arm["episodes"] >= plan["minimum_survival_episodes"]
        for arm in (baseline_result, candidate_result)
    )
    non_regression = enough and interval[0] is not None and interval[0] >= -allowed_loss
    regression = enough and interval[1] is not None and interval[1] < -allowed_loss
    reasons = []
    if regression:
        reasons.append("demonstrated_median_survival_regression")
    else:
        if not enough:
            reasons.append("insufficient_survival_episodes")
        if not non_regression:
            reasons.append("median_survival_non_regression_not_established")
    return {
        "status": "REJECT" if regression else "HOLD" if reasons else "PASS",
        "reasons": reasons,
        "minimum_episodes_per_checkpoint": plan["minimum_survival_episodes"],
        "allowed_median_loss_seconds": allowed_loss,
        "baseline": baseline_result,
        "candidate": candidate_result,
        "difference": {
            "point": _difference(
                candidate_result["median_seconds"], baseline_result["median_seconds"]
            ),
            "interval": interval,
        },
        "checks": {
            "sufficient_samples": enough,
            "non_regression": non_regression,
            "demonstrated_regression": regression,
        },
    }


def evaluate(plan, baseline_summary, candidate_summary, encounter_evidence):
    """Validate all inputs and return an advisory PROMOTE, HOLD, or REJECT report."""
    validate_plan(plan)
    baseline = _summary(baseline_summary, "baseline", plan["baseline_checkpoint"])
    candidate = _summary(candidate_summary, "candidate", plan["candidate_checkpoint"])
    _check_summary_conditions(baseline, candidate)
    evidence = _evidence(encounter_evidence, plan)

    interval_count = 2 * len(plan["mechanics"]) + 2
    interval_confidence = 1 - (1 - plan["confidence"]) / interval_count
    skills = [
        _skill_result(mechanic, evidence, interval_confidence)
        for mechanic in plan["mechanics"]
    ]
    survival = _survival_result(plan, baseline, candidate, interval_confidence)
    results = [survival, *skills]
    if any(result["status"] == "REJECT" for result in results):
        decision = "REJECT"
    elif any(result["status"] == "HOLD" for result in results):
        decision = "HOLD"
    else:
        decision = "PROMOTE"
    reasons = [f"survival:{reason}" for reason in survival["reasons"]]
    reasons += [
        f"skill:{skill['name']}:{reason}" for skill in skills for reason in skill["reasons"]
    ]
    if decision == "PROMOTE":
        reasons = ["all_required_checks_passed"]
    return {
        "schema_version": 1,
        "kind": "subway_promotion_gate_report",
        "decision": decision,
        "reasons": reasons,
        "advisory": True,
        "evidence_provenance_verified": False,
        "external_independence_verified": False,
        "baseline_checkpoint": plan["baseline_checkpoint"],
        "candidate_checkpoint": plan["candidate_checkpoint"],
        "family_confidence": plan["confidence"],
        "interval_confidence": interval_confidence,
        "simultaneous_interval_count": interval_count,
        "counts": {
            "required_mechanics": len(skills),
            "protected_mechanics": sum(skill["role"] == "protected" for skill in skills),
            "target_mechanics": sum(skill["role"] == "target" for skill in skills),
            "declared_cases": sum(skill["declared_cases"] for skill in skills),
            "paired_cases": sum(skill["paired_cases"] for skill in skills),
            "absent_cases": sum(skill["absent_cases"] for skill in skills),
            "unknown_or_absent_outcomes": sum(
                skill["unknown_or_absent_outcomes"] for skill in skills
            ),
            "baseline_survival_episodes": len(baseline["survivals"]),
            "candidate_survival_episodes": len(candidate["survivals"]),
        },
        "survival": survival,
        "skills": skills,
    }


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("baseline_summary", type=Path)
    parser.add_argument("candidate_summary", type=Path)
    parser.add_argument("encounter_evidence", type=Path)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        report = evaluate(
            read_json(args.plan),
            read_json(args.baseline_summary),
            read_json(args.candidate_summary),
            read_json(args.encounter_evidence),
        )
        output = json.dumps(report, indent=2, allow_nan=False)
    except (ValueError, OSError, RecursionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(output)
    return 0 if report["decision"] == "PROMOTE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
