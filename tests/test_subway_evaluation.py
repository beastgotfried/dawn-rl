"""Synthetic promotion-gate contracts; these tests are not emulator evidence."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from dawn_rl.subway_evaluation import PromotionGateError, evaluate, main, read_json


ROOT = Path(__file__).resolve().parents[1]
BASELINE = "baseline-checkpoint"
CANDIDATE = "candidate-checkpoint"


def plan_data():
    return {
        "schema_version": 1,
        "baseline_checkpoint": BASELINE,
        "candidate_checkpoint": CANDIDATE,
        "confidence": 0.95,
        "minimum_survival_episodes": 8,
        "maximum_median_survival_loss_seconds": 3.0,
        "mechanics": [
            {
                "name": "platform_landing",
                "role": "protected",
                "case_ids": [f"platform-{index:02d}" for index in range(40)],
                "minimum_cases": 20,
                "minimum_success_rate": 0.5,
                "maximum_regression": 0.2,
            },
            {
                "name": "ramp_entry_fast",
                "role": "target",
                "case_ids": [f"ramp-{index:02d}" for index in range(40)],
                "minimum_cases": 20,
                "minimum_improvement": 0.1,
            },
        ],
    }


def summary_data(checkpoint, survival):
    return {
        "policy": "ckpt",
        "checkpoint": checkpoint,
        "deterministic": True,
        "refractory_steps": 2,
        "control_hz": 10.0,
        "episodes": len(survival),
        "survivals": survival,
        "median_survival_seconds": 99999.0,
        "max_survival_seconds": 99999.0,
        "scores": [999999],
        "coins": [999999],
    }


def evidence_data():
    cases = []
    for index in range(40):
        cases.append({
            "mechanic": "platform_landing",
            "case_id": f"platform-{index:02d}",
            "outcomes": {BASELINE: True, CANDIDATE: True},
        })
        cases.append({
            "mechanic": "ramp_entry_fast",
            "case_id": f"ramp-{index:02d}",
            "outcomes": {BASELINE: index < 20, CANDIDATE: True},
        })
    return {
        "schema_version": 1,
        "baseline_checkpoint": BASELINE,
        "candidate_checkpoint": CANDIDATE,
        "cases": cases,
    }


def valid_inputs():
    return (
        plan_data(),
        summary_data(BASELINE, [10.0] * 20),
        summary_data(CANDIDATE, [11.0] * 20),
        evidence_data(),
    )


def write_inputs(tmp_path, values):
    paths = []
    for name, value in zip(("plan", "baseline", "candidate", "evidence"), values):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        paths.append(path)
    return paths


def cli_args(paths):
    return [str(path) for path in paths]


def test_valid_improvement_promotes_through_real_cli(tmp_path):
    paths = write_inputs(tmp_path, valid_inputs())
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-m", "dawn_rl.subway_evaluation", *cli_args(paths)],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["decision"] == "PROMOTE"
    assert report["counts"] == {
        "required_mechanics": 2,
        "protected_mechanics": 1,
        "target_mechanics": 1,
        "declared_cases": 80,
        "paired_cases": 80,
        "absent_cases": 0,
        "unknown_or_absent_outcomes": 0,
        "baseline_survival_episodes": 20,
        "candidate_survival_episodes": 20,
    }
    assert report["survival"]["baseline"]["median_seconds"] == 10.0
    assert report["survival"]["candidate"]["median_seconds"] == 11.0
    assert all(skill["status"] == "PASS" for skill in report["skills"])
    assert result.stderr == ""


def test_lucky_natural_survival_cannot_offset_mastered_skill_regression():
    plan, baseline, candidate, evidence = valid_inputs()
    candidate["survivals"] = [100.0] * 20
    candidate["episodes"] = 20
    for case in evidence["cases"]:
        if case["mechanic"] == "platform_landing":
            case["outcomes"][CANDIDATE] = False
    report = evaluate(plan, baseline, candidate, evidence)
    assert report["survival"]["status"] == "PASS"
    assert report["skills"][0]["status"] == "REJECT"
    assert "candidate_competency_below_minimum" in report["skills"][0]["reasons"]
    assert "demonstrated_regression" in report["skills"][0]["reasons"]
    assert report["decision"] == "REJECT"


def test_absent_platform_encounter_cannot_be_dropped_for_approval():
    plan, baseline, candidate, evidence = valid_inputs()
    evidence["cases"] = [
        case for case in evidence["cases"] if case["case_id"] != "platform-00"
    ]
    report = evaluate(plan, baseline, candidate, evidence)
    platform = report["skills"][0]
    assert platform["absent_cases"] == 1
    assert platform["paired_cases"] == 39
    assert platform["unknown_or_absent_outcomes"] == 2
    assert platform["status"] == "HOLD"
    assert "untested_or_unknown_cases" in platform["reasons"]
    assert report["decision"] == "HOLD"


def test_unknown_outcome_is_not_a_success_and_mismatched_models_fail_closed():
    plan, baseline, candidate, evidence = valid_inputs()
    evidence["cases"][0]["outcomes"][CANDIDATE] = None
    report = evaluate(plan, baseline, candidate, evidence)
    platform = report["skills"][0]
    assert platform["candidate"]["successes"] == 39
    assert platform["paired_cases"] == 39
    assert report["decision"] == "HOLD"

    mismatched = evidence_data()
    mismatched["candidate_checkpoint"] = "another-checkpoint"
    with pytest.raises(PromotionGateError, match="candidate checkpoint"):
        evaluate(plan, baseline, candidate, mismatched)
    mismatched = evidence_data()
    mismatched["cases"][0]["outcomes"] = {
        BASELINE: True,
        "another-checkpoint": True,
    }
    with pytest.raises(PromotionGateError, match="outcome checkpoints"):
        evaluate(plan, baseline, candidate, mismatched)


def test_duplicate_or_unplanned_case_evidence_fails_closed():
    plan, baseline, candidate, evidence = valid_inputs()
    duplicated = copy.deepcopy(evidence)
    duplicated["cases"].append(copy.deepcopy(duplicated["cases"][0]))
    with pytest.raises(PromotionGateError, match="duplicate case"):
        evaluate(plan, baseline, candidate, duplicated)

    unplanned = evidence_data()
    unplanned["cases"][0]["case_id"] = "post-hoc-case"
    with pytest.raises(PromotionGateError, match="unplanned mechanic/case"):
        evaluate(plan, baseline, candidate, unplanned)

    duplicate_plan = plan_data()
    duplicate_plan["mechanics"][1]["case_ids"][0] = "platform-00"
    with pytest.raises(PromotionGateError, match="globally unique"):
        evaluate(duplicate_plan, baseline, candidate, evidence)


def test_no_platform_appearances_are_untested_not_a_perfect_score():
    plan, baseline, candidate, evidence = valid_inputs()
    evidence["cases"] = [row for row in evidence["cases"] if row["mechanic"] != "platform_landing"]
    report = evaluate(plan, baseline, candidate, evidence)
    platform = report["skills"][0]
    assert platform["candidate"]["rate"] is None
    assert platform["paired_cases"] == 0
    assert platform["status"] == report["decision"] == "HOLD"


def test_incomplete_pairs_do_not_establish_a_regression_from_the_visible_subset():
    plan, baseline, candidate, evidence = valid_inputs()
    for case in evidence["cases"]:
        if case["mechanic"] == "platform_landing":
            case["outcomes"][CANDIDATE] = False if case["case_id"] < "platform-15" else None
    report = evaluate(plan, baseline, candidate, evidence)
    assert report["decision"] == "HOLD"
    assert not report["skills"][0]["checks"]["demonstrated_regression"]


def test_insufficient_survival_evidence_cannot_establish_a_regression():
    plan, baseline, candidate, evidence = valid_inputs()
    plan["minimum_survival_episodes"] = 100
    candidate["survivals"] = [1.0] * 20
    report = evaluate(plan, baseline, candidate, evidence)
    assert report["decision"] == "HOLD"
    assert not report["survival"]["checks"]["demonstrated_regression"]


def test_matching_bot_summaries_cannot_pass_as_checkpoint_trials():
    plan, baseline, candidate, evidence = valid_inputs()
    baseline["policy"] = candidate["policy"] = "bot"
    with pytest.raises(PromotionGateError, match="ckpt"):
        evaluate(plan, baseline, candidate, evidence)


def test_small_perfect_sample_does_not_have_zero_width_non_regression_evidence():
    plan, baseline, candidate, evidence = valid_inputs()
    mechanic = plan["mechanics"][0]
    kept = set(mechanic["case_ids"][:4])
    mechanic["case_ids"] = sorted(kept)
    mechanic["minimum_cases"] = 4
    evidence["cases"] = [
        case for case in evidence["cases"]
        if case["mechanic"] != "platform_landing" or case["case_id"] in kept
    ]
    report = evaluate(plan, baseline, candidate, evidence)
    platform = report["skills"][0]
    assert platform["baseline"]["rate"] == platform["candidate"]["rate"] == 1.0
    assert platform["candidate"]["wilson_interval"][0] < 0.5
    assert platform["difference"]["interval"][0] < 0.0
    assert platform["status"] == "HOLD"
    assert report["decision"] == "HOLD"


def test_weak_target_unchanged_is_inconclusive_not_improvement():
    plan, baseline, candidate, evidence = valid_inputs()
    for case in evidence["cases"]:
        if case["mechanic"] == "ramp_entry_fast":
            case["outcomes"][CANDIDATE] = case["outcomes"][BASELINE]
    report = evaluate(plan, baseline, candidate, evidence)
    target = report["skills"][1]
    assert target["difference"]["point"] == 0.0
    assert not target["checks"]["improvement"]
    assert target["status"] == "HOLD"
    assert report["decision"] == "HOLD"


def test_demonstrated_median_survival_regression_rejects():
    plan, baseline, candidate, evidence = valid_inputs()
    candidate["survivals"] = [5.0] * 20
    report = evaluate(plan, baseline, candidate, evidence)
    survival = report["survival"]
    assert survival["difference"]["point"] == -5.0
    assert survival["difference"]["interval"][1] < -3.0
    assert survival["checks"]["demonstrated_regression"]
    assert survival["status"] == "REJECT"
    assert report["decision"] == "REJECT"


def test_insufficient_natural_trials_hold_even_with_perfect_encounters():
    plan, baseline, candidate, evidence = valid_inputs()
    baseline = summary_data(BASELINE, [10.0] * 4)
    candidate = summary_data(CANDIDATE, [11.0] * 4)
    report = evaluate(plan, baseline, candidate, evidence)
    assert report["survival"]["baseline"]["median_interval"] == [None, None]
    assert report["survival"]["status"] == "HOLD"
    assert "insufficient_survival_episodes" in report["survival"]["reasons"]
    assert report["decision"] == "HOLD"


@pytest.mark.parametrize("decision,mutation", [
    ("HOLD", "weak_target"),
    ("REJECT", "survival_regression"),
])
def test_hold_and_reject_return_nonzero(tmp_path, capsys, decision, mutation):
    values = list(valid_inputs())
    if mutation == "weak_target":
        for case in values[3]["cases"]:
            if case["mechanic"] == "ramp_entry_fast":
                case["outcomes"][CANDIDATE] = case["outcomes"][BASELINE]
    else:
        values[2]["survivals"] = [5.0] * 20
    paths = write_inputs(tmp_path, values)
    assert main(cli_args(paths)) == 1
    assert json.loads(capsys.readouterr().out)["decision"] == decision


def test_bad_input_returns_two_with_a_concise_error(tmp_path, capsys):
    values = list(valid_inputs())
    values[1]["episodes"] = 19
    paths = write_inputs(tmp_path, values)
    assert main(cli_args(paths)) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: baseline episodes")
    assert len(captured.err.splitlines()) == 1


@pytest.mark.parametrize("field,value", [
    ("control_hz", float("nan")),
    ("control_hz", -1.0),
    ("refractory_steps", True),
    ("deterministic", "yes"),
])
def test_summary_numbers_and_types_fail_closed(field, value):
    plan, baseline, candidate, evidence = valid_inputs()
    baseline[field] = value
    with pytest.raises(PromotionGateError):
        evaluate(plan, baseline, candidate, evidence)


def test_summary_identity_conditions_and_declared_episodes_must_match():
    plan, baseline, candidate, evidence = valid_inputs()
    candidate["control_hz"] = 5.0
    with pytest.raises(PromotionGateError, match="control_hz"):
        evaluate(plan, baseline, candidate, evidence)
    candidate = summary_data(CANDIDATE, [11.0] * 20)
    candidate["deterministic"] = False
    with pytest.raises(PromotionGateError, match="mode"):
        evaluate(plan, baseline, candidate, evidence)
    candidate = summary_data(BASELINE, [11.0] * 20)
    with pytest.raises(PromotionGateError, match="candidate checkpoint"):
        evaluate(plan, baseline, candidate, evidence)


def test_plan_requires_nonempty_protected_and_improvement_objectives():
    _, baseline, candidate, evidence = valid_inputs()
    plan = plan_data()
    plan["mechanics"] = []
    with pytest.raises(PromotionGateError, match="nonempty"):
        evaluate(plan, baseline, candidate, evidence)
    plan = plan_data()
    plan["mechanics"] = plan["mechanics"][:1]
    with pytest.raises(PromotionGateError, match="target mechanic"):
        evaluate(plan, baseline, candidate, evidence)
    plan = plan_data()
    plan["mechanics"] = plan["mechanics"][1:]
    with pytest.raises(PromotionGateError, match="protected mechanic"):
        evaluate(plan, baseline, candidate, evidence)
    plan = plan_data()
    plan["mechanics"][1]["minimum_improvement"] = 0.0
    with pytest.raises(PromotionGateError, match="minimum_improvement"):
        evaluate(plan, baseline, candidate, evidence)


def test_json_reader_rejects_duplicate_keys_and_nonfinite_numbers(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(PromotionGateError, match="duplicate JSON key"):
        read_json(path)
    for source in ('{"a": NaN}', '{"a": 1e999}'):
        path.write_text(source, encoding="utf-8")
        with pytest.raises(PromotionGateError, match="nonfinite"):
            read_json(path)


def test_cli_rejects_out_of_range_integer_without_traceback(tmp_path, capsys):
    values = valid_inputs()
    values[1]["survivals"][0] = 10 ** 400
    assert main(cli_args(write_inputs(tmp_path, values))) == 2
    assert "error:" in capsys.readouterr().err


def test_module_import_has_no_torch_cv2_or_grpc_dependency():
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import dawn_rl.subway_evaluation; "
            "assert not {'torch', 'cv2', 'grpc'}.intersection(sys.modules)",
        ],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
