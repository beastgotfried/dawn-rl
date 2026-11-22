"""Offline review routing; no trainer, device, or authoritative state writes."""
import copy
from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path

import pytest


BASE = Path(__file__).resolve().parents[1] / "artifacts/pipeline-repair-20261122"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


watcher = load_module("review_watch_checks", BASE / "learning_watch.py")
loop = load_module("review_loop_checks", BASE / "reward_loop.py")
NOW = datetime(2026, 11, 22, 15, 28, tzinfo=timezone.utc)
CONFIG = "review-fixture-config"
CONDITION = "review-fixture-condition"

# Exact distances from run029's recorded disjoint21 review (rollouts1–20).
EARLIER = [472, 347, 390, 392, 226, 260, 341, 381, 508, 275]
LATER = [155, 225, 767, 162, 254, 151, 165, 522, 452, 169]


def episodes(earlier=EARLIER, later=LATER):
    rows = []
    for i, distance in enumerate([*earlier, *later]):
        known = distance is not None
        rows.append({
            "id": f"review-fixture:{i}", "run": "review-fixture",
            "configuration_fingerprint": CONFIG,
            "operating_condition_id": CONDITION,
            "cohort_fingerprint": watcher.cohort_fingerprint(CONFIG, CONDITION),
            "terminal": True, "boundary": "terminal", "rows": 10,
            "maximum_trusted_metres": distance, "last_trusted_metres": distance,
            "beyond_410m": known and distance > 410,
            "beyond_500m": known and distance > 500,
            "source_duration_seconds": 1.0,
            "near_vertical_same_distance_seconds": 0.0,
            "any_confirmed_topple_risk": True,
            "direct_optimizer_unique_rows": 10,
            "measured_net_progress_m_per_s": distance,
            "sampling_policy_entropy_nats": 0.7,
            "early_stop_kl": None, "final_full_batch_approx_kl": 0.01,
            "trusted_distance_samples": 10 if known else 0,
            "recorded_return": (distance or 0) * 0.1,
            "reward_components": {key: 0.0 for key in watcher.COMPONENTS},
            "terminal_after_first_risk_confirmation_seconds": 5.0,
        })
    return rows


def compare(rows):
    return watcher.compare_cohorts(rows, 10, CONFIG, CONDITION)


def evaluate(rows, *, remaining_seconds=3600, state="collecting", previous=None):
    comparison = compare(rows)
    manifest = {
        "window_id": "offline-review-fixture", "run_dir": "review-fixture",
        "state": state,
        "monitor_stop_after_utc": (NOW + timedelta(seconds=remaining_seconds)).isoformat(),
    }
    summary = {
        "window_id": manifest["window_id"], "active_run": manifest["run_dir"],
        "cohort_comparison": comparison, "episodes": rows,
        "adversarial_diagnostics": watcher.diagnostic_checklist(rows, comparison),
        "boundary_counts": {"terminal": len(rows)}, "runs": [],
    }
    previous = previous if previous is not None else {}
    before = copy.deepcopy((manifest, summary, previous))
    result, snapshots = loop.evaluate(manifest, summary, previous, NOW)
    assert (manifest, summary, previous) == before
    return result, snapshots


def test_joint_decline_is_not_masked_by_more_threshold_crossings():
    rows = episodes()
    comparison = compare(rows)
    assert comparison["median_distance_change_metres"] == -167
    assert comparison["mean_distance_change_metres"] == -57
    assert comparison["earlier"]["beyond_500_count"] == 1
    assert comparison["later"]["beyond_500_count"] == 2
    assert comparison["status"] == "descriptive_decline_in_disjoint_cohorts"
    assert "crossing gains remain mixed evidence" in comparison["reason"]
    assert watcher.diagnostic_checklist(rows, comparison)["eligible_for_stagnation_review"]
    assert comparison["recommendation_is_automatic_action"] is False
    assert comparison["tuning_recommendation"]["kind"] == "evidence_review_only"


def test_recorded_decline_routes_to_review_without_creating_a_reward_candidate():
    result, snapshots = evaluate(episodes())
    assert result["current_action"] == "red_team_stagnation"
    assert result["pending_review"]["decision"] == "red_team_stagnation"
    assert result.get("pending_candidate") is None
    assert len(snapshots) == 1
    review = json.loads(snapshots[0][1])
    assert review["comparison"]["later"]["beyond_500_count"] == 2
    assert result["policy"]["script_controls_device_or_trainer"] is False


@pytest.mark.parametrize("earlier,later", [
    ([400]*10, [200]*9+[450]),  # Only the 410 m crossing rate improves.
    ([450]*10, [200]*9+[550]),  # Only the 500 m crossing rate improves.
])
def test_either_tail_gain_cannot_mask_joint_decline(earlier, later):
    assert compare(episodes(earlier, later))["status"] == "descriptive_decline_in_disjoint_cohorts"


def test_decline_without_mechanism_evidence_does_not_invent_a_recommendation():
    rows = episodes()
    for row in rows:
        row["any_confirmed_topple_risk"] = False
    comparison = compare(rows)
    assert comparison["status"] == "descriptive_decline_in_disjoint_cohorts"
    assert comparison["tuning_recommendation"] is None
    assert evaluate(rows)[0]["current_action"] == "red_team_stagnation"


def test_repeated_decline_retains_one_review_without_duplicate_snapshots():
    first, _ = evaluate(episodes())
    repeated, snapshots = evaluate(episodes(), previous=first)
    assert snapshots == []
    assert len(repeated["reviews"]) == 1
    assert repeated["pending_review"] == first["pending_review"]
    assert repeated["current_action"] == "red_team_stagnation"


def test_decline_is_queued_until_older_review_has_an_evidence_bound_disposition():
    older, _ = evaluate(episodes()[:10])
    queued, snapshots = evaluate(episodes(), previous=older)
    assert len(snapshots) == 1
    assert queued["pending_review"] == older["pending_review"]
    assert queued["reviews"][-1]["decision"] == "red_team_stagnation"
    assert queued["current_action"] == "review_distance_gain_and_recurrent_failures"
    queued["pending_review"]["disposition"] = {
        "kind": "no_change_after_diagnosis", "recorded_at_utc": NOW.isoformat(),
        "evidence": [loop.reference(__file__)],
    }
    acknowledged, snapshots = evaluate(episodes(), previous=queued)
    assert snapshots == []
    assert acknowledged["pending_review"] is None
    resumed, snapshots = evaluate(episodes(), previous=acknowledged)
    assert snapshots == []
    assert len(resumed["reviews"]) == 2
    assert resumed["pending_review"]["review_id"] == queued["reviews"][-1]["review_id"]
    assert resumed["current_action"] == "red_team_stagnation"


@pytest.mark.parametrize("earlier,later,status", [
    ([300]*10, [400]*10, "descriptive_distance_gain_or_mixed_signal"),
    ([300]*10, [200]*10, "descriptive_decline_in_disjoint_cohorts"),
    ([300]*10, [300]*10, "descriptive_stagnation_in_disjoint_cohorts"),
    ([400]*10, [200]*6+[1000]*4, "descriptive_distance_gain_or_mixed_signal"),
    ([0]*6+[1500]*4, [400]*10, "descriptive_distance_gain_or_mixed_signal"),
    ([300]*10, [100]+[300]*8+[500], "descriptive_distance_gain_or_mixed_signal"),
])
def test_other_gain_stagnation_and_mixed_cases_keep_their_classification(earlier, later, status):
    assert compare(episodes(earlier, later))["status"] == status


@pytest.mark.parametrize("exclusion", ["short", "truncated", "condition", "configuration", "missing_distance"])
def test_decline_requires_twenty_comparable_measured_terminal_episodes(exclusion):
    rows = episodes()
    if exclusion == "short":
        rows.pop()
    elif exclusion == "truncated":
        rows[-1].update(terminal=False, boundary="clock_renewal_truncation")
    elif exclusion == "condition":
        rows[-1]["operating_condition_id"] = "different-vehicle-condition"
    elif exclusion == "configuration":
        rows[-1]["configuration_fingerprint"] = "different-reward-config"
    else:
        rows[-1]["maximum_trusted_metres"] = None
    comparison = compare(rows)
    assert comparison["status"].startswith("insufficient_")
    assert not watcher.diagnostic_checklist(rows, comparison)["eligible_for_stagnation_review"]


@pytest.mark.parametrize("remaining,state,action", [
    (-1, "collecting", "finalize_window"),
    (899, "collecting", "measure_final_cohort_no_new_behavior_revision"),
    (3600, "parked_user_stop", "respect_user_stop_no_relaunch"),
    (3600, "failed_recovery_blocked", "diagnose_mechanical_failure"),
])
def test_decline_review_does_not_override_window_stop_or_failure_boundaries(remaining, state, action):
    result, _ = evaluate(episodes(), remaining_seconds=remaining, state=state)
    assert result["current_action"] == action
    assert result.get("pending_candidate") is None
