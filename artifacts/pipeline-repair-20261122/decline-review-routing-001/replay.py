"""Replay frozen reviews without touching the watcher state or the device."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "artifacts/pipeline-repair-20261122"
REVIEWS = [
    "c5ecf189fda5384666368820",
    "a8db64f298796f10ed35491b",
    "3cce1aae2c6db1d3f787623b",
]


def reference(path):
    return {"path": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def replay():
    watcher = module("decline_replay_watcher", BASE / "learning_watch.py")
    runner = module("decline_replay_runner", BASE / "reward_loop.py")
    manifest_path = ROOT / "artifacts/native-session-002/active-monitor.json"
    manifest_before = reference(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    now = datetime.now(timezone.utc)
    assert now > datetime.fromisoformat(manifest["monitor_stop_after_utc"])
    assert manifest["restart_request"]["consumed"] is True
    assert manifest["scheduled_monitor_enabled"] is False
    results = []
    for rid in REVIEWS:
        path = BASE / "learning-watch/reviews" / (rid + ".json")
        frozen_before = reference(path)
        frozen = json.loads(path.read_text())
        original = frozen["comparison"]
        comparison = watcher.compare_cohorts(
            frozen["episodes"], original["required_terminals_per_disjoint_cohort"],
            frozen["configuration_fingerprint"], frozen["operating_condition_id"],
        )
        # The frozen payload retains its active cohort only. Thus the count
        # across all operating conditions is narrower, but both compared
        # cohorts, all their aggregate measurements and their IDs must match.
        changed_keys = {"status", "reason", "tuning_recommendation",
                        "configuration_terminal_count"}
        for key in original.keys() - changed_keys:
            assert comparison[key] == original[key], (rid, key)
        decline = rid == REVIEWS[0]
        expected = ("descriptive_decline_in_disjoint_cohorts" if decline
                    else "descriptive_distance_gain_or_mixed_signal")
        assert comparison["status"] == expected
        diagnostics = watcher.diagnostic_checklist(frozen["episodes"], comparison)
        assert diagnostics["eligible_for_stagnation_review"] is decline
        historical_manifest = {
            "window_id": frozen["window_id"], "run_dir": "artifacts/hcr-10hz-029",
            "state": "collecting",
            "monitor_stop_after_utc": manifest["monitor_stop_after_utc"],
        }
        summary = {
            "window_id": frozen["window_id"],
            "active_run": historical_manifest["run_dir"],
            "cohort_comparison": comparison, "episodes": frozen["episodes"],
            "adversarial_diagnostics": diagnostics,
            "boundary_counts": {"terminal": frozen["terminal_count"]},
            "runs": frozen["source_snapshots"],
        }
        inputs_before = copy.deepcopy((historical_manifest, summary, manifest))
        state, snapshots = runner.evaluate(
            historical_manifest, summary, {},
            datetime.fromisoformat(frozen["reviewed_at_utc"]),
        )
        decision = ("red_team_stagnation" if decline
                    else "review_distance_gain_and_recurrent_failures")
        assert len(snapshots) == 1
        assert json.loads(snapshots[0][1])["decision"] == decision
        assert state["pending_review"]["decision"] == decision
        expected_action = ("measure_final_cohort_no_new_behavior_revision"
                           if state["remaining_seconds"] < 900 else decision)
        assert state["current_action"] == expected_action
        assert state.get("pending_candidate") is None
        closed, _ = runner.evaluate(manifest, summary, {}, now)
        assert closed["current_action"] == "finalize_window"
        assert closed.get("pending_candidate") is None
        assert (historical_manifest, summary, manifest) == inputs_before
        assert reference(path) == frozen_before
        by_id = {episode["id"]: episode for episode in frozen["episodes"]}
        results.append({
            "frozen_review": frozen_before,
            "reviewed_at_utc": frozen["reviewed_at_utc"],
            "original_status": original["status"],
            "original_decision": frozen["decision"],
            "replayed_comparison": comparison,
            "earlier_metres": [by_id[e]["maximum_trusted_metres"]
                               for e in comparison["earlier_episode_ids"]],
            "later_metres": [by_id[e]["maximum_trusted_metres"]
                             for e in comparison["later_episode_ids"]],
            "historical_replay_decision": decision,
            "historical_replay_action_with_empty_pending_queue": state["current_action"],
            "closed_window_action": closed["current_action"],
            "snapshot_contents_only_not_written": True,
            "pending_candidate": state.get("pending_candidate"),
            "aggregate_measurements_and_cohort_ids_match_frozen_review": True,
            "frozen_review_unchanged": True,
        })
    assert reference(manifest_path) == manifest_before
    return {
        "schema_version": 1, "generated_at_utc": now.isoformat(),
        "kind": "offline_frozen_review_routing_replay",
        "passed": True, "reviews": results,
        "sources": [reference(p) for p in [BASE / "learning_watch.py",
                                           BASE / "reward_loop.py", Path(__file__)]],
        "manifest_reference": manifest_before, "manifest_unchanged": True,
        "scope": "Read-only frozen active-cohort input; pure comparison and runner evaluation. Historical routing assumes no older pending review. Other-condition terminal counts are intentionally absent. No authoritative state or review snapshots are written.",
        "limitations": [
            "This validates review prioritization, not a reward improvement or latency repair.",
            "A descriptive decline triggers diagnosis, not automatic parameter changes.",
            "The fixed two-hour window remains expired with its restart request consumed.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = replay()
    # Exclusive creation prevents overwriting any retained evidence.
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"passed": result["passed"], "reviews": len(result["reviews"]),
                      "output": str(args.output)}))
