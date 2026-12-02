"""Replay recorded HCR transitions under both topple eligibility modes.

Reads one completed episode from an events.jsonl file and feeds the exact
recorded pose, fuel, distance and source provenance to a fresh visual shaper.
The legacy mode and the opt-in posture mode therefore see identical evidence.
This is an offline counterfactual: it is not a frozen-policy evaluation and it
does not show that either cost improves driving.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from dawn_rl.visual_reward import VisualRewardConfig, VisualRewardShaper

COMPONENTS = ("reward_progress", "reward_refuel", "reward_stall",
              "reward_topple_risk", "reward_terminal")


class _NoRefuels:
    def reset(self):
        pass

    def update(self, *args, **kwargs):
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _episode_rows(path: Path, rollout_index: int) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("event") != "transition" or event.get("rollout_index") != rollout_index:
                continue
            if event.get("batch_episode_index", 0) != 0:
                continue
            rows.append(event)
    rows.sort(key=lambda row: row["index"])
    if not rows:
        raise SystemExit(f"no transitions for rollout_index={rollout_index}")
    return rows


def _config(config_path: Path, eligibility: int) -> VisualRewardConfig:
    configuration = json.loads(config_path.read_text())
    values = dict(configuration["visual_reward"])
    values["topple_detector_version"] = 3
    values["topple_eligibility_version"] = eligibility
    return VisualRewardConfig(**values)


def _replay(rows: list[dict], config: VisualRewardConfig) -> list[dict]:
    state = {"angle": None, "fuel": None}
    shaper = VisualRewardShaper(
        config,
        fuel_estimator=lambda *_a, **_k: {"accepted": state["fuel"] is not None,
                                          "fill_fraction": state["fuel"]},
        pose_estimator=lambda *_a, **_k: {"pose_accepted": state["angle"] is not None,
                                          "body_angle_deg": state["angle"]},
        refuel_tracker=_NoRefuels())
    replayed = []
    for row in rows:
        state["angle"] = row.get("body_angle_deg")
        state["fuel"] = row.get("fuel_fraction")
        deferred = row.get("reward_deferred") is True
        extra = shaper.observe(
            object(), state="gameplay",
            timestamp=row["outcome_observation_captured_at"],
            sequence_id=row["outcome_source_sequence_id"], episode_id=0,
            stream_epoch=row["outcome_stream_epoch"],
            generation=row["outcome_observation_generation"],
            invalidations=row["outcome_history_invalidations"],
            distance_m=row.get("distance_m"), progress_deferred=deferred,
            state_confident=True)
        info = shaper.last_info
        replayed.append({
            "index": row["index"],
            "recorded_index": row["index"],
            "deferred": deferred,
            "distance_m": row.get("distance_m"),
            "body_angle_deg": state["angle"],
            "captured_at": row["outcome_observation_captured_at"],
            "visual_reward_suppressed": info.get("visual_reward_suppressed"),
            "topple_frame_eligible": info.get("topple_frame_eligible"),
            "topple_pose_accepted": info.get("topple_pose_accepted"),
            "topple_posture_only": info.get("topple_posture_only"),
            "topple_risk_confirmed": info.get("topple_risk_confirmed"),
            "topple_penalty_incident_total": info.get("topple_penalty_incident_total"),
            "topple_penalty_episode_total": info.get("topple_penalty_episode_total"),
            "topple_risk_charged_seconds": info.get("topple_risk_charged_seconds"),
            "topple_risk_break_reason": info.get("topple_risk_break_reason"),
            "reward_topple_risk": info.get("reward_topple_risk"),
            "reward_progress": info.get("reward_progress"),
            "reward_refuel": info.get("reward_refuel"),
            "reward_stall": info.get("reward_stall"),
            "shaped_extra": extra,
        })
    return replayed


def _summary(rows: list[dict], replayed: list[dict], config: VisualRewardConfig) -> dict:
    charges = [row for row in replayed if row["reward_topple_risk"]]
    posture = [row for row in replayed if row["topple_posture_only"]]
    deferred = [row for row in replayed if row["deferred"]]
    first_hill = next((i for i, row in enumerate(rows) if row.get("distance_m") == 518.0), None)
    total = -sum(row["reward_topple_risk"] for row in replayed)
    violations = []
    for row in posture:
        if not row["deferred"] or row["distance_m"] is not None:
            violations.append({"index": row["index"], "reason": "posture without deferred distance"})
        if row["reward_progress"] or row["reward_refuel"] or row["reward_stall"]:
            violations.append({"index": row["index"], "reason": "posture changed another component"})
        if row["topple_pose_accepted"] is not True:
            violations.append({"index": row["index"], "reason": "posture without accepted pose"})
    for row in charges:
        if row["topple_risk_charged_seconds"] > config.max_sample_gap_seconds + 1e-9:
            violations.append({"index": row["index"], "reason": "charged interval exceeds sample gap"})
    incident_totals = [row["topple_penalty_incident_total"] for row in replayed]
    episode_totals = [row["topple_penalty_episode_total"] for row in replayed]
    return {
        "topple_eligibility_version": config.topple_eligibility_version,
        "topple_detector_version": config.topple_detector_version,
        "rows": len(replayed),
        "deferred_rows": len(deferred),
        "posture_only_rows": len(posture),
        "charged_rows": len(charges),
        "topple_cost_total": total,
        "first_charge_index": charges[0]["index"] if charges else None,
        "last_charge_index": charges[-1]["index"] if charges else None,
        "maximum_incident_paid": max(incident_totals, default=0.0),
        "maximum_episode_paid": max(episode_totals, default=0.0),
        "maximum_charge_seconds": max((row["topple_risk_charged_seconds"] for row in replayed),
                                      default=0.0),
        "charges_on_deferred_rows": [row["index"] for row in charges if row["deferred"]],
        "invariant_violations": violations,
        "distance_first_518_index": first_hill,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--rollout-index", type=int, required=True)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    events, config_path = Path(args.events), Path(args.config)
    rows = _episode_rows(events, args.rollout_index)
    legacy_cfg = _config(config_path, 1)
    posture_cfg = _config(config_path, 2)
    legacy = _replay(rows, legacy_cfg)
    posture = _replay(rows, posture_cfg)
    report = {
        "schema_version": 1,
        "kind": "offline_topple_eligibility_replay",
        "scope": ("Offline counterfactual over one recorded episode. Same recorded evidence "
                  "for both modes; no device action, source change, or training was performed."),
        "events_path": str(events),
        "events_sha256": _sha256(events),
        "config_path": str(config_path),
        "config_sha256": _sha256(config_path),
        "rollout_index": args.rollout_index,
        "recorded_detector_version": json.loads(config_path.read_text())["visual_reward"].get(
            "topple_detector_version"),
        "legacy": _summary(rows, legacy, legacy_cfg),
        "posture": _summary(rows, posture, posture_cfg),
        "duration_seconds": rows[-1]["outcome_observation_captured_at"] - rows[0]["outcome_observation_captured_at"],
        "terminal": bool(rows[-1].get("terminated")),
        "truncated": bool(rows[-1].get("truncated")),
        "delta_topple_cost": (-sum(row["reward_topple_risk"] for row in posture)
                              + sum(row["reward_topple_risk"] for row in legacy)),
        "limitations": [
            "Counterfactual replay, not a matched frozen-policy comparison.",
            "A cost change is a learning signal, not proof of a driving improvement.",
            "Recorded pose comes from the production estimator; replay does not re-run pixels.",
        ],
    }
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
