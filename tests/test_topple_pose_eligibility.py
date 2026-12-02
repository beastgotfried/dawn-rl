"""Opt-in posture-only topple evidence during trusted-distance OCR loss."""
from dataclasses import asdict
import importlib.util
from pathlib import Path

import pytest

from dawn_rl.live_training import CollectionError, _audit_visual_reward
from dawn_rl.visual_reward import VisualRewardConfig, VisualRewardShaper


_PATH = Path(__file__).resolve().parents[1] / "scripts/hcr_monitor/record_monitor_verification.py"
_SPEC = importlib.util.spec_from_file_location("pose_only_monitor", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


class _NoRefuels:
    def reset(self):
        pass

    def update(self, *args, **kwargs):
        return None


def _rows(angles, deferred=(), contexts=None, stamps=None):
    cfg = VisualRewardConfig(topple_detector_version=3,
                             topple_eligibility_version=2,
                             topple_cost_per_second=.25)
    state = {"angle": None}
    shaper = VisualRewardShaper(cfg,
        fuel_estimator=lambda *_a, **_k: {"accepted": True, "fill_fraction": .5},
        pose_estimator=lambda *_a, **_k: {
            "pose_accepted": state["angle"] is not None,
            "body_angle_deg": state["angle"]},
        refuel_tracker=_NoRefuels())
    rows = []
    for i, angle in enumerate(angles):
        state["angle"] = angle
        stamp = stamps[i] if stamps else 1 + i * .1
        context = contexts[i] if contexts else 1
        missing = i in deferred
        reward = shaper.observe(object(), state="gameplay", timestamp=stamp,
                                sequence_id=i + 10, episode_id=0,
                                stream_epoch=context, generation=1, invalidations=0,
                                distance_m=None if missing else 0.,
                                progress_deferred=missing, state_confident=True)
        info = dict(shaper.last_info, game_state="gameplay", terminated=False,
                    distance_m=None if missing else 0.,
                    reward_deferred=missing,
                    source_sequence_id=i + 10, stream_epoch=context,
                    observation_generation=1, history_invalidations=0,
                    observation_captured_at=stamp,
                    outcome_source_sequence_id=i + 10,
                    outcome_stream_epoch=context,
                    outcome_observation_generation=1,
                    outcome_history_invalidations=0,
                    outcome_observation_captured_at=stamp,
                    reward_progress=0., reward_terminal=0.,
                    reward_deferred_seconds=.1 if missing else 0.,
                    reward=reward)
        audit = {}
        _audit_visual_reward(audit, info, reward, expected_config=cfg)
        explicit = {"distance_m": None if missing else 0., "reward": reward,
                    "reward_progress": 0., "reward_terminal": 0., "reward_refuel": 0.,
                    "reward_stall": 0., "reward_deferred": missing,
                    "reward_deferred_seconds": .1 if missing else 0.,
                    "outcome_observation_captured_at": stamp,
                    "outcome_source_sequence_id": i + 10,
                    "outcome_stream_epoch": context,
                    "outcome_observation_generation": 1,
                    "outcome_history_invalidations": 0}
        if "reward_topple_risk" in audit:
            explicit["reward_topple_risk"] = audit["reward_topple_risk"]
        row = {"event": "transition", "rollout_index": 0,
               "batch_episode_index": 0, "index": i}
        row.update(info)
        row.update(explicit)
        row.update(audit)
        if i == 0:
            row["reward_baseline"] = {
                "distance_m": 0., "confidence": 1., "state_confidence": 1.,
                "captured_at": stamp - .1, "source_sequence_id": 9,
                "stream_epoch": context}
        rows.append(row)
    config = {"reward": {"distance_scale": .1, "terminal_penalty": -5.},
              "visual_reward": asdict(cfg)}
    return rows, config


def _verify(rows, config):
    result = _MODULE.audit_rewards(rows, config)
    assert result["passed"], result
    return result


def test_distance_only_ocr_loss_can_charge_bounded_posture_risk():
    rows, config = _rows([70, 80, 90, 95, 110, 120], deferred=(3, 4, 5))
    result = _verify(rows, config)
    assert rows[3]["topple_posture_only"] is True
    assert rows[3]["distance_m"] is None
    assert rows[3]["reward_progress"] == rows[3]["reward_refuel"] == rows[3]["reward_stall"] == 0
    assert rows[3]["reward_topple_risk"] < 0
    assert result["component_audit"]["topple_penalty_total"] <= .5


def test_default_eligibility_keeps_deferred_rows_zero():
    cfg = VisualRewardConfig(topple_detector_version=3, topple_cost_per_second=.25)
    assert cfg.topple_eligibility_version == 1
    shaper = VisualRewardShaper(cfg,
        fuel_estimator=lambda *_a, **_k: {"accepted": True, "fill_fraction": .5},
        pose_estimator=lambda *_a, **_k: {"pose_accepted": True, "body_angle_deg": 120},
        refuel_tracker=_NoRefuels())
    reward = shaper.observe(object(), state="gameplay", timestamp=1., sequence_id=1,
                            episode_id=0, stream_epoch=1, generation=1, invalidations=0,
                            distance_m=None, progress_deferred=True)
    assert reward == 0.
    assert shaper.last_info["topple_posture_only"] is False


@pytest.mark.parametrize("version,detector", [(2, 2), (2, 1), (3, 3), (True, 3), (2.0, 3)])
def test_eligibility_version_is_strict_and_detector_three_only(version, detector):
    with pytest.raises(ValueError):
        VisualRewardConfig(topple_detector_version=detector,
                           topple_eligibility_version=version)


@pytest.mark.parametrize("change", [
    {"topple_posture_only": False},
    {"topple_frame_eligible": False},
    {"topple_pose_accepted": False},
    {"outcome_stream_epoch": 9},
])
def test_posture_only_replay_rejects_forged_marker_or_provenance(change):
    rows, config = _rows([70, 80, 90, 95, 110], deferred=(3, 4))
    rows[3].update(change)
    rows[3]["reward"] = sum(rows[3][name] for name in _MODULE.ALL_COMPONENTS)
    assert not _MODULE.audit_rewards(rows, config)["passed"]


def test_missing_pose_breaks_without_backcharge():
    rows, config = _rows([70, 80, 90, None, 110, 120], deferred=(3, 4, 5))
    result = _verify(rows, config)
    assert rows[3]["topple_posture_only"] is False
    assert rows[3]["reward_topple_risk"] == 0
    assert rows[4]["reward_topple_risk"] == 0
    assert result["component_audit"]["topple_penalty_total"] == 0


def test_time_gap_breaks_without_backcharge():
    rows, config = _rows([70, 80, 90, 95, 110, 120], deferred=(3, 4, 5),
                         stamps=[1., 1.1, 1.2, 1.3, 1.7, 1.8])
    result = _verify(rows, config)
    assert rows[4]["topple_risk_break_reason"] == "context"
    assert rows[4]["reward_topple_risk"] == 0
    assert rows[4]["topple_risk_charged_seconds"] == 0
    assert rows[3]["topple_risk_charged_seconds"] == pytest.approx(.1)
    assert result["component_audit"]["topple_penalty_total"] == pytest.approx(.025)

