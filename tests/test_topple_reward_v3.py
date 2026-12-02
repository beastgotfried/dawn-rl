"""Relative angular-motion contracts, not native or training evidence."""
import math

import pytest

from dawn_rl.visual_reward import ToppleRiskTracker, VisualRewardConfig, VisualRewardShaper


def tracker(**changes):
    return ToppleRiskTracker(VisualRewardConfig(
        topple_detector_version=3, topple_cost_per_second=.25, **changes))


def feed(owner, angles, *, start=0.0, interval=.1):
    return [owner.observe(angle, start+i*interval, contiguous=i != 0, eligible=True)
            for i, angle in enumerate(angles)]


def wrapped(value):
    return (value+180.0) % 360.0-180.0


@pytest.mark.parametrize("sign", [1, -1])
def test_continued_rotation_through_inversion_is_not_recovery(sign):
    angles = [sign*a for a in (150, 160, 174, 179, -179, -170, -160)]
    rows = feed(tracker(), angles)
    assert rows[2]["topple_risk_confirmed"] is True
    assert rows[2]["reward_topple_risk"] == 0
    for angle, row in zip(angles[3:], rows[3:]):
        assert row["topple_risk_persisting"] is True
        assert row["topple_risk_recovery_reason"] is None
        assert row["topple_risk_reversal_degrees"] == 0
        assert row["reward_topple_risk"] == pytest.approx(-.025)
        reconstructed = row["topple_risk_anchor_signed_angle_deg"]+row["topple_risk_relative_rotation_deg"]
        assert wrapped(reconstructed-angle) == pytest.approx(0)
    assert rows[-1]["topple_risk_relative_rotation_deg"] == 50*sign
    assert rows[-1]["topple_risk_outward_degrees"] == 50
    assert rows[-1]["topple_risk_peak_angle_deg"] == 200
    assert rows[-1]["topple_risk_rotation_direction"] == sign


@pytest.mark.parametrize("sign", [1, -1])
def test_real_reversal_across_wrap_ends_incident_without_charging_recovery(sign):
    rows = feed(tracker(), [sign*a for a in (150, 160, 174, 179, -179, -170, -179, 179)])
    assert rows[-2]["topple_risk_reversal_degrees"] == 9
    assert rows[-2]["topple_risk_persisting"] is True
    assert rows[-1]["topple_risk_recovery_reason"] == "relative_reversal"
    assert rows[-1]["topple_risk_sample_count"] == 1
    assert rows[-1]["topple_risk_anchor_signed_angle_deg"] == sign*179
    assert rows[-1]["topple_risk_relative_rotation_deg"] == 0
    assert rows[-1]["reward_topple_risk"] == 0
    assert rows[-1]["topple_penalty_incident_total"] == 0
    assert rows[-1]["topple_penalty_episode_total"] == pytest.approx(.1)


@pytest.mark.parametrize("sign", [1, -1])
def test_completed_roll_can_reach_qualified_upright_orientation(sign):
    rows = feed(tracker(), [sign*a for a in (70, 80, 90, 120, 150, 179, -151, -121, -91, -61, -50)])
    assert rows[-2]["topple_risk_persisting"] is True
    assert rows[-2]["topple_risk_recovery_reason"] is None
    assert rows[-1]["topple_risk_recovery_reason"] == "upright_orientation"
    assert rows[-1]["topple_risk_sample_count"] == 0
    assert rows[-1]["topple_penalty_incident_total"] == 0
    assert rows[-1]["reward_topple_risk"] == 0
    assert rows[-1]["topple_penalty_episode_total"] == pytest.approx(.175)


def test_small_inward_dip_preserves_incident_and_signed_motion_evidence():
    rows = feed(tracker(), [70, 80, 90, 88, 88])
    assert rows[3]["topple_risk_wrapped_delta_deg"] == -2
    assert rows[3]["topple_risk_outward_rate_deg_s"] == pytest.approx(-20)
    assert rows[3]["topple_risk_reversal_degrees"] == 2
    assert rows[3]["topple_risk_relative_rotation_deg"] == 18
    assert rows[3]["topple_risk_peak_outward_degrees"] == 20
    assert rows[3]["topple_risk_persisting"] is True
    assert rows[4]["topple_risk_outward_rate_deg_s"] == 0
    assert rows[4]["topple_risk_reversal_degrees"] == 2


def test_preconfirmation_reversal_threshold_preserves_five_but_rejects_more():
    owner = tracker()
    rows = feed(owner, [70, 75, 70])
    assert rows[-1]["topple_risk_sample_count"] == 3
    assert rows[-1]["topple_risk_reversal_degrees"] == 5
    row = owner.observe(69.9, .3, contiguous=True, eligible=True)
    assert row["topple_risk_recovery_reason"] == "relative_reversal"
    assert row["topple_risk_sample_count"] == 1
    assert row["topple_risk_anchor_signed_angle_deg"] == 69.9


def test_slow_rotation_confirms_without_backfilling_earlier_time():
    rows = feed(tracker(), [65, 68, 71, 74, 77, 80, 83])
    assert not any(row["topple_risk_confirmed"] for row in rows[:5])
    assert rows[5]["topple_risk_confirmed"] is True
    assert rows[5]["topple_risk_outward_degrees"] == 15
    assert rows[5]["topple_risk_charged_seconds"] == 0
    assert rows[6]["reward_topple_risk"] == pytest.approx(-.025)


@pytest.mark.parametrize("angles", [[90]*20, [50, 60, 64, 62, 40], [62, 74, 62, 38], [110, 100, 90, 80]])
def test_static_low_tilt_and_successful_bump_controls_never_charge(angles):
    rows = feed(tracker(), angles)
    assert not any(row["topple_risk_confirmed"] for row in rows)
    assert sum(row["reward_topple_risk"] for row in rows) == 0


@pytest.mark.parametrize("kind", ["missing", "ineligible", "context", "gap", "time", "jump", "rate"])
def test_evidence_break_discards_motion_but_preserves_both_cap_balances(kind):
    owner = tracker()
    feed(owner, [70, 80, 90, 95])
    args = dict(angle=100, timestamp=.4, contiguous=True, eligible=True)
    if kind == "missing": args["angle"] = None
    if kind == "ineligible": args["eligible"] = False
    if kind == "context": args["contiguous"] = False
    if kind == "gap": args["timestamp"] = 1.
    if kind == "time": args["timestamp"] = .3
    if kind == "jump": args["angle"] = -100
    if kind == "rate": args.update(angle=110, timestamp=.31)
    row = owner.observe(**args)
    assert row["reward_topple_risk"] == 0
    assert row["topple_risk_confirmed"] is False
    assert row["topple_risk_charged_seconds"] == 0
    assert row["topple_risk_break_reason"] is not None
    assert row["topple_penalty_incident_total"] == pytest.approx(.025)
    assert row["topple_penalty_episode_total"] == pytest.approx(.025)
    assert row["topple_risk_incident_confirmed"] is True
    assert row["topple_risk_incident_direction"] == 1


@pytest.mark.parametrize("change,reason", [
    ({"angle":math.nan}, "invalid_pose"), ({"angle":math.inf}, "invalid_pose"),
    ({"angle":181}, "invalid_pose"), ({"angle":True}, "invalid_pose"),
    ({"timestamp":math.nan}, "invalid_timestamp"), ({"timestamp":-1}, "invalid_timestamp"),
])
def test_invalid_measurements_abstain_without_nonfinite_provenance(change, reason):
    owner = tracker()
    feed(owner, [70, 80, 90, 95])
    args = dict(angle=100, timestamp=.4, contiguous=True, eligible=True)
    args.update(change)
    row = owner.observe(**args)
    assert row["topple_risk_break_reason"] == reason
    assert row["topple_risk_sample_count"] == 0
    assert row["reward_topple_risk"] == 0
    assert row["topple_penalty_incident_total"] == pytest.approx(.025)
    assert all(math.isfinite(value) for value in row.values() if type(value) in (int,float))


@pytest.mark.parametrize("change", [{"contiguous":False}, {"timestamp":1.}, {"angle":0.}])
def test_unqualified_upright_sample_cannot_buy_new_incident_budget(change):
    owner = tracker()
    feed(owner, [70, 80, 90, 95])
    args = dict(angle=55, timestamp=.4, contiguous=True, eligible=True)
    args.update(change)
    row = owner.observe(**args)
    assert row["topple_risk_recovery_reason"] is None
    assert row["topple_risk_break_reason"] is not None
    assert row["topple_penalty_incident_total"] == pytest.approx(.025)
    assert row["reward_topple_risk"] == 0


def test_source_time_rate_boundary_and_postconfirmation_charging():
    rows = feed(tracker(), [70, 115, 160, -155], interval=.125)
    assert rows[2]["topple_risk_confirmed"] is True
    assert rows[2]["reward_topple_risk"] == 0
    assert rows[3]["topple_risk_outward_rate_deg_s"] == 360
    assert rows[3]["reward_topple_risk"] == pytest.approx(-.03125)


def test_incident_cap_cannot_be_bypassed_by_missing_samples():
    owner = tracker(topple_incident_cap=.05, topple_episode_cap=.08)
    first = feed(owner, [70, 80, 90, 95, 100])
    assert first[-1]["topple_penalty_incident_total"] == pytest.approx(.05)
    owner.observe(None, .5, contiguous=True, eligible=True)
    later = feed(owner, [70, 80, 90, 95], start=.6)
    assert later[-1]["topple_risk_persisting"] is True
    assert sum(row["reward_topple_risk"] for row in later) == 0
    assert later[-1]["topple_penalty_incident_total"] == pytest.approx(.05)
    recovery = owner.observe(80, 1., contiguous=True, eligible=True)
    assert recovery["topple_risk_recovery_reason"] == "relative_reversal"
    assert recovery["topple_penalty_incident_total"] == 0
    rows = [owner.observe(a, t, contiguous=True, eligible=True)
            for a,t in [(90,1.1),(100,1.2),(105,1.3),(110,1.4),(115,1.5)]]
    assert -sum(row["reward_topple_risk"] for row in rows) == pytest.approx(.03)
    assert rows[-1]["topple_penalty_episode_total"] == pytest.approx(.08)
    owner.reset()
    assert feed(owner,[70,80,90,95])[-1]["reward_topple_risk"] == pytest.approx(-.025)


def test_observed_postconfirmation_time_is_sampling_rate_independent():
    totals=[]
    for period in [.05,.1,.2]:
        owner=tracker()
        feed(owner,[70,80,90])
        for i in range(1,round(.8/period)+1):
            row=owner.observe(90,.2+i*period,contiguous=True,eligible=True)
        totals.append(row["topple_penalty_episode_total"])
    assert totals == pytest.approx([.2,.2,.2])


def test_mirrored_motion_has_identical_cost_and_opposite_signed_evidence():
    angles=[70,80,95,125,155,179,-170,-160,-165,-175]
    positive=feed(tracker(),angles)
    negative=feed(tracker(),[-a for a in angles])
    signed={"topple_risk_anchor_signed_angle_deg","topple_risk_relative_rotation_deg",
            "topple_risk_rotation_direction","topple_risk_wrapped_delta_deg",
            "topple_risk_incident_direction"}
    for a,b in zip(positive,negative):
        for key in a:
            assert a[key] == (-b[key] if key in signed else b[key])


def test_context_breaks_in_shaper_preserve_budget_but_new_episode_resets_it():
    class Refuel:
        def reset(self): pass
        def update(self,*args,**kwargs): return None
    measurement={"angle":70.}
    shaper=VisualRewardShaper(
        VisualRewardConfig(topple_detector_version=3,topple_cost_per_second=.25),
        fuel_estimator=lambda *a,**k:{"accepted":False},
        pose_estimator=lambda *a,**k:{"pose_accepted":True,"body_angle_deg":measurement["angle"]},
        refuel_tracker=Refuel())
    for i,angle in enumerate([70,80,90,95,100,105]):
        measurement["angle"]=angle
        shaper.observe(object(),state="gameplay",timestamp=i*.1,sequence_id=i,
                       episode_id=0 if i<5 else 1,stream_epoch=0,generation=1,invalidations=0,
                       distance_m=None if i==4 else 100.,progress_deferred=i==4)
        if i==4:
            assert shaper.last_info["reward_topple_risk"]==0
            assert shaper.last_info["topple_penalty_incident_total"]==pytest.approx(.025)
            assert shaper.last_info["topple_penalty_episode_total"]==pytest.approx(.025)
    assert shaper.last_info["topple_penalty_episode_total"]==0
    assert shaper.last_info["topple_penalty_incident_total"]==0


@pytest.mark.parametrize("version", [True,0,4,3.,"3"])
def test_unknown_version_still_rejected(version):
    with pytest.raises(ValueError):
        VisualRewardConfig(topple_detector_version=version)


def test_constant_state_memory_and_caps_on_long_plateau():
    owner=tracker()
    feed(owner,[70,80,90])
    for i in range(3,1000):
        row=owner.observe(90,i*.1,contiguous=True,eligible=True)
    assert len(owner.samples)==0
    assert len(owner._excursion_last)==2
    assert row["topple_penalty_incident_total"]==pytest.approx(.5)
    assert row["topple_penalty_episode_total"]==pytest.approx(.5)


@pytest.mark.parametrize("sign", [1, -1])
def test_saturated_incident_survives_gap_and_six_degree_dip(sign):
    angles = [70, 80, 90] + [95]*22 + [None, 95, 89, 99, 109, 114, 119]
    rows = feed(tracker(), [None if a is None else sign*a for a in angles])
    assert rows[24]["topple_penalty_incident_total"] == pytest.approx(.5)
    assert rows[27]["topple_risk_reversal_degrees"] == 6
    for row in rows[25:]:
        assert row["topple_risk_recovery_reason"] is None
        assert row["topple_risk_incident_confirmed"] is True
        assert row["topple_risk_incident_direction"] == sign
        assert row["topple_penalty_incident_total"] == pytest.approx(.5)
        assert row["topple_penalty_episode_total"] == pytest.approx(.5)
        assert row["reward_topple_risk"] == 0


@pytest.mark.parametrize("sign", [1, -1])
def test_context_break_across_inversion_retains_incident_direction(sign):
    owner = tracker()
    angles = [150, 160, 174, 179, -179, -170, -160, -150, -140, -130]
    rows = [owner.observe(sign*a, i*.1, contiguous=i not in (0, 6), eligible=True)
            for i, a in enumerate(angles)]
    assert rows[6]["topple_risk_break_reason"] == "context"
    assert rows[6]["topple_risk_relative_rotation_deg"] == 0
    assert rows[6]["topple_risk_confirmed"] is False
    assert rows[6]["topple_risk_incident_confirmed"] is True
    assert rows[6]["topple_risk_anchor_signed_angle_deg"] == -160*sign
    for row in rows[6:]:
        assert row["topple_risk_rotation_direction"] == sign
        assert row["topple_risk_incident_direction"] == sign
        assert row["topple_risk_recovery_reason"] is None
        assert row["topple_risk_reversal_degrees"] == 0
    assert [r["reward_topple_risk"] for r in rows[6:9]] == [0, 0, 0]
    assert rows[9]["reward_topple_risk"] == pytest.approx(-.025)


@pytest.mark.parametrize("sign", [1, -1])
def test_only_freshly_observed_ten_degree_reversal_resets_retained_incident(sign):
    # 95 -> 130 is unobserved, hence no integration or inference of recovery.
    rows = feed(tracker(), [None if a is None else sign*a
                            for a in [70,80,90,95,None,130,124,120]])
    assert rows[5]["topple_risk_relative_rotation_deg"] == 0
    assert rows[6]["topple_risk_reversal_degrees"] == 6
    assert rows[6]["topple_risk_recovery_reason"] is None
    assert rows[6]["topple_penalty_incident_total"] == pytest.approx(.025)
    assert rows[7]["topple_risk_recovery_reason"] == "relative_reversal"
    assert rows[7]["topple_risk_incident_confirmed"] is False
    assert rows[7]["topple_risk_incident_direction"] == 0
    assert rows[7]["topple_penalty_incident_total"] == 0
    assert rows[7]["topple_penalty_episode_total"] == pytest.approx(.025)
    assert all(row["reward_topple_risk"] == 0 for row in rows[4:])


def test_confirmed_but_unpaid_incident_keeps_recovery_threshold_across_gap():
    rows = feed(tracker(), [70,80,90,None,95,89,85])
    assert rows[2]["topple_risk_incident_confirmed"] is True
    assert rows[2]["topple_penalty_incident_total"] == 0
    assert rows[5]["topple_risk_recovery_reason"] is None
    assert rows[5]["topple_risk_incident_confirmed"] is True
    assert rows[6]["topple_risk_recovery_reason"] == "relative_reversal"


def test_qualified_upright_after_missing_evidence_clears_retained_incident():
    rows = feed(tracker(), [70,80,90,95,None,55])
    assert rows[-1]["topple_risk_recovery_reason"] == "upright_orientation"
    assert rows[-1]["topple_penalty_incident_total"] == 0
    assert rows[-1]["topple_risk_incident_confirmed"] is False
    assert rows[-1]["topple_penalty_episode_total"] == pytest.approx(.025)
