import json

import pytest

from dawn_rl.realtime import TimingConfig
from dawn_rl.realtime_check import load_setup, summarize_run


def test_empty_or_single_tick_report_cannot_pass_timing_gate():
    empty = summarize_run({"captures": [], "ticks": []}, TimingConfig())
    assert empty["offline_timing_check_passed"] is False
    assert empty["capture_hz"] is None
    one = summarize_run({"captures": [{"captured_at": 0, "received_at": 0, "published_at": 0}],
                         "ticks": [{"tick_at": 0, "status": "warming_history"}]}, TimingConfig())
    assert one["offline_timing_check_passed"] is False


def test_setup_round_trip_and_rejects_temporal_action_voting(tmp_path):
    from dataclasses import asdict
    from dawn_rl.hud_observations import HudCalibration
    payload = {"schema_version": 1, "action_selection": "per_tick_argmax",
               "timing": asdict(TimingConfig()), "hud_calibration": asdict(HudCalibration())}
    path = tmp_path / "setup.json"
    path.write_text(json.dumps(payload))
    timing, calibration = load_setup(path)
    assert timing.capture_hz == 30 and timing.control_hz == 20
    assert calibration.rpm_roi == (920, 800, 1230, 1076)
    payload["action_selection"] = "highest_probability_in_last_second"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="per_tick_argmax"):
        load_setup(path)


def test_slow_or_stale_runs_cannot_pass_diagnostic():
    def make_result(period, status="acted"):
        captures = [{"captured_at": i / 30, "received_at": i / 30, "published_at": i / 30} for i in range(30)]
        ticks = [{"tick_at": i * period, "status": status, "dispatched_at": i * period + .001,
                  "inferred_at": i * period + .001, "frame_age_ms": 10, "capture_to_dispatch_ms": 11}
                 for i in range(20)]
        return {"captures": captures, "ticks": ticks}
    assert summarize_run(make_result(.05), TimingConfig())["offline_timing_check_passed"]
    assert not summarize_run(make_result(.1), TimingConfig())["offline_timing_check_passed"]
    assert not summarize_run(make_result(.05, "stale_frame"), TimingConfig())["offline_timing_check_passed"]
