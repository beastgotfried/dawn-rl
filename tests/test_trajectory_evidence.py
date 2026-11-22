"""Bounded diagnostic crops are genuine, source-bound and stopped-export-only."""
import builtins
import copy
import hashlib
import json
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from PIL import Image

from dawn_rl.trajectory_evidence import (
    CROP_BYTES, MAX_PIXEL_BYTES, SCENE_CROP, TrajectoryEvidenceConfig, TrajectoryEvidenceRecorder,
)


def metadata(index=0, *, timestamp=None, distance=10.0, **changes):
    return {"captured_at": index * .25 if timestamp is None else timestamp,
            "source_sequence_id": index * 15 + 1, "stream_epoch": 1,
            "observation_generation": 2, "history_invalidations": 0,
            "state": "gameplay", "state_confidence": 1.0,
            "distance_m": distance, "distance_confidence": 1.0,
            "body_angle_deg": None, "action": 1, "episode_id": 4, "index": index, **changes}


@pytest.fixture
def pixels():
    frame = np.empty((540, 1200, 3), dtype=np.uint8)
    frame[:, :, 0] = np.arange(1200, dtype=np.uint16) % 256
    frame[:, :, 1] = (np.arange(540, dtype=np.uint16) % 256)[:, None]
    frame[:, :, 2] = 197
    return frame


def recorder(**changes):
    return TrajectoryEvidenceRecorder(TrajectoryEvidenceConfig(enabled=True, **changes))


def test_disabled_by_default_does_no_validation_copy_or_io(pixels, tmp_path, monkeypatch):
    item = TrajectoryEvidenceRecorder()
    def forbidden(*args, **kwargs):
        raise AssertionError("disabled recorder must not copy")
    monkeypatch.setattr(np, "array", forbidden)
    item.record(pixels, metadata())
    item.record(None, object())
    assert item.summary()["retained_frames"] == 0
    assert item.summary()["counts"] == {}
    assert not list(tmp_path.iterdir())


def test_config_is_frozen_and_detaches_mutable_region_input():
    regions = [[0, 30], [100, 200]]
    config = TrajectoryEvidenceConfig(regions=regions)
    regions[0][1] = 999
    assert config.regions == ((0.0, 30.0), (100.0, 200.0))
    with pytest.raises(FrozenInstanceError):
        config.sample_hz = 10


@pytest.mark.parametrize("changes", [
    {"enabled": 1}, {"max_bytes": True}, {"max_bytes": 0}, {"max_bytes": MAX_PIXEL_BYTES + 1},
    {"max_bytes": CROP_BYTES * 3 - 1}, {"sample_hz": 0}, {"sample_hz": float("inf")},
    {"sample_hz": True}, {"sample_hz": 60.1}, {"regions": []},
    {"regions": [(30, 0)]}, {"regions": [(0, float("nan"))]},
    {"regions": [(0, 30), (30, 50)]}, {"regions": [(120, 180), (0, 30)]},
    {"regions": "private-session-token"}, {"regions": [(0, 10)] * 17},
    {"pin_first_tilt_window": 1}, {"pin_window_seconds": 0},
    {"pin_window_seconds": float("nan")}, {"pin_window_seconds": 10.1},
    {"pin_abs_angle_deg": 0}, {"pin_abs_angle_deg": float("inf")},
    {"pin_abs_angle_deg": 181}, {"pin_abs_angle_deg": True},
])
def test_invalid_config_is_rejected(changes):
    with pytest.raises(ValueError):
        TrajectoryEvidenceConfig(**changes)


def test_record_copies_exact_crop_without_aliases_or_live_encoding(pixels, tmp_path, monkeypatch):
    item = recorder()
    source = metadata()
    source["private_token"] = "private-session-token"
    original_import = builtins.__import__
    def guarded_import(name, *args, **kwargs):
        if name in {"hashlib", "json"} or name.startswith("PIL"):
            raise AssertionError("No encoding/hashing/serialization imports in record")
        return original_import(name, *args, **kwargs)
    expected = pixels[90:386, 64:600].copy()
    with monkeypatch.context() as context:
        context.setattr(builtins, "__import__", guarded_import)
        context.setattr(Image.Image, "save", lambda *a, **k: pytest.fail("No live image writes"))
        item.record(pixels, source)
    source["distance_m"] = 999
    pixels[:] = 0
    stored = item._rings[0][0][3]
    assert stored.flags.owndata and stored.flags.c_contiguous
    assert not stored.flags.writeable
    assert np.array_equal(stored, expected)
    report = item.export(tmp_path / "evidence", stopped=True)
    assert report["frames"][0]["metadata"]["distance_m"] == 10
    assert "private-session-token" not in json.dumps(report)
    restored = np.asarray(Image.open(tmp_path / "evidence" / report["frames"][0]["file"]))
    assert np.array_equal(restored, expected)
    assert report["frames"][0]["crop_rgb_sha256"] == hashlib.sha256(expected.tobytes()).hexdigest()
    assert report["frames"][0]["png_sha256"] == hashlib.sha256(
        (tmp_path / "evidence" / report["frames"][0]["file"]).read_bytes()).hexdigest()
    assert report["crop_xyxy"] == list(SCENE_CROP)
    assert report["native_shape_hwc"] == [540, 1200, 3]
    assert report["coverage_complete"] is False
    assert report["export_complete"] is True


def test_region_rings_are_fair_and_peak_bytes_stay_inside_budget(pixels, tmp_path, monkeypatch):
    item = recorder(max_bytes=CROP_BYTES * 6)
    original_array = np.array
    copying = []
    def observed_copy(*args, **kwargs):
        copying.append(item._retained_bytes + CROP_BYTES)
        assert item._retained_bytes + CROP_BYTES <= item.config.max_bytes
        return original_array(*args, **kwargs)
    monkeypatch.setattr(np, "array", observed_copy)
    for index, distance in enumerate([10, 125, 500, 11, 130, 510, 12, 13, 14]):
        item.record(pixels, metadata(index, distance=distance))
    report = item.export(tmp_path / "ring", stopped=True)
    assert max(copying) == CROP_BYTES * 6
    assert report["high_water_crop_bytes"] == report["retained_crop_bytes"] == CROP_BYTES * 6
    assert report["counts"]["sampled"] == 9
    assert report["counts"]["evicted"] == 3
    assert [r["retained_frames"] for r in report["regions"]] == [2, 2, 2]
    assert [r["counts"].get("evicted", 0) for r in report["regions"]] == [3, 0, 0]
    by_region = {i: [f["metadata"]["distance_m"] for f in report["frames"] if f["region_index"] == i]
                 for i in range(3)}
    assert by_region == {0: [13, 14], 1: [125, 130], 2: [500, 510]}


def test_source_time_rate_limit_and_context_reset(pixels, tmp_path):
    item = recorder()
    times = [1.0, 1.05, 1.19, 1.21, 1.25]
    for index, stamp in enumerate(times):
        item.record(pixels, metadata(index, timestamp=stamp))
    item.record(pixels, metadata(5, timestamp=1.26, stream_epoch=2, source_sequence_id=1))
    report = item.export(tmp_path / "rate", stopped=True)
    assert [f["metadata"]["captured_at"] for f in report["frames"]] == [1.0, 1.21, 1.26]
    assert report["counts"]["rate_limited"] == 3
    assert report["counts"]["source_context_changes"] == 1
    assert [f["recorder_continuity_segment"] for f in report["frames"]] == [0, 0, 1]


def test_nonmonotonic_row_is_rejected_and_resets_sampling_segment(pixels, tmp_path):
    item = recorder()
    item.record(pixels, metadata(0, timestamp=10))
    item.record(pixels, metadata(1, timestamp=9))
    item.record(pixels, metadata(2, timestamp=9.1))
    report = item.export(tmp_path / "nonmonotonic", stopped=True)
    assert [f["metadata"]["captured_at"] for f in report["frames"]] == [10, 9.1]
    assert report["counts"]["nonmonotonic_source"] == 1
    assert [f["recorder_continuity_segment"] for f in report["frames"]] == [0, 1]


def test_unobserved_source_time_gap_starts_a_fresh_segment(pixels, tmp_path):
    item = recorder()
    item.record(pixels, metadata(0, timestamp=1.0))
    item.record(pixels, metadata(1, timestamp=1.1))
    item.record(pixels, metadata(2, timestamp=1.36))
    report = item.export(tmp_path / "gap", stopped=True)
    assert [f["metadata"]["captured_at"] for f in report["frames"]] == [1.0, 1.36]
    assert [f["recorder_continuity_segment"] for f in report["frames"]] == [0, 1]
    assert report["counts"]["source_time_gaps"] == 1
    assert report["counts"]["temporal_breaks"] == 1
    assert report["maximum_observed_call_gap_seconds"] == .25


def test_record_never_mutates_source_pixels_or_caller_metadata(pixels):
    item = recorder()
    info = metadata()
    info["private_field"] = {"do_not_change": [1, 2, 3]}
    expected_info = copy.deepcopy(info)
    expected_pixels = pixels.copy()
    item.record(pixels, info)
    assert np.array_equal(pixels, expected_pixels)
    assert pixels.flags.writeable
    assert info == expected_info


@pytest.mark.parametrize("changes,reason", [
    ({"state": "unknown"}, "ineligible_state"),
    ({"state": "terminal"}, "ineligible_state"),
    ({"captured_at": None}, "invalid_source_time"),
    ({"captured_at": float("nan")}, "invalid_source_time"),
    ({"captured_at": True}, "invalid_source_time"),
    ({"source_sequence_id": True}, "invalid_source_identity"),
    ({"stream_epoch": -1}, "invalid_source_identity"),
    ({"observation_generation": None}, "invalid_source_identity"),
    ({"history_invalidations": 2**63}, "invalid_source_identity"),
    ({"state_confidence": .89}, "unconfident_evidence"),
    ({"distance_confidence": float("inf")}, "unconfident_evidence"),
    ({"distance_confidence": 1.1}, "unconfident_evidence"),
    ({"distance_m": None}, "missing_or_invalid_distance"),
    ({"distance_m": -1}, "missing_or_invalid_distance"),
    ({"distance_m": float("nan")}, "missing_or_invalid_distance"),
    ({"body_angle_deg": 181}, "invalid_optional_metadata"),
    ({"action": "accelerate"}, "invalid_optional_metadata"),
    ({"action": True}, "invalid_optional_metadata"),
    ({"policy_version": -1}, "invalid_optional_metadata"),
    ({"episode_id": float("inf")}, "invalid_optional_metadata"),
])
def test_metadata_abstention_is_counted_without_retaining_bad_evidence(pixels, changes, reason):
    item = recorder()
    item.record(pixels, metadata(**changes))
    assert item.summary()["retained_frames"] == 0
    assert item.summary()["counts"][reason] == 1


@pytest.mark.parametrize("bad_pixels", [
    None, np.zeros((10, 10, 3), dtype=np.uint8), np.zeros((540, 1200), dtype=np.uint8),
    np.zeros((540, 1200, 3), dtype=np.float32),
])
def test_invalid_pixels_abstain(bad_pixels):
    item = recorder()
    item.record(bad_pixels, metadata())
    assert item.summary()["counts"]["unsupported_pixels"] == 1
    assert item.summary()["retained_crop_bytes"] == 0


def test_missing_evidence_breaks_temporal_sampling_and_summary_has_no_buffers(pixels):
    item = recorder()
    item.record(pixels, metadata(0, timestamp=1.0))
    item.record(pixels, metadata(1, timestamp=1.05, state="unknown"))
    item.record(pixels, metadata(2, timestamp=1.1))
    assert item.summary()["retained_frames"] == 2
    assert item.summary()["counts"]["temporal_breaks"] == 1
    payload = json.dumps(item.summary(), allow_nan=False)
    assert "body_angle_deg" not in payload
    assert "frames" not in item.summary()


def test_region_bounds_are_inclusive_and_outside_frames_are_counted(pixels):
    item = recorder()
    for index, distance in enumerate([0, 30, 31, 120, 180, 181, 480, 550, 551]):
        item.record(pixels, metadata(index, distance=distance))
    assert item.summary()["retained_frames"] == 6
    assert item.summary()["counts"]["outside_regions"] == 3


@pytest.mark.parametrize("stopped", [False, None, 1, "true"])
def test_export_requires_explicit_boolean_stopped(pixels, tmp_path, stopped):
    item = recorder()
    item.record(pixels, metadata())
    with pytest.raises(RuntimeError, match="confirmed stopped controls"):
        item.export(tmp_path / "evidence", stopped=stopped)
    assert not (tmp_path / "evidence").exists()


def test_export_refuses_existing_and_broken_symlink_paths(pixels, tmp_path):
    item = recorder()
    item.record(pixels, metadata())
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "sentinel"
    sentinel.write_text("preserve")
    with pytest.raises(FileExistsError):
        item.export(output, stopped=True)
    assert sentinel.read_text() == "preserve"
    link = tmp_path / "dangling"
    link.symlink_to(tmp_path / "absent")
    with pytest.raises(FileExistsError):
        item.export(link, stopped=True)


def test_encoding_failure_does_not_publish_a_complete_manifest_or_clear_evidence(pixels, tmp_path, monkeypatch):
    item = recorder()
    item.record(pixels, metadata())
    def failed_save(*args, **kwargs):
        raise OSError("simulated failed storage")
    monkeypatch.setattr(Image.Image, "save", failed_save)
    with pytest.raises(OSError):
        item.export(tmp_path / "failure", stopped=True)
    assert not (tmp_path / "failure" / "manifest.json").exists()
    assert item.summary()["retained_frames"] == 1


def test_copy_allocation_failure_is_counted_and_never_exceeds_budget(pixels, monkeypatch):
    item = recorder(max_bytes=CROP_BYTES * 3)
    item.record(pixels, metadata())
    def allocation_failure(*args, **kwargs):
        raise MemoryError("private-session-token")
    monkeypatch.setattr(np, "array", allocation_failure)
    item.record(pixels, metadata(1))
    report = item.summary()
    assert report["retained_crop_bytes"] == 0
    assert report["counts"]["evicted"] == 1
    assert report["counts"]["copy_allocation_failed"] == 1
    assert "private-session-token" not in json.dumps(report)


def test_first_tilt_window_survives_a_longer_later_neutral_trajectory(pixels, tmp_path):
    item = recorder(pin_first_tilt_window=True, regions=((480, 550),), max_bytes=40*CROP_BYTES)
    for index in range(120):
        item.record(pixels, metadata(index, distance=517 if index < 30 else 538,
                                    body_angle_deg=60.0 if index in (12, 80) else 0.0))
    report = item.export(tmp_path / "pinned", stopped=True)
    state = report["regions"][0]["pin"]
    pinned = [f for f in report["frames"] if f["retention"] == "first_tilt_window"]
    tail = [f for f in report["frames"] if f["retention"] == "rolling_tail"]
    assert [f["metadata"]["index"] for f in pinned] == list(range(4, 21))
    assert [f["metadata"]["index"] for f in tail] == list(range(97, 120))
    assert state["trigger_source_sequence_id"] == 12*15+1
    assert state["trigger_body_angle_deg"] == 60.0
    assert state["status"] == "window_elapsed"
    assert state["trigger_frame_retained"] is True
    assert state["pinned_pre_frames"] == state["pinned_post_frames"] == 8
    assert report["counts"]["pin_triggers"] == 1
    assert report["retained_frames"] == 40
    assert report["retained_crop_bytes"] == report["high_water_crop_bytes"] == 40*CROP_BYTES
    assert len({f["recorder_ordinal"] for f in report["frames"]}) == 40


def test_trigger_may_override_periodic_sampler_once_per_region(pixels, tmp_path):
    item = recorder(pin_first_tilt_window=True, regions=((0, 30),))
    for index in range(12):
        item.record(pixels, metadata(index, timestamp=index*.05,
                                    body_angle_deg=45.0 if index >= 1 else 0.0))
    report = item.export(tmp_path / "override", stopped=True)
    stamps = [f["metadata"]["captured_at"] for f in report["frames"]]
    assert stamps[:2] == [0.0, .05]
    assert all(b-a >= .2 for a, b in zip(stamps[1:], stamps[2:]))
    assert report["counts"]["pin_trigger_sample_overrides"] == 1
    assert report["counts"]["pin_triggers"] == 1
    assert report["sample_hz_upper_bound_per_contiguous_context"] is None
    assert report["periodic_sample_hz_upper_bound"] == 5.0
    assert report["maximum_extra_trigger_samples_per_region"] == 1
    assert report["regions"][0]["pin"]["status"] == "incomplete_at_export"
    assert report["regions"][0]["pin"]["interrupted_at_export"] is True


def test_pinning_disabled_preserves_original_periodic_sampler(pixels, tmp_path):
    item = recorder(regions=((0, 30),))
    for index in range(12):
        item.record(pixels, metadata(index, timestamp=index*.05, body_angle_deg=90.0))
    report = item.export(tmp_path / "no-pin", stopped=True)
    stamps = [f["metadata"]["captured_at"] for f in report["frames"]]
    assert stamps[0] == 0.0
    assert all(b-a >= .2 for a, b in zip(stamps, stamps[1:]))
    assert not report["counts"].get("pin_triggers")
    assert report["regions"][0]["pinned_frames"] == 0
    assert report["sample_hz_upper_bound_per_contiguous_context"] == 5.0
    assert all(f["retention"] == "rolling_tail" for f in report["frames"])


@pytest.mark.parametrize("break_kind,reason", [
    ("missing_distance", "missing_or_invalid_distance"),
    ("unknown_state", "ineligible_state"),
    ("context", "source_context_changed"),
    ("gap", "source_time_gap"),
    ("region_exit", "distance_region_exit"),
])
def test_incomplete_post_window_stops_at_evidence_break(pixels, tmp_path, break_kind, reason):
    item = recorder(pin_first_tilt_window=True, regions=((0, 30),))
    item.record(pixels, metadata(0, body_angle_deg=0.0))
    item.record(pixels, metadata(1, body_angle_deg=-60.0))
    changes = {"body_angle_deg": 0.0}
    if break_kind == "missing_distance": changes["distance_m"] = None
    elif break_kind == "unknown_state": changes["state"] = "unknown"
    elif break_kind == "context": changes["stream_epoch"] = 2
    elif break_kind == "gap": changes["timestamp"] = .75
    else: changes["distance"] = 50
    item.record(pixels, metadata(2, **changes))
    for index in range(3, 15):
        item.record(pixels, metadata(index, body_angle_deg=90.0))
    report = item.export(tmp_path / break_kind, stopped=True)
    pin = report["regions"][0]["pin"]
    assert pin["status"] == "interrupted"
    assert pin["end_reason"] == reason
    assert [f["metadata"]["index"] for f in report["frames"] if f["retention"] == "first_tilt_window"] == [0, 1]
    assert report["counts"]["pin_triggers"] == 1


@pytest.mark.parametrize("capacity", [1, 2, 3, 4, 5, 6])
def test_small_capacity_pins_are_explicit_and_never_exceed_half_budget(pixels, tmp_path, monkeypatch, capacity):
    item = recorder(pin_first_tilt_window=True, regions=((0, 30),), max_bytes=capacity*CROP_BYTES)
    original_array = np.array
    def bounded_copy(*args, **kwargs):
        assert item._retained_bytes+CROP_BYTES <= capacity*CROP_BYTES
        return original_array(*args, **kwargs)
    monkeypatch.setattr(np, "array", bounded_copy)
    for index in range(30):
        item.record(pixels, metadata(index, body_angle_deg=90.0 if index == 5 else 0.0))
    report = item.export(tmp_path / str(capacity), stopped=True)
    region = report["regions"][0]
    assert region["pinned_frames"] <= capacity//2
    assert region["retained_frames"] == capacity
    assert report["retained_crop_bytes"] == report["high_water_crop_bytes"] == capacity*CROP_BYTES
    assert len({f["recorder_ordinal"] for f in report["frames"]}) == capacity
    if capacity == 1:
        assert region["pin"]["status"] == "capacity_unavailable"
        assert region["pin"]["trigger_frame_retained"] is False
    else:
        assert region["pin"]["trigger_frame_retained"] is True
        assert any(f["metadata"]["index"] == 5 for f in report["frames"])
        assert region["pin"]["pre_window_omitted_capacity"] > 0
        assert region["pin"]["post_window_omitted_capacity"] > 0
    assert region["pin"]["capacity_truncated"] is True


def test_pin_with_no_preceding_frames_and_exact_endpoint_is_retained(pixels, tmp_path):
    item = recorder(pin_first_tilt_window=True, regions=((0, 30),))
    for index in range(10):
        item.record(pixels, metadata(index, body_angle_deg=45.0 if index == 0 else 0.0))
    report = item.export(tmp_path / "first", stopped=True)
    pin = report["regions"][0]["pin"]
    assert pin["pinned_pre_frames"] == 0
    assert pin["first_pinned_captured_at"] == 0
    assert pin["last_pinned_captured_at"] == 2.0
    assert pin["requested_post_end_captured_at"] == 2.0
    assert pin["status"] == "window_elapsed"
    assert [f["metadata"]["index"] for f in report["frames"] if f["retention"] == "first_tilt_window"] == list(range(9))
