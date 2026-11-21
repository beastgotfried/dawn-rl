from dataclasses import FrozenInstanceError, asdict

import numpy as np
from PIL import Image
import pytest

from dawn_rl.hud_observations import (
    FUEL_SHAPE, RPM_SHAPE, SCREEN_SHAPE, FreshHeadHudObservationBuilder, HudCalibration, HudObservationBuilder,
)


@pytest.fixture
def calibration():
    return HudCalibration(screen_width=160, screen_height=72,
                          fuel_roi=(4, 2, 40, 12), rpm_roi=(70, 40, 105, 70))


def source(calibration, value=20):
    frame = np.full((calibration.screen_height, calibration.screen_width, 3), value, dtype=np.uint8)
    for roi, color in ((calibration.fuel_roi, [value + 1, value + 2, value + 3]),
                       (calibration.rpm_roi, [value + 4, value + 5, value + 6])):
        left, top, right, bottom = roi
        frame[top:bottom, left:right] = color
    return frame


def assert_equal_observations(left, right):
    assert left.keys() == right.keys()
    for key in left:
        assert np.array_equal(left[key], right[key]), key


def test_defaults_match_verified_reference_layout_and_are_immutable():
    calibration = HudCalibration()
    assert (calibration.screen_width, calibration.screen_height) == (2400, 1080)
    assert calibration.fuel_roi == (340, 12, 628, 78)
    assert calibration.rpm_roi == (920, 800, 1230, 1076)
    assert HudCalibration(**asdict(calibration)) == calibration
    with pytest.raises(FrozenInstanceError):
        calibration.screen_width = 10


def test_reset_uses_one_source_for_all_inputs_and_exposes_padding(calibration):
    builder = HudObservationBuilder(calibration)
    frame = source(calibration)
    observation = builder.reset(frame, timestamp_seconds=1.25, sequence_id=12)
    for key, shape in (("screen", SCREEN_SHAPE), ("fuel", FUEL_SHAPE), ("rpm", RPM_SHAPE)):
        assert observation[key].shape == shape
        assert observation[key].dtype == np.uint8
        assert observation[key].flags.c_contiguous
    assert np.array_equal(observation["fuel"][:, 0, 0], [21, 22, 23])
    assert np.array_equal(observation["rpm"][:, 0, 0], [24, 25, 26])
    for index in range(4):
        assert np.array_equal(observation["screen"][index * 3:(index + 1) * 3], frame.transpose(2, 0, 1))
    assert builder.timestamps == (1.25,) * 4
    assert builder.sequence_ids == (12,) * 4
    assert builder.valid_frames == 1
    assert builder.hud_timestamp_seconds == 1.25
    assert builder.hud_sequence_id == 12


def test_append_preserves_scene_history_but_hud_always_comes_from_newest(calibration):
    builder = HudObservationBuilder(calibration)
    builder.reset(source(calibration, 10), timestamp_seconds=0, sequence_id=0)
    for index in range(1, 6):
        observation = builder.append(source(calibration, 10 + index),
                                     timestamp_seconds=index / 30, sequence_id=index * 2)
    assert builder.valid_frames == 4
    assert builder.sequence_ids == (4, 6, 8, 10)
    assert builder.timestamps == tuple(index / 30 for index in range(2, 6))
    assert builder.hud_sequence_id == 10
    assert builder.hud_timestamp_seconds == 5 / 30
    assert np.array_equal(observation["screen"][:, 0, 0], np.repeat([12, 13, 14, 15], 3))
    assert np.all(observation["fuel"] == np.array([16, 17, 18])[:, None, None])
    assert np.all(observation["rpm"] == np.array([19, 20, 21])[:, None, None])


def test_crops_use_full_resolution_before_main_scene_downsampling():
    # A one-pixel HUD survives independently even when main downsampling
    # necessarily loses that detail.
    calibration = HudCalibration(screen_width=320, screen_height=144,
                                 fuel_roi=(0, 0, 1, 1), rpm_roi=(319, 143, 320, 144))
    frame = np.zeros((144, 320, 3), dtype=np.uint8)
    frame[0, 0] = (255, 50, 20)
    frame[-1, -1] = (10, 100, 200)
    observation = HudObservationBuilder(calibration).reset(frame, timestamp_seconds=0, sequence_id=0)
    assert np.all(observation["fuel"] == np.array([255, 50, 20])[:, None, None])
    assert np.all(observation["rpm"] == np.array([10, 100, 200])[:, None, None])
    assert observation["screen"][0, 0, 0] < 255


def test_inputs_and_outputs_cannot_mutate_stored_state(calibration):
    builder = HudObservationBuilder(calibration)
    frame = source(calibration)
    returned = builder.reset(frame, timestamp_seconds=0, sequence_id=0)
    expected = {key: value.copy() for key, value in returned.items()}
    frame[:] = 0
    for value in returned.values():
        value[:] = 0
    assert_equal_observations(builder.observation(), expected)
    second = builder.observation()
    for value in second.values():
        value[:] = 0
    assert_equal_observations(builder.observation(), expected)


def test_reset_replaces_hud_and_history_and_restarts_metadata(calibration):
    builder = HudObservationBuilder(calibration)
    builder.reset(source(calibration, 1), timestamp_seconds=100, sequence_id=100)
    builder.append(source(calibration, 2), timestamp_seconds=101, sequence_id=101)
    observation = builder.reset(source(calibration, 40), timestamp_seconds=0, sequence_id=0)
    assert builder.valid_frames == 1
    assert builder.timestamps == (0,) * 4
    assert builder.sequence_ids == (0,) * 4
    assert builder.hud_sequence_id == 0
    assert np.array_equal(observation["screen"][:, 0, 0], [40] * 12)
    assert np.array_equal(observation["fuel"][:, 0, 0], [41, 42, 43])
    assert np.array_equal(observation["rpm"][:, 0, 0], [44, 45, 46])


@pytest.mark.parametrize("method", ["append", "reset"])
@pytest.mark.parametrize("timestamp,sequence", [(float("nan"), 12), (float("inf"), 12),
                                                (True, 12), (12, True), (12, -1), (12, 1.5)])
def test_invalid_metadata_does_not_partially_replace_hud(calibration, method, timestamp, sequence):
    builder = HudObservationBuilder(calibration)
    before = builder.reset(source(calibration), timestamp_seconds=10, sequence_id=10)
    with pytest.raises(ValueError):
        getattr(builder, method)(source(calibration, 99), timestamp_seconds=timestamp, sequence_id=sequence)
    assert_equal_observations(builder.observation(), before)
    assert builder.timestamps == (10,) * 4
    assert builder.sequence_ids == (10,) * 4
    assert builder.valid_frames == 1


@pytest.mark.parametrize("timestamp,sequence", [(10, 11), (9, 11), (11, 10), (11, 9)])
def test_append_rejects_old_or_duplicate_metadata_atomically(calibration, timestamp, sequence):
    builder = HudObservationBuilder(calibration)
    before = builder.reset(source(calibration), timestamp_seconds=10, sequence_id=10)
    with pytest.raises(ValueError, match="strictly increase"):
        builder.append(source(calibration, 90), timestamp_seconds=timestamp, sequence_id=sequence)
    assert_equal_observations(builder.observation(), before)
    assert builder.hud_sequence_id == 10
    assert builder.hud_timestamp_seconds == 10


@pytest.mark.parametrize("frame", [
    np.zeros((72, 160, 3), dtype=np.float32),
    np.zeros((72, 160), dtype=np.uint8),
    np.zeros((72, 160, 4), dtype=np.uint8),
    np.zeros((0, 160, 3), dtype=np.uint8),
    np.zeros((72, 159, 3), dtype=np.uint8),
    Image.new("RGB", (161, 72)),
])
def test_invalid_frame_does_not_mutate_any_inputs(calibration, frame):
    builder = HudObservationBuilder(calibration)
    before = builder.reset(source(calibration), timestamp_seconds=0, sequence_id=0)
    with pytest.raises(ValueError):
        builder.append(frame, timestamp_seconds=1, sequence_id=1)
    assert_equal_observations(builder.observation(), before)
    assert builder.valid_frames == 1


def test_wrong_resolution_requires_explicit_calibration(calibration):
    with pytest.raises(ValueError, match="do not match HUD calibration"):
        HudObservationBuilder().reset(source(calibration), timestamp_seconds=0, sequence_id=0)
    HudObservationBuilder(calibration).reset(source(calibration), timestamp_seconds=0, sequence_id=0)


@pytest.mark.parametrize("changes", [
    {"screen_width": True}, {"screen_height": 0}, {"screen_width": 2400.0},
    {"fuel_roi": (0, 0, 0, 2)}, {"rpm_roi": (10, 0, 5, 2)},
    {"fuel_roi": (0, 3, 2, 3)}, {"fuel_roi": (-1, 0, 2, 2)},
    {"rpm_roi": (0, 0, 2401, 1080)}, {"rpm_roi": (0, 0, 2400, 1081)},
    {"fuel_roi": (False, 0, 2, 2)}, {"fuel_roi": (0.0, 0, 2, 2)},
    {"rpm_roi": (0, 0, 2)}, {"rpm_roi": "0,0,2,2"},
])
def test_invalid_calibration_is_rejected(changes):
    with pytest.raises(ValueError):
        HudCalibration(**changes)


def test_calibration_accepts_numpy_integers_and_freezes_list_rois():
    calibration = HudCalibration(screen_width=np.int64(160), screen_height=np.int64(72),
                                 fuel_roi=[0, 0, 20, 20], rpm_roi=[30, 30, 50, 50])
    assert isinstance(calibration.screen_width, int)
    assert calibration.fuel_roi == (0, 0, 20, 20)
    assert isinstance(calibration.fuel_roi, tuple)


def test_pillow_input_is_converted_to_rgb(calibration):
    observation = HudObservationBuilder(calibration).reset(
        Image.new("L", (160, 72), 77), timestamp_seconds=0, sequence_id=0)
    assert all(np.all(value == 77) for value in observation.values())


def test_uninitialized_builder_rejects_observation_and_append(calibration):
    builder = HudObservationBuilder(calibration)
    assert builder.timestamps == ()
    assert builder.sequence_ids == ()
    assert builder.valid_frames == 0
    assert builder.hud_timestamp_seconds is None
    assert builder.hud_sequence_id is None
    with pytest.raises(RuntimeError, match="reset"):
        builder.observation()
    with pytest.raises(RuntimeError, match="reset"):
        builder.append(source(calibration), timestamp_seconds=0, sequence_id=0)


def test_wrong_object_types_are_rejected(calibration):
    with pytest.raises(TypeError, match="HudCalibration"):
        HudObservationBuilder({})
    with pytest.raises(TypeError, match="NumPy RGB array or Pillow"):
        HudObservationBuilder(calibration).reset("frame.png", timestamp_seconds=0, sequence_id=0)


def test_fresh_head_updates_every_native_frame_with_30_hz_scene_spacing(calibration):
    builder = FreshHeadHudObservationBuilder(calibration)
    builder.reset(source(calibration, 10), timestamp_seconds=0, sequence_id=0)
    for index in range(1, 14):
        observation = builder.append(source(calibration, 10 + index),
                                     timestamp_seconds=index / 60, sequence_id=index)
        if index < 6:
            assert builder.valid_frames < 4
            continue
        expected = (index - 6, index - 4, index - 2, index)
        assert builder.valid_frames == 4
        assert builder.sequence_ids == expected
        assert builder.timestamps == tuple(value / 60 for value in expected)
        assert np.allclose(np.diff(builder.timestamps), 1 / 30)
        assert builder.hud_sequence_id == index
        assert builder.hud_timestamp_seconds == index / 60
        assert np.array_equal(observation["screen"][:, 0, 0], np.repeat([10 + value for value in expected], 3))
        assert np.all(observation["fuel"] == np.array([11 + index, 12 + index, 13 + index])[:, None, None])
        assert np.all(observation["rpm"] == np.array([14 + index, 15 + index, 16 + index])[:, None, None])
        for name, shape in (("screen", SCREEN_SHAPE), ("fuel", FUEL_SHAPE), ("rpm", RPM_SHAPE)):
            assert observation[name].shape == shape and observation[name].dtype == np.uint8
            assert observation[name].flags.c_contiguous


def test_fresh_head_warmup_requires_full_horizon_not_four_fast_frames(calibration):
    builder = FreshHeadHudObservationBuilder(calibration)
    builder.reset(source(calibration), timestamp_seconds=0, sequence_id=0)
    assert builder.valid_frames == 1 and builder.sequence_ids == (0,) * 4
    for index, expected_count in enumerate((1, 2, 2, 3, 3, 4), start=1):
        builder.append(source(calibration), timestamp_seconds=index / 60, sequence_id=index)
        assert builder.valid_frames == expected_count
        assert len(set(builder.sequence_ids)) == expected_count
    assert builder.timestamps == (0, 2 / 60, 4 / 60, 6 / 60)


def test_fresh_head_missing_native_frame_selects_real_neighbor_without_faking_time(calibration):
    builder = FreshHeadHudObservationBuilder(calibration)
    builder.reset(source(calibration, 10), timestamp_seconds=0, sequence_id=0)
    for index in (1, 3, 4, 5, 6):
        builder.append(source(calibration, 10 + index), timestamp_seconds=index / 60, sequence_id=index)
    assert builder.valid_frames == 4
    # The missing frame at2/60 is replaced by the equidistant older real frame.
    assert builder.sequence_ids == (0, 1, 4, 6)
    assert builder.timestamps == (0, 1 / 60, 4 / 60, 6 / 60)
    assert all(a < b for a, b in zip(builder.timestamps, builder.timestamps[1:]))
    assert all(a < b for a, b in zip(builder.sequence_ids, builder.sequence_ids[1:]))


def test_fresh_head_selection_finds_unique_assignment_when_tolerance_windows_overlap(calibration):
    builder = FreshHeadHudObservationBuilder(calibration, nearest_tolerance_seconds=0.018)
    builder.reset(source(calibration), timestamp_seconds=0, sequence_id=0)
    for index, timestamp in enumerate((0.050, 0.084, 0.100), start=1):
        builder.append(source(calibration), timestamp_seconds=timestamp, sequence_id=index)
    # Greedily taking50ms for the66.7ms target would steal the only candidate
    # near33.3ms. The complete chronological assignment uses50ms then84ms.
    assert builder.valid_frames == 4
    assert builder.timestamps == (0, 0.050, 0.084, 0.100)
    assert builder.sequence_ids == (0, 1, 2, 3)


def test_fresh_head_uncovered_history_is_not_marked_ready(calibration):
    builder = FreshHeadHudObservationBuilder(calibration)
    builder.reset(source(calibration), timestamp_seconds=0, sequence_id=0)
    for index, timestamp in enumerate((1 / 60, 6 / 60, 7 / 60), start=1):
        builder.append(source(calibration), timestamp_seconds=timestamp, sequence_id=index)
    assert builder.valid_frames < 4
    assert builder.hud_timestamp_seconds == 7 / 60
    assert len(set(builder.sequence_ids)) == builder.valid_frames


def test_fresh_head_reset_copy_isolation_and_no_raw_frame_retention(calibration):
    builder = FreshHeadHudObservationBuilder(calibration)
    frame = source(calibration, 30)
    returned = builder.reset(frame, timestamp_seconds=100, sequence_id=100)
    expected = {name: value.copy() for name, value in returned.items()}
    frame[:] = 0
    for value in returned.values():
        value[:] = 0
    assert_equal_observations(builder.observation(), expected)
    for index in range(1, 8):
        builder.append(source(calibration, 30 + index), timestamp_seconds=100 + index / 60, sequence_id=100 + index)
    assert builder.valid_frames == 4
    returned = builder.observation()
    expected = {name: value.copy() for name, value in returned.items()}
    for value in returned.values():
        value[:] = 0
    assert_equal_observations(builder.observation(), expected)
    builder.reset(source(calibration, 90), timestamp_seconds=0, sequence_id=0)
    assert builder.valid_frames == 1
    assert builder.sequence_ids == (0,) * 4
    assert builder.timestamps == (0,) * 4
    assert builder.buffered_frames == 1
    assert np.all(builder.observation()["screen"][:, 0, 0] == 90)
    assert all(entry[2].shape == (3, 72, 160) for entry in builder._history)


def test_fresh_head_history_memory_is_bounded_even_when_intake_exceeds_capacity(calibration):
    builder = FreshHeadHudObservationBuilder(calibration, max_history_frames=8)
    builder.reset(source(calibration), timestamp_seconds=0, sequence_id=0)
    for index in range(1, 301):
        builder.append(source(calibration), timestamp_seconds=index / 1000, sequence_id=index)
        assert builder.buffered_frames <= 8
    assert builder.valid_frames < 4  # Eight1ms-spaced frames cannot supply100ms of history.
    assert sum(entry[2].nbytes for entry in builder._history) <= 8 * 3 * 72 * 160
    # After a new episode at the expected rate, retention follows the time
    # horizon instead of filling the larger configured32-scene bound.
    builder = FreshHeadHudObservationBuilder(calibration)
    builder.reset(source(calibration), timestamp_seconds=0, sequence_id=0)
    for index in range(1, 301):
        builder.append(source(calibration), timestamp_seconds=index / 60, sequence_id=index)
    assert builder.valid_frames == 4 and builder.buffered_frames <= 8


@pytest.mark.parametrize("method", ["append", "reset"])
@pytest.mark.parametrize("timestamp,sequence", [(float("nan"), 12), (float("inf"), 12),
                                                (True, 12), (12, True), (12, -1), (12, 1.5)])
def test_fresh_head_invalid_metadata_leaves_history_and_hud_unchanged(calibration, method, timestamp, sequence):
    builder = FreshHeadHudObservationBuilder(calibration)
    before = builder.reset(source(calibration), timestamp_seconds=10, sequence_id=10)
    with pytest.raises(ValueError):
        getattr(builder, method)(source(calibration, 99), timestamp_seconds=timestamp, sequence_id=sequence)
    assert_equal_observations(builder.observation(), before)
    assert builder.timestamps == (10,) * 4 and builder.sequence_ids == (10,) * 4
    assert builder.buffered_frames == builder.valid_frames == 1


@pytest.mark.parametrize("timestamp,sequence", [(10, 11), (9, 11), (11, 10), (11, 9)])
def test_fresh_head_rejects_duplicate_or_out_of_order_native_frames(calibration, timestamp, sequence):
    builder = FreshHeadHudObservationBuilder(calibration)
    before = builder.reset(source(calibration), timestamp_seconds=10, sequence_id=10)
    with pytest.raises(ValueError, match="strictly increase"):
        builder.append(source(calibration, 90), timestamp_seconds=timestamp, sequence_id=sequence)
    assert_equal_observations(builder.observation(), before)
    assert builder.hud_sequence_id == 10 and builder.hud_timestamp_seconds == 10


def test_fresh_head_bad_image_does_not_replace_metadata_or_history(calibration):
    builder = FreshHeadHudObservationBuilder(calibration)
    before = builder.reset(source(calibration), timestamp_seconds=10, sequence_id=10)
    with pytest.raises(ValueError, match="calibration"):
        builder.append(np.zeros((71, 160, 3), np.uint8), timestamp_seconds=11, sequence_id=11)
    assert_equal_observations(builder.observation(), before)
    assert builder.timestamps == (10,) * 4 and builder.buffered_frames == 1


@pytest.mark.parametrize("changes", [
    {"history_hz": 0}, {"history_hz": float("nan")}, {"history_hz": True},
    {"nearest_tolerance_seconds": -0.01}, {"nearest_tolerance_seconds": float("inf")},
    {"nearest_tolerance_seconds": True}, {"nearest_tolerance_seconds": 1 / 30},
    {"max_history_frames": 3}, {"max_history_frames": True}, {"max_history_frames": 8.5},
])
def test_fresh_head_invalid_temporal_configuration_is_rejected(calibration, changes):
    with pytest.raises(ValueError):
        FreshHeadHudObservationBuilder(calibration, **changes)


def test_fresh_head_uninitialized_state_and_explicit_zero_tolerance(calibration):
    builder = FreshHeadHudObservationBuilder(calibration, nearest_tolerance_seconds=0)
    assert builder.timestamps == builder.sequence_ids == ()
    assert builder.valid_frames == builder.buffered_frames == 0
    assert builder.hud_sequence_id is None and builder.hud_timestamp_seconds is None
    with pytest.raises(RuntimeError, match="reset"):
        builder.observation()
    with pytest.raises(RuntimeError, match="reset"):
        builder.append(source(calibration), timestamp_seconds=0, sequence_id=0)
    builder.reset(Image.new("L", (160, 72), 77), timestamp_seconds=0, sequence_id=0)
    for index in range(1, 7):
        result = builder.append(Image.new("L", (160, 72), 77), timestamp_seconds=index / 60, sequence_id=index)
    assert builder.valid_frames == 4
    assert all(np.all(value == 77) for value in result.values())


def test_fresh_head_large_clock_origin_preserves_exact_source_metadata(calibration):
    builder = FreshHeadHudObservationBuilder(calibration, nearest_tolerance_seconds=0)
    origin = 1_000_000.0
    builder.reset(source(calibration), timestamp_seconds=origin, sequence_id=0)
    for index in range(1, 7):
        builder.append(source(calibration), timestamp_seconds=origin + index / 60, sequence_id=index)
    assert builder.valid_frames == 4
    assert builder.timestamps == tuple(origin + index / 60 for index in (0, 2, 4, 6))


def test_fresh_head_pixels_match_default_builder_for_the_selected_actual_frames():
    calibration = HudCalibration(screen_width=320, screen_height=144,
                                 fuel_roi=(8, 4, 80, 24), rpm_roi=(140, 80, 210, 140))
    rng = np.random.default_rng(8)
    frames = [rng.integers(0, 256, (144, 320, 3), dtype=np.uint8) for _ in range(8)]
    builder = FreshHeadHudObservationBuilder(calibration)
    builder.reset(frames[0], timestamp_seconds=0, sequence_id=0)
    for index in range(1, 8):
        actual = builder.append(frames[index], timestamp_seconds=index / 60, sequence_id=index)
    assert builder.sequence_ids == (1, 3, 5, 7)
    reference = HudObservationBuilder(calibration)
    reference.reset(frames[1], timestamp_seconds=1 / 60, sequence_id=1)
    for index in (3, 5, 7):
        expected = reference.append(frames[index], timestamp_seconds=index / 60, sequence_id=index)
    assert_equal_observations(actual, expected)
