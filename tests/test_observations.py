import numpy as np
from PIL import Image
import pytest

from dawn_rl.observations import FrameStack


def rgb_frame(color=(20, 40, 60), *, height=9, width=20):
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:] = color
    return frame


def test_default_preprocessing_preserves_landscape_rgb_and_uint8():
    stack = FrameStack()
    observation = stack.reset(
        rgb_frame(height=1080, width=2400), timestamp_seconds=2.5, sequence_id=10,
    )

    assert observation.shape == (12, 72, 160)
    assert observation.dtype == np.uint8
    assert observation.flags.c_contiguous
    assert np.array_equal(observation[:, 0, 0], [20, 40, 60] * 4)
    assert np.array_equal(observation[:, -1, -1], [20, 40, 60] * 4)
    assert stack.timestamps == (2.5,) * 4
    assert stack.sequence_ids == (10,) * 4
    assert stack.valid_frames == 1


def test_letterbox_keeps_square_content_square_and_centres_it():
    stack = FrameStack(stack_size=1, width=12, height=6)
    observation = stack.reset(
        Image.new("RGB", (8, 8), "red"), timestamp_seconds=0.0, sequence_id=0,
    )

    assert np.all(observation[:, :, :3] == 0)
    assert np.all(observation[:, :, 9:] == 0)
    assert np.all(observation[0, :, 3:9] == 255)
    assert np.all(observation[1:, :, 3:9] == 0)


def test_pillow_grayscale_is_converted_to_rgb():
    stack = FrameStack(stack_size=1, width=4, height=4)
    observation = stack.reset(
        Image.new("L", (4, 4), 93), timestamp_seconds=0.0, sequence_id=0,
    )
    assert observation.shape == (3, 4, 4)
    assert np.all(observation == 93)


def test_frames_are_chronological_with_explicit_padding_and_sequence_gaps():
    stack = FrameStack(stack_size=3, width=20, height=9)
    stack.reset(rgb_frame((1, 2, 3)), timestamp_seconds=1.0, sequence_id=10)
    second = stack.append(rgb_frame((4, 5, 6)), timestamp_seconds=1.05, sequence_id=12)
    assert np.array_equal(second[:, 0, 0], [1, 2, 3, 1, 2, 3, 4, 5, 6])
    assert stack.valid_frames == 2

    stack.append(rgb_frame((7, 8, 9)), timestamp_seconds=1.1, sequence_id=14)
    fourth = stack.append(rgb_frame((10, 11, 12)), timestamp_seconds=1.15, sequence_id=16)
    assert np.array_equal(fourth[:, 0, 0], [4, 5, 6, 7, 8, 9, 10, 11, 12])
    assert stack.timestamps == (1.05, 1.1, 1.15)
    assert stack.sequence_ids == (12, 14, 16)
    assert stack.valid_frames == 3


def test_reset_clears_episode_history_and_allows_new_clock_origin():
    stack = FrameStack(stack_size=2, width=20, height=9)
    stack.reset(rgb_frame((1, 2, 3)), timestamp_seconds=100.0, sequence_id=100)
    stack.append(rgb_frame((4, 5, 6)), timestamp_seconds=101.0, sequence_id=101)
    observation = stack.reset(rgb_frame((9, 8, 7)), timestamp_seconds=0.0, sequence_id=0)

    assert np.array_equal(observation[:, 0, 0], [9, 8, 7] * 2)
    assert stack.timestamps == (0.0, 0.0)
    assert stack.sequence_ids == (0, 0)
    assert stack.valid_frames == 1


def test_input_and_returned_observations_cannot_mutate_buffer():
    stack = FrameStack(stack_size=1, width=20, height=9)
    frame = rgb_frame()
    first = stack.reset(frame, timestamp_seconds=0.0, sequence_id=0)
    frame[:] = 0
    first[:] = 0
    second = stack.observation()
    assert np.array_equal(second[:, 0, 0], [20, 40, 60])
    second[:] = 0
    assert np.array_equal(stack.observation()[:, 0, 0], [20, 40, 60])


@pytest.mark.parametrize("timestamp,sequence", [
    (10.0, 11), (9.0, 11), (11.0, 10), (11.0, 9),
    (float("nan"), 11), (float("inf"), 11), (True, 11), ("11", 11),
    (11.0, 11.5), (11.0, True), (11.0, -1), (11.0, "11"),
])
def test_invalid_append_metadata_leaves_history_unchanged(timestamp, sequence):
    stack = FrameStack()
    before = stack.reset(rgb_frame(), timestamp_seconds=10.0, sequence_id=10)
    with pytest.raises(ValueError):
        stack.append(rgb_frame((0, 0, 0)), timestamp_seconds=timestamp, sequence_id=sequence)

    assert np.array_equal(stack.observation(), before)
    assert stack.timestamps == (10.0,) * 4
    assert stack.sequence_ids == (10,) * 4
    assert stack.valid_frames == 1


def test_new_capture_with_equal_pixels_is_valid():
    stack = FrameStack()
    stack.reset(rgb_frame(), timestamp_seconds=0.0, sequence_id=0)
    stack.append(rgb_frame(), timestamp_seconds=0.05, sequence_id=1)
    assert stack.valid_frames == 2


@pytest.mark.parametrize("frame", [
    np.zeros((10, 10), dtype=np.uint8),
    np.zeros((10, 10, 4), dtype=np.uint8),
    np.zeros((10, 10, 3), dtype=np.float32),
    np.zeros((0, 10, 3), dtype=np.uint8),
    np.zeros((10, 0, 3), dtype=np.uint8),
    Image.new("RGB", (0, 10)),
])
def test_invalid_frame_shape_or_dtype_leaves_history_unchanged(frame):
    stack = FrameStack()
    before = stack.reset(rgb_frame(), timestamp_seconds=0.0, sequence_id=0)
    with pytest.raises(ValueError):
        stack.append(frame, timestamp_seconds=1.0, sequence_id=1)
    assert np.array_equal(stack.observation(), before)
    assert stack.valid_frames == 1


def test_wrong_frame_type_is_rejected():
    with pytest.raises(TypeError, match="NumPy RGB array or Pillow"):
        FrameStack().reset("screenshot.png", timestamp_seconds=0.0, sequence_id=0)


@pytest.mark.parametrize("name,value", [
    ("stack_size", 0), ("stack_size", True), ("stack_size", 2.5),
    ("width", -1), ("width", 160.0), ("height", False), ("height", float("nan")),
])
def test_configuration_requires_positive_integers(name, value):
    with pytest.raises(ValueError, match="positive integer"):
        FrameStack(**{name: value})


def test_numpy_scalar_metadata_and_dimensions_are_supported():
    stack = FrameStack(stack_size=np.int64(1), width=np.int64(20), height=np.int64(9))
    stack.reset(rgb_frame(), timestamp_seconds=np.float64(1.5), sequence_id=np.int64(5))
    assert stack.timestamps == (1.5,)
    assert stack.sequence_ids == (5,)


def test_uninitialised_stack_has_no_history_and_cannot_yield_observations():
    stack = FrameStack()
    assert stack.timestamps == ()
    assert stack.sequence_ids == ()
    assert stack.valid_frames == 0
    with pytest.raises(RuntimeError, match="reset"):
        stack.observation()
    with pytest.raises(RuntimeError, match="reset"):
        stack.append(rgb_frame(), timestamp_seconds=0.0, sequence_id=0)
