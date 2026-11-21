import threading
import time

import numpy as np
import pytest

from dawn_rl.stream_frames import ClockMappingError, ClockSample, LatestRgbFrameSource, SameHostClockMapper


def sample(at=10.0, *, wall_shift=0.0, span=0.0002):
    return ClockSample(990 + at + wall_shift, at, at + span)


def mapper(**kwargs):
    return SameHostClockMapper(sample(), source_uncertainty_seconds=0.001, **kwargs)


def source(**kwargs):
    return LatestRgbFrameSource(width=2, height=2, row_order=kwargs.pop("row_order", "top_down"),
                                clock_mapper=mapper(), **kwargs)


def publish(stream, seq=0, *, timestamp_us=None, received=None, **kwargs):
    at = 10.02 + seq / 30
    stream.publish_rgb(kwargs.pop("data", bytes([seq % 256] * 12)),
                       source_timestamp_us=timestamp_us if timestamp_us is not None else round((990 + at) * 1e6),
                       sequence_id=seq, episode_id=kwargs.pop("episode_id", 0),
                       gameplay=kwargs.pop("gameplay", True),
                       receipt=received if received is not None else sample(at + 0.01), **kwargs)


def test_clock_mapping_preserves_source_age_and_adds_conservative_uncertainty():
    clock = mapper()
    first = clock.map_timestamp(1_000_020_000, receipt=sample(10.08))
    delayed = clock.map_timestamp(1_000_020_000, receipt=sample(10.12))
    assert first == delayed == pytest.approx(10.017)
    assert 10.0802 - first > 0.06


def test_clock_mapping_does_not_hide_small_accepted_clock_movement():
    clock = mapper()
    original = clock.map_timestamp(1_000_020_000, receipt=sample(10.03))
    drifted = clock.map_timestamp(1_000_020_000, receipt=sample(10.04, wall_shift=0.001))
    assert original == drifted


@pytest.mark.parametrize("shift", [-1, -0.01, 0.01, 1])
def test_clock_steps_are_rejected(shift):
    with pytest.raises(ValueError, match="wall clock changed"):
        mapper().map_timestamp(1_000_020_000, receipt=sample(10.03, wall_shift=shift))


def test_receipt_interval_must_fit_conservative_clock_bounds():
    # An interval can overlap the old offset but still be too uncertain to
    # justify the advertised lower capture-time bound.
    with pytest.raises(ValueError, match="wall clock changed"):
        mapper().map_timestamp(1_000_020_000,
                               receipt=ClockSample(1000.033, 10.03, 10.034))


@pytest.mark.parametrize("receipt,expected_span,expected_low,expected_high", [
    # Both narrow offset bounds move: genuine clock movement evidence.
    (ClockSample(1012.003, 22.0, 22.000001), 0.000001, -0.003, -0.003),
    # A broad receipt bracket can trigger the same guard with constant offset.
    (ClockSample(1012.003, 22.0, 22.003001), 0.003001, -0.003, 0.0),
])
def test_clock_rejection_retains_evidence_distinguishing_movement_from_uncertainty(
        receipt, expected_span, expected_low, expected_high):
    anchor = ClockSample(1000.0, 10.0, 10.000001)
    clock = SameHostClockMapper(anchor, source_uncertainty_seconds=0.001)
    with pytest.raises(ClockMappingError, match="wall clock changed") as caught:
        clock.map_timestamp(1_011_980_000, receipt=receipt)
    assert caught.value.clock_diagnostics == pytest.approx({
        "anchor_span_seconds": 0.000001,
        "receipt_span_seconds": expected_span,
        "offset_low_change_seconds": expected_low,
        "offset_high_change_seconds": expected_high,
        "anchor_age_seconds": receipt.monotonic_after - anchor.monotonic_after,
    }, abs=1e-10)
    assert clock.anchor is anchor
    assert clock.max_offset_change_seconds == 0.002
    assert clock.max_sample_span_seconds == 0.005


@pytest.mark.parametrize("timestamp", [0, -1, True, 1.5, float("nan"), "1000020000"])
def test_source_timestamp_is_required_and_integral(timestamp):
    with pytest.raises(ValueError):
        mapper().map_timestamp(timestamp, receipt=sample(10.03))


def test_clock_rejects_future_or_pre_monotonic_origin_source_time():
    for timestamp in [1_001_000_000, 1]:
        with pytest.raises(ValueError, match="compatible monotonic clock"):
            mapper().map_timestamp(timestamp, receipt=sample(10.03))


def test_clock_rejects_bad_samples_and_excessive_sampling_uncertainty():
    with pytest.raises(ValueError):
        ClockSample(float("nan"), 10, 10.01)
    with pytest.raises(ValueError):
        ClockSample(1000, 10.01, 10)
    with pytest.raises(ValueError, match="excessive uncertainty"):
        SameHostClockMapper(sample(span=0.01), source_uncertainty_seconds=0.001)
    with pytest.raises(ValueError, match="excessive uncertainty"):
        mapper().map_timestamp(1_000_020_000, receipt=sample(10.03, span=0.01))
    with pytest.raises(ValueError, match="predates"):
        mapper().map_timestamp(1_000_020_000, receipt=sample(9.9))


def test_actual_clock_sample_brackets_local_wall_clock():
    value = ClockSample.now()
    assert value.monotonic_before <= value.monotonic_after <= time.monotonic()
    assert abs(value.unix_seconds - time.time()) < 1


@pytest.mark.parametrize("row_order", ["top_down", "bottom_up"])
def test_complete_rgb_decode_orientation_ownership_and_provenance(row_order):
    stream = source(row_order=row_order)
    raw = bytes(range(12))
    publish(stream, data=raw, episode_id=3, gameplay=False)
    packet = stream.read_latest(0)
    expected = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    if row_order == "bottom_up":
        expected = expected[::-1]
    np.testing.assert_array_equal(packet.pixels, expected)
    assert packet.pixels.flags.owndata
    assert packet.pixels.flags.c_contiguous
    assert not packet.pixels.flags.writeable
    assert packet.episode_id == 3
    assert packet.gameplay is False
    assert packet.sequence_id == 0
    assert packet.captured_at == pytest.approx(10.017)
    assert packet.received_at == pytest.approx(10.0302)
    packet.pixels.flags.writeable = True
    packet.pixels.fill(50)
    assert raw == bytes(range(12))


def test_producer_overwrites_backlog_and_reads_each_packet_only_once():
    stream = source()
    publish(stream, 0)
    publish(stream, 1)
    publish(stream, 4)
    assert stream.read_latest(0).sequence_id == 4
    assert stream.read_latest(0) is None
    publish(stream, 9)
    assert stream.read_latest(0).sequence_id == 9
    assert stream.read_latest(0) is None


@pytest.mark.parametrize("changes", [
    {"seq": 0},
    {"seq": 2, "timestamp_us": 1_000_020_000},
    {"seq": 2, "timestamp_us": 1_000_019_000},
    {"seq": 2, "episode_id": 0},
    {"seq": 2, "received": sample(10.025), "timestamp_us": 1_000_021_000},
])
def test_reordered_metadata_fails_closed_and_discards_old_pending_frame(changes):
    stream = source()
    publish(stream, 0, episode_id=1)
    arguments = {"seq": 2, "episode_id": 1, **changes}
    with pytest.raises(ValueError):
        publish(stream, **arguments)
    with pytest.raises(RuntimeError, match="stream failed"):
        stream.read_latest(0)
    with pytest.raises(RuntimeError, match="stream failed"):
        publish(stream, 10, episode_id=1)


def test_episode_increase_keeps_stream_provenance():
    stream = source()
    publish(stream, 4, episode_id=1)
    publish(stream, 9, episode_id=2)
    packet = stream.read_latest(0)
    assert (packet.sequence_id, packet.episode_id) == (9, 2)


def test_overwritten_non_gameplay_requires_new_episode_on_resume():
    stream = source()
    publish(stream, 0, episode_id=1)
    assert stream.read_latest(0).episode_id == 1
    publish(stream, 1, episode_id=1, gameplay=False)
    with pytest.raises(ValueError, match="new episode ID"):
        publish(stream, 2, episode_id=1, gameplay=True)
    with pytest.raises(RuntimeError, match="stream failed"):
        stream.read_latest(0)


def test_overwritten_non_gameplay_cannot_hide_history_reset():
    stream = source()
    publish(stream, 0, episode_id=1)
    assert stream.read_latest(0).episode_id == 1
    publish(stream, 1, episode_id=1, gameplay=False)
    publish(stream, 2, episode_id=1, gameplay=False)
    publish(stream, 3, episode_id=2, gameplay=True)
    packet = stream.read_latest(0)
    assert packet.gameplay is True
    assert packet.episode_id == 2
    assert packet.sequence_id == 3


@pytest.mark.parametrize("changes,exception", [
    ({"data": bytearray(12)}, TypeError),
    ({"data": memoryview(bytes(12))}, TypeError),
    ({"data": bytes(11)}, ValueError),
    ({"data": bytes(13)}, ValueError),
    ({"gameplay": 1}, ValueError),
    ({"episode_id": True}, ValueError),
    ({"seq": -1}, ValueError),
    ({"seq": True}, ValueError),
    ({"received": "now"}, TypeError),
])
def test_invalid_packets_cannot_leave_a_valid_looking_pending_frame(changes, exception):
    stream = source()
    publish(stream, 0)
    with pytest.raises(exception):
        publish(stream, **{"seq": 1, **changes})
    with pytest.raises(RuntimeError, match="stream failed"):
        stream.read_latest(0)


@pytest.mark.parametrize("kwargs", [
    {"width": 0}, {"height": -1}, {"width": True},
    {"width": 5000, "height": 5000}, {"row_order": "automatic"},
])
def test_invalid_stream_layouts_are_rejected(kwargs):
    arguments = dict(width=2, height=2, row_order="top_down", clock_mapper=mapper())
    with pytest.raises(ValueError):
        LatestRgbFrameSource(**{**arguments, **kwargs})


@pytest.mark.parametrize("timeout", [-1, True, float("inf"), float("nan"), "1"])
def test_read_timeout_must_be_finite_and_nonnegative(timeout):
    with pytest.raises(ValueError):
        source().read_latest(timeout)


def test_close_discards_pending_frame_is_idempotent_and_rejects_publish():
    stream = source()
    publish(stream)
    stream.close()
    stream.close()
    assert stream.read_latest(0) is None
    with pytest.raises(RuntimeError, match="closed"):
        publish(stream, 1)


@pytest.mark.parametrize("operation", ["close", "fail", "publish", "invalid_publish"])
def test_waiting_reader_wakes_promptly(operation):
    stream = source()
    ready = threading.Event()
    result = []

    def read():
        ready.set()
        try:
            result.append(stream.read_latest(30))
        except Exception as exc:
            result.append(exc)

    worker = threading.Thread(target=read, daemon=True)
    worker.start()
    assert ready.wait(1)
    if operation == "close":
        stream.close()
    elif operation == "fail":
        stream.fail(OSError("connection lost"))
    elif operation == "invalid_publish":
        with pytest.raises(ValueError):
            publish(stream, data=b"")
    else:
        publish(stream)
    worker.join(timeout=1)
    assert not worker.is_alive()
    assert len(result) == 1
    if operation in ("fail", "invalid_publish"):
        assert isinstance(result[0], RuntimeError)
    elif operation == "close":
        assert result[0] is None
    else:
        assert result[0].sequence_id == 0


def test_failure_discards_pending_frame_preserves_original_cause_after_close():
    stream = source()
    publish(stream)
    cause = OSError("stream disconnected")
    stream.fail(cause)
    stream.fail(OSError("secondary error"))
    stream.close()
    with pytest.raises(RuntimeError) as caught:
        stream.read_latest(0)
    assert caught.value.__cause__ is cause
