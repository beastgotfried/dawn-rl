"""Transport tests use a local protocol fake, never an Android device."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import ctypes
import json
from types import SimpleNamespace
import threading
import time

import numpy as np
import pytest

grpc = pytest.importorskip("grpc")
pytest.importorskip("google.protobuf")
from google.protobuf.empty_pb2 import Empty

from dawn_rl.emulator_proto import Image, ImageFormat, RGB888, SERVICE, TouchEvent
from dawn_rl.emulator_stream import (
    EmulatorStreamConfig, EmulatorStreamTransport, FrameDecoder, HeldPedals, native_touch_point,
    validate_stream_image_format, _stream_failure_details, sanitize_stream_failure, _STREAM_FAILURE_BYTES,
)
from dawn_rl.hcr import HCRAction
from dawn_rl.stream_frames import ClockMappingError, ClockSample


def config(**kwargs):
    return EmulatorStreamConfig("127.0.0.1:12345", "bottom_up", 0.001,
                                width=4, height=2, **kwargs)


def diagnostic_transport():
    """Construct only the local lifecycle stores read by diagnostics."""
    transport = EmulatorStreamTransport.__new__(EmulatorStreamTransport)
    transport._close_requested = False
    transport._thread_qos = {}
    transport._shared = SimpleNamespace(receive_diagnostics=lambda: {}, capture_trace=None)
    return transport


def test_capture_trace_is_opt_in_and_requires_a_boolean():
    import multiprocessing as mp
    from dawn_rl.emulator_stream import _SharedFrame

    assert config().diagnostic_trace is False
    for invalid in (0, 1, "true", None):
        with pytest.raises(ValueError, match="boolean"):
            config(diagnostic_trace=invalid)
    shared = _SharedFrame(mp.get_context("spawn"), 4, 2)
    try:
        assert shared.capture_trace is None
    finally:
        shared.ready.close()


def test_capture_trace_wraps_coherently_and_does_not_relabel_next_message():
    import multiprocessing as mp
    from dawn_rl.emulator_stream import _CaptureTrace, RawFrame

    trace = _CaptureTrace(mp.get_context("spawn"), capacity=3)
    message = wire_frame(seq=17)
    frame = RawFrame(np.zeros((2, 4, 3), dtype=np.uint8), 10.0, 10.01, 17)
    trace.record("deserialize_end", message=message, at=10.009)
    trace.record("decode_end", message=message, frame=frame, at=10.02)
    trace.record("publish_end", message=message, frame=frame, at=10.03)
    trace.record("next_enter", at=10.04)
    snapshot = trace.snapshot()
    assert snapshot["recorded_events"] == 4
    assert snapshot["retained_events"] == 3 and snapshot["overwritten_events"] == 1
    assert snapshot["dropped_events_lower_bound"] == 0 and snapshot["drop_count_exact"]
    assert [entry["ordinal"] for entry in snapshot["entries"]] == [1, 2, 3]
    assert snapshot["retained_first_monotonic_at"] == 10.02
    assert snapshot["retained_last_monotonic_at"] == 10.04
    decoded, published, pending = snapshot["entries"]
    assert decoded["source_sequence_id"] == published["source_sequence_id"] == 17
    assert decoded["captured_at"] == 10.0 and decoded["source_metadata_validated"]
    assert decoded["source_timestamp_us"] == message.timestampUs
    assert "source_sequence_id" not in pending and "source_timestamp_us" not in pending
    assert "captured_at" not in pending and not pending["source_metadata_validated"]
    assert pending["native_thread_id"] == threading.get_native_id()
    assert pending["calling_thread_cpu_seconds"] >= decoded["calling_thread_cpu_seconds"]


def test_capture_trace_drops_contention_without_waiting_or_touching_frame_locks():
    import multiprocessing as mp
    from dawn_rl.emulator_stream import _CaptureTrace

    trace = _CaptureTrace(mp.get_context("spawn"), capacity=2)
    assert trace.lock.acquire(block=False)
    try:
        trace.record("next_enter", at=1.0)
        unavailable = trace.snapshot()
        assert unavailable["available"] is False
        assert unavailable["reason"] == "trace_lock_busy"
    finally:
        trace.lock.release()
    snapshot = trace.snapshot()
    assert snapshot["recorded_events"] == 0
    assert snapshot["retained_first_monotonic_at"] is None
    assert snapshot["retained_last_monotonic_at"] is None
    assert snapshot["dropped_events_lower_bound"] == 1
    assert snapshot["drop_count_exact"] is True
    assert trace.drop_lock.acquire(block=False)
    try:
        trace.record("unknown-stage")
    finally:
        trace.drop_lock.release()
    assert trace.summary()["drop_count_exact"] is False


def test_capture_trace_rejects_arbitrary_metadata_without_serializing_it():
    import multiprocessing as mp
    from dawn_rl.emulator_stream import _CaptureTrace

    trace = _CaptureTrace(mp.get_context("spawn"), capacity=8)
    private = SimpleNamespace(seq="private-session-token", timestampUs=100)
    trace.record("deserialize_end", message=private)
    trace.record("private-session-token")
    trace.record(["private-session-token"])
    trace.record("next_enter", at=float("nan"))
    trace.record("deserialize_enter", at=1.0)
    trace.record("deserialize_end", message=wire_frame(seq=0), at=1.01)
    snapshot = trace.snapshot()
    assert snapshot["dropped_events_lower_bound"] == 4
    assert len(snapshot["entries"]) == 2
    assert snapshot["entries"][1]["source_sequence_id"] == 0
    assert not snapshot["entries"][1]["source_metadata_validated"]
    assert "private-session-token" not in json.dumps(snapshot)


def wire_frame(seq=0, timestamp=1_001_000_000, data=None):
    return Image(format=ImageFormat(format=RGB888, width=4, height=2),
                 image=data if data is not None else bytes(range(24)),
                 seq=seq, timestampUs=timestamp)


def test_wire_field_numbers_match_shipped_protocol():
    assert {f.name: f.number for f in Image.DESCRIPTOR.fields} == {
        "format": 1, "width": 2, "height": 3, "image": 4, "seq": 5, "timestampUs": 6}
    assert ImageFormat(format=2, width=4, height=2).SerializeToString() == b"\x08\x02\x18\x04\x20\x02"
    touch = TouchEvent()
    touch.touches.add(x=10, y=20, identifier=1, pressure=1)
    assert TouchEvent.FromString(touch.SerializeToString()).touches[0].identifier == 1


@pytest.mark.parametrize("endpoint", ["10.0.0.1:8554", "https://localhost:8554", "localhost", "localhost:0", "[::1]:99999"])
def test_endpoint_must_be_explicit_loopback(endpoint):
    with pytest.raises(ValueError, match="loopback"):
        replace(config(), endpoint=endpoint)


def test_credentials_not_exposed_in_config_repr():
    assert "secret" not in repr(replace(config(), authorization="Bearer secret", tls_root_certificates=b"secret"))


def test_slower_decision_profile_keeps_an_explicit_bounded_source_lease():
    assert config().max_action_age_seconds == .1
    assert config(max_action_age_seconds=.2).max_action_age_seconds == .2
    assert config(max_action_age_seconds=.25).max_action_age_seconds == .25
    with pytest.raises(ValueError, match="250 ms"):
        config(max_action_age_seconds=.25001)


@pytest.mark.parametrize("code,expected", [
    (b"frame_stream_failed", "frame_stream_failed"),
    (b"bridge_release_unconfirmed", "bridge_release_unconfirmed"),
    (b"private-session-token", "unknown_transport_failure"),
    (b"\xffprivate-session-token", "unknown_transport_failure"),
])
def test_failure_diagnostics_are_safe_without_live_workers_or_device_calls(code, expected):
    transport = diagnostic_transport()
    transport._closed = False
    transport._error = None
    transport._errors = SimpleNamespace(value=code)
    transport._stop = SimpleNamespace(is_set=lambda: True)
    transport._bridge = SimpleNamespace(is_alive=lambda: False)
    transport._guardian = SimpleNamespace(is_alive=lambda: True)
    diagnostics = transport.diagnostics()
    assert diagnostics == {"failure_code": expected, "closed": False, "stop_requested": True,
                           "close_requested": False, "bridge_alive": False, "guardian_alive": True,
                           "thread_qos": {}, "receive_progress": {}}
    with pytest.raises(RuntimeError, match=expected) as failed:
        transport._check()
    assert "private-session-token" not in str(failed.value)
    transport._closed = True
    assert transport.diagnostics()["failure_code"] == expected
    assert transport.diagnostics()["closed"] is True


def test_clean_close_is_not_misreported_as_worker_failure():
    transport = diagnostic_transport()
    transport._closed, transport._error = True, None
    transport._errors = SimpleNamespace(value=b"")
    transport._stop = SimpleNamespace(is_set=lambda: True)
    transport._bridge = transport._guardian = SimpleNamespace(is_alive=lambda: False)
    assert transport.diagnostics()["failure_code"] is None
    transport._closed = False
    assert transport.diagnostics()["failure_code"] == "worker_stopped"


@pytest.mark.parametrize("error,reason", [
    (ValueError("host wall clock changed; restart stream and history"), "clock_offset_changed"),
    (ValueError("clock sample has excessive uncertainty"), "clock_sample_uncertain"),
    (ValueError("source sequence and timestamp must increase"), "source_order_invalid"),
    (ValueError("source rotation changed or differs from calibration"), "rotation_changed"),
    (ValueError("RGB888 frame has an invalid complete-payload length"), "payload_length_invalid"),
    (ValueError("stream image format or geometry changed"), "geometry_changed"),
    (ValueError("receipt predates clock anchor"), "receipt_before_anchor"),
    (ValueError("source timestamp is outside the compatible monotonic clock range"),
     "source_timestamp_out_of_range"),
    (ValueError("source timestamp must be an integer >= 1"), "source_timestamp_invalid"),
    (RuntimeError("shared frame lock unavailable"), "shared_frame_lock_timeout"),
    (ValueError("private-session-token"), "unknown_exception"),
    (RuntimeError("host wall clock changed; restart stream and history"), "unknown_exception"),
])
def test_stream_failure_only_maps_fixed_typed_validation_messages(error, reason):
    details = _stream_failure_details("decode", error)
    assert details == {"stage": "decode", "reason": reason}
    assert "private-session-token" not in json.dumps(details)


def test_stream_failure_never_stringifies_an_unknown_exception_or_rpc_metadata():
    class PrivateError(Exception):
        def __str__(self):
            raise AssertionError("must not stringify exception")

    class UnknownRpc(grpc.RpcError):
        def code(self):
            return "private-session-token"

        def details(self):
            raise AssertionError("must not inspect RPC details")

    assert _stream_failure_details("publish", PrivateError("private-session-token")) == {
        "stage": "publish", "reason": "unknown_exception"}
    assert _stream_failure_details("receive", UnknownRpc()) == {
        "stage": "receive", "reason": "grpc_error"}


def test_stream_failure_sanitizer_drops_unknown_fields_and_non_enums():
    assert sanitize_stream_failure({"stage": "private-session-token", "reason": "grpc_error"}) is None
    assert sanitize_stream_failure(["private-session-token"]) is None
    assert sanitize_stream_failure({"stage": "receive", "reason": "private-session-token",
                                    "grpc_status": "UNAVAILABLE", "error": "private-session-token"}) == {
        "stage": "receive", "reason": "unknown_exception"}
    assert sanitize_stream_failure({"stage": "receive", "reason": "grpc_error",
                                    "grpc_status": "private-session-token"}) == {
        "stage": "receive", "reason": "grpc_error"}
    assert sanitize_stream_failure({"stage": "decode", "reason": []}) == {
        "stage": "decode", "reason": "unknown_exception"}


def clock_diagnostics():
    return {"anchor_span_seconds": 0.000001, "receipt_span_seconds": 0.003001,
            "offset_low_change_seconds": -0.003, "offset_high_change_seconds": 0.0,
            "anchor_age_seconds": 12.003}


def test_actual_clock_failure_crosses_shared_diagnostics_without_arbitrary_text():
    decoder = FrameDecoder(config(), anchor=ClockSample(1000, 10, 10.000001))
    with pytest.raises(ClockMappingError) as caught:
        decoder.decode(wire_frame(), receipt=ClockSample(1001.013, 11.01, 11.010001))
    assert decoder._last is None
    caught.value.clock_diagnostics["secret"] = "private-session-token"
    details = _stream_failure_details("decode", caught.value)
    assert details["reason"] == "clock_offset_changed"
    assert set(details["clock"]) == set(clock_diagnostics())
    assert details["clock"]["offset_low_change_seconds"] == pytest.approx(-0.003)
    assert "private-session-token" not in json.dumps(details)
    transport = diagnostic_transport()
    transport._closed, transport._error = True, None
    transport._errors = SimpleNamespace(value=b"frame_stream_failed")
    transport._stop = SimpleNamespace(is_set=lambda: True)
    transport._bridge = transport._guardian = SimpleNamespace(is_alive=lambda: False)
    transport._stream_failure = ctypes.create_string_buffer(_STREAM_FAILURE_BYTES)
    transport._stream_failure.value = json.dumps(details).encode("ascii")
    assert transport.diagnostics()["stream_failure"] == details


@pytest.mark.parametrize("field,bad", [
    ("anchor_age_seconds", True), ("anchor_age_seconds", float("nan")),
    ("offset_low_change_seconds", float("inf")),
    ("receipt_span_seconds", -0.001), ("anchor_span_seconds", "private-session-token"),
    ("anchor_age_seconds", 10 ** 1000),
])
def test_clock_diagnostics_require_all_finite_numeric_fields(field, bad):
    clock = clock_diagnostics()
    clock[field] = bad
    assert sanitize_stream_failure({"stage": "decode", "reason": "clock_offset_changed",
                                    "clock": clock}) == {
        "stage": "decode", "reason": "clock_offset_changed"}


def test_clock_diagnostics_are_allowlisted_and_fit_shared_failure_buffer():
    clock = {key: 1.7976931348623157e308 for key in clock_diagnostics()}
    clock["offset_low_change_seconds"] *= -1
    clock["secret"] = "private-session-token"
    clean = sanitize_stream_failure({"stage": "decode", "reason": "clock_offset_changed",
                                     "clock": clock})
    assert set(clean["clock"]) == set(clock_diagnostics())
    assert len(json.dumps(clean).encode("ascii")) < _STREAM_FAILURE_BYTES
    assert "private-session-token" not in json.dumps(clean)
    assert "clock" not in sanitize_stream_failure({"stage": "decode", "reason": "geometry_changed",
                                                   "clock": clock})


def test_decoder_uses_source_clock_and_explicit_row_order():
    decoder = FrameDecoder(config(), anchor=ClockSample(1000, 10, 10.001))
    raw = decoder.decode(wire_frame(), receipt=ClockSample(1001.01, 11.01, 11.011))
    assert raw.sequence_id == 0
    assert raw.captured_at == pytest.approx(10.997)
    assert raw.received_at == 11.011
    np.testing.assert_array_equal(raw.pixels[0].reshape(-1), np.arange(12, 24))
    assert not raw.pixels.flags.writeable
    assert raw.pixels.flags.c_contiguous


def test_rotated_source_geometry_matches_portrait_emulator_stream():
    cfg = replace(config(), width=4, height=2, rotate_quarter_turns=1, expected_rotation=0)
    message = wire_frame()
    message.format.width = 2
    message.format.height = 4
    message.format.rotation.rotation = 0
    validate_stream_image_format(cfg, message.format)
    with pytest.raises(ValueError, match="geometry"):
        validate_stream_image_format(config(), message.format)


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_explicit_native_frame_rotation_and_inverse_touch_mapping(turns):
    cfg = replace(config(), row_order="top_down", rotate_quarter_turns=turns,
                  touch_rotation_quarter_turns=turns, display_width=4, display_height=2,
                  accelerate=(3, 1), brake_reverse=(0, 1))
    width, height = (2, 4) if turns % 2 else (4, 2)
    raw_pixels = np.arange(24, dtype=np.uint8).reshape(height, width, 3)
    msg = wire_frame(data=raw_pixels.tobytes())
    msg.format.width, msg.format.height = width, height
    result = FrameDecoder(cfg, anchor=ClockSample(1000, 10, 10.001)).decode(
        msg, receipt=ClockSample(1001.01, 11.01, 11.011))
    expected = np.rot90(raw_pixels, turns)
    np.testing.assert_array_equal(result.pixels, expected)
    assert result.pixels.shape == (2, 4, 3)
    for y in range(2):
        for x in range(4):
            natural_x, natural_y = native_touch_point(cfg, x, y)
            np.testing.assert_array_equal(raw_pixels[natural_y, natural_x], expected[y, x])


@pytest.mark.parametrize("bad", [-1, 4, True, 1.5])
def test_invalid_native_rotation_is_rejected(bad):
    for field in ("rotate_quarter_turns", "touch_rotation_quarter_turns"):
        with pytest.raises(ValueError, match=field):
            replace(config(), **{field: bad})


@pytest.mark.parametrize("change", ["duplicate", "backward_timestamp", "future_clock", "wrong_geometry", "missing_pixels", "wrong_format", "rotation"])
def test_decoder_rejects_bad_or_replayed_sources(change):
    decoder = FrameDecoder(config(), anchor=ClockSample(1000, 10, 10.001))
    decoder.decode(wire_frame(seq=10), receipt=ClockSample(1001.01, 11.01, 11.011))
    msg = wire_frame(seq=11, timestamp=1_001_020_000)
    if change == "duplicate":
        msg.seq = 10
    elif change == "backward_timestamp":
        msg.timestampUs = 1_000_000_000
    elif change == "future_clock":
        msg.timestampUs = 1_002_000_000
    elif change == "wrong_geometry":
        msg.format.width = 8
    elif change == "missing_pixels":
        msg.image = b""
    elif change == "wrong_format":
        msg.format.format = 0
    elif change == "rotation":
        msg.format.rotation.rotation = 1
    with pytest.raises(ValueError):
        decoder.decode(msg, receipt=ClockSample(1001.03, 11.03, 11.031))


class FakeTouch:
    def __init__(self):
        self.events = []
        self.fail_next = False

    def release_all(self):
        self.events.append("release")

    def touch(self, events):
        self.events.append(events)
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("lost acknowledgement")


def test_held_pedal_refresh_does_not_retap_and_switch_releases_first():
    now = [10.0]
    client = FakeTouch()
    pedals = HeldPedals(client, config(), clock=lambda: now[0])
    for seq in range(3):
        now[0] = 10 + seq * .02
        result = pedals.apply(HCRAction.ACCELERATE, expires_at=now[0] + .08,
                              source_sequence_id=seq, source_captured_at=now[0] - .01)
        assert result["accepted"] and result["acknowledgement"] == "scheduling"
    assert client.events.count([(0, 2140, 880, 1)]) == 1
    pedals.apply(HCRAction.BRAKE_REVERSE, expires_at=now[0] + .08,
                 source_sequence_id=3, source_captured_at=now[0] - .01)
    assert client.events[-2:] == ["release", [(1, 388, 880, 1)]]
    now[0] += .081
    pedals.tick()
    assert client.events[-1] == "release"
    assert pedals.action == HCRAction.COAST
    assert pedals.lease_expirations == 1


def test_expired_repeated_and_unknown_age_commands_release():
    now = [10.0]
    client = FakeTouch()
    pedals = HeldPedals(client, config(), clock=lambda: now[0])
    good = dict(expires_at=10.08, source_sequence_id=5, source_captured_at=9.99)
    assert pedals.apply(HCRAction.ACCELERATE, **good)["accepted"]
    assert not pedals.apply(HCRAction.ACCELERATE, **good)["accepted"]
    assert pedals.action == HCRAction.COAST
    for expiry, captured in [(9.99, 9.98), (10.5, 10), (10.08, 10.01)]:
        assert not pedals.apply(HCRAction.ACCELERATE, expires_at=expiry,
                                source_sequence_id=6, source_captured_at=captured)["accepted"]


def test_lost_touch_ack_and_menu_tap_release_every_contact():
    client = FakeTouch()
    pedals = HeldPedals(client, config(), clock=lambda: 10)
    client.fail_next = True
    with pytest.raises(RuntimeError, match="lost acknowledgement"):
        pedals.apply(HCRAction.ACCELERATE, expires_at=10.08,
                     source_sequence_id=1, source_captured_at=9.99)
    assert client.events[-1] == "release"
    pedals.tap(123, 456)
    assert client.events[-3:] == [[(2, 123, 456, 1)], [(2, 123, 456, 0)], "release"]


class FakeController:
    def __init__(self):
        self.stream_calls = 0
        self.touches = []
        self.stop = threading.Event()
        self.pause_stream = threading.Event()
        self.drop_stream = threading.Event()
        self.stream_error = None
        self.invalid_geometry = False
        self.server = grpc.server(ThreadPoolExecutor(max_workers=8))
        handlers = {
            "streamScreenshot": grpc.unary_stream_rpc_method_handler(
                self.frames, request_deserializer=ImageFormat.FromString,
                response_serializer=Image.SerializeToString),
            "sendTouch": grpc.unary_unary_rpc_method_handler(
                self.touch, request_deserializer=TouchEvent.FromString,
                response_serializer=Empty.SerializeToString),
        }
        self.server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(SERVICE.strip("/"), handlers),))
        self.port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()

    def frames(self, request, context):
        self.stream_calls += 1
        assert request.format == RGB888
        seq = 0
        while not self.stop.is_set() and context.is_active() and not self.drop_stream.is_set():
            if self.stream_error is not None:
                context.abort(self.stream_error, "private-session-token")
            if not self.pause_stream.is_set():
                frame = Image(format=request, image=bytes([seq % 256]) * (request.width * request.height * 3),
                              seq=seq, timestampUs=time.time_ns() // 1000)
                if self.invalid_geometry:
                    frame.format.width += 1
                yield frame
                seq += 1
            self.stop.wait(.01)

    def touch(self, event, context):
        self.touches.append((time.monotonic(), [(v.identifier, v.x, v.y, v.pressure) for v in event.touches]))
        return Empty()

    def close(self):
        self.stop.set()
        self.server.stop(0).wait(timeout=2)


@pytest.fixture
def service():
    server = FakeController()
    try:
        yield server
    finally:
        server.close()


def transport_for(service):
    return EmulatorStreamTransport(replace(config(), endpoint=f"127.0.0.1:{service.port}",
                                           guardian_timeout_seconds=.07))


def wait_until(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("condition did not arrive before timeout")
        time.sleep(.01)


def test_real_grpc_stream_and_ipc_return_latest_complete_frame(service):
    with transport_for(service) as transport:
        first = transport.read_latest(2)
        assert first is not None
        time.sleep(.09)  # Consumer falls behind; transport must overwrite, not queue.
        second = transport.read_latest(2)
        assert second.sequence_id > first.sequence_id + 1
        assert np.all(second.pixels == second.sequence_id % 256)
        assert second.captured_at <= second.received_at <= time.monotonic()
        assert service.stream_calls == 1
        assert transport.safety_capabilities["continuous_frame_stream"]
        assert not transport.safety_capabilities["effective_input_timing_verified"]


def test_capture_trace_real_grpc_wait_and_recovery_survive_close(service):
    transport = EmulatorStreamTransport(replace(config(), endpoint=f"127.0.0.1:{service.port}",
                                                guardian_timeout_seconds=.07, diagnostic_trace=True))
    try:
        first = transport.read_latest(2)
        service.pause_stream.set()
        time.sleep(.12)
        resumed_at = time.monotonic()
        service.pause_stream.clear()
        deadline = resumed_at + 2
        recovered = transport.read_latest(2)
        while recovered.captured_at < resumed_at:
            assert time.monotonic() < deadline
            recovered = transport.read_latest(2)
        assert recovered.sequence_id > first.sequence_id
        summary = transport.diagnostics()["capture_trace_summary"]
        assert summary["enabled"] and "entries" not in summary
    finally:
        service.pause_stream.clear()
        transport.close()
    trace = transport.capture_trace_snapshot()
    assert trace["available"] and trace["recorded_events"] > 0
    stages = {row["stage"] for row in trace["entries"]}
    assert stages == {"next_enter", "deserialize_enter", "deserialize_end", "iterator_return",
                      "decode_enter", "decode_end", "publish_enter", "publish_end", "receive_stopped"}
    nexts = [row for row in trace["entries"] if row["stage"] == "next_enter"]
    assert all("source_sequence_id" not in row for row in nexts)
    entries = trace["entries"]
    waits = [right["monotonic_at"] - left["monotonic_at"]
             for left, right in zip(entries, entries[1:])
             if left["stage"] == "next_enter" and right["stage"] == "deserialize_enter"]
    assert max(waits) >= .05
    assert any(row.get("source_sequence_id") == recovered.sequence_id
               and row["stage"] == "publish_end" for row in entries)
    assert transport.diagnostics()["bridge_alive"] is False
    assert transport.diagnostics()["guardian_alive"] is False
    assert "private-session-token" not in json.dumps(trace)


def test_bridge_holds_then_expires_while_learner_stops_sending(service):
    with transport_for(service) as transport:
        frame = transport.read_latest(2)
        receipt = transport.apply(HCRAction.ACCELERATE, expires_at=frame.captured_at + .1,
                                  source_sequence_id=frame.sequence_id)
        assert receipt["accepted"] and receipt["applied_action"] == 1
        wait_until(lambda: any(any(v[3] == 1 for v in touches) for _, touches in service.touches))
        press_index = next(i for i, (_, contacts) in enumerate(service.touches) if any(v[3] == 1 for v in contacts))
        wait_until(lambda: len(service.touches) > press_index + 1)
        assert all(v[3] == 0 for v in service.touches[press_index + 1][1])
        assert transport._bridge.is_alive()
        assert transport._guardian.is_alive()


def test_unknown_source_rejected_and_stream_end_fails_closed(service):
    with transport_for(service) as transport:
        frame = transport.read_latest(2)
        receipt = transport.apply(HCRAction.ACCELERATE, expires_at=frame.captured_at + .1,
                                  source_sequence_id=frame.sequence_id + 100000)
        assert not receipt["accepted"]
        service.drop_stream.set()
        wait_until(lambda: transport._stop.is_set())
        with pytest.raises(RuntimeError, match="failed"):
            transport.read_latest(.1)


@pytest.mark.parametrize("failure,expected", [
    ("rpc", {"stage": "receive", "reason": "grpc_error", "grpc_status": "UNAVAILABLE"}),
    ("decode", {"stage": "decode", "reason": "geometry_changed"}),
    ("publish", {"stage": "publish", "reason": "shared_frame_lock_timeout"}),
])
def test_stream_failure_retains_safe_stage_and_reason_after_cleanup(service, failure, expected):
    transport = transport_for(service)
    lock_held = False
    try:
        transport.read_latest(2)
        if failure == "rpc":
            service.stream_error = grpc.StatusCode.UNAVAILABLE
        elif failure == "decode":
            service.invalid_geometry = True
        else:
            assert transport._shared.lock.acquire(timeout=1)
            lock_held = True
        wait_until(lambda: transport._stop.is_set())
        diagnostics = transport.diagnostics()
        assert diagnostics["failure_code"] == "frame_stream_failed"
        assert diagnostics["stream_failure"] == expected
        assert "private-session-token" not in json.dumps(diagnostics)
        with pytest.raises(RuntimeError, match="frame_stream_failed"):
            transport.read_latest(.1)
    finally:
        if lock_held:
            transport._shared.lock.release()
        transport.close()
    # Cancellation, worker exit, and cleanup must not replace the first error.
    assert transport.diagnostics()["failure_code"] == "frame_stream_failed"
    assert transport.diagnostics()["stream_failure"] == expected


def test_bridge_process_death_triggers_independent_release(service):
    transport = transport_for(service)
    try:
        frame = transport.read_latest(2)
        receipt = transport.apply(HCRAction.ACCELERATE, expires_at=frame.captured_at + .1,
                                  source_sequence_id=frame.sequence_id)
        assert receipt["accepted"]
        count = len(service.touches)
        transport._bridge.kill()
        transport._bridge.join(timeout=2)
        wait_until(lambda: len(service.touches) > count)
        assert all(v[3] == 0 for v in service.touches[-1][1])
        with pytest.raises(RuntimeError):
            transport.read_latest(.1)
    finally:
        transport.close()


def test_release_guard_process_death_stops_bridge_and_releases(service):
    transport = transport_for(service)
    try:
        transport.read_latest(2)
        count = len(service.touches)
        transport._guardian.kill()
        transport._guardian.join(timeout=2)
        wait_until(lambda: len(service.touches) > count)
        assert all(v[3] == 0 for v in service.touches[-1][1])
        wait_until(lambda: transport._stop.is_set())
    finally:
        transport.close()


def test_learner_command_connection_loss_releases_and_stops_bridge(service):
    transport = transport_for(service)
    try:
        frame = transport.read_latest(2)
        receipt = transport.apply(HCRAction.ACCELERATE, expires_at=frame.captured_at + .1,
                                  source_sequence_id=frame.sequence_id)
        assert receipt["accepted"]
        count = len(service.touches)
        # Closing this endpoint is the exact EOF observed when the learner exits.
        transport._command.close()
        wait_until(lambda: len(service.touches) > count)
        assert all(v[3] == 0 for v in service.touches[-1][1])
        wait_until(lambda: transport._stop.is_set())
    finally:
        transport.close()
