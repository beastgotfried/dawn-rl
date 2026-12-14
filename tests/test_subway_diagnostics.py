"""Offline tests for non-blocking Subway diagnostic sinks."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import dawn_rl.subway.runner as runner_module
from dawn_rl.subway.config import SubwayEnvConfig
from dawn_rl.subway.features import LaneFeatureSummary
from dawn_rl.subway.overlay import SubwayOverlayClient
from dawn_rl.subway.runner import SubwayLiveRuntime


def _summary() -> LaneFeatureSummary:
    return LaneFeatureSummary(
        lane_probs=(0.0, 1.0, 0.0),
        estimated_lane=1,
        visual_confident=False,
        guard_close=0.0,
        grid=np.zeros((3, 6, 4), dtype=np.float32),
    )


def _overlay_kwargs() -> dict:
    return {
        "action_probs": [1.0, 0.0, 0.0, 0.0, 0.0],
        "current_lane": 1,
        "chosen_action": 0,
        "value_estimate": 0.0,
        "tag": "TEST",
        "action_mask": [True] * 5,
    }


class _FakeStream:
    def __init__(self) -> None:
        self.rgb = np.zeros((1200, 540, 3), dtype=np.uint8)
        self.stack = np.zeros((12, 120, 84), dtype=np.uint8)
        self.actions: list[int] = []
        self.latest_calls = 0
        self.started = False

    def start(self) -> None:
        self.started = True

    def latest(self):
        self.latest_calls += 1
        return SimpleNamespace(rgb=self.rgb), self.stack

    def dispatch_action(self, action: int) -> None:
        self.actions.append(int(action))


def test_vision_write_does_not_block_action_dispatch(tmp_path, monkeypatch) -> None:
    started = threading.Event()
    release = threading.Event()

    def slow_write(*_args, **_kwargs) -> None:
        assert threading.current_thread() is not threading.main_thread()
        started.set()
        release.wait(5.0)

    monkeypatch.setattr(runner_module, "extract_lane_grid", lambda *_args, **_kwargs: _summary())
    monkeypatch.setattr(runner_module, "render_vision", lambda *_args, **_kwargs: np.zeros((10, 10, 3), dtype=np.uint8))
    monkeypatch.setattr(runner_module, "write_jpeg_atomic", slow_write)
    stream = _FakeStream()
    runtime = SubwayLiveRuntime(SubwayEnvConfig(), stream=stream, vision_path=tmp_path / "vision.jpg")
    runtime.start()
    try:
        runtime._encode_telemetry(stream.rgb)
        assert started.wait(2.0)
        stream.dispatch_action(1)
        assert stream.actions == [1]
        assert not release.is_set()
    finally:
        release.set()
        runtime.close()


def test_overlay_publish_does_not_block_action_dispatch() -> None:
    started = threading.Event()
    release = threading.Event()

    class SlowOverlay:
        enabled = True

        def publish(self, **_kwargs) -> bool:
            assert threading.current_thread() is not threading.main_thread()
            started.set()
            release.wait(5.0)
            return True

        def close(self) -> None:
            pass

    stream = _FakeStream()
    runtime = SubwayLiveRuntime(SubwayEnvConfig(), stream=stream, overlay=SlowOverlay())
    runtime.start()
    try:
        assert runtime.publish_overlay(**_overlay_kwargs())
        assert started.wait(2.0)
        stream.dispatch_action(1)
        assert stream.actions == [1]
        assert not release.is_set()
    finally:
        release.set()
        runtime.close()


def test_blocked_overlay_cannot_starve_the_vision_image(tmp_path, monkeypatch) -> None:
    entered = threading.Event()
    release = threading.Event()
    image_written = threading.Event()

    def blocked_publish(**_kwargs):
        entered.set()
        release.wait(5.0)

    overlay = SimpleNamespace(enabled=True, publish=blocked_publish, close=lambda: None)
    stream = _FakeStream()
    runtime = SubwayLiveRuntime(SubwayEnvConfig(), stream=stream, overlay=overlay, vision_path=tmp_path / "vision.jpg")
    monkeypatch.setattr(runner_module, "write_jpeg_atomic", lambda *_: image_written.set())
    runtime.start()
    try:
        runtime.publish_overlay(**_overlay_kwargs())
        assert entered.wait(1.0)
        runtime._encode_telemetry(stream.rgb, screen_stack=stream.stack)
        runtime.publish_overlay(**_overlay_kwargs())
        assert image_written.wait(1.0)
    finally:
        release.set()
        runtime.close()


def test_vision_snapshot_uses_policy_stack_without_a_second_latest(tmp_path, monkeypatch) -> None:
    entered = threading.Event()
    release = threading.Event()
    captured = {}
    summary = _summary()

    def block_worker() -> None:
        entered.set()
        release.wait(5.0)

    def capture_render(rgb, actual_summary, tracked_lane, *, model_input=None):
        captured.update(
            rgb=rgb,
            summary=actual_summary,
            tracked_lane=tracked_lane,
            model_input=model_input,
        )
        return np.zeros((10, 10, 3), dtype=np.uint8)

    monkeypatch.setattr(runner_module, "extract_lane_grid", lambda *_args, **_kwargs: summary)
    monkeypatch.setattr(runner_module, "render_vision", capture_render)
    monkeypatch.setattr(runner_module, "write_jpeg_atomic", lambda *_args, **_kwargs: None)
    stream = _FakeStream()
    runtime = SubwayLiveRuntime(SubwayEnvConfig(), stream=stream, vision_path=tmp_path / "vision.jpg")
    runtime.start()
    try:
        assert runtime._vision_worker is not None
        assert runtime._vision_worker.submit(block_worker)
        assert entered.wait(2.0)
        runtime._encode_telemetry(stream.rgb, screen_stack=stream.stack)
        runtime._tracked_lane = 2
        release.set()
    finally:
        release.set()
        runtime.close()

    assert stream.latest_calls == 0
    assert captured["rgb"] is stream.rgb
    assert captured["summary"] is summary
    assert captured["tracked_lane"] == 1
    assert np.shares_memory(captured["model_input"], stream.stack)
    np.testing.assert_array_equal(captured["model_input"], np.transpose(stream.stack[-3:], (1, 2, 0)))


def test_latest_only_worker_drops_stale_jobs_and_recovers_after_failure(capsys) -> None:
    from dawn_rl.subway.diagnostics import LatestOnlyWorker

    worker = LatestOnlyWorker()
    worker.start()
    first_started = threading.Event()
    release_first = threading.Event()
    latest_done = threading.Event()
    jobs: list[int] = []

    def first() -> None:
        jobs.append(1)
        first_started.set()
        release_first.wait(5.0)

    try:
        assert worker.submit(first)
        assert first_started.wait(2.0)
        assert worker.submit(lambda: jobs.append(2))
        assert worker.submit(lambda: (jobs.append(3), latest_done.set()))
        release_first.set()
        assert latest_done.wait(2.0)
        assert jobs == [1, 3]

        failure_started = threading.Event()
        after_failure = threading.Event()

        def fail() -> None:
            failure_started.set()
            raise OSError("simulated missing sink")

        assert worker.submit(fail)
        assert failure_started.wait(2.0)
        assert worker.submit(after_failure.set)
        assert after_failure.wait(2.0)
        assert worker.error_count == 1
        assert isinstance(worker.last_error, OSError)
        assert "simulated missing sink" in capsys.readouterr().out
        assert worker.close(timeout=2.0)
    finally:
        release_first.set()
        worker.close(timeout=2.0)


def test_latest_only_worker_close_is_bounded_and_rejects_new_jobs() -> None:
    from dawn_rl.subway.diagnostics import LatestOnlyWorker

    stopped = threading.Event()
    worker = LatestOnlyWorker(on_stop=stopped.set)
    worker.start()
    started = threading.Event()
    release = threading.Event()

    def slow_job() -> None:
        started.set()
        release.wait(5.0)

    assert worker.submit(slow_job)
    assert started.wait(2.0)
    assert worker.submit(lambda: None)
    assert worker.close(timeout=0.0) is False
    assert worker.submit(lambda: None) is False
    assert not stopped.is_set()
    release.set()
    assert worker.close(timeout=2.0)
    assert stopped.is_set()
    assert worker.close(timeout=0.0)


@pytest.mark.parametrize("vision_path", [None, ""])
def test_disabled_diagnostics_do_not_start_a_worker(vision_path, monkeypatch) -> None:
    monkeypatch.setattr(runner_module, "extract_lane_grid", lambda *_args, **_kwargs: _summary())
    stream = _FakeStream()
    overlay = SubwayOverlayClient(enabled=False)
    runtime = SubwayLiveRuntime(
        SubwayEnvConfig(),
        stream=stream,
        vision_path=vision_path,
        overlay=overlay,
    )
    runtime.start()
    try:
        assert runtime._vision_worker is None and runtime._overlay_worker is None
        runtime._encode_telemetry(stream.rgb, screen_stack=stream.stack)
        assert runtime.publish_overlay(**_overlay_kwargs()) is False
    finally:
        runtime.close()


def test_missing_overlay_connection_uses_retry_backoff(monkeypatch) -> None:
    import dawn_rl.subway.overlay as overlay_module

    now = [10.0]
    attempts = []

    def fail_connection(*_args, **_kwargs):
        attempts.append(now[0])
        raise OSError("overlay unavailable")

    monkeypatch.setattr(overlay_module.socket, "create_connection", fail_connection)
    monkeypatch.setattr(overlay_module.time, "monotonic", lambda: now[0])
    client = SubwayOverlayClient(retry_delay_seconds=1.0)
    assert client.publish(**_overlay_kwargs()) is False
    now[0] = 10.5
    assert client.publish(**_overlay_kwargs()) is False
    assert attempts == [10.0]
    now[0] = 11.0
    assert client.publish(**_overlay_kwargs()) is False
    assert attempts == [10.0, 11.0]


def test_real_diagnostic_jpeg_write_uses_worker_and_no_overlay(tmp_path, monkeypatch) -> None:
    original_write = runner_module.write_jpeg_atomic
    write_threads = []

    def record_write(*args, **kwargs) -> None:
        write_threads.append(threading.current_thread().name)
        original_write(*args, **kwargs)

    monkeypatch.setattr(runner_module, "extract_lane_grid", lambda *_args, **_kwargs: _summary())
    monkeypatch.setattr(runner_module, "write_jpeg_atomic", record_write)
    stream = _FakeStream()
    path = tmp_path / "nested" / "vision.jpg"
    runtime = SubwayLiveRuntime(SubwayEnvConfig(), stream=stream, vision_path=path)
    runtime.start()
    runtime._encode_telemetry(stream.rgb, screen_stack=stream.stack)
    runtime.close()

    assert write_threads == ["subway-vision"]
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert image is not None
    assert image.shape == (750, 540, 3)
    assert not path.with_name(path.name + ".tmp").exists()
