"""Failure evidence is bounded real source RGB, exported only after cleanup."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from dawn_rl.hcr import HCRAction
from dawn_rl.live_env import (LiveEnvironmentError, _diagnostic_pixels,
                              sanitize_environment_diagnostics)
from test_live_env import clocked_env, run_capture_synchronously


def test_capture_retains_actual_rgb_without_changing_policy_history(run_capture_synchronously):
    capture, seen = run_capture_synchronously([100.0 + i / 60 for i in range(12)])
    sample = capture._latest
    assert sample.valid_frames == 4
    assert sample.diagnostic_pixels.shape == (16, 32, 3)
    assert sample.diagnostic_pixels[0, 0, 2] == seen[-1]
    assert sample.diagnostic_pixels.flags.owndata
    assert not sample.diagnostic_pixels.flags.writeable
    assert set(sample.images) == {"screen", "fuel", "rpm"}
    assert not any("pixels" in row for row in capture.recent_metadata())


def test_native_readonly_buffers_are_referenced_but_reused_adapters_are_copied():
    native = np.full((16, 32, 3), 123, dtype=np.uint8)
    native.flags.writeable = False
    assert _diagnostic_pixels(native) is native
    reused = np.full((16, 32, 3), 42, dtype=np.uint8)
    retained = _diagnostic_pixels(reused)
    reused[:] = 0
    assert np.all(retained == 42)
    assert not retained.flags.writeable
    # A read-only view can still have a mutable owner, so it must be detached.
    view = reused.view()
    view.flags.writeable = False
    detached = _diagnostic_pixels(view)
    reused[:] = 255
    assert np.all(detached == 0)


@pytest.mark.parametrize("pixels", [
    np.zeros((1200, 1200, 3), np.uint8), np.zeros((16, 32, 3), np.float32),
    np.zeros((16, 32), np.uint8), np.zeros((0, 32, 3), np.uint8), None,
])
def test_invalid_or_oversized_diagnostic_pixels_are_not_retained(pixels):
    assert _diagnostic_pixels(pixels) is None


def test_failure_pixels_survive_release_and_only_export_after_cleanup(clocked_env, tmp_path):
    env, now, snapshot = clocked_env
    before = _diagnostic_pixels(np.full((16, 32, 3), 17, np.uint8))
    failed = _diagnostic_pixels(np.full((16, 32, 3), 91, np.uint8))
    env._decision = env.capture.sample = replace(env._decision, diagnostic_pixels=before)

    def latest(*, after_sequence=-1, timeout=.25):
        if after_sequence < 0:
            return env.capture.sample
        reading = SimpleNamespace(state="unknown", distance_m=None, confidence=0,
                                  state_confidence=0, terminal_reason=None,
                                  detail="no unique calibrated screen state")
        env.capture.sample = replace(snapshot(2, now[0] - .005), reading=reading,
                                     valid_frames=0, invalidations=1, diagnostic_pixels=failed)
        return env.capture.sample

    env.capture.latest = latest
    original_release = env.transport.release

    def release():
        original_release()
        env.capture.sample.reading.state = "paused"
        env.capture.sample.reading.detail = "private-session-token"
        env.capture.sample = replace(env.capture.sample, diagnostic_pixels=before)

    env.transport.release = release
    with pytest.raises(LiveEnvironmentError, match="invalid screen or source gap"):
        env.step(HCRAction.ACCELERATE)
    assert env.transport.releases == 1
    assert env._held_action == HCRAction.COAST
    assert [pixels for _, _, pixels in env._failure_frames] == [before, failed]
    directory = tmp_path / "failure-frames"
    with pytest.raises(LiveEnvironmentError, match="completed environment cleanup"):
        env.save_failure_frames(directory)
    assert not directory.exists()
    cleanup = []
    env.capture.close = lambda: cleanup.append("capture")
    env.capture.vision = SimpleNamespace()
    env.transport.close = lambda: cleanup.append("transport")
    env.close()
    assert cleanup == ["capture", "transport"]
    # A later halt failure must not replace the original driving evidence.
    retained = env._failure_frames
    env._latch_halt_failure(None, None, None, "timeout", None, None, now[0])
    assert env._failure_frames is retained
    report = env.save_failure_frames(directory)
    assert report["available"]
    assert np.all(np.asarray(Image.open(directory / "previous.png")) == 17)
    assert np.all(np.asarray(Image.open(directory / "current.png")) == 91)
    current = report["frames"][1]["metadata"]
    assert current["state"] == "unknown"
    assert current["detail"] == "no unique calibrated screen state"
    assert current["sequence_id"] == 2
    assert "private-session-token" not in (directory / "manifest.json").read_text()
    assert "diagnostic_pixels" not in json.dumps(env.diagnostics())


def test_failure_exports_unknown_frames_between_gameplay_decisions(
        clocked_env, run_capture_synchronously, tmp_path):
    env, _, snapshot = clocked_env
    capture, _ = run_capture_synchronously(
        [100.0 + i / 30 for i in range(6)],
        states=['unknown', 'gameplay', 'unknown', 'unknown', 'gameplay', 'gameplay'])
    env.capture = capture
    env._latch_step_failure(snapshot(1, 100.03), capture._latest, HCRAction.ACCELERATE,
                            LiveEnvironmentError('invalid screen or source gap during an action'))
    capture.close = lambda: None
    env.transport.close = lambda: None
    env.close()
    directory = tmp_path / 'evidence'
    frames = env.save_failure_frames(directory)['frames']
    unknown = [row for row in frames if row['metadata']['state'] == 'unknown']
    assert [row['metadata']['sequence_id'] for row in unknown] == [2, 3]
    for row in unknown:
        with Image.open(directory / row['file']) as image:
            assert image.getpixel((0, 0))[2] == row['metadata']['sequence_id']


def test_failed_cleanup_never_permits_image_export(clocked_env, tmp_path):
    env, _, _ = clocked_env
    env.capture.close = lambda: None
    env.capture.vision = SimpleNamespace()
    env.transport.close = lambda: None

    def fail_release():
        raise RuntimeError("release was not acknowledged")

    env.transport.release = fail_release
    with pytest.raises(LiveEnvironmentError, match="cannot confirm the failed release acknowledgement"):
        env.close()
    with pytest.raises(LiveEnvironmentError, match="completed environment cleanup"):
        env.save_failure_frames(tmp_path / "failure-frames")
    assert not (tmp_path / "failure-frames").exists()


@pytest.mark.parametrize("detail", ["private-session-token", {"token": "secret"}, [], None])
def test_vision_details_never_expose_arbitrary_strings_or_objects(detail):
    result = sanitize_environment_diagnostics({"current": {"state": "unknown", "detail": detail}})
    assert "detail" not in result["current"]


def test_failure_evidence_errors_do_not_mask_control_failure(clocked_env):
    env, _, _ = clocked_env
    class BrokenSnapshot:
        @property
        def diagnostic_pixels(self):
            raise RuntimeError("private-session-token")
    env._latch_failure_frames(current=BrokenSnapshot())
    assert env._failure_frames == ()
