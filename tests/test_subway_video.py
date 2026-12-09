"""A video file must become the same step format that the live runtime gives the model."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from dawn_rl.subway.config import SubwayEnvConfig
from dawn_rl.subway.video import gameplay_runs, pause_button_visible, video_to_steps


def _write_video(path: Path, fps: float, frames: int, *, size: tuple[int, int] = (270, 600)) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    for index in range(frames):
        frame = np.full((size[1], size[0], 3), 20 + 4 * (index % 50), dtype=np.uint8)  # brightness names the frame
        writer.write(frame)
    writer.release()


def test_thirty_fps_video_gives_one_step_per_three_frames(tmp_path: Path) -> None:
    config = SubwayEnvConfig()
    path = tmp_path / "clip.mp4"
    _write_video(path, 30.0, 30)
    steps = video_to_steps(path, config)
    obs = config.observation
    # The first step needs a full stack of four frames, so one second gives nine steps.
    assert steps.screens.shape == (9, 3 * obs.frame_stack, obs.obs_height, obs.obs_width)
    assert steps.vertical_stretch == pytest.approx(1.0, abs=0.01)  # 270x600 has the device shape
    assert not steps.gameplay.any()  # a grey picture has no pause button
    # The newest frame of step k is source frame 3k + 3, and the stack runs back one frame at a time.
    newest = steps.screens[:, -3:, 10, 10].mean(axis=1)
    assert np.allclose(np.diff(newest), 12.0, atol=3.0)
    one_step = steps.screens[5].reshape(obs.frame_stack, 3, obs.obs_height, obs.obs_width)[:, 0, 10, 10].astype(float)
    assert np.allclose(np.diff(one_step), 4.0, atol=2.5)


def test_other_frame_rates_are_resampled_to_the_same_step_rate(tmp_path: Path) -> None:
    config = SubwayEnvConfig()
    path = tmp_path / "clip60.mp4"
    _write_video(path, 60.0, 60)
    assert len(video_to_steps(path, config).screens) == 9  # the same count as at 30 fps
    assert len(video_to_steps(path, config, max_seconds=0.5).screens) == 4


def test_a_sixteen_by_nine_portrait_video_reports_its_stretch(tmp_path: Path) -> None:
    path = tmp_path / "clip916.mp4"
    _write_video(path, 30.0, 12, size=(270, 480))
    assert video_to_steps(path, SubwayEnvConfig()).vertical_stretch == pytest.approx(1.25, abs=0.01)


def test_pause_button_check_accepts_blue_and_yellow_bodies() -> None:
    roi = (18, 80, 74, 136)
    for body in ((60, 140, 230), (245, 200, 40)):
        canvas = np.zeros((1200, 540, 3), dtype=np.uint8)
        canvas[80:136, 18:74] = body
        canvas[92:124, 34:40] = 255
        canvas[92:124, 52:58] = 255
        assert pause_button_visible(canvas, roi, ref_width=540, ref_height=1200)
    assert not pause_button_visible(np.zeros((1200, 540, 3), dtype=np.uint8), roi, ref_width=540, ref_height=1200)


def test_gameplay_runs_drop_short_pieces() -> None:
    flags = np.array([0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1], dtype=bool)
    assert gameplay_runs(flags, min_steps=3) == [(1, 4), (7, 11)]
