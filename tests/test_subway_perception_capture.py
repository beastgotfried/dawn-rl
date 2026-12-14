"""Perception labels must come from the frame before the requested action."""
from types import SimpleNamespace

import numpy as np
import pytest

from dawn_rl.subway import runner
from dawn_rl.subway.features import LaneFeatureSummary
from dawn_rl.subway.vision import SubwayScreenState


@pytest.mark.parametrize('labelled', [False, True])
def test_record_keeps_pixel_and_teacher_rows_together(tmp_path, monkeypatch, labelled):
    cfg = runner.SubwayEnvConfig()
    count = 0

    def latest():
        nonlocal count
        count += 1
        rgb = np.full((24, 16, 3), count, dtype=np.uint8)
        # Raw images arrive faster than the stack history. The stack can lag by one image.
        return SimpleNamespace(rgb=rgb, captured_at=count / 10), np.full((12, 120, 84), count - 1, np.uint8)

    def summary(rgb, **kwargs):
        i = int(rgb[0, 0, 0])
        return LaneFeatureSummary(
            (0., 1., 0.), 1, i % 2 == 0, 0., np.zeros((3, 6, 4), np.float32),
            on_roof=i >= 4, ramp_extents=(None, (1, 5) if i == 3 else None, None),
            roof_gap_depth=0 if i == 5 else None,
        )

    stream = SimpleNamespace(start=lambda: None, latest=latest, dispatch_action=lambda a: None)
    rt = runner.SubwayLiveRuntime(cfg, stream=stream)
    rt.detector = SimpleNamespace(classify=lambda rgb: SimpleNamespace(
        state=SubwayScreenState.GAMEPLAY if int(rgb[0, 0, 0]) < 10 else SubwayScreenState.RESULTS))
    rt.read_hud = lambda rgb: SimpleNamespace(score=0)
    monkeypatch.setattr(runner, '_load_cfg', lambda path: cfg)
    monkeypatch.setattr(runner, 'SubwayLiveRuntime', lambda *args, **kwargs: rt)
    monkeypatch.setattr(runner, 'extract_lane_grid', summary)
    monkeypatch.setattr(runner.SubwayVisionBot, 'act', lambda *args, **kwargs: 0)
    monkeypatch.setattr(runner.time, 'sleep', lambda delay: None)
    path = tmp_path / 'record.npz'
    flags = ['--perception-labels'] if labelled else []
    runner.main(['record', '--no-overlay', '--vision-path', '', '--episodes', '1',
                 '--min-survival', '0', '--output', str(path), *flags])
    with np.load(path, allow_pickle=False) as data:
        # First frame is classification only. The recorder trims two frames before the crash.
        rows = np.arange(2, 8)
        assert len(data['actions']) == len(rows)
        if labelled:
            np.testing.assert_array_equal(data['screens'][:, -1, 20, 20], rows)
            np.testing.assert_array_equal(data['visual_confident'], rows % 2 == 0)
            np.testing.assert_array_equal(data['on_roof'], rows >= 4)
            np.testing.assert_array_equal(data['ramp_visible'][:, 1], rows == 3)
            np.testing.assert_array_equal(data['roof_gap_depth'], np.where(rows == 5, 0, -1))
        else:
            np.testing.assert_array_equal(data['screens'][:, -1, 20, 20], rows - 1)
            assert 'on_roof' not in data.files
