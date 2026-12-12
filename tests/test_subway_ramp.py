"""A run-up ramp must read as open track; real trains and wagons must stay obstacles."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from dawn_rl.subway.features import (
    SINGLE_STEP_FEATURE_DIM,
    _ramp_extent,
    extract_lane_grid,
)
from dawn_rl.subway.imitation import SubwayVisionBot
from dawn_rl.subway.env import SubwayAction

FIXTURE_DIR = Path(__file__).with_name("fixtures") / "subway_ramp"
CROP_TOP = 300  # fixtures hold rows 300..670 of a live 1200x540 frame
BOT_TRAIN_THRESHOLD = 0.42


def _load(name: str) -> np.ndarray:
    crop = np.asarray(Image.open(FIXTURE_DIR / f"{name}.png").convert("RGB"), dtype=np.uint8)
    frame = np.zeros((1200, 540, 3), dtype=np.uint8)
    frame[CROP_TOP : CROP_TOP + crop.shape[0]] = crop
    return frame


@pytest.mark.parametrize(
    ("name", "runner_lane", "ramp_lane"),
    [
        ("ramp_centre_far_lane1", 1, 1),
        ("ramp_centre_near_lane1", 1, 1),
        ("ramp_centre_seen_from_lane0", 0, 1),
    ],
)
def test_ramp_lane_reads_as_open_track(name: str, runner_lane: int, ramp_lane: int) -> None:
    grid = extract_lane_grid(_load(name), fallback_lane=runner_lane).grid
    assert grid.shape == (3, 6, 4)
    assert float(grid[ramp_lane, :, 0].max()) < BOT_TRAIN_THRESHOLD


def test_bot_does_not_swipe_off_a_ramp_in_its_own_lane() -> None:
    for name in ("ramp_centre_far_lane1", "ramp_centre_near_lane1"):
        bot = SubwayVisionBot()
        assert bot.act(_load(name), lane=1) == int(SubwayAction.NOOP), name


def test_trains_beside_a_ramp_stay_obstacles() -> None:
    grid = extract_lane_grid(_load("ramp_centre_far_lane1"), fallback_lane=1).grid
    assert float(grid[0, :3, 0].max()) >= BOT_TRAIN_THRESHOLD
    assert float(grid[2, :3, 0].max()) >= BOT_TRAIN_THRESHOLD


@pytest.mark.parametrize(
    ("name", "runner_lane", "blocked_lane"),
    [
        ("train_head_on_lane2", 2, 2),
        ("wagons_lane0", 0, 0),
        ("wagons_lane0", 0, 2),
        ("trains_both_sides_lane1", 1, 0),
        ("trains_both_sides_lane1", 1, 2),
    ],
)
def test_real_trains_are_not_ramps(name: str, runner_lane: int, blocked_lane: int) -> None:
    frame = _load(name)
    for lane in range(3):
        assert _ramp_extent(frame, lane, float(runner_lane - 1), own_lane=lane == runner_lane) is None
    grid = extract_lane_grid(frame, fallback_lane=runner_lane).grid
    assert float(grid[blocked_lane, :, 0].max()) >= BOT_TRAIN_THRESHOLD


def test_feature_vector_size_is_unchanged() -> None:
    assert SINGLE_STEP_FEATURE_DIM == 83


def test_bot_holds_after_a_lane_change_instead_of_flapping() -> None:
    frame = _load("train_head_on_lane2")
    bot = SubwayVisionBot(action_cooldown_steps=2)
    assert bot.act(frame, lane=2) == int(SubwayAction.LEFT)
    # Same blocked view on the next ticks: the bot must wait for the camera to settle.
    assert [bot.act(frame, lane=2) for _ in range(3)] == [int(SubwayAction.NOOP)] * 3
    assert bot.act(frame, lane=2) == int(SubwayAction.LEFT)


def test_a_train_head_on_in_a_side_lane_blocks_that_lane_and_not_the_centre() -> None:
    """The lane columns follow the rails; the first hand-set model put them a third of a lane off."""
    grid = extract_lane_grid(_load("train_head_on_lane2"), fallback_lane=2).grid
    assert float(grid[2, :2, 0].min()) >= BOT_TRAIN_THRESHOLD   # the runner's lane: train at the runner
    assert float(grid[1, :4, 0].max()) < BOT_TRAIN_THRESHOLD    # centre lane: open, the way out


ROOF_DIR = Path(__file__).with_name("fixtures") / "subway_roof"


def _load_feet(name: str) -> np.ndarray:
    """Fixtures hold rows 590..870 of a live 960x540 frame: the runner and the surface at its feet."""
    crop = np.asarray(Image.open(ROOF_DIR / f"{name}_rows590.png").convert("RGB"), dtype=np.uint8)
    frame = np.zeros((960, 540, 3), dtype=np.uint8)
    frame[590 : 590 + crop.shape[0]] = crop
    return frame


@pytest.mark.parametrize(
    ("name", "on_roof"),
    [("wagon_roof", True), ("locomotive_roof", True), ("ramp_plank", True), ("ground", False)],
)
def test_surface_at_the_runner_feet_tells_roof_from_ground(name: str, on_roof: bool) -> None:
    assert extract_lane_grid(_load_feet(name), fallback_lane=1).on_roof is on_roof


def test_bot_holds_on_a_roof_only_when_asked() -> None:
    frame = _load_feet("wagon_roof")
    assert SubwayVisionBot(hold_on_roof=True).act(frame) == int(SubwayAction.NOOP)


def test_bot_seeks_a_reachable_ramp_in_an_adjacent_lane(monkeypatch: pytest.MonkeyPatch) -> None:
    from dawn_rl.subway import imitation
    from dawn_rl.subway.features import LaneFeatureSummary

    def summary(ramp_bottom: int, side_train_depth: int | None = None) -> LaneFeatureSummary:
        grid = np.zeros((3, 6, 4), dtype=np.float32)
        if side_train_depth is not None:
            grid[2, side_train_depth, 0] = 1.0
        return LaneFeatureSummary((0.0, 1.0, 0.0), 1, True, 0.0, grid, ramp_extents=(None, None, (400, ramp_bottom)))

    frame = np.zeros((960, 540, 3), dtype=np.uint8)
    cases = [
        (dict(seek_ramps=True), summary(560), SubwayAction.RIGHT),          # ramp ahead on the right, way clear
        (dict(seek_ramps=False), summary(560), SubwayAction.NOOP),          # rule off
        (dict(seek_ramps=True), summary(660), SubwayAction.NOOP),           # ramp base is already beside the runner
        (dict(seek_ramps=True), summary(560, side_train_depth=1), SubwayAction.NOOP),  # a train is in the way
    ]
    for flags, value, expected in cases:
        monkeypatch.setattr(imitation, "extract_lane_grid", lambda *a, _v=value, **k: _v)
        assert SubwayVisionBot(**flags).act(frame, lane=1) == int(expected)
