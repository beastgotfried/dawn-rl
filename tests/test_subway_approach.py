"""Temporal decisions: approach speed, roof gaps, and ramps as escape routes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from dawn_rl.subway.env import SubwayAction
from dawn_rl.subway.features import roof_gap_depth
from dawn_rl.subway.imitation import ApproachTracker, SubwayVisionBot


def _grid(depths: tuple[int, int, int]) -> np.ndarray:
    grid = np.zeros((3, 6, 4), dtype=np.float32)
    for lane, depth in enumerate(depths):
        if depth < 6:
            grid[lane, depth, 0] = 1.0
    return grid


def test_fast_approach_has_less_time_than_the_same_blocked_depth() -> None:
    tracker = ApproachTracker()
    for index, depth in enumerate((5, 5, 5, 5, 5)):
        eta = tracker.update(_grid((depth, 6, 6)), float(index) / 10.0)
    assert eta[0] == 5 / 8.0
    tracker.reset()
    for index, depth in enumerate((5, 4, 3, 2, 1)):
        eta = tracker.update(_grid((depth, 6, 6)), float(index) / 10.0)
    assert eta[0] < 5 / 8.0  # faster approach, same lane and less time than a stationary obstacle


def test_open_lane_has_no_time_to_contact() -> None:
    tracker = ApproachTracker()
    for index in range(4):
        eta = tracker.update(_grid((6, 6, 6)), float(index) / 10.0)
    assert eta == (float("inf"),) * 3


def _roof_frame(name: str) -> np.ndarray:
    crop = np.asarray(Image.open(Path(__file__).with_name("fixtures") / "subway_roof" / f"{name}_rows300.png").convert("RGB"), dtype=np.uint8)
    frame = np.zeros((960, 540, 3), dtype=np.uint8)
    frame[300 : 300 + crop.shape[0]] = crop
    return frame


def test_roof_gap_is_seen_before_the_fall_and_not_on_a_continuing_roof() -> None:
    assert roof_gap_depth(_roof_frame("roof_gap_soon"), 2, 1.0) in (1, 2)
    assert roof_gap_depth(_roof_frame("roof_continues"), 2, 1.0) is None


def test_bot_jumps_a_roof_gap_instead_of_holding() -> None:
    bot = SubwayVisionBot(hold_on_roof=True)
    assert bot.act(_roof_frame("roof_gap_soon"), lane=2) == int(SubwayAction.JUMP)
