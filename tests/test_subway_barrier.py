"""A solid chevron-panel barrier must read as jump; a bare bar on posts must read as roll."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from dawn_rl.subway.env import SubwayAction
from dawn_rl.subway.features import extract_lane_grid
from dawn_rl.subway.imitation import SubwayVisionBot

FIXTURE_DIR = Path(__file__).with_name("fixtures") / "subway_barrier"
CROP_TOP = 400  # fixtures hold rows 400..692 of a live 1200x540 frame


def _load(name: str) -> np.ndarray:
    crop = np.asarray(Image.open(FIXTURE_DIR / f"{name}.png").convert("RGB"), dtype=np.uint8)
    frame = np.zeros((1200, 540, 3), dtype=np.uint8)
    frame[CROP_TOP : CROP_TOP + crop.shape[0]] = crop
    return frame


@pytest.mark.parametrize(
    ("name", "lane", "action", "channel"),
    [
        ("panel_barrier_lane1", 1, SubwayAction.JUMP, 1),
        ("panel_barrier_behind_coin_lane2", 2, SubwayAction.JUMP, 1),
        ("bar_on_posts_lane0", 0, SubwayAction.ROLL, 2),
    ],
)
def test_barrier_type_selects_jump_or_roll(name: str, lane: int, action: SubwayAction, channel: int) -> None:
    frame = _load(name)
    grid = extract_lane_grid(frame, fallback_lane=lane).grid
    other = 3 - channel
    assert float(grid[lane, :, channel].max()) == 1.0
    assert float(grid[lane, :, other].max()) == 0.0
    assert SubwayVisionBot().act(frame, lane=lane) == int(action)


def test_bot_gives_one_swipe_per_barrier() -> None:
    frame = _load("panel_barrier_lane1")
    bot = SubwayVisionBot(action_cooldown_steps=2)
    assert bot.act(frame, lane=1) == int(SubwayAction.JUMP)
    assert [bot.act(frame, lane=1) for _ in range(3)] == [int(SubwayAction.NOOP)] * 3
