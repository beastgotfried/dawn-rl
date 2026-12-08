from __future__ import annotations

from pathlib import Path
import re

import cv2
import numpy as np
import pytest

from dawn_rl.subway.hud import HudDeltaTracker, HudReading, SubwayHudReader


FIXTURE_DIR = Path(__file__).with_name("fixtures") / "subway_hud"
CROP_X = 394
CROP_Y = 87
CROP_WIDTH = 134
CROP_HEIGHT = 90
POSITIVE_FIXTURES = sorted(FIXTURE_DIR.glob("run*.png"))
NEGATIVE_FIXTURES = sorted(FIXTURE_DIR.glob("negative*.png"))


def _load_fixture(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert bgr is not None, path
    assert bgr.shape == (CROP_HEIGHT, CROP_WIDTH, 3)
    frame = np.zeros((1200, 540, 3), dtype=np.uint8)
    frame[
        CROP_Y : CROP_Y + CROP_HEIGHT,
        CROP_X : CROP_X + CROP_WIDTH,
    ] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return frame


def _expected_values(path: Path) -> tuple[int, int]:
    match = re.search(r"_s(\d{6})_c(\d+)\.png$", path.name)
    assert match is not None
    return int(match.group(1)), int(match.group(2))


def _reading(score: int | None, coins: int | None) -> HudReading:
    return HudReading(
        score=score,
        coins=coins,
        score_confidence=1.0 if score is not None else 0.0,
        coins_confidence=1.0 if coins is not None else 0.0,
    )


@pytest.mark.parametrize("path", POSITIVE_FIXTURES, ids=lambda path: path.stem)
def test_real_hud_fixtures_exact_match(path: Path) -> None:
    expected_score, expected_coins = _expected_values(path)
    reading = SubwayHudReader().read(_load_fixture(path))

    assert reading.score == expected_score
    assert reading.coins == expected_coins
    assert reading.score_confidence >= 0.88
    assert reading.coins_confidence >= 0.88


def test_real_fixtures_cover_digits_and_coin_counts() -> None:
    assert len(POSITIVE_FIXTURES) >= 25
    expected = [_expected_values(path) for path in POSITIVE_FIXTURES]
    score_digits = {int(digit) for score, _ in expected for digit in f"{score:06d}"}
    assert score_digits == set(range(10))
    assert len({coins for _, coins in expected}) >= 3


@pytest.mark.parametrize("path", NEGATIVE_FIXTURES, ids=lambda path: path.stem)
def test_non_gameplay_fixtures_return_none(path: Path) -> None:
    reading = SubwayHudReader().read(_load_fixture(path))

    assert reading.score is None
    assert reading.coins is None


@pytest.mark.parametrize("fill_value", [0, 255], ids=["black", "white"])
def test_constant_frames_return_none(fill_value: int) -> None:
    frame = np.full((1200, 540, 3), fill_value, dtype=np.uint8)
    reading = SubwayHudReader().read(frame)

    assert reading.score is None
    assert reading.coins is None


def test_reader_rejects_low_confidence_digits() -> None:
    path = FIXTURE_DIR / "run02_022_s000023_c3.png"
    reading = SubwayHudReader(min_confidence=0.95).read(_load_fixture(path))

    assert reading.score is None
    assert 0.88 < reading.score_confidence < 0.95


def test_reader_validates_frame_shape_and_dtype() -> None:
    reader = SubwayHudReader()
    with pytest.raises(ValueError, match="shape"):
        reader.read(np.zeros((10, 10, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="dtype"):
        reader.read(np.zeros((1200, 540, 3), dtype=np.float32))


def test_delta_tracker_starts_with_a_baseline() -> None:
    tracker = HudDeltaTracker()

    assert tracker.update(_reading(100, 10)) == (0, 0)
    assert tracker.update(_reading(105, 12)) == (5, 2)
    assert tracker.update(_reading(105, 12)) == (0, 0)


def test_delta_tracker_ignores_incomplete_readings() -> None:
    tracker = HudDeltaTracker()
    tracker.update(_reading(100, 10))

    assert tracker.update(_reading(None, 11)) == (0, 1)
    assert tracker.update(_reading(104, None)) == (4, 0)
    assert tracker.update(_reading(None, None)) == (0, 0)
    assert tracker.update(_reading(105, 12)) == (1, 1)


@pytest.mark.parametrize(
    ("bad_reading", "expected_bad", "next_reading", "expected_next"),
    [
        (_reading(99, 10), (0, 0), _reading(105, 12), (5, 2)),
        (_reading(105, 9), (5, 0), _reading(105, 12), (0, 2)),
        (_reading(601, 10), (0, 0), _reading(105, 12), (5, 2)),
        (_reading(105, 31), (5, 0), _reading(105, 12), (0, 2)),
    ],
    ids=["negative_score", "negative_coins", "score_jump", "coin_jump"],
)
def test_delta_tracker_rejects_implausible_transitions(
    bad_reading: HudReading,
    expected_bad: tuple[int, int],
    next_reading: HudReading,
    expected_next: tuple[int, int],
) -> None:
    tracker = HudDeltaTracker()
    tracker.update(_reading(100, 10))

    assert tracker.update(bad_reading) == expected_bad
    assert tracker.update(next_reading) == expected_next


def test_delta_tracker_accepts_jump_boundaries() -> None:
    tracker = HudDeltaTracker()
    tracker.update(_reading(100, 10))

    assert tracker.update(_reading(600, 30)) == (500, 20)


def test_delta_tracker_tracks_score_and_coins_independently() -> None:
    tracker = HudDeltaTracker()
    tracker.update(_reading(100, 10))

    # Coins unreadable for several steps while score keeps counting.
    assert tracker.update(_reading(110, None)) == (10, 0)
    assert tracker.update(_reading(120, None)) == (10, 0)
    assert tracker.update(_reading(130, None)) == (10, 0)

    # Score unreadable for several steps while coins keep counting.
    assert tracker.update(_reading(None, 15)) == (0, 5)
    assert tracker.update(_reading(None, 18)) == (0, 3)

    # Both fields readable again.
    assert tracker.update(_reading(140, 20)) == (10, 2)
    assert tracker.last_score == 140
    assert tracker.last_coins == 20


def test_delta_tracker_exposes_last_values_and_reset() -> None:
    tracker = HudDeltaTracker()

    assert tracker.last_score is None
    assert tracker.last_coins is None

    tracker.update(_reading(100, 10))
    assert tracker.last_score == 100
    assert tracker.last_coins == 10

    tracker.reset()
    assert tracker.last_score is None
    assert tracker.last_coins is None
    assert tracker.update(_reading(500, 50)) == (0, 0)
    assert tracker.update(_reading(505, 51)) == (5, 1)
