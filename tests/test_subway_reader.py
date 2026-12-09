"""The action reader must name an action from the frames after it, not from the scene before it."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dawn_rl.subway.reader import load_action_reader, per_class_scores, train_action_reader, window_starts


# Training mirrors the picture and swaps LEFT and RIGHT, so the fake cues must mirror too:
# LEFT is a block at the left edge, RIGHT at the right edge, JUMP top centre, ROLL bottom centre.
_BLOCKS = {
    1: (slice(10, 20), slice(0, 6)),
    2: (slice(10, 20), slice(18, 24)),
    3: (slice(0, 6), slice(8, 16)),
    4: (slice(24, 30), slice(8, 16)),
}


def _synthetic_dataset(tmp_path: Path) -> Path:
    """Each step shows noise; a swipe at step t paints a block at step t+1 whose place names the action."""
    rng = np.random.default_rng(0)
    episode_steps = [40] * 10
    total = sum(episode_steps)
    actions = np.zeros(total, dtype=np.int64)
    screens = rng.integers(0, 40, size=(total, 12, 30, 24), dtype=np.uint8)
    offset = 0
    for steps in episode_steps:
        for t in range(offset + 1, offset + steps - 2, 4):
            action = int(rng.integers(1, 5))
            actions[t] = action
            rows, cols = _BLOCKS[action]
            screens[t + 1, :, rows, cols] = 250
        offset += steps
    path = tmp_path / "seed.npz"
    np.savez_compressed(path, screens=screens, actions=actions)
    path.with_suffix(".json").write_text(
        json.dumps({"episodes": [{"steps": s} for s in episode_steps], "control_hz": 10.0}), encoding="utf-8"
    )
    return path


def test_window_starts_stay_inside_one_episode() -> None:
    assert window_starts([4, 2, 3], 3).tolist() == [0, 1, 6]
    assert window_starts([2], 3).tolist() == []


def test_per_class_scores_separate_precision_from_recall() -> None:
    truth = np.array([0, 0, 1, 1, 3])
    said = np.array([0, 1, 1, 0, 3])
    scores = per_class_scores(truth, said)
    assert scores["LEFT"] == {"count": 2, "precision": 0.5, "recall": 0.5}
    assert scores["JUMP"] == {"count": 1, "precision": 1.0, "recall": 1.0}


def test_reader_learns_the_action_from_the_next_step_and_marks_unreadable_steps(tmp_path: Path) -> None:
    dataset = _synthetic_dataset(tmp_path)
    result = train_action_reader(dataset, output_checkpoint=tmp_path / "reader.pt", context_steps=2, epochs=8, seed=0)
    assert result["held_out_episodes"] == 2
    assert result["swipe_quality"] >= 0.9, result["held_out"]

    reader = load_action_reader(tmp_path / "reader.pt")
    data = np.load(dataset)
    actions, confidence = reader.read(data["screens"], [40] * 10)
    assert actions[39] == -1 and actions[79] == -1  # last step of an episode has no next step
    readable = actions >= 0
    assert (actions[readable] == data["actions"][readable]).mean() >= 0.95
    strict, _ = reader.read(data["screens"], [40] * 10, min_confidence=1.01)
    assert (strict == -1).all()
    assert confidence.shape == actions.shape
