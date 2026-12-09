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


# Cues for the policy: a top corner on the side of the coming lane change. They are away from
# the reader's blocks and mirror-consistent. The fake video has lane changes only.
_CUES = {1: (slice(0, 8), slice(0, 8)), 2: (slice(0, 8), slice(16, 24))}


def _synthetic_dataset(tmp_path: Path, *, corner_distractors: bool = False) -> Path:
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
        if corner_distractors:  # bright corners with no action: the reader must learn to ignore them
            for t in rng.integers(offset, offset + steps, size=10):
                cue_rows, cue_cols = _CUES[int(rng.integers(1, 3))]
                screens[t, :, cue_rows, cue_cols] = 250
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


def test_video_policy_learns_from_reader_labels_and_skips_unusable_steps(tmp_path: Path) -> None:
    from dawn_rl.subway.policy import load_subway_checkpoint
    from dawn_rl.subway.video_bc import label_step_files, train_video_policy

    # The reader learns "block at step t+1 names the action at step t" on the labelled set.
    dataset = _synthetic_dataset(tmp_path, corner_distractors=True)
    train_action_reader(dataset, output_checkpoint=tmp_path / "reader.pt", context_steps=2, epochs=10, seed=0)
    reader = load_action_reader(tmp_path / "reader.pt")

    # "Video": no action labels. A cue the step BEFORE each swipe lets a policy predict it.
    steps_dir = tmp_path / "steps"
    steps_dir.mkdir()
    rng = np.random.default_rng(1)
    chunk_files = []
    for chunk in range(3):
        screens = rng.integers(0, 40, size=(200, 12, 30, 24), dtype=np.uint8)
        for t in range(20, 195, 5):
            action = int(rng.integers(1, 3))
            rows, cols = _BLOCKS[action]
            screens[t + 1, :, rows, cols] = 250      # what the reader sees after the swipe
            cue_rows, cue_cols = _CUES[action]
            screens[t, :, cue_rows, cue_cols] = 250  # what the policy can see before it
        gameplay = np.ones(200, dtype=bool)
        gameplay[:5] = False
        name = f"vid_{chunk:05d}.npz"
        np.savez_compressed(steps_dir / name, screens=screens, gameplay=gameplay)
        chunk_files.append({"file": name})
    (steps_dir / "vid.json").write_text(json.dumps({"chunks": chunk_files}), encoding="utf-8")

    counts = label_step_files(reader, steps_dir, min_confidence=0.6, tag="t")
    labels = np.load(steps_dir / "vid_00000.t.labels.npz")["actions"]
    assert (labels[:20] == -1).all()   # outside gameplay, and the first 15 steps of the run
    assert labels[-1] == -1            # the reader cannot see past the end
    assert sum(counts["total"][1:5]) >= 60

    result = train_video_policy(steps_dir, tag="t", output_checkpoint=tmp_path / "policy.pt", holdout_every=3, epochs=20, seed=0)
    assert result["held_out_chunks"] == 1
    lane_changes = [result["final"]["held_out"][name] for name in ("LEFT", "RIGHT")]
    assert min(min(s["precision"], s["recall"]) for s in lane_changes) >= 0.8, result["final"]
    model, raw = load_subway_checkpoint(tmp_path / "policy.pt")
    assert model.telemetry_encoder is None and raw["metadata"]["source"] == "video_bc"


def test_consensus_reader_drops_steps_where_views_disagree_and_collapses_double_reads(tmp_path: Path) -> None:
    from dawn_rl.subway.reader import ConsensusReader

    dataset = _synthetic_dataset(tmp_path)
    for seed in (0, 1):
        train_action_reader(dataset, output_checkpoint=tmp_path / f"r{seed}.pt", context_steps=2, epochs=8, seed=seed)
    consensus = ConsensusReader(readers=(load_action_reader(tmp_path / "r0.pt"), load_action_reader(tmp_path / "r1.pt")))
    data = np.load(dataset)
    screens, truth = data["screens"].copy(), data["actions"]
    # The fake no-action frames are plain noise, so their probability stays low; real frames differ.
    actions, _ = consensus.read(screens, [40] * 10, min_confidence=0.2, noop_doubt=1.01)
    labelled = actions >= 0
    assert labelled.mean() > 0.4  # the steps beside each swipe are left out on purpose
    assert (actions[np.flatnonzero(truth > 0) + 1] == -1).all()
    assert (actions[labelled] == truth[labelled]).mean() >= 0.99  # what is kept is right

    # The same block on two steps in a row is one swipe: only one step keeps the label.
    screens[11, :, _BLOCKS[3][0], _BLOCKS[3][1]] = 250
    screens[12, :, _BLOCKS[3][0], _BLOCKS[3][1]] = 250
    screens[10, :] = screens[9, :]
    doubled, _ = consensus.read(screens, [40] * 10, min_confidence=0.2, noop_doubt=1.01)
    assert (doubled[9:13] == 3).sum() <= 1

    # With the doubt guard on, an unsure no-action step is left out; the swipes stay.
    guarded, _ = consensus.read(data["screens"], [40] * 10, min_confidence=0.2)
    assert (guarded == 0).sum() == 0
    assert (guarded > 0).sum() >= 0.9 * (truth[:-1] > 0).sum()
