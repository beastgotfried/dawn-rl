"""Action reader: names the action a player made from the frames around that moment.

Gameplay video has no action labels. The reader is trained on emulator play where the
actions are known, and then gives labels to video so that a policy can be trained on it.
It sees the frame stacks of steps t, t+1, ... (the swipe at step t shows on screen from
about 80 ms after it), so it reads what happened; it does not predict.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .env import ACTION_NAMES
from .policy import SubwayImpalaActorCritic, SubwayPolicyConfig

READER_MODEL_TYPE = "dawn_rl_subway_action_reader"
NUM_ACTIONS = 5
_HFLIP_ACTION = torch.tensor([0, 2, 1, 3, 4])
_OBSERVATION_KEYS = (
    "control_hz", "crop_top_fraction", "crop_bottom_fraction", "mask_overlay_band", "obs_width", "obs_height", "frame_stack",
)


def window_starts(episode_steps: list[int], context_steps: int) -> np.ndarray:
    """Indices t whose whole window t .. t+context_steps-1 lies inside one episode."""
    starts: list[np.ndarray] = []
    offset = 0
    for steps in episode_steps:
        usable = steps - context_steps + 1
        if usable > 0:
            starts.append(np.arange(offset, offset + usable))
        offset += steps
    return np.concatenate(starts) if starts else np.zeros(0, dtype=np.int64)


def _windows(screens: np.ndarray, starts: np.ndarray, context_steps: int) -> torch.Tensor:
    """Stack the frame stacks of consecutive steps along the channel axis."""
    return torch.as_tensor(np.concatenate([screens[starts + k] for k in range(context_steps)], axis=1))


def _augment_windows(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Random colour change (same for all frames of a window) and repeated frames."""
    batch, channels, height, width = x.shape
    frames = x.float().view(batch, channels // 3, 3, height, width)
    if rng.random() < 0.5:  # another colour world: swap the colour channels
        frames = frames[:, :, torch.as_tensor(rng.permutation(3))]
    gain = torch.as_tensor(rng.uniform(0.7, 1.3, size=(batch, 1, 3, 1, 1)), dtype=torch.float32)
    offset = torch.as_tensor(rng.uniform(-20.0, 20.0, size=(batch, 1, 1, 1, 1)), dtype=torch.float32)
    frames = (frames * gain + offset).clamp(0.0, 255.0)
    if rng.random() < 0.3:  # a 24 fps source repeats one frame in five after resampling
        phase = int(rng.integers(0, 5))
        for index in range(1, frames.shape[1]):
            if (index + phase) % 5 == 0:
                frames[:, index] = frames[:, index - 1]
    # Back to uint8: the network scales uint8 input by 1/255 and takes float input as it is.
    return frames.round().to(torch.uint8).view(batch, channels, height, width)


def build_reader(frames_per_step: int, context_steps: int, *, height: int, width: int) -> SubwayImpalaActorCritic:
    """The policy network shape without the grid input; only its action logits are used."""
    return SubwayImpalaActorCritic(
        SubwayPolicyConfig(
            frame_stack=frames_per_step * context_steps,
            image_height=height,
            image_width=width,
            telemetry_dim=0,
            critic_reads_telemetry=False,
        )
    )


@dataclass(frozen=True)
class ActionReader:
    model: SubwayImpalaActorCritic
    context_steps: int
    device: str

    def read(
        self,
        screens: np.ndarray,
        episode_steps: list[int],
        *,
        min_confidence: float = 0.0,
        batch_size: int = 256,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (action, confidence) per step.

        The last context_steps-1 steps of each episode cannot be read and get action -1.
        A swipe that is read with confidence under `min_confidence` also gets -1, so that
        an unsure label is left out of training and not stored as a wrong label.
        """
        actions = np.full(len(screens), -1, dtype=np.int64)
        confidence = np.zeros(len(screens), dtype=np.float32)
        starts = window_starts(episode_steps, self.context_steps)
        self.model.eval()
        with torch.no_grad():
            for s in range(0, len(starts), batch_size):
                idx = starts[s : s + batch_size]
                logits, _ = self.model(_windows(screens, idx, self.context_steps).to(self.device))
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                actions[idx] = probs.argmax(axis=1)
                confidence[idx] = probs.max(axis=1)
        actions[(confidence < min_confidence) & (actions >= 0)] = -1
        return actions, confidence


def _probabilities(reader: ActionReader, screens: np.ndarray, starts: np.ndarray, *, mirror: bool, batch_size: int = 256) -> np.ndarray:
    out: list[np.ndarray] = []
    reader.model.eval()
    with torch.no_grad():
        for s in range(0, len(starts), batch_size):
            x = _windows(screens, starts[s : s + batch_size], reader.context_steps)
            if mirror:
                x = torch.flip(x, dims=[3])
            probs = torch.softmax(reader.model(x.to(reader.device))[0], dim=-1).cpu().numpy()
            out.append(probs[:, _HFLIP_ACTION.numpy()] if mirror else probs)
    return np.concatenate(out) if out else np.zeros((0, NUM_ACTIONS), dtype=np.float32)


@dataclass(frozen=True)
class ConsensusReader:
    """Several readers that must all agree, on the picture and on its mirror image.

    A step gets a label only when every view names the same action and the mean
    probability is at least `min_confidence`. One swipe that is read on two or more
    steps in a row keeps only its most certain step. A step is labelled "no action" only
    when no view sees a possible swipe on it or on a step next to it, because a reading
    can be one step early or late. Every other step gets -1: it is left out of training.
    A wrong label is worse than a missing one.
    """

    readers: tuple[ActionReader, ...]

    def read(
        self,
        screens: np.ndarray,
        episode_steps: list[int],
        *,
        min_confidence: float = 0.9,
        noop_doubt: float = 0.10,
    ) -> tuple[np.ndarray, np.ndarray]:
        context = max(reader.context_steps for reader in self.readers)
        if any(reader.context_steps != context for reader in self.readers):
            raise ValueError("All readers of a consensus must use the same context length")
        actions = np.full(len(screens), -1, dtype=np.int64)
        confidence = np.zeros(len(screens), dtype=np.float32)
        starts = window_starts(episode_steps, context)
        if len(starts) == 0:
            return actions, confidence
        views = [
            _probabilities(reader, screens, starts, mirror=mirror)
            for reader in self.readers
            for mirror in (False, True)
        ]
        mean = np.mean(views, axis=0)
        named = mean.argmax(axis=1)
        agree = np.all([view.argmax(axis=1) == named for view in views], axis=0)
        sure = mean.max(axis=1)
        actions[starts] = np.where(agree & (sure >= min_confidence), named, -1)
        confidence[starts] = sure
        # One swipe read on neighbouring steps: keep the most certain step only.
        offset = 0
        for steps in episode_steps:
            index = offset
            while index < offset + steps:
                stop = index + 1
                if actions[index] > 0:
                    while stop < offset + steps and actions[stop] == actions[index]:
                        stop += 1
                    if stop - index > 1:
                        best = index + int(np.argmax(confidence[index:stop]))
                        keep = actions[best]
                        actions[index:stop] = -1
                        actions[best] = keep
                index = stop
            offset += steps
        # "No action" needs a quiet neighbourhood: no doubt and no swipe on the step or beside it.
        doubt = np.zeros(len(screens), dtype=bool)
        doubt[starts] = np.max([1.0 - view[:, 0] for view in views], axis=0) >= noop_doubt
        doubt |= actions > 0
        near = doubt.copy()
        near[1:] |= doubt[:-1]
        near[:-1] |= doubt[1:]
        actions[(actions == 0) & near] = -1
        return actions, confidence


def load_consensus_reader(paths: list[str | Path], *, device: str = "cpu") -> ConsensusReader:
    return ConsensusReader(readers=tuple(load_action_reader(path, device=device) for path in paths))


def load_action_reader(path: str | Path, *, device: str = "cpu") -> ActionReader:
    raw = torch.load(Path(path), map_location=device, weights_only=False)
    if raw.get("model_type") != READER_MODEL_TYPE:
        raise ValueError(f"Not an action reader checkpoint: {raw.get('model_type')!r}")
    model = SubwayImpalaActorCritic(SubwayPolicyConfig.from_dict(raw["policy_config"])).to(device)
    model.load_state_dict(raw["model_state"])
    return ActionReader(model=model.eval(), context_steps=int(raw["context_steps"]), device=device)


def per_class_scores(truth: np.ndarray, predicted: np.ndarray) -> dict[str, dict[str, float]]:
    """Precision and recall per action; precision is what protects the training labels."""
    scores: dict[str, dict[str, float]] = {}
    for action in range(NUM_ACTIONS):
        said = predicted == action
        real = truth == action
        hit = int((said & real).sum())
        scores[ACTION_NAMES[action]] = {
            "count": int(real.sum()),
            "precision": round(hit / max(1, int(said.sum())), 4),
            "recall": round(hit / max(1, int(real.sum())), 4),
        }
    return scores


def train_action_reader(
    dataset_path: str | Path,
    *,
    output_checkpoint: str | Path,
    context_steps: int = 3,
    epochs: int = 20,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    holdout_every: int = 5,
    device: str = "cpu",
    seed: int = 0,
    augment: bool = True,
) -> dict[str, Any]:
    """Train on one recorded dataset; every `holdout_every`-th episode is held out whole.

    `augment` changes colours and repeats frames at random, so that the reader names an
    action from the motion and still works on another world theme and on 24 fps video.
    """
    started = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dataset_path = Path(dataset_path)
    data = np.load(dataset_path, allow_pickle=False)
    screens = data["screens"]
    actions = data["actions"].astype(np.int64)
    summary = json.loads(dataset_path.with_suffix(".json").read_text(encoding="utf-8"))
    episode_steps = [int(episode["steps"]) for episode in summary["episodes"]]
    if sum(episode_steps) != len(actions):
        raise ValueError("Episode lengths in the summary do not match the dataset")

    bounds = np.cumsum([0] + episode_steps)
    held_mask = np.zeros(len(actions), dtype=bool)
    for episode in range(holdout_every - 1, len(episode_steps), holdout_every):
        held_mask[bounds[episode] : bounds[episode + 1]] = True
    starts = window_starts(episode_steps, context_steps)
    train_idx = starts[~held_mask[starts]]
    held_idx = starts[held_mask[starts]]
    if len(train_idx) == 0 or len(held_idx) == 0:
        raise ValueError("Dataset is too small for a held-out split")

    frames_per_step = screens.shape[1] // 3
    model = build_reader(frames_per_step, context_steps, height=screens.shape[2], width=screens.shape[3]).to(device)
    counts = np.bincount(actions[train_idx], minlength=NUM_ACTIONS).astype(np.float64)
    weights = np.clip(counts.max() / np.maximum(counts, 1.0), 1.0, 12.0)
    class_weights = torch.as_tensor(weights, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    def predict(indices: np.ndarray) -> np.ndarray:
        model.eval()
        out: list[np.ndarray] = []
        with torch.no_grad():
            for s in range(0, len(indices), 256):
                logits, _ = model(_windows(screens, indices[s : s + 256], context_steps).to(device))
                out.append(logits.argmax(dim=-1).cpu().numpy())
        return np.concatenate(out)

    best: tuple[float, dict[str, Any], dict[str, torch.Tensor]] | None = None
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(train_idx)
        losses: list[float] = []
        for s in range(0, len(order), batch_size):
            idx = order[s : s + batch_size]
            x = _windows(screens, idx, context_steps)
            y = torch.as_tensor(actions[idx])
            if rng.random() < 0.5:  # mirror the picture and swap the left and right labels
                x = torch.flip(x, dims=[3])
                y = _HFLIP_ACTION[y]
            if augment:
                x = _augment_windows(x, rng)
            logits, _ = model(x.to(device))
            loss = F.cross_entropy(logits, y.to(device), weight=class_weights)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))
        predicted = predict(held_idx)
        scores = per_class_scores(actions[held_idx], predicted)
        swipes = [scores[ACTION_NAMES[a]] for a in range(1, NUM_ACTIONS) if scores[ACTION_NAMES[a]]["count"]]
        quality = float(np.mean([min(s["precision"], s["recall"]) for s in swipes])) if swipes else 0.0
        if best is None or quality > best[0]:
            metrics = {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4), "held_out": scores,
                       "held_out_accuracy": round(float((predicted == actions[held_idx]).mean()), 4)}
            best = (quality, metrics, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    assert best is not None
    output_checkpoint = Path(output_checkpoint)
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_type": READER_MODEL_TYPE,
            "policy_config": model.config.to_dict(),
            "model_state": best[2],
            "context_steps": context_steps,
            "metadata": {
                "dataset": str(dataset_path),
                "observation": {key: summary[key] for key in _OBSERVATION_KEYS if key in summary},
            },
        },
        output_checkpoint,
    )
    return {
        "saved_checkpoint": str(output_checkpoint),
        "context_steps": context_steps,
        "train_windows": int(len(train_idx)),
        "held_out_windows": int(len(held_idx)),
        "held_out_episodes": int(len(range(holdout_every - 1, len(episode_steps), holdout_every))),
        "swipe_quality": round(best[0], 4),
        **best[1],
        "wall_seconds": round(time.perf_counter() - started, 1),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Train the action reader on a recorded dataset with known actions.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", default="artifacts/subway-reader/reader.pt")
    parser.add_argument("--context-steps", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    result = train_action_reader(
        args.dataset, output_checkpoint=args.output, context_steps=args.context_steps, epochs=args.epochs,
        learning_rate=args.learning_rate, device=args.device, seed=args.seed,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
