"""Train and run the 36-feature Subway ego policy."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .features import SINGLE_STEP_FEATURE_DIM, extract_lane_grid
from .imitation import ApproachTracker
from .learner import _load_bc_dataset
from .perception import _save_new_checkpoint

_FORMAT = "dawn_rl.subway.ego.v1"
_MIRROR_ACTION = torch.tensor([0, 2, 1, 3, 4])
_CLASS_WEIGHT = torch.tensor([1.0, 3.0, 3.0, 3.0, 3.0])


class _History:
    def __init__(self) -> None:
        self.since_move = 100
        self.since_lateral = 100
        self.approach = ApproachTracker()

    def applied(self, action: int) -> None:
        self.since_move = 1 if action else self.since_move + 1
        self.since_lateral = 1 if action in (1, 2) else self.since_lateral + 1

    def features(
        self,
        lane: int,
        grid: np.ndarray,
        roof: bool,
        ramp: np.ndarray,
        gap: int,
        now: float,
    ) -> list[float]:
        eta = self.approach.update(grid, now)

        def depth(mask: np.ndarray) -> int:
            indices = np.flatnonzero(mask)
            return int(indices[0]) if indices.size else 6

        def side(index: int) -> list[float]:
            if index < 0 or index > 2:
                return [0.0] * 8
            return [
                1,
                depth(grid[index, :, 0] >= 0.42) / 6,
                min(1.0, eta[index]),
                int(ramp[index]),
                grid[index, 1:4, 3].mean(),
                int((grid[index, :2, 0] >= 0.42).any()),
                int(np.any(grid[index, :2, 1:3] >= 0.5)),
                int(eta[index] > eta[lane] + 0.05),
            ]

        low, high = [depth(grid[lane, :, channel] >= 0.5) for channel in (1, 2)]
        core = [
            min(self.since_move, 8) / 8,
            min(self.since_lateral, 6) / 6,
            self.since_move >= 2,
            self.since_move >= 6,
            self.since_lateral >= 4,
            roof,
            gap >= 0,
            low / 6,
            high / 6,
            low <= 2,
            high <= 3,
            eta[lane] <= 0.45,
        ]
        return core + side(lane) + side(lane - 1) + side(lane + 1)


def _model() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(36, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 5),
    )


def _training_data(path: str | Path) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    path = Path(path)
    dataset = _load_bc_dataset(path)
    count = len(dataset.actions)
    if dataset.telemetry.shape != (count, SINGLE_STEP_FEATURE_DIM):
        raise ValueError(f"Ego telemetry must have shape (N, {SINGLE_STEP_FEATURE_DIM}): {path}")
    if np.any(dataset.actions >= 5):
        raise ValueError(f"Ego actions must contain labels in 0..4: {path}")
    if dataset.observation is None or dataset.observation.get("control_hz") != 10.0:
        raise ValueError(f"Ego recordings must use 10 Hz control: {path}")
    lanes = dataset.telemetry[:, :3]
    if not np.all((lanes == 0) | (lanes == 1)) or not np.all(lanes.sum(axis=1) == 1):
        raise ValueError(f"Ego lane labels must be one-hot in telemetry[:, 0:3]: {path}")
    grid_values = dataset.telemetry[:, 6:78]
    if np.any((grid_values < 0) | (grid_values > 1)):
        raise ValueError(f"Ego grid labels must be values in [0, 1]: {path}")

    with np.load(path, allow_pickle=False) as raw:
        missing = {"on_roof", "ramp_visible", "roof_gap_depth"} - set(raw.files)
        if missing:
            raise ValueError(f"Ego dataset lacks arrays {sorted(missing)}: {path}")
        roof = np.asarray(raw["on_roof"])
        ramp = np.asarray(raw["ramp_visible"])
        gaps = np.asarray(raw["roof_gap_depth"])
    if roof.shape != (count,) or roof.dtype != np.bool_:
        raise ValueError(f"on_roof must be a boolean array with shape (N,): {path}")
    if ramp.shape != (count, 3) or ramp.dtype != np.bool_:
        raise ValueError(f"ramp_visible must be a boolean array with shape (N, 3): {path}")
    if gaps.shape != (count,) or gaps.dtype != np.int16 or np.any((gaps < -1) | (gaps > 2)):
        raise ValueError(f"roof_gap_depth must be int16 and contain -1 or a depth in [0, 2]: {path}")
    if len(dataset.episode_steps) < 2:
        raise ValueError(f"Ego needs at least two episodes for independent validation: {path}")

    rows: list[list[float]] = []
    row = 0
    seen_episodes: set[str] = set()
    for steps, episode_id in zip(dataset.episode_steps, dataset.episode_ids):
        pixels = np.ascontiguousarray(dataset.screens[row : row + steps])
        digest = hashlib.sha256(memoryview(pixels).cast("B")).hexdigest()
        if digest in seen_episodes:
            raise ValueError(f"Duplicate ego episode content: {path} episode {episode_id}")
        seen_episodes.add(digest)
        history = _History()
        for local_step in range(steps):
            rows.append(history.features(
                int(dataset.telemetry[row, :3].argmax()),
                dataset.telemetry[row, 6:78].reshape(3, 6, 4),
                roof[row],
                ramp[row],
                gaps[row],
                local_step * 0.1,
            ))
            history.applied(int(dataset.actions[row]))
            row += 1
    features = torch.from_numpy(np.asarray(rows, dtype=np.float32))
    labels = torch.from_numpy(dataset.actions.astype(np.int64, copy=True))
    return features, labels, dataset.episode_steps


def _split(episode_steps: list[int], seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    count = len(episode_steps)
    if count < 2:
        raise ValueError("Ego needs at least two episodes for independent validation")
    order = np.random.default_rng(seed).permutation(count)
    validation_count = min(count - 1, max(1, int(round(0.15 * count))))
    held_out = set(map(int, order[:validation_count]))
    bounds = np.cumsum([0, *episode_steps])

    def indices(episodes: list[int]) -> torch.Tensor:
        return torch.cat([
            torch.arange(int(bounds[episode]), int(bounds[episode + 1])) for episode in episodes
        ])

    train = indices([episode for episode in range(count) if episode not in held_out])
    validation = indices([episode for episode in range(count) if episode in held_out])
    return train, validation


def train(
    dataset: str | Path,
    output: str | Path,
    *,
    epochs: int = 50,
    seed: int = 0,
) -> dict[str, str | int | float]:
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing ego output: {output}")
    if epochs < 1:
        raise ValueError("Ego epochs must be positive")
    torch.manual_seed(seed)
    features, labels, episode_steps = _training_data(dataset)
    train_rows, validation_rows = _split(episode_steps, seed)
    raw_features = features[train_rows]
    raw_labels = labels[train_rows]
    mirrored = torch.cat((raw_features[:, :20], raw_features[:, 28:], raw_features[:, 20:28]), dim=1)
    train_features = torch.cat((raw_features, mirrored))
    train_labels = torch.cat((raw_labels, _MIRROR_ACTION[raw_labels]))

    model = _model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(train_features)).split(128):
            loss = nn.functional.cross_entropy(
                model(train_features[batch]), train_labels[batch], weight=_CLASS_WEIGHT
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = nn.functional.cross_entropy(
                model(features[validation_rows]), labels[validation_rows], weight=_CLASS_WEIGHT
            ).item()
        if not np.isfinite(validation_loss):
            raise FloatingPointError(f"Non-finite ego validation loss at epoch {epoch}")
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("Ego training did not produce a validation state")

    source = str(Path(dataset).resolve())
    checkpoint = {
        "format": _FORMAT,
        "source": source,
        "model_state": best_state,
        "seed": seed,
        "control_hz": 10.0,
        "episode_steps": episode_steps,
        "validation_rows": validation_rows.tolist(),
        "epoch": best_epoch,
        "validation_loss": best_loss,
    }
    _save_new_checkpoint(output, checkpoint)
    return {"output": str(output), "source": source, "epoch": best_epoch, "validation_loss": best_loss}


class EgoPolicy:
    def __init__(self, model: nn.Sequential) -> None:
        self.model = model
        self.model.eval()
        self.reset()

    @classmethod
    def load(cls, path: str | Path) -> EgoPolicy:
        path = Path(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get("format") != _FORMAT:
            raise ValueError(f"Invalid ego checkpoint format: {path}")
        state = checkpoint.get("model_state")
        if not isinstance(state, dict) or any(not isinstance(value, torch.Tensor) for value in state.values()):
            raise ValueError(f"Invalid ego model state: {path}")
        if any(value.dtype != torch.float32 or not torch.isfinite(value).all() for value in state.values()):
            raise ValueError(f"Ego model state must contain finite float32 tensors: {path}")
        model = _model()
        try:
            model.load_state_dict(state)
        except (RuntimeError, TypeError, AttributeError) as error:
            raise ValueError(f"Ego model state does not match the 36-feature architecture: {path}") from error
        return cls(model)

    def reset(self) -> None:
        self.history = _History()

    def act(self, rgb: np.ndarray, *, is_jumping: bool = False, lane: int) -> int:
        if lane not in (0, 1, 2):
            raise ValueError(f"Ego lane must be 0, 1, or 2: {lane}")
        summary = extract_lane_grid(rgb, fallback_lane=lane, is_jumping=is_jumping)
        features = self.history.features(
            lane,
            summary.grid,
            summary.on_roof,
            np.asarray([extent is not None for extent in summary.ramp_extents]),
            summary.roof_gap_depth if summary.roof_gap_depth is not None else -1,
            time.monotonic(),
        )
        with torch.inference_mode():
            logits = self.model(torch.as_tensor(np.asarray(features, dtype=np.float32)))
            if lane == 0:
                logits[1] = -torch.inf
            if lane == 2:
                logits[2] = -torch.inf
            action = int(logits.argmax())
        self.history.applied(action)
        return action


def main() -> None:
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description="Train the 36-feature Subway ego policy on CPU")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        report = train(args.dataset, args.output, epochs=args.epochs, seed=args.seed)
    except (OSError, ValueError, RuntimeError, FloatingPointError) as error:
        parser.error(str(error))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
