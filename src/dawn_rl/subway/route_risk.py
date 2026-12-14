"""Offline temporal survival estimates from native Subway episode archives."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .env import ACTION_NAMES
from .experience import SURVIVAL_HORIZONS_SECONDS, load_episode, survival_targets

ROUTE_RISK_MODEL_TYPE = "dawn_subway_temporal_survival"
ROUTE_RISK_CHECKPOINT_VERSION = 1
NUM_ACTIONS = 5
NUM_HORIZONS = len(SURVIVAL_HORIZONS_SECONDS)


@dataclass(frozen=True)
class RouteRiskConfig:
    telemetry_dim: int = 83
    hidden_dim: int = 32

    def __post_init__(self) -> None:
        if self.telemetry_dim < 1 or self.hidden_dim < 1:
            raise ValueError("Route-risk dimensions must be positive")

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RouteRiskConfig:
        return cls(telemetry_dim=int(raw["telemetry_dim"]), hidden_dim=int(raw["hidden_dim"]))


class RouteRiskModel(nn.Module):
    """A causal GRU with monotonic action-conditioned survival outputs."""

    def __init__(self, config: RouteRiskConfig | None = None) -> None:
        super().__init__()
        self.config = config or RouteRiskConfig()
        # Telemetry, roof state, three ramp flags, four gap states, and elapsed delta.
        input_dim = self.config.telemetry_dim + 1 + 3 + 4 + 1
        self.encoder = nn.Sequential(nn.Linear(input_dim, self.config.hidden_dim), nn.ReLU())
        self.gru = nn.GRU(self.config.hidden_dim, self.config.hidden_dim, batch_first=True)
        self.conditional_head = nn.Linear(self.config.hidden_dim, NUM_ACTIONS * NUM_HORIZONS)

    def _run(
        self,
        telemetry: Tensor,
        on_roof: Tensor,
        ramp_visible: Tensor,
        roof_gap_depth: Tensor,
        delta_seconds: Tensor,
        hidden: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        if telemetry.ndim != 3 or telemetry.shape[-1] != self.config.telemetry_dim:
            raise ValueError(f"telemetry must have shape (batch, time, {self.config.telemetry_dim})")
        batch, steps, _ = telemetry.shape
        expected = {
            "on_roof": (on_roof, (batch, steps)),
            "ramp_visible": (ramp_visible, (batch, steps, 3)),
            "roof_gap_depth": (roof_gap_depth, (batch, steps)),
            "delta_seconds": (delta_seconds, (batch, steps)),
        }
        for name, (value, shape) in expected.items():
            if value.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
        values = (telemetry, on_roof, ramp_visible, delta_seconds)
        if any(not bool(torch.isfinite(value.float()).all()) for value in values):
            raise ValueError("Route-risk inputs must be finite")
        if bool((delta_seconds < 0).any()):
            raise ValueError("delta_seconds must not be negative")
        if roof_gap_depth.dtype.is_floating_point or bool(((roof_gap_depth < -1) | (roof_gap_depth > 2)).any()):
            raise ValueError("roof_gap_depth must contain integer values in [-1, 2]")
        gap_one_hot = F.one_hot(roof_gap_depth.long() + 1, num_classes=4).float()
        features = torch.cat(
            [
                telemetry.float(),
                on_roof.float().unsqueeze(-1),
                ramp_visible.float(),
                gap_one_hot,
                delta_seconds.float().unsqueeze(-1),
            ],
            dim=-1,
        )
        recurrent, next_hidden = self.gru(self.encoder(features), hidden)
        conditional = torch.sigmoid(
            self.conditional_head(recurrent).reshape(batch, steps, NUM_ACTIONS, NUM_HORIZONS)
        )
        # Each head estimates survival through one successive interval. Their cumulative
        # product is monotone without reordering or constraining the learned logits.
        return torch.cumprod(conditional, dim=-1), next_hidden

    def forward(
        self,
        telemetry: Tensor,
        on_roof: Tensor,
        ramp_visible: Tensor,
        roof_gap_depth: Tensor,
        observation_times_seconds: Tensor,
        *,
        hidden: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return survival as (batch, time, action, horizon) and the final GRU state."""
        if observation_times_seconds.shape != telemetry.shape[:2]:
            raise ValueError("observation_times_seconds must have shape (batch, time)")
        if not bool(torch.isfinite(observation_times_seconds).all()):
            raise ValueError("observation_times_seconds must be finite")
        if observation_times_seconds.shape[1] and bool(
            (observation_times_seconds[:, 1:] < observation_times_seconds[:, :-1]).any()
        ):
            raise ValueError("observation_times_seconds must be monotonic")
        deltas = torch.zeros_like(observation_times_seconds)
        deltas[:, 1:] = observation_times_seconds[:, 1:] - observation_times_seconds[:, :-1]
        return self._run(telemetry, on_roof, ramp_visible, roof_gap_depth, deltas, hidden)

    def step(
        self,
        telemetry: Tensor,
        on_roof: Tensor,
        ramp_visible: Tensor,
        roof_gap_depth: Tensor,
        delta_seconds: Tensor,
        *,
        hidden: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Advance one observation; omit hidden to start a new episode."""
        if telemetry.ndim != 2 or delta_seconds.shape != telemetry.shape[:1]:
            raise ValueError("step telemetry must be (batch, features) with one delta per batch item")
        survival, next_hidden = self._run(
            telemetry.unsqueeze(1),
            on_roof.unsqueeze(1),
            ramp_visible.unsqueeze(1),
            roof_gap_depth.unsqueeze(1),
            delta_seconds.unsqueeze(1),
            hidden,
        )
        return survival[:, 0], next_hidden


def _requested_survival(survival: Tensor, requested_actions: Tensor) -> Tensor:
    batch, steps = requested_actions.shape
    index = requested_actions.long().reshape(batch, steps, 1, 1).expand(-1, -1, 1, NUM_HORIZONS)
    return survival.gather(2, index).squeeze(2)


def observed_survival_loss(survival: Tensor, requested_actions: Tensor, targets: Tensor) -> Tensor:
    """Compute BCE for observed targets of the requested action only."""
    if survival.ndim != 4 or survival.shape[2:] != (NUM_ACTIONS, NUM_HORIZONS):
        raise ValueError("survival must have shape (batch, time, 5, 6)")
    if (
        requested_actions.shape != survival.shape[:2]
        or targets.shape != survival.shape[:2] + (NUM_HORIZONS,)
    ):
        raise ValueError("Requested actions or survival targets have incompatible shapes")
    if requested_actions.dtype.is_floating_point or bool(
        ((requested_actions < 0) | (requested_actions >= NUM_ACTIONS)).any()
    ):
        raise ValueError("requested_actions must contain integers in [0, 4]")
    if not bool(((targets == -1) | (targets == 0) | (targets == 1)).all()):
        raise ValueError("survival targets must contain only -1, 0, or 1")
    observed = targets >= 0
    if not bool(observed.any()):
        raise ValueError("No observed survival targets")
    chosen = _requested_survival(survival, requested_actions)
    return F.binary_cross_entropy(chosen[observed], targets[observed].to(chosen.dtype))


@dataclass(frozen=True)
class _Episode:
    path: str
    archive_sha256: str
    clip_sha256: str
    start_context: str
    observation: dict[str, Any]
    telemetry: np.ndarray
    requested_actions: np.ndarray
    observation_times_seconds: np.ndarray
    on_roof: np.ndarray
    ramp_visible: np.ndarray
    roof_gap_depth: np.ndarray
    targets: np.ndarray

    @property
    def verified(self) -> bool:
        return self.start_context == "from_results"


def _read_episode(path: Path) -> _Episode:
    with path.open("rb") as handle:
        archive_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    episode = load_episode(path)
    screens = np.ascontiguousarray(episode["screens"])
    digest = hashlib.sha256()
    digest.update(f"{screens.dtype}:{screens.shape}".encode("ascii"))
    digest.update(memoryview(screens).cast("B"))
    record = _Episode(
        path=str(path),
        archive_sha256=archive_sha256,
        clip_sha256=digest.hexdigest(),
        start_context=episode["start_context"],
        observation=dict(episode["observation_metadata"]),
        telemetry=episode["telemetry"],
        requested_actions=episode["requested_actions"],
        observation_times_seconds=episode["observation_times_seconds"],
        on_roof=episode["on_roof"],
        ramp_visible=episode["ramp_visible"],
        roof_gap_depth=episode["roof_gap_depth"],
        targets=survival_targets(
            episode["observation_times_seconds"],
            episode["final_elapsed_seconds"],
            confirmed_failure=episode["failure_confirmed"],
        ),
    )
    return record


def _load_split(directory: Path, label: str) -> list[_Episode]:
    if not directory.is_dir():
        raise ValueError(f"Missing {label} directory: {directory}")
    paths = sorted(path for path in directory.glob("*.npz") if path.is_file())
    if not paths:
        raise ValueError(f"The {label} split has no NPZ episodes: {directory}")
    records = []
    for path in paths:
        try:
            records.append(_read_episode(path))
        except (OSError, ValueError) as error:
            raise ValueError(f"Unsupported {label} episode {path}: {error}") from error
    return records


def _batch(records: Sequence[_Episode]) -> tuple[dict[str, Tensor], Tensor, Tensor]:
    if not records:
        raise ValueError("Cannot batch an empty episode split")
    episode_count = len(records)
    steps = max(len(record.requested_actions) for record in records)
    telemetry_dim = records[0].telemetry.shape[1]
    telemetry = np.zeros((episode_count, steps, telemetry_dim), dtype=np.float32)
    on_roof = np.zeros((episode_count, steps), dtype=bool)
    ramp_visible = np.zeros((episode_count, steps, 3), dtype=bool)
    roof_gap_depth = np.full((episode_count, steps), -1, dtype=np.int64)
    times = np.zeros((episode_count, steps), dtype=np.float64)
    actions = np.zeros((episode_count, steps), dtype=np.int64)
    targets = np.full((episode_count, steps, NUM_HORIZONS), -1, dtype=np.int8)
    for index, record in enumerate(records):
        length = len(record.requested_actions)
        rows = slice(0, length)
        telemetry[index, rows] = record.telemetry
        on_roof[index, rows] = record.on_roof
        ramp_visible[index, rows] = record.ramp_visible
        roof_gap_depth[index, rows] = record.roof_gap_depth
        times[index, rows] = record.observation_times_seconds
        times[index, length:] = record.observation_times_seconds[-1]
        actions[index, rows] = record.requested_actions
        targets[index, rows] = record.targets
    inputs = {
        "telemetry": torch.from_numpy(telemetry),
        "on_roof": torch.from_numpy(on_roof),
        "ramp_visible": torch.from_numpy(ramp_visible),
        "roof_gap_depth": torch.from_numpy(roof_gap_depth),
        "observation_times_seconds": torch.from_numpy(times),
    }
    return inputs, torch.from_numpy(actions), torch.from_numpy(targets)


def _split_metadata(records: Sequence[_Episode]) -> dict[str, Any]:
    return {
        "episodes_total": len(records),
        "episodes_used": sum(record.verified for record in records),
        "unverified_starts": sum(not record.verified for record in records),
        "episodes": [
            {
                "path": record.path,
                "archive_sha256": record.archive_sha256,
                "clip_sha256": record.clip_sha256,
                "start_context": record.start_context,
                "used": record.verified,
            }
            for record in records
        ],
    }


@torch.no_grad()
def _held_out_metrics(
    model: RouteRiskModel, train_actions: Tensor, train_targets: Tensor, records: Sequence[_Episode]
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    if records:
        inputs, actions, targets = _batch(records)
        survival, _ = model(**inputs)
        predicted = _requested_survival(survival, actions)
    else:
        actions = torch.empty((0, 0), dtype=torch.long)
        targets = torch.empty((0, 0, NUM_HORIZONS), dtype=torch.int8)
        predicted = torch.empty((0, 0, NUM_HORIZONS), dtype=torch.float32)
    def scores(action: int | None) -> list[dict[str, Any]]:
        metrics = []
        for horizon, seconds in enumerate(SURVIVAL_HORIZONS_SECONDS):
            trained = train_targets[..., horizon] >= 0
            observed = targets[..., horizon] >= 0
            if action is not None:
                trained &= train_actions == action
                observed &= actions == action
            support = torch.bincount(train_actions[trained], minlength=NUM_ACTIONS)
            unsupported = int((support[actions[observed]] == 0).sum())
            train_labels = train_targets[..., horizon][trained].float()
            labels = targets[..., horizon][observed].float()
            count, positives = labels.numel(), int(labels.sum())
            baseline = float(train_labels.mean()) if train_labels.numel() else None
            brier = constant_brier = None
            status = "untested"
            if count and not unsupported and baseline is not None:
                estimates = predicted[..., horizon][observed]
                brier = float(torch.mean((estimates - labels) ** 2))
                constant_brier = float(torch.mean((baseline - labels) ** 2))
                both_classes = 0 < positives < count and 0 < baseline < 1
                status = "measured" if both_classes else "single_outcome"
            metrics.append({
                "horizon_seconds": seconds, "status": status,
                "samples": count, "unsupported_samples": unsupported,
                "positives": positives, "negatives": count - positives,
                "brier": brier, "training_samples": train_labels.numel(),
                "training_constant": baseline, "constant_brier": constant_brier,
            })
        return metrics

    return scores(None), {ACTION_NAMES[a]: scores(a) for a in range(NUM_ACTIONS)}


def save_route_risk_checkpoint(
    path: str | Path,
    model: RouteRiskModel,
    *,
    metadata: dict[str, Any],
) -> Path:
    """Atomically save weights and reproducibility metadata without actor or optimizer state."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_version": ROUTE_RISK_CHECKPOINT_VERSION,
        "model_type": ROUTE_RISK_MODEL_TYPE,
        "model_config": model.config.to_dict(),
        "horizons_seconds": list(SURVIVAL_HORIZONS_SECONDS),
        "model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "metadata": metadata,
    }
    # Publish without replacing a previous model or an input archive.
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".tmp") as temporary:
        torch.save(payload, temporary)
        temporary.flush()
        os.fsync(temporary.fileno())
        os.link(temporary.name, output)
    return output


def load_route_risk_checkpoint(
    path: str | Path, *, device: str | torch.device = "cpu"
) -> tuple[RouteRiskModel, dict[str, Any]]:
    """Load only the risk checkpoint schema with tensor-safe torch loading."""
    raw = torch.load(Path(path), map_location=device, weights_only=True)
    if not isinstance(raw, dict) or raw.get("model_type") != ROUTE_RISK_MODEL_TYPE:
        raise ValueError("Unsupported route-risk checkpoint model type")
    if raw.get("checkpoint_version") != ROUTE_RISK_CHECKPOINT_VERSION:
        raise ValueError("Unsupported route-risk checkpoint version")
    if raw.get("horizons_seconds") != list(SURVIVAL_HORIZONS_SECONDS):
        raise ValueError("Unsupported route-risk survival horizons")
    model = RouteRiskModel(RouteRiskConfig.from_dict(raw["model_config"]))
    model.load_state_dict(raw["model_state"], strict=True)
    model.to(device).eval()
    return model, raw


def train_route_risk(
    train_dir: str | Path,
    held_out_dir: str | Path,
    output: str | Path,
    *,
    epochs: int = 50,
    learning_rate: float = 1.0e-3,
    hidden_dim: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit a CPU risk model from separate episode splits and save its checkpoint."""
    if epochs < 1 or hidden_dim < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("epochs, hidden_dim, and learning_rate must be positive")
    if Path(output).exists():
        raise FileExistsError(f"Select a new output path: {output}")
    train_path, held_out_path = Path(train_dir), Path(held_out_dir)
    if train_path.resolve() == held_out_path.resolve():
        raise ValueError("Train and held-out directories must differ")
    train_records = _load_split(train_path, "training")
    held_out_records = _load_split(held_out_path, "held-out")
    all_records = [("training", record) for record in train_records] + [
        ("held-out", record) for record in held_out_records
    ]
    observation = all_records[0][1].observation
    seen_clips: dict[str, tuple[str, str]] = {}
    for split, record in all_records:
        if record.observation != observation:
            raise ValueError(f"Differing observation settings: {record.path}")
        if record.clip_sha256 in seen_clips:
            other_split, other_path = seen_clips[record.clip_sha256]
            raise ValueError(
                f"Duplicate episode clip in {split} split: {record.path}; first seen in {other_split}: {other_path}"
            )
        seen_clips[record.clip_sha256] = (split, record.path)

    # Unverified starts are reported and excluded, never treated as natural episodes.
    train_used = [record for record in train_records if record.verified]
    held_out_used = [record for record in held_out_records if record.verified]
    if not train_used:
        raise ValueError("No usable training targets: no verified training episodes")
    train_inputs, train_actions, train_targets = _batch(train_used)
    if not bool((train_targets >= 0).any()):
        raise ValueError("No usable training targets after censoring and start-context checks")

    torch.manual_seed(seed)
    model = RouteRiskModel(
        RouteRiskConfig(telemetry_dim=train_inputs["telemetry"].shape[-1], hidden_dim=hidden_dim)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.eval()
    with torch.no_grad():
        initial_survival, _ = model(**train_inputs)
        initial_loss = float(observed_survival_loss(initial_survival, train_actions, train_targets))
    for _ in range(epochs):
        model.train()
        survival, _ = model(**train_inputs)
        loss = observed_survival_loss(survival, train_actions, train_targets)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Non-finite route-risk training loss")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        final_survival, _ = model(**train_inputs)
        final_loss = float(observed_survival_loss(final_survival, train_actions, train_targets))
    if not np.isfinite(final_loss):
        raise RuntimeError("Non-finite final route-risk training loss")
    metrics, per_action = _held_out_metrics(model, train_actions, train_targets, held_out_used)
    train_split = _split_metadata(train_records)
    held_out_split = _split_metadata(held_out_records)
    metadata = {
        "source": "offline_native_episodes",
        "observation": observation,
        "training": {
            "seed": seed,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "hidden_dim": hidden_dim,
            "optimizer": "Adam",
            "initial_loss": initial_loss,
            "final_loss": final_loss,
        },
        "train": train_split,
        "held_out": held_out_split,
        "held_out_metrics": metrics,
        "held_out_by_action": per_action,
        "versions": {
            "python": platform.python_version(),
            "numpy": str(np.__version__),
            "torch": str(torch.__version__),
        },
    }
    saved = save_route_risk_checkpoint(output, model, metadata=metadata)
    return {
        "checkpoint": str(saved),
        "train_episodes": train_split["episodes_total"],
        "train_episodes_used": train_split["episodes_used"],
        "train_unverified_starts": train_split["unverified_starts"],
        "held_out_episodes": held_out_split["episodes_total"],
        "held_out_episodes_used": held_out_split["episodes_used"],
        "held_out_unverified_starts": held_out_split["unverified_starts"],
        "train_samples": int((train_targets >= 0).sum()),
        "initial_train_loss": initial_loss,
        "final_train_loss": final_loss,
        "held_out_metrics": metrics,
        "held_out_by_action": per_action,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--held-out-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = train_route_risk(
            args.train_dir,
            args.held_out_dir,
            args.output,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            hidden_dim=args.hidden_dim,
            seed=args.seed,
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
