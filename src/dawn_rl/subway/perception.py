"""Train a compact pixel-only multitask CNN from weak Subway detector labels."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .features import SINGLE_STEP_FEATURE_DIM, _DEPTH_BANDS_540x1200, _lane_x_bounds
from .learner import _load_bc_dataset

MODEL_TYPE = "dawn_subway_perception_cnn"
CHECKPOINT_VERSION = 1
OBSERVATION_SHAPE = (12, 120, 84)
GRID_THRESHOLDS = np.asarray([0.42, 0.5, 0.5, 0.25], dtype=np.float32)
METRIC_NAMES = ("blocked", "jump", "roll", "coin", "roof", "ramp")
LABEL_SOURCE = {
    "kind": "weak_detectors_not_verified_truth",
    "lane": "telemetry[:, 0:3] one-hot; visual_confident masks lane loss and metrics",
    "grid": "telemetry[:, 6:78] reshaped to (N, 3, 6, 4), thresholds [0.42, 0.5, 0.5, 0.25]",
    "roof": "on_roof",
    "ramp": "ramp_visible",
    "not_model_inputs": ["telemetry", "actions", "visual_confident", "future frames"],
    "not_predicted": "roof_gap_depth",
}


@dataclass(frozen=True)
class _PerceptionDataset:
    screens: np.ndarray
    lane: np.ndarray
    grid: np.ndarray
    roof: np.ndarray
    ramp: np.ndarray
    confident: np.ndarray
    observation: dict[str, Any]
    train_indices: np.ndarray
    validation_indices: np.ndarray
    split: dict[str, Any]


def _validate_observation(raw: dict[str, Any] | None) -> dict[str, Any]:
    if raw is None:
        raise ValueError("Perception dataset requires observation metadata")
    required = {
        "control_hz", "crop_top_fraction", "crop_bottom_fraction", "mask_overlay_band",
        "obs_width", "obs_height", "frame_stack",
    }
    if not required <= set(raw):
        raise ValueError("Observation metadata lacks required settings")
    dimensions = tuple(raw[name] for name in ("obs_width", "obs_height", "frame_stack"))
    if any(type(value) is not int for value in dimensions) or dimensions != (84, 120, 4):
        raise ValueError("Observation metadata does not match (12, 120, 84) RGB stacks")
    try:
        control_hz = float(raw["control_hz"])
        crops = np.asarray([raw["crop_top_fraction"], raw["crop_bottom_fraction"]], dtype=np.float64)
        mask = raw["mask_overlay_band"]
        if mask is not None and (not isinstance(mask, list) or len(mask) != 2):
            raise ValueError("mask_overlay_band must be null or a pair")
        mask_values = np.asarray([] if mask is None else mask, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid observation metadata values") from error
    if not np.isfinite(control_hz) or control_hz <= 0:
        raise ValueError("Observation metadata control_hz must be finite and positive")
    if not np.isfinite(crops).all() or np.any((crops < 0) | (crops >= 1)) or float(crops.sum()) >= 1:
        raise ValueError("Invalid observation metadata crop fractions")
    if not np.isfinite(mask_values).all() or (
        mask_values.size and not 0 <= mask_values[0] < mask_values[1] <= 1
    ):
        raise ValueError("Invalid observation metadata mask band")
    return dict(raw)


def _load_perception_dataset(path: Path) -> _PerceptionDataset:
    base = _load_bc_dataset(path)
    if base.screens.ndim != 4 or tuple(base.screens.shape[1:]) != OBSERVATION_SHAPE or base.screens.dtype != np.uint8:
        raise ValueError("Perception screens must be uint8 with shape (N, 12, 120, 84)")
    count = len(base.screens)
    if base.telemetry.shape != (count, SINGLE_STEP_FEATURE_DIM):
        raise ValueError(f"Perception telemetry must have shape (N, {SINGLE_STEP_FEATURE_DIM})")
    if not path.with_suffix(".json").exists():
        raise ValueError("Perception training requires the recorder JSON sidecar")
    if len(base.episode_steps) < 5:
        raise ValueError("Perception training requires at least five complete episodes")
    observation = _validate_observation(base.observation)

    with np.load(path, allow_pickle=False) as raw:
        missing = {"on_roof", "ramp_visible", "roof_gap_depth", "visual_confident"} - set(raw.files)
        if missing:
            raise ValueError(f"Perception dataset lacks arrays: {sorted(missing)}")
        roof = np.asarray(raw["on_roof"])
        ramp = np.asarray(raw["ramp_visible"])
        gaps = np.asarray(raw["roof_gap_depth"])
        confident = np.asarray(raw["visual_confident"])
    if roof.shape != (count,) or roof.dtype != np.bool_:
        raise ValueError("on_roof must be a boolean array with shape (N,)")
    if ramp.shape != (count, 3) or ramp.dtype != np.bool_:
        raise ValueError("ramp_visible must be a boolean array with shape (N, 3)")
    if gaps.shape != (count,) or gaps.dtype != np.int16 or np.any((gaps < -1) | (gaps > 2)):
        raise ValueError("roof_gap_depth must be int16 and contain -1 or a depth in [0, 2]")
    if confident.shape != (count,) or confident.dtype != np.bool_:
        raise ValueError("visual_confident must be a boolean array with shape (N,)")

    lane_one_hot = base.telemetry[:, :3]
    if not np.all((lane_one_hot == 0) | (lane_one_hot == 1)) or not np.all(lane_one_hot.sum(axis=1) == 1):
        raise ValueError("Perception lane labels must be one-hot in telemetry[:, 0:3]")
    grid_values = base.telemetry[:, 6:78]
    if not np.isfinite(grid_values).all() or np.any((grid_values < 0) | (grid_values > 1)):
        raise ValueError("Perception grid labels must be finite values in [0, 1]")
    lane = lane_one_hot.argmax(axis=1).astype(np.int64, copy=False)
    grid = grid_values.reshape(count, 3, 6, 4) >= GRID_THRESHOLDS

    train_indices: list[np.ndarray] = []
    validation_indices: list[np.ndarray] = []
    train_episodes: list[dict[str, Any]] = []
    validation_episodes: list[dict[str, Any]] = []
    seen_content: dict[str, int | str] = {}
    row_start = 0
    for index, (steps, episode_id) in enumerate(zip(base.episode_steps, base.episode_ids)):
        row_stop = row_start + steps
        pixels = np.ascontiguousarray(base.screens[row_start:row_stop])
        digest = hashlib.sha256(memoryview(pixels).cast("B")).hexdigest()
        if digest in seen_content:
            raise ValueError(
                f"Duplicate perception episode screen content: {episode_id!r} and {seen_content[digest]!r}"
            )
        seen_content[digest] = episode_id
        entry = {
            "id": episode_id, "sha256": digest, "steps": steps,
            "row_start": row_start, "row_stop": row_stop,
        }
        rows = np.arange(row_start, row_stop, dtype=np.int64)
        if index % 5 == 4:
            validation_indices.append(rows)
            validation_episodes.append(entry)
        else:
            train_indices.append(rows)
            train_episodes.append(entry)
        row_start = row_stop
    split = {
        "method": "every_fifth_complete_episode",
        "holdout_every": 5,
        "train_episodes": train_episodes,
        "validation_episodes": validation_episodes,
    }
    return _PerceptionDataset(
        screens=base.screens,
        lane=lane,
        grid=grid,
        roof=roof,
        ramp=ramp,
        confident=confident,
        observation=observation,
        train_indices=np.concatenate(train_indices),
        validation_indices=np.concatenate(validation_indices),
        split=split,
    )


class LocalBarrierHead(nn.Module):
    """Share one classifier across lane cells instead of predicting small bars from the entire scene."""

    def __init__(self, observation: dict[str, Any]) -> None:
        super().__init__()
        # The 540x960 view occupies rows 120:1080 on the detector's reference canvas.
        crop_top = round(960 * float(observation["crop_top_fraction"]))
        first = 120 + crop_top
        height = 960 - crop_top - round(960 * float(observation["crop_bottom_fraction"]))
        if height <= 0:
            raise ValueError("The crop leaves no visible rows for the barrier classifier")
        grids = []
        for camera in (-1, 0, 1):
            cells = []
            for lane in range(3):
                for top, bottom in _DEPTH_BANDS_540x1200:
                    left, right = _lane_x_bounds(lane, (top + bottom) / 2, camera)
                    span = right - left
                    x = torch.linspace(left - 0.4 * span, right + 0.4 * span, 24)
                    y = torch.linspace(top - (bottom - top), bottom + 0.5 * (bottom - top), 24)
                    yy, xx = torch.meshgrid(y, x, indexing="ij")
                    cells.append(torch.stack([2 * xx / 540 - 1, 2 * (yy - first) / height - 1], dim=-1))
            grids.append(torch.cat(cells))
        self.register_buffer("grids", torch.stack(grids))
        self.classifier = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(12, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 3 * 3, 32), nn.ReLU(), nn.Linear(32, 2),
        )

    def forward(self, pixels: Tensor, lane_logits: Tensor) -> Tensor:
        grid = self.grids.index_select(0, lane_logits.argmax(dim=1))
        # Only the predicted lane selects a projection. The teacher never supplies the crop.
        strips = F.grid_sample(pixels[:, -3:], grid, align_corners=False)
        cells = strips.reshape(-1, 3, 18, 24, 24).transpose(1, 2).reshape(-1, 3, 24, 24)
        return self.classifier(cells).reshape(-1, 3, 6, 2)


class SubwayPerceptionCNN(nn.Module):
    """Convolutional multitask perception model with pixels as its only input."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(12, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
        )
        self.trunk = nn.Sequential(nn.Flatten(), nn.Linear(64 * 8 * 6, 128), nn.ReLU())
        self.lane_head = nn.Linear(128, 3)
        self.grid_head = nn.Linear(128, 3 * 6 * 4)
        self.roof_head = nn.Linear(128, 1)
        self.ramp_head = nn.Linear(128, 3)
        self.barriers: LocalBarrierHead | None = None

    def forward(self, screen: Tensor) -> dict[str, Tensor]:
        if screen.ndim != 4 or tuple(screen.shape[1:]) != OBSERVATION_SHAPE:
            raise ValueError("screen must have shape (B, 12, 120, 84)")
        if screen.dtype != torch.uint8:
            raise TypeError("screen must contain uint8 RGB pixels")
        pixels = screen.float().div_(255.0)
        hidden = self.trunk(self.encoder(pixels))
        lane = self.lane_head(hidden)
        grid = self.grid_head(hidden).reshape(-1, 3, 6, 4)
        if self.barriers is not None:
            local = self.barriers(pixels, lane)
            grid = torch.cat((grid[..., :1], local, grid[..., 3:]), dim=-1)
        return {
            "lane_logits": lane,
            "grid_logits": grid,
            "roof_logits": self.roof_head(hidden),
            "ramp_logits": self.ramp_head(hidden),
        }


def _device(name: str | torch.device) -> torch.device:
    device = torch.device(name)
    if device.type not in {"cpu", "mps"} or device.index is not None:
        raise ValueError("Perception device must be 'cpu' or 'mps'")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is not available")
    return device


def _positive_weights(target: np.ndarray, device: torch.device) -> Tensor:
    flat = target.reshape(-1, target.shape[-1]) if target.ndim > 1 else target.reshape(-1, 1)
    positives = flat.sum(axis=0, dtype=np.int64)
    negatives = flat.shape[0] - positives
    weights = np.ones(flat.shape[1], dtype=np.float32)
    present = positives > 0
    weights[present] = np.clip(negatives[present] / positives[present], 1.0, 8.0)
    return torch.as_tensor(weights, dtype=torch.float32, device=device)


def _loss(outputs: dict[str, Tensor], batch: dict[str, Tensor], weights: dict[str, Tensor]) -> Tensor:
    grid_loss = F.binary_cross_entropy_with_logits(
        outputs["grid_logits"], batch["grid"], pos_weight=weights["grid"]
    )
    roof_loss = F.binary_cross_entropy_with_logits(
        outputs["roof_logits"], batch["roof"], pos_weight=weights["roof"]
    )
    ramp_loss = F.binary_cross_entropy_with_logits(
        outputs["ramp_logits"], batch["ramp"], pos_weight=weights["ramp"]
    )
    if batch["confident"].any():
        lane_loss = F.cross_entropy(
            outputs["lane_logits"][batch["confident"]], batch["lane"][batch["confident"]]
        )
    else:
        lane_loss = grid_loss.new_zeros(())
    return lane_loss + grid_loss + roof_loss + ramp_loss


def _batch(data: _PerceptionDataset, rows: np.ndarray, device: torch.device) -> tuple[Tensor, dict[str, Tensor]]:
    screens = torch.as_tensor(data.screens[rows], dtype=torch.uint8, device=device)
    labels = {
        "lane": torch.as_tensor(data.lane[rows], dtype=torch.long, device=device),
        "grid": torch.as_tensor(data.grid[rows], dtype=torch.float32, device=device),
        "roof": torch.as_tensor(data.roof[rows, None], dtype=torch.float32, device=device),
        "ramp": torch.as_tensor(data.ramp[rows], dtype=torch.float32, device=device),
        "confident": torch.as_tensor(data.confident[rows], dtype=torch.bool, device=device),
    }
    return screens, labels


def _binary_scores(truth: np.ndarray, predictions: np.ndarray) -> dict[str, float | int | None]:
    truth = np.asarray(truth, dtype=bool).reshape(-1)
    predictions = np.asarray(predictions, dtype=bool).reshape(-1)
    positives = int(truth.sum())
    predicted = int(predictions.sum())
    true_positives = int((truth & predictions).sum())
    precision = true_positives / predicted if predicted else None
    recall = true_positives / positives if positives else None
    f1_denominator = positives + predicted
    f1 = 2 * true_positives / f1_denominator if f1_denominator else None
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "positives": positives,
        "predictions": predicted,
    }


def _evaluate(
    model: SubwayPerceptionCNN,
    data: _PerceptionDataset,
    rows: np.ndarray,
    weights: dict[str, Tensor],
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    model.eval()
    outputs: dict[str, list[np.ndarray]] = {name: [] for name in ("lane", "grid", "roof", "ramp")}
    total_loss = 0.0
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            selected = rows[start : start + batch_size]
            screens, labels = _batch(data, selected, device)
            predicted = model(screens)
            loss = _loss(predicted, labels, weights)
            total_loss += float(loss.item()) * len(selected)
            for name in outputs:
                outputs[name].append(predicted[f"{name}_logits"].cpu().numpy())
    lane_logits = np.concatenate(outputs["lane"])
    grid_logits = np.concatenate(outputs["grid"])
    roof_logits = np.concatenate(outputs["roof"])
    ramp_logits = np.concatenate(outputs["ramp"])
    confident = data.confident[rows]
    lane_accuracy = (
        float((lane_logits.argmax(axis=1)[confident] == data.lane[rows][confident]).mean())
        if confident.any()
        else None
    )
    metrics = {
        name: _binary_scores(data.grid[rows, :, :, channel], grid_logits[:, :, :, channel] >= 0)
        for channel, name in enumerate(METRIC_NAMES[:4])
    }
    metrics["roof"] = _binary_scores(data.roof[rows], roof_logits[:, 0] >= 0)
    metrics["ramp"] = _binary_scores(data.ramp[rows], ramp_logits >= 0)
    val_loss = total_loss / len(rows)
    if not np.isfinite(val_loss):
        raise FloatingPointError("Non-finite validation loss")
    return {"val_loss": val_loss, "lane_accuracy": lane_accuracy, "metrics": metrics}


def _report(
    epoch: int,
    epochs: int,
    train_loss: float | None,
    evaluation: dict[str, Any],
    started: float,
    model: SubwayPerceptionCNN,
    optimizer_steps: int,
) -> dict[str, Any]:
    return {
        "device": str(next(model.parameters()).device),
        "optimizer_steps": optimizer_steps,
        "epoch": epoch,
        "epochs": epochs,
        "train_loss": train_loss,
        **evaluation,
        "wall_seconds": time.perf_counter() - started,
    }


def _append_progress(path: Path | None, report: dict[str, Any]) -> None:
    if path is None:
        return
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(report, allow_nan=False) + "\n")


def _baseline(data: _PerceptionDataset) -> dict[str, Any]:
    train_confident = data.confident[data.train_indices]
    train_lanes = data.lane[data.train_indices][train_confident]
    counts = np.bincount(train_lanes, minlength=3)
    majority = int(counts.argmax()) if len(train_lanes) else None
    validation_confident = data.confident[data.validation_indices]
    validation_lanes = data.lane[data.validation_indices][validation_confident]
    accuracy = (
        float((validation_lanes == majority).mean())
        if majority is not None and len(validation_lanes)
        else None
    )
    return {
        "train_majority_lane": majority,
        "train_confident_counts": counts.tolist(),
        "validation_confident_rows": len(validation_lanes),
        "lane_accuracy": accuracy,
    }


def _save_new_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            try:
                torch.save(payload, handle)
            except Exception:
                path.unlink(missing_ok=True)
                raise
    except FileExistsError as error:
        raise FileExistsError(f"Refusing to overwrite existing model: {path}") from error


def train_perception(
    dataset: str | Path,
    *,
    output_checkpoint: str | Path,
    progress_path: str | Path | None = None,
    epochs: int = 10,
    device: str | torch.device = "cpu",
    seed: int = 0,
    batch_size: int = 32,
    refine_barriers_from: str | Path | None = None,
) -> dict[str, Any]:
    """Fit fixed-epoch pixel-only perception and return its held-episode report."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    output = Path(output_checkpoint)
    progress = Path(progress_path) if progress_path is not None else None
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing model: {output}")
    if progress is not None and progress.resolve() == output.resolve():
        raise ValueError("Progress and checkpoint paths must differ")
    if progress is not None and progress.exists():
        raise FileExistsError(f"Choose a new progress file: {progress}")
    started = time.perf_counter()
    data = _load_perception_dataset(Path(dataset))
    dev = _device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if refine_barriers_from is None:
        model = SubwayPerceptionCNN().to(dev)
    else:
        model, prior = load_perception_checkpoint(refine_barriers_from, device=dev)
        if prior["split"] != data.split or prior["observation"] != data.observation:
            raise ValueError("Refinement requires the original training split and observation settings")
        if model.barriers is not None:
            raise ValueError("Select the original perception checkpoint, not a refinement")
        model.requires_grad_(False)
        model.barriers = LocalBarrierHead(data.observation).to(dev)
    weights = {
        "grid": _positive_weights(data.grid[data.train_indices], dev),
        "roof": _positive_weights(data.roof[data.train_indices, None], dev),
        "ramp": _positive_weights(data.ramp[data.train_indices], dev),
    }
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)

    if progress is not None:
        progress.parent.mkdir(parents=True, exist_ok=True)
        progress.touch(exist_ok=False)
    optimizer_steps = 0
    pre_fit = _report(0, epochs, None, _evaluate(
        model, data, data.validation_indices, weights, dev, batch_size
    ), started, model, optimizer_steps)
    _append_progress(progress, pre_fit)
    final = pre_fit
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        order = rng.permutation(data.train_indices)
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            screens, labels = _batch(data, rows, dev)
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(model(screens), labels, weights)
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError(f"Non-finite training loss in epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer_steps += 1
            total_loss += float(loss.item()) * len(rows)
        final = _report(epoch, epochs, total_loss / len(order), _evaluate(
            model, data, data.validation_indices, weights, dev, batch_size
        ), started, model, optimizer_steps)
        _append_progress(progress, final)

    baseline = _baseline(data)
    weight_metadata = {name: value.detach().cpu().tolist() for name, value in weights.items()}
    metadata = {
        "observation": data.observation,
        "split": data.split,
        "label_source": LABEL_SOURCE,
        "grid_thresholds": GRID_THRESHOLDS.tolist(),
        "prediction_threshold": 0.5,
        "positive_weights": weight_metadata,
        "positive_weight_cap": 8.0,
        "training": {
            "epochs": epochs, "seed": seed, "batch_size": batch_size,
            "optimizer": "Adam", "learning_rate": 1e-3, "gradient_clip_norm": 1.0,
            "augmentation": None, "device": final["device"], "optimizer_steps": optimizer_steps,
            "barrier_refinement": model.barriers is not None,
        },
        "pre_fit": pre_fit,
        "final": final,
        "baseline": baseline,
    }
    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "model_type": MODEL_TYPE,
        "observation_shape": list(OBSERVATION_SHAPE),
        "model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "metadata": metadata,
    }
    _save_new_checkpoint(output, payload)
    return {
        "saved_checkpoint": str(output),
        "dataset": str(dataset),
        "split": data.split,
        "label_source": LABEL_SOURCE,
        "positive_weights": weight_metadata,
        "pre_fit": pre_fit,
        "final": final,
        "baseline": baseline,
        "wall_seconds": time.perf_counter() - started,
    }


def load_perception_checkpoint(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[SubwayPerceptionCNN, dict[str, Any]]:
    """Safely load a perception-only checkpoint and return (model, metadata)."""
    dev = _device(device)
    raw = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError("Invalid perception checkpoint")
    if raw.get("model_type") != MODEL_TYPE:
        raise ValueError(f"Unsupported perception checkpoint model_type: {raw.get('model_type')!r}")
    if raw.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported perception checkpoint version: {raw.get('checkpoint_version')!r}")
    if raw.get("observation_shape") != list(OBSERVATION_SHAPE):
        raise ValueError("Perception checkpoint observation shape is incompatible")
    metadata = raw.get("metadata")
    if not isinstance(metadata, dict) or not {"observation", "split", "label_source"} <= set(metadata):
        raise ValueError("Perception checkpoint lacks required metadata")
    model = SubwayPerceptionCNN()
    if metadata.get("training", {}).get("barrier_refinement"):
        model.barriers = LocalBarrierHead(_validate_observation(metadata["observation"]))
    model.load_state_dict(raw["model_state"], strict=True)
    model.to(dev).eval()
    return model, metadata


def predict_perception(model: SubwayPerceptionCNN, screen: np.ndarray) -> dict[str, Any]:
    """Predict one `(12,120,84)` uint8 stack; probability outputs use no telemetry."""
    screen = np.asarray(screen)
    if screen.shape != OBSERVATION_SHAPE:
        raise ValueError("screen must have shape (12, 120, 84)")
    if screen.dtype != np.uint8:
        raise TypeError("screen must contain uint8 RGB pixels")
    dev = next(model.parameters()).device
    with torch.no_grad():
        output = model(torch.as_tensor(screen, device=dev).unsqueeze(0))
        lane_probabilities = torch.softmax(output["lane_logits"], dim=1)[0].cpu().numpy()
        return {
            "lane": int(lane_probabilities.argmax()),
            "lane_probabilities": lane_probabilities,
            "grid": torch.sigmoid(output["grid_logits"])[0].cpu().numpy(),
            "on_roof": float(torch.sigmoid(output["roof_logits"])[0, 0].item()),
            "ramp_visible": torch.sigmoid(output["ramp_logits"])[0].cpu().numpy(),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--progress")
    parser.add_argument("--refine-barriers-from", type=Path, help="Freeze a 9:16 checkpoint and learn local jump/roll labels")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    report = train_perception(
        args.dataset,
        output_checkpoint=args.output,
        progress_path=args.progress,
        epochs=args.epochs,
        device=args.device,
        seed=args.seed,
        refine_barriers_from=args.refine_barriers_from,
    )
    print(json.dumps(report, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
