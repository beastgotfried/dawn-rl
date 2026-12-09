"""Train a pixel-only policy on gameplay video whose actions were read by the action reader.

Step files come from scripts/subway_video_dataset.py. The reader names the action that
starts at each step from the frames after it; the policy then learns to choose that action
from the frames up to that step only. Steps that the reader cannot name stay out of training.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .policy import SubwayImpalaActorCritic, SubwayPolicyConfig, save_subway_checkpoint
from .reader import NUM_ACTIONS, ActionReader, ConsensusReader, per_class_scores
from .video import gameplay_runs

_HFLIP_ACTION = torch.tensor([0, 2, 1, 3, 4])


def label_chunk(
    reader: ActionReader | ConsensusReader,
    screens: np.ndarray,
    gameplay: np.ndarray,
    *,
    min_confidence: float,
    skip_start_steps: int = 15,
    min_run_steps: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (action, confidence) per step; -1 marks a step that must not be trained on.

    Left out: steps outside gameplay, the first `skip_start_steps` of each run (the camera
    swoop at a run start reads as false swipes), the last steps of a run that the reader
    cannot see past, and swipes read with low confidence.
    """
    actions = np.full(len(screens), -1, dtype=np.int64)
    confidence = np.zeros(len(screens), dtype=np.float32)
    for start, stop in gameplay_runs(gameplay, min_steps=min_run_steps):
        run_actions, run_confidence = reader.read(screens[start:stop], [stop - start], min_confidence=min_confidence)
        run_actions[:skip_start_steps] = -1
        actions[start:stop] = run_actions
        confidence[start:stop] = run_confidence
    return actions, confidence


def label_step_files(
    reader: ActionReader | ConsensusReader,
    steps_dir: str | Path,
    *,
    min_confidence: float,
    tag: str,
) -> dict[str, Any]:
    """Write `<chunk>.<tag>.labels.npz` next to every chunk and return the label counts."""
    steps_dir = Path(steps_dir)
    totals = np.zeros(NUM_ACTIONS + 1, dtype=np.int64)  # last slot: left out
    per_video: dict[str, list[int]] = {}
    for index_file in sorted(steps_dir.glob("*.json")):
        index = json.loads(index_file.read_text(encoding="utf-8"))
        counts = np.zeros(NUM_ACTIONS + 1, dtype=np.int64)
        for chunk in index["chunks"]:
            data = np.load(steps_dir / chunk["file"])
            actions, confidence = label_chunk(reader, data["screens"], data["gameplay"], min_confidence=min_confidence)
            np.savez_compressed(
                steps_dir / chunk["file"].replace(".npz", f".{tag}.labels.npz"), actions=actions, confidence=confidence
            )
            counts += np.bincount(np.where(actions < 0, NUM_ACTIONS, actions), minlength=NUM_ACTIONS + 1)
        per_video[index_file.stem] = counts.tolist()
        totals += counts
    return {"per_video": per_video, "total": totals.tolist(), "order": ["NOOP", "LEFT", "RIGHT", "JUMP", "ROLL", "left_out"]}


def train_video_policy(
    steps_dir: str | Path,
    *,
    tag: str,
    output_checkpoint: str | Path,
    videos: list[str] | None = None,
    holdout_every: int = 5,
    epochs: int = 8,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    device: str = "cpu",
    seed: int = 0,
    observation_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Behaviour cloning on labelled step files; every `holdout_every`-th chunk is held out."""
    started = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    steps_dir = Path(steps_dir)
    chunks: list[str] = []
    for index_file in sorted(steps_dir.glob("*.json")):
        if videos is not None and index_file.stem not in videos:
            continue
        chunks.extend(chunk["file"] for chunk in json.loads(index_file.read_text(encoding="utf-8"))["chunks"])
    if len(chunks) < 2:
        raise ValueError("Need at least two step chunks: one to train on and one to hold out")
    held = [c for i, c in enumerate(chunks) if i % holdout_every == holdout_every - 1] or chunks[-1:]
    train = [c for c in chunks if c not in held]

    def load(chunk: str) -> tuple[np.ndarray, np.ndarray]:
        labels = np.load(steps_dir / chunk.replace(".npz", f".{tag}.labels.npz"))["actions"]
        keep = np.flatnonzero(labels >= 0)
        return np.load(steps_dir / chunk)["screens"][keep], labels[keep]

    counts = np.zeros(NUM_ACTIONS, dtype=np.float64)
    for chunk in train:
        labels = np.load(steps_dir / chunk.replace(".npz", f".{tag}.labels.npz"))["actions"]
        counts += np.bincount(labels[labels >= 0], minlength=NUM_ACTIONS)
    class_weights = torch.as_tensor(np.clip(counts.max() / np.maximum(counts, 1.0), 1.0, 12.0), dtype=torch.float32, device=device)

    first = np.load(steps_dir / chunks[0])["screens"]
    model = SubwayImpalaActorCritic(
        SubwayPolicyConfig(
            frame_stack=first.shape[1] // 3, image_height=first.shape[2], image_width=first.shape[3],
            telemetry_dim=0, critic_reads_telemetry=False,
        )
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    def evaluate() -> tuple[dict[str, dict[str, float]], float]:
        model.eval()
        truth: list[np.ndarray] = []
        said: list[np.ndarray] = []
        with torch.no_grad():
            for chunk in held:
                screens, labels = load(chunk)
                for s in range(0, len(labels), 256):
                    logits, _ = model(torch.as_tensor(screens[s : s + 256]).to(device))
                    said.append(logits.argmax(dim=-1).cpu().numpy())
                truth.append(labels)
        truth_all, said_all = np.concatenate(truth), np.concatenate(said)
        return per_class_scores(truth_all, said_all), float((truth_all == said_all).mean())

    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        losses: list[float] = []
        for chunk_index in rng.permutation(len(train)):
            screens, labels = load(train[chunk_index])
            model.train()
            order = rng.permutation(len(labels))
            for s in range(0, len(order), batch_size):
                idx = np.sort(order[s : s + batch_size])
                x = torch.as_tensor(screens[idx])
                y = torch.as_tensor(labels[idx])
                if rng.random() < 0.5:  # mirror the picture and swap the left and right labels
                    x = torch.flip(x, dims=[3])
                    y = _HFLIP_ACTION[y]
                logits, _ = model(x.to(device))
                loss = F.cross_entropy(logits, y.to(device), weight=class_weights)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.item()))
        scores, accuracy = evaluate()
        history.append({"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4), "held_out_accuracy": round(accuracy, 4), "held_out": scores})

    metadata: dict[str, Any] = {"source": "video_bc", "label_tag": tag, "train_chunks": train, "held_out_chunks": held}
    if observation_metadata is not None:
        metadata["observation"] = observation_metadata
    path = save_subway_checkpoint(
        output_checkpoint, model=model, optimizer=optimizer, counters={"policy_version": 0}, metadata=metadata
    )
    return {
        "saved_checkpoint": str(path),
        "train_chunks": len(train),
        "held_out_chunks": len(held),
        "label_counts_train": {name: int(counts[i]) for i, name in enumerate(["NOOP", "LEFT", "RIGHT", "JUMP", "ROLL"])},
        "final": history[-1],
        "history": [{k: h[k] for k in ("epoch", "train_loss", "held_out_accuracy")} for h in history],
        "wall_seconds": round(time.perf_counter() - started, 1),
    }
