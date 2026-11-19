"""Offline checks for the visual policy; never controls a device or trains HCR.

The gradient check uses synthetic targets on a disposable model copy. It proves
that optimization is wired correctly, not that the policy has learned to drive.
The saved checkpoint contains the original randomly initialized policy.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time

import numpy as np
from PIL import Image


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for report and untrained checkpoint.")
    parser.add_argument("--device", choices=("cpu", "mps", "auto", "all"), default="auto")
    parser.add_argument("--frame", type=Path, help="Optional saved screenshot; no device capture occurs.")
    parser.add_argument("--iterations", type=_positive_int, default=100)
    parser.add_argument("--warmup", type=_positive_int, default=20)
    parser.add_argument("--cpu-threads", type=_positive_int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    return parser


def _gradient_check(policy, observation, device: str) -> dict:
    import copy
    import torch

    trial = copy.deepcopy(policy).to(device).train()
    # Two different inputs exercise a nonconstant target. This is not a game
    # rollout, demonstration set, or PPO update.
    batch = torch.cat([observation, 255 - observation], dim=0).to(device)
    labels = torch.tensor([0, 2], dtype=torch.long, device=device)
    returns = torch.tensor([0.8, -0.4], dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(trial.parameters(), lr=1e-4)
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        sampled_actions, _, _, _ = trial.get_action_and_value(batch)
        if sampled_actions.shape != (2,) or not bool(((sampled_actions >= 0) & (sampled_actions < 3)).all()):
            raise RuntimeError("invalid sampled action during synthetic policy check")
    _, log_probs, entropy, values = trial.get_action_and_value(batch, action=labels)
    # A simple actor/value diagnostic, not PPO: advantages are synthetic and
    # there are no game rollouts, old-policy ratios, or clipped objectives.
    loss = -(log_probs * returns).mean() + 0.5 * (values - returns).square().mean() - 0.01 * entropy.mean()
    if not torch.isfinite(loss).item():
        raise RuntimeError(f"nonfinite synthetic loss on {device}")
    loss.backward()
    gradient_norms = {}
    before = {}
    for name, parameter in trial.named_parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all().item():
            raise RuntimeError(f"missing/nonfinite gradient: {device}/{name}")
        norm = float(parameter.grad.norm().item())
        gradient_norms[name] = norm
        before[name] = parameter.detach().clone()
    if not any(norm > 0 for norm in gradient_norms.values()):
        raise RuntimeError("synthetic gradient check produced only zero gradients")
    optimizer.step()
    changed = []
    for name, parameter in trial.named_parameters():
        if not torch.isfinite(parameter).all().item():
            raise RuntimeError(f"nonfinite parameter after optimizer step: {name}")
        if not torch.equal(before[name], parameter.detach()):
            changed.append(name)
    if not changed:
        raise RuntimeError("optimizer did not update any parameters")
    return {
        "purpose": "wiring_only_not_game_learning",
        "loss": float(loss.detach().item()),
        "all_parameter_gradients_finite": True,
        "sampled_actions_valid": True,
        "changed_parameter_tensors": changed,
        "gradient_norms": gradient_norms,
    }


def _benchmark(policy, observation, device: str, warmup: int, iterations: int) -> dict:
    import copy
    import torch

    candidate = copy.deepcopy(policy).to(device).eval()

    def decide() -> int:
        # Include host->device input transfer and host-readable action return.
        logits, _ = candidate(observation.to(device))
        action = int(logits.argmax(dim=-1).item())
        if device == "mps":
            torch.mps.synchronize()
        return action

    timings = []
    with torch.inference_mode():
        for _ in range(warmup):
            decide()
        for _ in range(iterations):
            started = time.perf_counter_ns()
            action = decide()
            timings.append((time.perf_counter_ns() - started) / 1_000_000)
    return {
        "device": device,
        "batch_size": 1,
        "iterations": iterations,
        "warmup_iterations": warmup,
        "includes": ["input_transfer", "cnn_mlp_forward", "argmax", "host_action_readback"],
        "excludes": ["emulator_capture", "image_preprocessing", "input_dispatch", "game_response", "training"],
        "median_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
        "p99_ms": float(np.percentile(timings, 99)),
        "min_ms": float(min(timings)),
        "max_ms": float(max(timings)),
        "samples_ms": timings,
        "last_action_from_untrained_policy": action,
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        parser.error("install the policy dependencies: python -m pip install -e '.[rl]'")
    from .observations import FrameStack
    from .policy import ImpalaActorCritic, PolicyConfig

    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    mps_available = torch.backends.mps.is_available()
    if args.device == "mps" and not mps_available:
        parser.error("MPS is unavailable; choose cpu or install an MPS-enabled PyTorch build")
    if args.device == "all":
        devices = ["cpu"] + (["mps"] if mps_available else [])
    elif args.device == "auto":
        devices = ["mps" if mps_available else "cpu"]
    else:
        devices = [args.device]
    config = PolicyConfig()
    stack = FrameStack(stack_size=config.frame_stack, width=config.image_width, height=config.image_height)
    if args.frame is not None:
        with Image.open(args.frame) as source:
            pixels = source.convert("RGB")
            stack.reset(pixels, timestamp_seconds=0.0, sequence_id=0)
        source_description = "saved_frame_repeated_for_initial_padding_not_motion_evidence"
    else:
        for index in range(config.frame_stack):
            pixels = rng.integers(0, 256, size=(config.image_height, config.image_width, 3), dtype=np.uint8)
            method = stack.reset if index == 0 else stack.append
            method(pixels, timestamp_seconds=index / 30.0, sequence_id=index)
        source_description = "synthetic_random_frames_not_game_experience"
    observation = torch.from_numpy(stack.observation()).unsqueeze(0)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    policy = ImpalaActorCritic(config).eval()
    checkpoint_path = output_dir / "untrained-policy.pt"
    policy.save_checkpoint(checkpoint_path)
    restored = ImpalaActorCritic.load_checkpoint(checkpoint_path).eval()
    with torch.inference_mode():
        expected = policy(observation)
        actual = restored(observation)
        if not all(torch.equal(a, b) for a, b in zip(expected, actual)):
            raise RuntimeError("checkpoint round-trip changed model outputs")
    checks = {}
    benchmarks = []
    for device in devices:
        checks[device] = _gradient_check(policy, observation, device)
        benchmarks.append(_benchmark(policy, observation, device, args.warmup, args.iterations))
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_status": "untrained_random_initialization",
        "gameplay_evaluated": False,
        "config": asdict(config),
        "parameter_count": sum(p.numel() for p in policy.parameters()),
        "input_shape": list(observation.shape),
        "input_source": source_description,
        "valid_input_frames": stack.valid_frames,
        "torch_version": str(torch.__version__),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_threads": args.cpu_threads,
        "mps_available": mps_available,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_round_trip_identical": True,
        "synthetic_gradient_checks": checks,
        "benchmarks": benchmarks,
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Keep stdout readable; the complete samples/gradient diagnostics are in JSON.
    summary = {key: report[key] for key in ("training_status", "gameplay_evaluated", "parameter_count", "input_shape", "mps_available", "checkpoint_round_trip_identical")}
    summary["benchmarks"] = [{k: v for k, v in result.items() if k != "samples_ms"} for result in benchmarks]
    summary["report_path"] = str(output_dir / "report.json")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
