"""Offline 30 FPS / 20 Hz HUD-policy setup check, never a live game driver.

Images are replayed in memory with synthetic source timestamps. This validates
preprocessing, independent scheduling, model inference, and simulated held
controls. It cannot certify emulator frame delivery or physical control delay.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from .hud_observations import HudCalibration, HudObservationBuilder
from .realtime import (
    ControlLoop, ExpiringControlSink, FramePacket, ObservationMailbox,
    TimingConfig, TorchHudDecision, run_controller,
)


class ReplayFrameSource:
    """Repeated local image, NOT distinct live video or simulated game physics."""

    def __init__(self, pixels: np.ndarray):
        self.pixels = pixels.copy()
        self.sequence_id = 0
        self.closed = False

    def read_latest(self, timeout_seconds: float) -> FramePacket | None:
        if self.closed:
            return None
        now = time.monotonic()
        packet = FramePacket(self.pixels, now, now, self.sequence_id, 0, True)
        self.sequence_id += 1
        return packet

    def close(self):
        self.closed = True


def load_setup(path: Path | None) -> tuple[TimingConfig, HudCalibration]:
    if path is None:
        return TimingConfig(), HudCalibration()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or set(payload) != {"schema_version", "action_selection", "timing", "hud_calibration"}:
        raise ValueError("invalid setup configuration keys")
    if payload["schema_version"] != 1 or payload["action_selection"] != "per_tick_argmax":
        raise ValueError("setup requires schema 1 and per_tick_argmax")
    return TimingConfig(**payload["timing"]), HudCalibration(**payload["hud_calibration"])


def _rate(timestamps: list[float]) -> float | None:
    if len(timestamps) < 2 or timestamps[-1] <= timestamps[0]:
        return None
    return (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])


def _distribution(values: list[float]) -> dict | None:
    if not values:
        return None
    return {"median": float(np.median(values)), "p95": float(np.percentile(values, 95)), "max": max(values)}


def summarize_run(result: dict, timing: TimingConfig) -> dict:
    captures, ticks = result["captures"], result["ticks"]
    acted = [tick for tick in ticks if tick["status"] == "acted"]
    statuses = {status: sum(tick["status"] == status for tick in ticks)
                for status in sorted({tick["status"] for tick in ticks})}
    capture_hz = _rate([frame["captured_at"] for frame in captures])
    tick_hz = _rate([tick["tick_at"] for tick in ticks])
    action_hz = _rate([tick["dispatched_at"] for tick in acted])
    unexpected_skips = sum(count for status, count in statuses.items()
                           if status not in {"acted", "warming_history", "no_gameplay_frame"})
    passed = bool(capture_hz and tick_hz and action_hz
                  and capture_hz >= timing.capture_hz * 0.9
                  and tick_hz >= timing.control_hz * 0.9
                  and action_hz >= timing.control_hz * 0.9
                  and unexpected_skips == 0)
    return {
        "offline_timing_check_passed": passed,
        "capture_hz": capture_hz, "control_tick_hz": tick_hz, "acted_hz_after_warmup": action_hz,
        "capture_count": len(captures), "tick_count": len(ticks), "status_counts": statuses,
        "frame_age_ms": _distribution([tick["frame_age_ms"] for tick in acted]),
        "capture_to_simulated_dispatch_ms": _distribution([tick["capture_to_dispatch_ms"] for tick in acted]),
        "inference_and_output_ms": _distribution([(tick["inferred_at"] - tick["tick_at"]) * 1000 for tick in acted]),
        "preprocessing_and_publication_ms": _distribution([(frame["published_at"] - frame["received_at"]) * 1000 for frame in captures]),
    }


def _gradient_check(model, observation: dict[str, np.ndarray], device: str) -> dict:
    import copy
    import torch
    trial = copy.deepcopy(model).to(device).train()
    batch = {key: torch.from_numpy(np.stack([value, 255 - value])).to(device)
             for key, value in observation.items()}
    _, log_prob, entropy, values = trial.get_action_and_value(
        batch, action=torch.tensor([0, 2], device=device),
    )
    targets = torch.tensor([0.7, -0.3], device=device)
    loss = -(log_prob * targets).mean() + 0.5 * (values - targets).square().mean() - 0.01 * entropy.mean()
    loss.backward()
    by_branch = {}
    for branch in ("encoder", "embedding", "fuel_encoder", "rpm_encoder", "mlp", "policy_head", "value_head"):
        grads = [parameter.grad for name, parameter in trial.named_parameters() if name.startswith(branch + ".")]
        if not grads or any(grad is None or not bool(torch.isfinite(grad).all()) for grad in grads):
            raise RuntimeError(f"missing or nonfinite gradients in {branch}")
        norm = sum(float(grad.abs().sum().item()) for grad in grads)
        if norm <= 0:
            raise RuntimeError(f"no gradient through {branch}")
        by_branch[branch] = norm
    return {"all_branches_finite_nonzero_gradients": True, "branch_gradient_l1": by_branch,
            "optimizer_steps": 0, "gameplay_training": False}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--frame", type=Path, help="Saved image for replay; omit for synthetic pixels.")
    parser.add_argument("--duration", type=float, default=10.0, help="Seconds per backend, in (0,60].")
    parser.add_argument("--device", choices=("cpu", "mps", "auto", "all"), default="auto")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not np.isfinite(args.duration) or not 0 < args.duration <= 60:
        parser.error("duration must be in (0,60] seconds")
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        parser.error("install the optional policy dependencies: pip install -e '.[rl]'")
    from .hud_policy import HudImpalaActorCritic

    torch.set_num_threads(4)
    torch.manual_seed(7)
    timing, calibration = load_setup(args.config)
    available = torch.backends.mps.is_available()
    if args.device == "mps" and not available:
        parser.error("MPS is unavailable")
    devices = (["cpu", "mps"] if available else ["cpu"]) if args.device == "all" else [
        ("mps" if available else "cpu") if args.device == "auto" else args.device]
    if args.frame:
        with Image.open(args.frame) as frame:
            pixels = np.asarray(frame.convert("RGB"), dtype=np.uint8).copy()
        source_kind = "saved_image_replayed_with_synthetic_timestamps"
    else:
        pixels = np.random.default_rng(7).integers(0, 256,
            size=(calibration.screen_height, calibration.screen_width, 3), dtype=np.uint8)
        source_kind = "synthetic_image_replayed_with_synthetic_timestamps"
    sample_builder = HudObservationBuilder(calibration)
    observation = sample_builder.reset(pixels, timestamp_seconds=0.0, sequence_id=0)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    model = HudImpalaActorCritic().eval()
    checkpoint = model.save_checkpoint(output_dir / "untrained-hud-policy.pt")
    restored = HudImpalaActorCritic.load_checkpoint(checkpoint)
    with torch.inference_mode():
        batch = {key: torch.from_numpy(value).unsqueeze(0) for key, value in observation.items()}
        if not all(torch.equal(a, b) for a, b in zip(model(batch), restored(batch))):
            raise RuntimeError("checkpoint round-trip altered outputs")
    (output_dir / "setup.json").write_text(json.dumps({
        "schema_version": 1, "action_selection": "per_tick_argmax",
        "timing": asdict(timing), "hud_calibration": asdict(calibration),
    }, indent=2) + "\n", encoding="utf-8")
    checks = {}
    for device in devices:
        gradients = _gradient_check(model, observation, device)
        decision = TorchHudDecision(HudImpalaActorCritic.load_checkpoint(checkpoint), device=device)
        for _ in range(20):
            decision(observation)
        source = ReplayFrameSource(pixels)
        changes = []
        sink = ExpiringControlSink(lambda action: changes.append({"at": time.monotonic(), "action": action.name.lower()}))
        loop = ControlLoop(ObservationMailbox(HudObservationBuilder(calibration), timing), decision, sink, timing)
        result = run_controller(source, loop, duration_seconds=args.duration)
        summary = summarize_run(result, timing)
        checks[device] = {"gradients": gradients, "summary": summary, "run": result, "simulated_input_changes": changes}
    report = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_status": "untrained_random_initialization", "optimizer_steps": 0,
        "gameplay_training": False, "live_ready": False,
        "scope": "offline_memory_replay_and_simulated_controls_only",
        "source_kind": source_kind, "distinct_gameplay_frames": False,
        "timing_targets": asdict(timing), "hud_calibration": asdict(calibration),
        "model_config": asdict(model.config), "parameter_count": model.parameter_count,
        "checkpoint_round_trip_identical": True, "checkpoint": str(checkpoint),
        "torch_version": str(torch.__version__), "checks": checks,
        "remaining_live_gates": [
            "validated_30fps_device_frame_source_with_source_timestamps",
            "validated_persistent_device_controls_and_release_watchdog",
            "sustained_live_capture_to_effective_input_latency_measurements",
            "gameplay_terminal_detection_reward_extraction_and_reliable_resets",
            "PPO_collector_and_update_time_game_handling",
        ],
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"parameter_count": model.parameter_count, "training_status": report["training_status"],
                      "live_ready": False, "checks": {device: check["summary"] for device, check in checks.items()},
                      "report": str(output_dir / "report.json")}, indent=2, allow_nan=False))
    return 0 if all(check["summary"]["offline_timing_check_passed"] for check in checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
