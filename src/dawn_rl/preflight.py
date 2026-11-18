"""Reproducible checks for the offline environment and Parsewave seam.

The preflight command keeps external game access separate from local checks.
It verifies the Gymnasium contract, the calibrated Android action seam, and an
optional live Astra request against a supplied screenshot.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from gymnasium.utils.env_checker import check_env

from .android import (
    DriveButtonCalibration, DryRunTransport, FrameDifferenceDetector,
    SlingCalibration, execute_drive_action, execute_shot,
)
from .env import MockAngryBirdsEnv
from .hcr import HCRAction, MockHillClimbEnv
from .hcr_parsewave import PiParsewaveHCRClient
from .parsewave import PiParsewaveClient


def check_mock_environment() -> dict[str, Any]:
    """Validate the mock environment and execute one perfect proposal shot."""

    env = MockAngryBirdsEnv()
    check_env(env, skip_render_check=True)
    observation, reset_info = env.reset(seed=7, options={"level_id": "mock-001"})
    action = {"target_index": 0, "delta_angle": 0.0, "delta_power": 0.0}
    next_observation, reward, terminated, truncated, info = env.step(action)
    env.close()
    return {
        "level_id": reset_info["level_id"],
        "observation_valid": env.observation_space.contains(observation),
        "next_observation_valid": env.observation_space.contains(next_observation),
        "reward": reward,
        "hit": info["hit"],
        "terminated": terminated,
        "truncated": truncated,
    }


def check_hcr_environment() -> dict[str, Any]:
    """Validate the deterministic HCR1 driving contract and one control step."""

    env = MockHillClimbEnv(action_repeat=1)
    check_env(env, skip_render_check=True)
    observation, reset_info = env.reset(seed=7, options={"level_id": "countryside"})
    next_observation, reward, terminated, truncated, info = env.step(HCRAction.ACCELERATE)
    env.close()
    return {
        "level_id": reset_info["level_id"],
        "observation_valid": env.observation_space.contains(observation),
        "next_observation_valid": env.observation_space.contains(next_observation),
        "progress_delta": info["progress_delta"],
        "reward": reward,
        "terminated": terminated,
        "truncated": truncated,
    }


def check_android_seam(output_dir: str | Path) -> dict[str, Any]:
    """Exercise screenshot, calibration, gesture, and settled-frame handling."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    transport = DryRunTransport()
    before = transport.capture_screenshot(output_dir / "before.png")
    calibration = SlingCalibration(500, 1000, 200, 1080, 2400)
    endpoint = execute_shot(
        transport,
        calibration,
        angle_degrees=42.0,
        power=0.78,
    )
    after = transport.capture_screenshot(output_dir / "after.png")
    return {
        "before_frame": str(before),
        "after_frame": str(after),
        "endpoint": list(endpoint),
        "settled": FrameDifferenceDetector().is_settled(before, after),
        "events": len(transport.events),
    }


def check_hcr_controls() -> dict[str, Any]:
    """Validate drive action routing without opening a device."""

    transport = DryRunTransport()
    calibration = DriveButtonCalibration((100, 800), (1900, 800), 2000, 1000)
    for action in HCRAction:
        execute_drive_action(transport, calibration, action, duration_ms=160)
    return {"mode": "dry_run", "events": transport.events}


def check_parsewave(
    image_path: str | Path,
    model: str = "parsewave/gpt-6-astra",
    game: str = "hcr1",
) -> dict[str, Any]:
    """Send one screenshot through the configured Parsewave route."""

    started = time.perf_counter()
    if game not in {"hcr1", "angry-birds"}:
        raise ValueError(f"unsupported game: {game}")
    client = PiParsewaveHCRClient(model=model) if game == "hcr1" else PiParsewaveClient(model=model)
    proposal = client.propose(image_path)
    return {
        "model": model,
        "game": game,
        "latency_seconds": round(time.perf_counter() - started, 3),
        "proposal": proposal.to_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--game",
        choices=("hcr1", "angry-birds"),
        default="hcr1",
        help="Proposal schema for the optional live model call (default: hcr1).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/preflight"),
        help="Directory for dry-run screenshots.",
    )
    parser.add_argument(
        "--live-parsewave",
        action="store_true",
        help="Run one external Astra request through the configured pi route.",
    )
    parser.add_argument(
        "--frame",
        type=Path,
        help="Screenshot to send when --live-parsewave is set.",
    )
    parser.add_argument(
        "--model",
        default="parsewave/gpt-6-astra",
        help="Parsewave model identifier for the live request.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results: dict[str, Any] = {
        "mock_environment": check_mock_environment(),
        "hcr_environment": check_hcr_environment(),
        "hcr_controls": check_hcr_controls(),
        "android_seam": check_android_seam(args.output_dir),
    }
    if args.live_parsewave:
        if args.frame is None:
            raise SystemExit("--frame is required with --live-parsewave")
        results["parsewave"] = check_parsewave(args.frame, args.model, args.game)
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
