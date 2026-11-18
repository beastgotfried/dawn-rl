"""Capture one live Hill Climb Racing control transition without training.

Before running the CLI, open ``com.fingersoft.hillclimb`` with the bound
``agent-device`` session and enter active, unpaused gameplay. This module
checks screenshot dimensions, but cannot classify menus, pause screens, ads,
or game-over screens. It does not launch the app or reset an episode.

Set ``DAWN_RL_AGENT_DEVICE`` to the exact command returned by ``device_open``.
The CLI requires ``--live`` to select external device interaction.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from numbers import Real
import os
from pathlib import Path
import time
from typing import Any

from PIL import Image

from .android import (
    AgentDeviceTransport,
    DeviceTransport,
    DriveButtonCalibration,
    execute_drive_action,
)
from .hcr import HCRAction


ACTION_NAMES = ("coast", "accelerate", "brake_reverse")


def load_calibration(path: str | Path) -> DriveButtonCalibration:
    """Load a local JSON calibration, validating all coordinates and sizes.

    Required keys are ``screen_width``, ``screen_height``, ``brake_reverse``
    and ``accelerate``. Each button is a two-element ``[x, y]`` array.
    Additional metadata keys are allowed but do not affect control mapping.
    """

    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("calibration must be a JSON object")
    required = {"screen_width", "screen_height", "brake_reverse", "accelerate"}
    missing = required - payload.keys()
    if missing:
        raise ValueError(f"calibration is missing: {', '.join(sorted(missing))}")
    return DriveButtonCalibration(**{key: payload[key] for key in required})


def _validate_action(action: str | HCRAction) -> HCRAction:
    if isinstance(action, HCRAction):
        return action
    if isinstance(action, str) and action in ACTION_NAMES:
        return HCRAction[action.upper()]
    raise ValueError(f"action must be one of: {', '.join(ACTION_NAMES)}")


def _validate_duration(duration_ms: object) -> int:
    if (
        isinstance(duration_ms, bool)
        or not isinstance(duration_ms, Real)
        or not math.isfinite(duration_ms)
        or duration_ms != int(duration_ms)
        or not 1 <= duration_ms <= 10000
    ):
        raise ValueError("duration_ms must be a whole number in [1, 10000]")
    return int(duration_ms)


def _verify_frame(path: Path, calibration: DriveButtonCalibration) -> None:
    with Image.open(path) as frame:
        size = frame.size
        frame.verify()
    expected = (calibration.screen_width, calibration.screen_height)
    if size != expected:
        raise ValueError(
            f"screenshot dimensions {size} do not match calibration {expected}: {path}"
        )


def capture_drive_step(
    transport: DeviceTransport,
    calibration: DriveButtonCalibration,
    *,
    output_dir: str | Path,
    action: str | HCRAction,
    duration_ms: int = 120,
) -> dict[str, Any]:
    """Save before/after frames and timing for one control interval.

    The caller must supply an open session already in active gameplay. No
    reward or telemetry is estimated. All outputs go into a newly created
    directory; an existing path is refused, even if it is empty. On failure,
    partial captures are retained for diagnosis and must not be reused.

    The before frame must match the calibration before any action is sent.
    Elapsed wall time includes screenshot and command overhead. The separate
    action elapsed time also includes command dispatch overhead, so neither
    measurement is a frame-exact game time.
    """

    selected = _validate_action(action)
    duration = _validate_duration(duration_ms)
    # Validate the mapping before contacting a device or creating artifacts.
    point = calibration.point_for(selected)
    directory = Path(output_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=False)
    before = directory / "before.png"
    after = directory / "after.png"
    started_utc = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    transport.capture_screenshot(before)
    _verify_frame(before, calibration)
    action_started = time.perf_counter()
    execute_drive_action(transport, calibration, selected, duration_ms=duration)
    action_elapsed = time.perf_counter() - action_started
    transport.capture_screenshot(after)
    _verify_frame(after, calibration)
    elapsed = time.perf_counter() - started
    record = {
        "schema_version": 1,
        "action": selected.name.lower(),
        "requested_duration_ms": duration,
        "started_at_utc": started_utc,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_wall_seconds": elapsed,
        "action_elapsed_wall_seconds": action_elapsed,
        "before_frame": str(before),
        "after_frame": str(after),
        "control_point": list(point) if point is not None else None,
        "screen_width": calibration.screen_width,
        "screen_height": calibration.screen_height,
    }
    with (directory / "transition.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", required=True,
        help="Select live device interaction; app must already be in active gameplay.",
    )
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New output directory; must not exist.")
    parser.add_argument("--action", choices=ACTION_NAMES, required=True)
    parser.add_argument("--duration-ms", type=int, default=120)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    binary = os.environ.get("DAWN_RL_AGENT_DEVICE", "").strip()
    if not binary:
        parser.error("set DAWN_RL_AGENT_DEVICE to the bound command from device_open")
    try:
        calibration = load_calibration(args.calibration)
        record = capture_drive_step(
            AgentDeviceTransport(binary=binary), calibration,
            output_dir=args.output_dir, action=args.action, duration_ms=args.duration_ms,
        )
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"HCR capture failed: {error}\n")
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
