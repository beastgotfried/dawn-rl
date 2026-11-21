"""Publish one archived-frame network snapshot, without training or devices."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", type=Path, required=True, help="Saved RGB gameplay screenshot")
    parser.add_argument("--checkpoint", type=Path, required=True, help="HUD inference checkpoint")
    parser.add_argument("--run-dir", type=Path, required=True, help="Dashboard telemetry directory")
    parser.add_argument("--config", type=Path, help="Realtime JSON containing hud_calibration")
    parser.add_argument("--weights-status", choices=("unknown", "untrained", "trained"), default="unknown",
                        help="Explicit provenance label; the command never trains these weights")
    args = parser.parse_args(argv)
    import torch
    from .hud_observations import HudCalibration, HudObservationBuilder
    from .hud_policy import HudImpalaActorCritic
    from .network_telemetry import NetworkRecorder

    calibration = (HudCalibration(**json.loads(args.config.read_text())["hud_calibration"])
                   if args.config else HudCalibration())
    with Image.open(args.frame) as image:
        # No capture time is known for an archived image. This ID is only a
        # placeholder for reset preprocessing, never live freshness evidence.
        observations = HudObservationBuilder(calibration).reset(
            image.convert("RGB"), timestamp_seconds=0.0, sequence_id=0,
        )
    model = HudImpalaActorCritic.load_checkpoint(args.checkpoint)
    recorder = NetworkRecorder(model, args.run_dir)
    snapshot = recorder.capture(
        {key: torch.from_numpy(value).unsqueeze(0) for key, value in observations.items()},
        mode="offline",
        sample={
            "description": "One archived HCR1 image; three history slots are reset padding. No training.",
            "history_valid_frames": 1,
            "source": args.frame.name,
            "weights_status": args.weights_status,
        },
        include_gradients=False,
    )
    print(json.dumps({"snapshot_id": snapshot["snapshot_id"], "mode": "offline",
                      "parameter_count": snapshot["model"]["parameter_count"],
                      "training_performed": False, "run_dir": str(args.run_dir.resolve())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
