"""Label video step files with the action reader, then train a pixel-only policy on them."""
from __future__ import annotations

import argparse
import json

from dawn_rl.subway.config import SubwayEnvConfig
from dawn_rl.subway.reader import load_action_reader, load_consensus_reader
from dawn_rl.subway.runner import observation_metadata
from dawn_rl.subway.video_bc import label_step_files, train_video_policy


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps-dir", default="artifacts/subway-videos/steps")
    parser.add_argument("--readers", nargs="+", required=True, help="reader checkpoints; all must agree on a label")
    parser.add_argument("--labels-only", action="store_true")
    parser.add_argument("--single", action="store_true",
                        help="use the first reader alone: many more labels, lower label accuracy")
    parser.add_argument("--config", default="configs/subway/subway-surfers-android-916-v1.json")
    parser.add_argument("--min-confidence", type=float, default=0.9)
    parser.add_argument("--tag", default=None, help="name of the label set; default from the confidence")
    parser.add_argument("--videos", nargs="*", default=None, help="video ids to train on; default all")
    parser.add_argument("--output", default="artifacts/subway-video-bc/policy.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-labels", action="store_true", help="reuse label files of this tag")
    args = parser.parse_args()
    tag = args.tag or f"c{int(round(args.min_confidence * 100)):03d}"
    result: dict = {"tag": tag}
    if not args.skip_labels:
        if args.single:
            reader = load_action_reader(args.readers[0], device=args.device)
        else:
            reader = load_consensus_reader(args.readers, device=args.device)
        result["labels"] = label_step_files(reader, args.steps_dir, min_confidence=args.min_confidence, tag=tag)
    if args.labels_only:
        print(json.dumps(result, indent=2))
        return 0
    config = SubwayEnvConfig.from_file(args.config)
    result["training"] = train_video_policy(
        args.steps_dir, tag=tag, output_checkpoint=args.output, videos=args.videos, epochs=args.epochs,
        learning_rate=args.learning_rate, device=args.device, seed=args.seed,
        observation_metadata=observation_metadata(config, 10.0),
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
