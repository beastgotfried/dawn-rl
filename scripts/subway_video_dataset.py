"""Convert gameplay video files into model-input step files (one .npz per chunk of a video).

Each chunk holds `screens` (N, 3*frame_stack, H, W) uint8 and `gameplay` (N,) bool, made by
dawn_rl.subway.video.video_to_steps with the given config, so the steps match live input.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from dawn_rl.subway.config import SubwayEnvConfig
from dawn_rl.subway.video import gameplay_runs, video_to_steps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--config", default="configs/subway/subway-surfers-android-916-v1.json")
    parser.add_argument("--out", default="artifacts/subway-videos/steps")
    parser.add_argument("--chunk-seconds", type=float, default=600.0)
    parser.add_argument("--max-stretch-error", type=float, default=0.03,
                        help="refuse a video whose shape differs from the device shape by more than this share")
    args = parser.parse_args()
    config = SubwayEnvConfig.from_file(args.config)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for video in args.videos:
        capture = cv2.VideoCapture(video)
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        duration = capture.get(cv2.CAP_PROP_FRAME_COUNT) / max(fps, 1e-6)
        capture.release()
        video_id = Path(video).stem
        index: dict = {"video": video, "source_fps": round(fps, 3), "duration_seconds": round(duration, 1), "chunks": []}
        start = 0.0
        while start < duration - 1.0:
            steps = video_to_steps(video, config, start_seconds=start, max_seconds=args.chunk_seconds)
            if abs(steps.vertical_stretch - 1.0) > args.max_stretch_error:
                raise SystemExit(f"{video}: shape does not fit the device (stretch {steps.vertical_stretch:.3f})")
            name = f"{video_id}_{int(start):05d}.npz"
            np.savez_compressed(out_dir / name, screens=steps.screens, gameplay=steps.gameplay)
            runs = gameplay_runs(steps.gameplay, min_steps=30)
            index["chunks"].append({
                "file": name, "start_seconds": start, "steps": int(len(steps.screens)),
                "gameplay_share": round(float(steps.gameplay.mean()), 3), "runs": runs,
            })
            print(f"{name}: steps {len(steps.screens)} gameplay {steps.gameplay.mean():.2f} runs {len(runs)}", flush=True)
            start += args.chunk_seconds
        (out_dir / f"{video_id}.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
