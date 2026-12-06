#!/usr/bin/env python3
"""Extract chronological real Blue Garage Car frames from Run 045/046/047 MP4 clips.

Creates per-clip subfolders (`frame-0001.png`, ...) under the output directory so
`dawn_rl.sim.trainer.build_real_visual_feature_bank` builds authentic 4-frame
chronological visual stacks from real Blue Garage Car gameplay.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess


DEFAULT_SOURCE_DIRS = (
    "artifacts/hcr-20hz-045-garage-blue-scratch-120u/clips",
    "artifacts/hcr-20hz-046-garage-blue-posefix-b4096/clips",
    "artifacts/hcr-20hz-047-garage-blue-wheelgate-t27/clips",
)


def extract_clips_to_frames(
    source_dirs: list[Path],
    output_dir: Path,
    *,
    fps: float = 3.0,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    clips: list[Path] = []
    for src in source_dirs:
        if src.exists():
            clips.extend(sorted(src.glob("*.mp4")))

    extracted_clips: list[dict[str, object]] = []
    total_frames = 0
    for clip_path in clips:
        run_tag = clip_path.parent.parent.name
        sub_dir = output_dir / f"{run_tag}__{clip_path.stem}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        for old_png in sub_dir.glob("frame-*.png"):
            old_png.unlink()
        pattern = str(sub_dir / "frame-%04d.png")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(clip_path),
                "-vf",
                f"fps={fps}",
                pattern,
            ],
            check=True,
        )
        frame_count = len(list(sub_dir.glob("frame-*.png")))
        total_frames += frame_count
        extracted_clips.append({
            "source_mp4": str(clip_path),
            "output_dir": str(sub_dir),
            "frames": frame_count,
        })

    manifest = {
        "schema_version": 1,
        "fps": fps,
        "clip_count": len(extracted_clips),
        "total_frames": total_frames,
        "clips": extracted_clips,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build real Blue Garage Car visual frame bank from MP4 clips.")
    parser.add_argument(
        "--source-dir",
        action="append",
        dest="source_dirs",
        default=None,
        help="Clip directory containing *.mp4 files (repeatable).",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/hcr-sim-blue-visual-bank/frames",
        help="Destination folder for extracted chronological PNG frames.",
    )
    parser.add_argument("--fps", type=float, default=3.0, help="Extraction frame rate per clip.")
    args = parser.parse_args()

    src_list = [Path(p) for p in (args.source_dirs or DEFAULT_SOURCE_DIRS)]
    manifest = extract_clips_to_frames(src_list, Path(args.output_dir), fps=args.fps)
    print(
        f"Extracted {manifest['total_frames']} real Blue frames from {manifest['clip_count']} clips -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
