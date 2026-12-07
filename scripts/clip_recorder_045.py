#!/usr/bin/env python3
"""Low-overhead milestone clip recorder for Run 045 (120-update from-scratch journey).

Watches events.jsonl and captures compact 8-second 6 fps (480x216) MP4, GIF,
and 4-frame filmstrip PNG clippings at key PPO update milestones and new
personal-best distance jumps (+50 m) with minimal host/emulator overhead.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import grpc
import numpy as np
from PIL import Image as PILImage, ImageDraw

from dawn_rl.emulator_proto import Image, ImageFormat, RGB888, SERVICE

MILESTONE_UPDATES = {0, 1, 3, 5, 10, 15, 20, 30, 40, 50, 60, 75, 90, 105, 119}


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def capture_clip(
    get_shot,
    meta: tuple[tuple[str, str], ...],
    clips_dir: Path,
    tag: str,
    label_text: str,
    *,
    width: int = 480,
    height: int = 216,
    fps: int = 6,
    duration_s: float = 8.0,
) -> dict | None:
    n_frames = max(6, int(fps * duration_s))
    period = 1.0 / fps
    req = ImageFormat(format=RGB888, width=width, height=height, display=0)
    frames: list[np.ndarray] = []
    t_start = time.monotonic()
    for idx in range(n_frames):
        target = t_start + idx * period
        rem = target - time.monotonic()
        if rem > 0:
            time.sleep(rem)
        try:
            msg = get_shot(req, timeout=0.5, metadata=meta)
            if len(msg.image) == width * height * 3:
                arr = np.frombuffer(msg.image, dtype=np.uint8).reshape(height, width, 3).copy()
                frames.append(arr)
        except Exception:
            break
    if len(frames) < 6:
        return None

    clips_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = clips_dir / f"{tag}.mp4"
    gif_path = clips_dir / f"{tag}.gif"
    strip_path = clips_dir / f"{tag}_strip.png"

    # Encode compact MP4 via ffmpeg rawvideo pipe
    try:
        proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{width}x{height}", "-pix_fmt", "rgb24",
                "-r", str(fps), "-i", "-",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                "-pix_fmt", "yuv420p", str(mp4_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        assert proc.stdin is not None
        for fr in frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        proc.wait(timeout=15)
    except Exception:
        mp4_path = None

    # Save compact animated GIF (subsample to 3 fps for tiny size)
    try:
        pil_frames = [PILImage.fromarray(f) for f in frames[::2]]
        pil_frames[0].save(
            gif_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=int(1000 / max(1, fps // 2)),
            loop=0,
            optimize=True,
        )
    except Exception:
        gif_path = None

    # Build 4-frame annotated filmstrip PNG (960x132)
    try:
        pick_indices = [
            0,
            len(frames) // 3,
            (2 * len(frames)) // 3,
            len(frames) - 1,
        ]
        tw, th = 240, 108
        header_h = 24
        strip = PILImage.new("RGB", (tw * 4, th + header_h), (18, 20, 26))
        draw = ImageDraw.Draw(strip)
        draw.text((8, 6), label_text, fill=(235, 240, 250))
        for col, fi in enumerate(pick_indices):
            thumb = PILImage.fromarray(frames[fi]).resize((tw, th), PILImage.Resampling.BILINEAR)
            strip.paste(thumb, (col * tw, header_h))
            draw.text((col * tw + 6, header_h + 4), f"t={fi / fps:.1f}s", fill=(255, 255, 140))
        strip.save(strip_path, optimize=True)
    except Exception:
        strip_path = None

    return {
        "tag": tag,
        "label": label_text,
        "frames": len(frames),
        "fps": fps,
        "mp4": str(mp4_path) if mp4_path and mp4_path.exists() else None,
        "gif": str(gif_path) if gif_path and gif_path.exists() else None,
        "strip": str(strip_path) if strip_path and strip_path.exists() else None,
        "captured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main() -> int:
    os.nice(15)
    run_dir = Path(sys.argv[1])
    pid_file = Path(sys.argv[2])
    auth_file = Path(sys.argv[3])
    clips_dir = run_dir / "clips"
    manifest_path = clips_dir / "manifest.json"
    log_path = run_dir.parent / "hcr-v8-launch" / "clip_recorder_045.log"

    def log(msg: str) -> None:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with log_path.open("a") as fh:
            fh.write(f"[{ts}] {msg}\n")

    pid = int(pid_file.read_text().strip())
    auth = auth_file.read_text().strip()
    meta = (("authorization", auth),)
    ch = grpc.insecure_channel(
        "127.0.0.1:8554",
        options=[("grpc.max_receive_message_length", 4 * 1024 * 1024)],
    )
    get_shot = ch.unary_unary(
        SERVICE + "getScreenshot",
        request_serializer=ImageFormat.SerializeToString,
        response_deserializer=Image.FromString,
    )

    events_path = run_dir / "events.jsonl"
    status_path = run_dir / "status.json"
    log(f"Started clip recorder for pid={pid} run_dir={run_dir}")

    offset = 0
    updates_seen = 0
    best_dist_m = 0.0
    last_pb_clip_m = 0.0
    recent_dists: list[float] = []
    last_entropy = 1.099
    last_kl = 0.0
    recorded_milestones: set[int] = set()
    manifest: list[dict] = []

    def save_manifest() -> None:
        clips_dir.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({"clips": manifest}, indent=2) + "\n")

    def maybe_record(reason: str, upd_num: int) -> None:
        # Wait briefly until trainer is in collecting state
        for _ in range(15):
            if not pid_alive(pid):
                return
            if status_path.exists():
                try:
                    st = json.loads(status_path.read_text())
                    if st.get("status") == "collecting":
                        break
                except Exception:
                    pass
            time.sleep(1.0)
        time.sleep(3.0)
        if not pid_alive(pid):
            return
        med = float(np.median(recent_dists[-10:])) if recent_dists else 0.0
        tag = f"clip_u{upd_num:03d}_{reason}_pb{int(best_dist_m)}m"
        label = (
            f"Run 045 Blue Garage Scratch | U{upd_num:03d} ({reason}) | "
            f"PB {best_dist_m:.0f}m | Med10 {med:.0f}m | Ent {last_entropy:.3f} | KL {last_kl:.4f}"
        )
        rec = capture_clip(get_shot, meta, clips_dir, tag, label)
        if rec is not None:
            rec.update(
                update=upd_num,
                reason=reason,
                best_distance_m=best_dist_m,
                recent_median_m=round(med, 1),
                entropy=round(last_entropy, 4),
                exact_kl=round(last_kl, 5),
            )
            manifest.append(rec)
            save_manifest()
            log(f"Captured {tag}: frames={rec['frames']} strip={rec['strip']}")

    try:
        while True:
            if not pid_alive(pid):
                log(f"Trainer pid={pid} exited; total clips={len(manifest)}")
                break
            if events_path.exists():
                size = events_path.stat().st_size
                if size > offset:
                    with events_path.open("rb") as fh:
                        fh.seek(offset)
                        chunk = fh.read()
                    last_nl = chunk.rfind(b"\n")
                    if last_nl != -1:
                        complete = chunk[: last_nl + 1]
                        offset += len(complete)
                        trigger_pb = False
                        trigger_ms = False
                        for raw in complete.splitlines():
                            if b'"run_started"' in raw and 0 not in recorded_milestones:
                                recorded_milestones.add(0)
                                trigger_ms = True
                            elif b'"episode_collected"' in raw:
                                try:
                                    ev = json.loads(raw)
                                    if ev.get("event") == "episode_collected":
                                        d = float(ev.get("reward_progress", 0.0) or 0.0) * 10.0
                                        if ev.get("episode_complete"):
                                            recent_dists.append(d)
                                        if d > best_dist_m:
                                            best_dist_m = d
                                            if best_dist_m >= last_pb_clip_m + 50.0 and updates_seen >= 2:
                                                trigger_pb = True
                                except Exception:
                                    pass
                            elif b'"update_completed"' in raw:
                                try:
                                    ev = json.loads(raw)
                                    if ev.get("event") == "update_completed":
                                        updates_seen += 1
                                        last_entropy = float(ev.get("entropy", last_entropy) or last_entropy)
                                        last_kl = float(
                                            ev.get("final_full_batch_exact_categorical_kl", ev.get("approx_kl", 0.0))
                                            or 0.0
                                        )
                                        if updates_seen in MILESTONE_UPDATES and updates_seen not in recorded_milestones:
                                            recorded_milestones.add(updates_seen)
                                            trigger_ms = True
                                except Exception:
                                    pass
                        if trigger_ms:
                            maybe_record("milestone", updates_seen)
                        elif trigger_pb:
                            last_pb_clip_m = best_dist_m
                            maybe_record("new_pb", updates_seen)
            time.sleep(3.0)
    finally:
        ch.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
