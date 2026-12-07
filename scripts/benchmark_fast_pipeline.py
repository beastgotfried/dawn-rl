#!/usr/bin/env python3
"""Live end-to-end 20 Hz benchmark for Dawn-RL optimized pipeline vs baseline.

Measures both:
1. Full production process-isolated stack (MMAP + FastCommandChannel + atomic
   pre-serialized sendTouch + inline NEON perception + Apple BNNS inference + C pose/ground)
2. Direct zero-copy MMAP-to-Model streamer (atomic_unary and streamInputEvent modes)
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from dawn_rl.direct_stream import DirectEmulatorModelStream
from dawn_rl.emulator_stream import EmulatorStreamConfig, EmulatorStreamTransport
from dawn_rl.fast_inference import NativeBnnsPolicyRunner
from dawn_rl.hud_observations import HudCalibration
from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig
from dawn_rl.live_env import RaceCapture
from dawn_rl.race_vision import RaceCalibration, RaceVision
from dawn_rl.realtime import TimingConfig
from dawn_rl.visual_reward import VisualRewardConfig, VisualRewardShaper


def main() -> None:
    cfg = json.loads(Path("configs/hcr-live-20hz-visual-v8-finetune.json").read_text())
    auth = Path("artifacts/hcr-v8-launch/eval_auth.txt").read_text().strip()
    stream_cfg = EmulatorStreamConfig(**cfg["transport"], authorization=auth)
    hud_cal = HudCalibration(**cfg["hud_calibration"])
    race_cal = RaceCalibration.load(cfg["race_calibration"])
    timing = TimingConfig(**cfg["timing"])

    payload = torch.load(
        "artifacts/hcr-20hz-042-a3-757m/checkpoint-policy-750.pt",
        map_location="cpu",
        weights_only=False,
    )
    sd = payload["model_state"]
    mcfg = payload["model_config"]
    model = HudImpalaActorCritic(
        HudPolicyConfig(**{k: v for k, v in mcfg.items() if k in HudPolicyConfig.__dataclass_fields__})
    ).eval()
    model.load_state_dict(sd, strict=True)

    print("=== 1. PRODUCTION STACK LIVE BENCHMARK (MMAP + FastCmd + AtomicTouch + Native C/NEON + BNNS) ===")
    with EmulatorStreamTransport(stream_cfg) as transport:
        vision = RaceVision(race_cal)
        capture = RaceCapture(transport, vision, hud_cal, timing)
        runner = NativeBnnsPolicyRunner(model)
        vr = VisualRewardShaper(VisualRewardConfig(**cfg["visual_reward"]))
        try:
            seq = -1
            for _ in range(30):
                s = capture.latest(after_sequence=seq, timeout=0.5)
                seq = s.sequence_id
            capture.reset_metrics()

            cmd_ms: list[float] = []
            inf_ms: list[float] = []
            vis_ms: list[float] = []
            dummy_obs = {
                "screen": np.zeros((12, 72, 160), dtype=np.uint8),
                "fuel": np.zeros((3, 16, 96), dtype=np.uint8),
                "rpm": np.zeros((3, 48, 64), dtype=np.uint8),
                "telemetry": np.zeros((24,), dtype=np.float32),
            }
            for _ in range(60):
                for _ in range(3):
                    s = capture.latest(after_sequence=seq, timeout=0.5)
                    seq = s.sequence_id
                obs = s.images if s.images is not None else dummy_obs
                if "telemetry" not in obs:
                    obs = {**obs, "telemetry": dummy_obs["telemetry"]}
                t0 = time.perf_counter()
                runner.forward_numpy(obs)
                t1 = time.perf_counter()
                transport.release()
                t2 = time.perf_counter()
                if s.diagnostic_pixels is not None:
                    vr.measure(
                        s.diagnostic_pixels,
                        (s.captured_at, s.sequence_id, 1, 0, s.generation, s.invalidations),
                    )
                t3 = time.perf_counter()
                inf_ms.append((t1 - t0) * 1000.0)
                cmd_ms.append((t2 - t1) * 1000.0)
                vis_ms.append((t3 - t2) * 1000.0)

            m = capture.metrics()
            st = transport.stats()
            print(
                f"  source_frames_received: {st['source_frames_received']}  "
                f"source_message_hz: {st['source_message_hz']:.3f}"
            )
            for k in (
                "observed_source_hz",
                "publication_age_p50_ms", "publication_age_p95_ms", "publication_age_p99_ms",
                "source_to_receipt_p50_ms", "source_to_receipt_p95_ms",
                "grpc_deserialize_p50_ms", "grpc_deserialize_p95_ms",
                "decode_p50_ms", "decode_p95_ms",
                "shared_publish_p50_ms", "shared_publish_p95_ms",
                "shared_wait_and_take_p50_ms", "shared_wait_and_take_p95_ms",
                "recognition_p50_ms", "recognition_p95_ms",
                "preprocessing_p50_ms", "preprocessing_p95_ms",
                "history_p50_ms", "history_p95_ms",
            ):
                if k in m:
                    print(f"  {k:34s}: {m[k]:.3f}")
            for name, vals in (
                ("BNNS inference (ms)", inf_ms),
                ("FastCmd + atomic sendTouch (ms)", cmd_ms),
                ("Visual measurement (ms)", vis_ms),
            ):
                a = np.asarray(vals)
                print(
                    f"  {name:34s}: p50={np.percentile(a, 50):.3f}  "
                    f"p95={np.percentile(a, 95):.3f}  p99={np.percentile(a, 99):.3f}  max={a.max():.3f}"
                )
        finally:
            capture.close()

    print("\n=== 2. DIRECT ZERO-COPY MMAP-TO-MODEL STREAMER BENCHMARK (20 Hz) ===")
    for mode in ("atomic_unary", "stream"):
        with DirectEmulatorModelStream(stream_cfg, hud_cal, model, input_mode=mode) as ds:
            res = ds.benchmark_live_20hz(decisions=60, frame_stride=3, dry_run_release_only=True)
            print(f"\n  Mode: {mode}")
            for k, v in res.items():
                if isinstance(v, dict):
                    print(
                        f"    {k:34s}: p50={v['p50']:.3f}  p95={v['p95']:.3f}  "
                        f"p99={v['p99']:.3f}  min={v['min']:.3f}  max={v['max']:.3f}"
                    )
                else:
                    print(f"    {k:34s}: {v}")


if __name__ == "__main__":
    main()
