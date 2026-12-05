import multiprocessing as mp
import time

import numpy as np
import pytest
import torch

from dawn_rl.emulator_stream import RawFrame, _SharedFrame
from dawn_rl.fast_inference import OnnxPolicyRunner, _onnx_export_available
from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig


@pytest.mark.skipif(not _onnx_export_available(), reason="onnx/onnxruntime not installed")
@pytest.mark.parametrize("telemetry_dim", [0, 24])
@pytest.mark.parametrize("prefer_coreml", [False, True])
def test_onnx_policy_runner_matches_pytorch_and_resyncs_weights(telemetry_dim, prefer_coreml):
    torch.manual_seed(7)
    cfg = HudPolicyConfig(telemetry_dim=telemetry_dim)
    model = HudImpalaActorCritic(cfg).eval()
    runner = OnnxPolicyRunner(model, prefer_coreml=prefer_coreml)

    obs = {
        "screen": torch.randint(0, 256, (12, 72, 160), dtype=torch.uint8),
        "fuel": torch.randint(0, 256, (3, 16, 96), dtype=torch.uint8),
        "rpm": torch.randint(0, 256, (3, 48, 64), dtype=torch.uint8),
    }
    if telemetry_dim > 0:
        obs["telemetry"] = torch.randn((telemetry_dim,), dtype=torch.float32)

    with torch.inference_mode():
        ref_logits, ref_value = model({k: v.unsqueeze(0) for k, v in obs.items()})
    out_logits, out_value = runner.forward(obs)
    atol = 1e-4 if prefer_coreml else 1e-5
    assert torch.allclose(out_logits, ref_logits, atol=atol)
    assert torch.allclose(out_value, ref_value, atol=atol)

    # Mutating weights + bumping stamp must re-export and match new outputs.
    with torch.no_grad():
        model.policy_head.bias.add_(0.75)
        model.value_head.bias.add_(-1.25)
    runner.sync(model, stamp=("v2", 1))
    with torch.inference_mode():
        new_ref_logits, new_ref_value = model({k: v.unsqueeze(0) for k, v in obs.items()})
    new_logits, new_value = runner.forward(obs)
    assert torch.allclose(new_logits, new_ref_logits, atol=atol)
    assert torch.allclose(new_value, new_ref_value, atol=atol)


@pytest.mark.skipif(not _onnx_export_available(), reason="onnx/onnxruntime not installed")
def test_onnx_policy_runner_rejects_nonfinite_telemetry():
    cfg = HudPolicyConfig(telemetry_dim=24)
    model = HudImpalaActorCritic(cfg).eval()
    runner = OnnxPolicyRunner(model, prefer_coreml=False)
    obs = {
        "screen": torch.zeros((12, 72, 160), dtype=torch.uint8),
        "fuel": torch.zeros((3, 16, 96), dtype=torch.uint8),
        "rpm": torch.zeros((3, 48, 64), dtype=torch.uint8),
        "telemetry": torch.full((24,), float("nan"), dtype=torch.float32),
    }
    with pytest.raises(ValueError, match="finite"):
        runner.forward(obs)


def test_triple_slot_shared_frame_preserves_pinned_read_slot():
    ctx = mp.get_context("spawn")
    shared = _SharedFrame(ctx, 8, 4)
    try:
        for seq in range(1, 6):
            pixels = np.full((4, 8, 3), seq * 10, dtype=np.uint8)
            pixels.flags.writeable = False
            now = time.monotonic()
            shared.publish(RawFrame(pixels, now, now, seq))
        taken = shared.take(0)
        assert taken is not None
        frame, count = taken
        assert count == 5
        assert frame.sequence_id == 5
        assert int(frame.pixels[0, 0, 0]) == 50

        # Simulate consumer holding reading_slot while producer publishes multiple frames.
        with shared.lock:
            pinned = int(shared._slot_state[0])
            shared._slot_state[1] = pinned
        for seq in range(6, 12):
            pixels = np.full((4, 8, 3), seq * 10, dtype=np.uint8)
            pixels.flags.writeable = False
            now = time.monotonic()
            shared.publish(RawFrame(pixels, now, now, seq))
        # Pinned slot must remain untouched at seq=5 value (50).
        pinned_bytes = np.frombuffer(shared._slots[pinned], dtype=np.uint8)
        assert int(pinned_bytes[0]) == 50
        with shared.lock:
            shared._slot_state[1] = -1
        latest, count2 = shared.take(count)
        assert count2 == 11
        assert latest.sequence_id == 11
        assert int(latest.pixels[0, 0, 0]) == 110
    finally:
        shared.ready.close()
