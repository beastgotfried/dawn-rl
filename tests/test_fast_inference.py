import multiprocessing as mp
import time

import numpy as np
import pytest
import torch

from dawn_rl.emulator_proto import Image, ImageFormat, ImageTransport, RGB888, TRANSPORT_MMAP
from dawn_rl.emulator_stream import (
    EmulatorStreamConfig, FrameDecoder, RawFrame, _FastCommandChannel, _SharedFrame,
)
from dawn_rl.fast_inference import (
    NativeBnnsPolicyRunner, OnnxPolicyRunner, _onnx_export_available,
)
from dawn_rl.hud_observations import HudCalibration, HudObservationBuilder
from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig
from dawn_rl import native_fast
from dawn_rl.stream_frames import ClockSample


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


@pytest.mark.skipif(not native_fast.available(), reason="libdawn_fast native engine unavailable")
@pytest.mark.parametrize("telemetry_dim", [0, 24])
def test_native_bnns_policy_runner_matches_pytorch_and_resyncs(telemetry_dim):
    torch.manual_seed(11)
    cfg = HudPolicyConfig(telemetry_dim=telemetry_dim)
    model = HudImpalaActorCritic(cfg).eval()
    runner = NativeBnnsPolicyRunner(model)
    assert runner.provider == "AppleBNNSFP32"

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
    assert torch.allclose(out_logits, ref_logits, atol=1e-5)
    assert torch.allclose(out_value, ref_value, atol=1e-5)

    with torch.no_grad():
        model.policy_head.bias.add_(0.5)
        model.value_head.bias.add_(-0.75)
    runner.sync(model, stamp=("bnns-v2", 1))
    with torch.inference_mode():
        new_ref_logits, new_ref_value = model({k: v.unsqueeze(0) for k, v in obs.items()})
    new_logits, new_value = runner.forward(obs)
    assert torch.allclose(new_logits, new_ref_logits, atol=1e-5)
    assert torch.allclose(new_value, new_ref_value, atol=1e-5)


@pytest.mark.skipif(not native_fast.available(), reason="libdawn_fast native engine unavailable")
def test_native_bnns_runner_rejects_nonfinite_telemetry():
    cfg = HudPolicyConfig(telemetry_dim=24)
    model = HudImpalaActorCritic(cfg).eval()
    runner = NativeBnnsPolicyRunner(model)
    obs = {
        "screen": np.zeros((12, 72, 160), dtype=np.uint8),
        "fuel": np.zeros((3, 16, 96), dtype=np.uint8),
        "rpm": np.zeros((3, 48, 64), dtype=np.uint8),
        "telemetry": np.full((24,), float("nan"), dtype=np.float32),
    }
    with pytest.raises(ValueError, match="finite"):
        runner.forward(obs)


def test_frame_decoder_zero_copy_mmap_and_direct_slot_decode():
    cfg = EmulatorStreamConfig(
        "127.0.0.1:12345", "top_down", 0.001, width=4, height=2, transport_channel="mmap",
    )
    raw = np.arange(24, dtype=np.uint8)
    mmap_buf = bytearray(raw.tobytes())
    decoder = FrameDecoder(cfg, anchor=ClockSample(1000.0, 10.0, 10.001), mmap_view=memoryview(mmap_buf))
    msg = Image(
        format=ImageFormat(
            format=RGB888, width=4, height=2,
            transport=ImageTransport(channel=TRANSPORT_MMAP, handle="file:///tmp/fake.raw"),
        ),
        image=b"",
        seq=1,
        timestampUs=1_001_000_000,
    )
    dst_slot = bytearray(24)
    frame = decoder.decode_into_slot(msg, dst_slot, receipt=ClockSample(1001.01, 11.01, 11.011))
    assert frame.sequence_id == 1
    np.testing.assert_array_equal(np.frombuffer(dst_slot, dtype=np.uint8), raw)


def test_direct_source_orientation_matches_landscape_model_geometry():
    from dawn_rl.direct_stream import orient_source_frame

    cfg = EmulatorStreamConfig(
        "127.0.0.1:12345", "top_down", 0.001, width=4, height=2,
        rotate_quarter_turns=1,
    )
    source = np.arange(24, dtype=np.uint8).reshape(4, 2, 3)
    expected = np.rot90(source, 1)
    result = orient_source_frame(source, cfg)
    np.testing.assert_array_equal(result, expected)
    assert result.shape == (2, 4, 3)
    assert result.flags.c_contiguous


def test_direct_stream_close_releases_oriented_mmap_views():
    import mmap
    from dawn_rl.direct_stream import DirectEmulatorModelStream

    stream = object.__new__(DirectEmulatorModelStream)
    stream._raw_touch = None
    stream._raw_payloads = {}
    stream._input_queue = None
    stream._input_future = None
    stream._stream_call = None
    stream._channel = None
    stream._source_view = np.frombuffer(mmap.mmap(-1, 24), dtype=np.uint8).reshape(2, 4, 3)
    stream._model_frame = np.empty((2, 4, 3), dtype=np.uint8)
    stream._mmap_arr = stream._source_view
    stream._source_rotation = 0
    stream._mmap_obj = stream._source_view.base
    stream._mmap_fd = None
    stream._mmap_path = None
    stream._metadata = ()
    stream.close()
    assert stream._mmap_obj is None


@pytest.mark.skipif(not native_fast.available(), reason="libdawn_fast native engine unavailable")
def test_direct_emulator_model_stream_step_raw_buffer_matches_pytorch():
    from dawn_rl.direct_stream import DirectEmulatorModelStream

    torch.manual_seed(3)
    cal = HudCalibration(screen_width=1200, screen_height=540, fuel_roi=(170, 6, 314, 39), rpm_roi=(460, 400, 615, 538))
    stream_cfg = EmulatorStreamConfig("127.0.0.1:8554", "top_down", 0.002, width=1200, height=540)
    model = HudImpalaActorCritic(HudPolicyConfig(telemetry_dim=24)).eval()
    builder = HudObservationBuilder(cal)
    ds = DirectEmulatorModelStream(stream_cfg, cal, model)

    rng = np.random.default_rng(19)
    tel = rng.standard_normal(24).astype(np.float32)
    frames = [rng.integers(0, 256, size=(540, 1200, 3), dtype=np.uint8) for _ in range(4)]

    obs = None
    for idx, frame in enumerate(frames):
        action, logits, value = ds.step_raw_buffer(frame, tel)
        if idx == 0:
            obs = builder.reset(frame, timestamp_seconds=1.0, sequence_id=1)
        else:
            obs = builder.append(frame, timestamp_seconds=1.0 + idx * 0.05, sequence_id=1 + idx)

    with torch.inference_mode():
        ref_logits, ref_value = model({
            "screen": torch.from_numpy(obs["screen"]).unsqueeze(0),
            "fuel": torch.from_numpy(obs["fuel"]).unsqueeze(0),
            "rpm": torch.from_numpy(obs["rpm"]).unsqueeze(0),
            "telemetry": torch.from_numpy(tel).unsqueeze(0),
        })
    np.testing.assert_allclose(logits, ref_logits.numpy()[0], atol=1e-5)
    assert abs(value - float(ref_value.item())) < 1e-5
