"""Optional ONNX Runtime (CoreML / CPU) inference engine for HudImpalaActorCritic.

Live 10 Hz collection on Apple Silicon runs a batch-size-1 forward pass while
QEMU renders Android frames on the same Metal GPU. Running B=1 inference via
PyTorch MPS suffers 7-74 ms GPU-queue contention spikes. Exporting the frozen
behavior policy to ONNX Runtime (CoreMLExecutionProvider or CPUExecutionProvider)
at each PPO policy-version boundary cuts B=1 inference to ~0.35-0.85 ms while
keeping PyTorch MPS for batched PPO updates.

The runner verifies numerical parity against PyTorch on every sync and falls
back cleanly to PyTorch if onnx/onnxruntime are unavailable or parity fails.
"""
from __future__ import annotations

from collections.abc import Mapping
import io
import os
from typing import Any
import warnings

import numpy as np
import torch
from torch import Tensor, nn

from .hud_policy import HudImpalaActorCritic

try:
    import onnxruntime as _ort
except ImportError:  # pragma: no cover - optional fast extra
    _ort = None


def _onnx_export_available() -> bool:
    if _ort is None:
        return False
    try:
        import onnx  # noqa: F401
        return True
    except ImportError:  # pragma: no cover - optional fast extra
        return False


class _ExportWrapper(nn.Module):
    """Stateless export wrapper matching HudImpalaActorCritic.forward exactly."""

    def __init__(self, model: HudImpalaActorCritic) -> None:
        super().__init__()
        self.model = model
        self.has_telemetry = model.telemetry_encoder is not None

    def forward(self, *args: Tensor) -> tuple[Tensor, Tensor]:
        screen, fuel, rpm = args[0], args[1], args[2]
        s = screen.to(dtype=torch.float32) * (1.0 / 255.0)
        f = fuel.to(dtype=torch.float32) * (1.0 / 255.0)
        r = rpm.to(dtype=torch.float32) * (1.0 / 255.0)
        visual_features = self.model.embedding(self.model.encoder(s))
        fused = torch.cat(
            (visual_features, self.model.fuel_encoder(f), self.model.rpm_encoder(r)),
            dim=-1,
        )
        features = self.model.mlp(fused)
        if self.has_telemetry:
            features = features + self.model.telemetry_encoder(args[3])
        return self.model.policy_head(features), self.model.value_head(features).squeeze(-1)


class OnnxPolicyRunner:
    """Version-stamped ONNX Runtime B=1 inference cache for HudImpalaActorCritic."""

    def __init__(
        self,
        model: HudImpalaActorCritic,
        *,
        prefer_coreml: bool = True,
        intra_op_threads: int = 2,
        parity_atol: float = 1e-4,
    ) -> None:
        if not isinstance(model, HudImpalaActorCritic):
            raise TypeError("model must be HudImpalaActorCritic")
        if not _onnx_export_available():
            raise RuntimeError("OnnxPolicyRunner requires onnx and onnxruntime")
        self._prefer_coreml = bool(prefer_coreml)
        self._intra_op_threads = max(1, int(intra_op_threads))
        self._parity_atol = float(parity_atol)
        self._stamp: Any = None
        self._session: Any = None
        self._provider: str = "none"
        self._input_names: tuple[str, ...] = ()
        self._has_telemetry: bool = model.telemetry_encoder is not None
        self.sync(model, stamp=None)

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def stamp(self) -> Any:
        return self._stamp

    def sync(self, model: HudImpalaActorCritic, *, stamp: Any) -> None:
        """Re-export weights into ONNX Runtime when the policy stamp changes."""
        if self._session is not None and stamp is not None and stamp == self._stamp:
            return
        cfg = model.config
        self._has_telemetry = model.telemetry_encoder is not None
        input_names = ["screen", "fuel", "rpm"]
        dummy_tensors: list[Tensor] = [
            torch.zeros((1, *cfg.input_shape), dtype=torch.uint8),
            torch.zeros((1, 3, cfg.fuel_height, cfg.fuel_width), dtype=torch.uint8),
            torch.zeros((1, 3, cfg.rpm_height, cfg.rpm_width), dtype=torch.uint8),
        ]
        if self._has_telemetry:
            input_names.append("telemetry")
            dummy_tensors.append(torch.zeros((1, cfg.telemetry_dim), dtype=torch.float32))

        # Export from a temporary CPU copy without disturbing the caller's device
        # placement or training/eval state.
        was_training = model.training
        cpu_model = HudImpalaActorCritic(cfg).eval()
        cpu_model.load_state_dict(
            {k: v.detach().cpu() for k, v in model.state_dict().items()},
            strict=True,
        )
        wrapper = _ExportWrapper(cpu_model).eval()
        buffer = io.BytesIO()
        with torch.inference_mode(), warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            torch.onnx.export(
                wrapper,
                tuple(dummy_tensors),
                buffer,
                input_names=input_names,
                output_names=["logits", "value"],
                dynamo=False,
                opset_version=17,
            )
            # Deterministic non-zero probe to verify numerical parity.
            gen = torch.Generator(device="cpu").manual_seed(0)
            probe: list[Tensor] = [
                torch.randint(0, 256, (1, *cfg.input_shape), dtype=torch.uint8, generator=gen),
                torch.randint(0, 256, (1, 3, cfg.fuel_height, cfg.fuel_width), dtype=torch.uint8, generator=gen),
                torch.randint(0, 256, (1, 3, cfg.rpm_height, cfg.rpm_width), dtype=torch.uint8, generator=gen),
            ]
            if self._has_telemetry:
                probe.append(torch.randn((1, cfg.telemetry_dim), dtype=torch.float32, generator=gen))
            ref_logits, ref_value = wrapper(*probe)
        if was_training:
            model.train()

        onnx_bytes = buffer.getvalue()
        probe_feed = {name: tensor.numpy() for name, tensor in zip(input_names, probe)}
        available = set(_ort.get_available_providers())
        provider_candidates: list[list[str]] = []
        if self._prefer_coreml and "CoreMLExecutionProvider" in available:
            provider_candidates.append(["CoreMLExecutionProvider", "CPUExecutionProvider"])
        provider_candidates.append(["CPUExecutionProvider"])

        last_error: Exception | None = None
        for providers in provider_candidates:
            try:
                options = _ort.SessionOptions()
                options.intra_op_num_threads = self._intra_op_threads
                options.inter_op_num_threads = 1
                options.graph_optimization_level = _ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                options.log_severity_level = 3
                session = _ort.InferenceSession(onnx_bytes, sess_options=options, providers=providers)
                out_logits, out_value = session.run(None, probe_feed)
                logits_err = float(np.abs(out_logits - ref_logits.numpy()).max())
                value_err = float(np.abs(out_value - ref_value.numpy()).max())
                if (not np.isfinite(out_logits).all() or not np.isfinite(out_value).all()
                        or max(logits_err, value_err) > self._parity_atol):
                    last_error = RuntimeError(
                        f"ONNX parity mismatch ({providers[0]}): logits_err={logits_err:.2e}, value_err={value_err:.2e}"
                    )
                    continue
                self._session = session
                self._provider = session.get_providers()[0] if session.get_providers() else providers[0]
                self._input_names = tuple(input_names)
                self._stamp = stamp
                return
            except Exception as exc:
                last_error = exc
        raise RuntimeError("failed to initialize verified ONNX Runtime session") from last_error

    def forward(self, images: Mapping[str, Tensor | np.ndarray]) -> tuple[Tensor, Tensor]:
        """Run single-item forward pass, returning CPU float32 (logits [1,3], value [1])."""
        feed: dict[str, np.ndarray] = {}
        for name in self._input_names:
            raw = images[name]
            arr = raw.detach().cpu().numpy() if isinstance(raw, Tensor) else np.asarray(raw)
            if name == "telemetry":
                if arr.ndim == 1:
                    arr = arr[None, :]
                if arr.dtype != np.float32:
                    raise TypeError("telemetry must have dtype float32")
                if not bool(np.isfinite(arr).all()):
                    raise ValueError("telemetry must contain finite float32 values")
            else:
                if arr.ndim == 3:
                    arr = arr[None, :]
                if arr.dtype != np.uint8:
                    raise TypeError(f"{name} must have dtype uint8")
            feed[name] = np.ascontiguousarray(arr)
        logits_np, value_np = self._session.run(None, feed)
        return (
            torch.from_numpy(np.ascontiguousarray(logits_np, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(value_np, dtype=np.float32)),
        )


def resolve_inference_engine() -> str:
    """Return configured inference backend: 'auto', 'onnx_coreml', 'onnx_cpu', or 'torch'."""
    raw = os.environ.get("DAWN_RL_INFERENCE_ENGINE", "auto").strip().lower()
    if raw in {"auto", "onnx", "onnx_coreml", "onnx_cpu", "torch"}:
        return raw
    return "auto"


def get_or_sync_onnx_runner(trainer: Any, stamp: Any) -> OnnxPolicyRunner | None:
    """Return a synced OnnxPolicyRunner for trainer, or None to use PyTorch."""
    mode = resolve_inference_engine()
    if mode == "torch" or not _onnx_export_available():
        return None
    model = getattr(trainer, "model", None)
    if type(model) is not HudImpalaActorCritic:
        return None
    if any(attr in model.__dict__ for attr in ("forward", "get_action_and_value", "get_action_and_value_from_output")):
        return None
    # In auto mode, activate immediately on MPS (CoreML: ~0.35 ms, zero Metal
    # queue contention with QEMU) and lazily after 4 calls on CPU (CPU EP:
    # ~0.73 ms, <1e-8 fp32 parity with PyTorch) so tiny unit tests pay zero
    # export overhead.
    device = getattr(trainer, "device", "cpu")
    if mode == "auto" and device != "mps":
        calls = int(getattr(trainer, "_onnx_warmup_calls", 0)) + 1
        trainer._onnx_warmup_calls = calls
        if calls < 4:
            return None
    if mode == "auto":
        prefer_coreml = device == "mps"
    else:
        prefer_coreml = mode in {"onnx", "onnx_coreml"}
    runner = getattr(trainer, "_onnx_runner", None)
    if runner is None:
        try:
            runner = OnnxPolicyRunner(model, prefer_coreml=prefer_coreml)
            trainer._onnx_runner = runner
            runner._stamp = stamp
        except Exception:
            return None
    elif runner.stamp != stamp:
        try:
            runner.sync(model, stamp=stamp)
        except Exception:
            return None
    return runner


__all__ = ["OnnxPolicyRunner", "get_or_sync_onnx_runner", "resolve_inference_engine"]
