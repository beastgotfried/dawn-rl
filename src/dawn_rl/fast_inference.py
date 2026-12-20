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
import copy
import ctypes
import io
import os
import threading
from typing import Any
import warnings

import numpy as np
import torch
from torch import Tensor, nn

from .hud_policy import HudImpalaActorCritic
from . import native_fast as _native_fast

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
            features = features + self.model.telemetry_encoder(self.model.telemetry_features(args[3]))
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
            dummy_tensors.append(torch.zeros((1, *cfg.observation_shapes["telemetry"]), dtype=torch.float32))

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
                probe.append(torch.randn((1, *cfg.observation_shapes["telemetry"]), dtype=torch.float32, generator=gen))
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
                self._observation_shapes = cfg.observation_shapes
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
                if arr.ndim == len(self._observation_shapes[name]):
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
            if arr.shape != (1, *self._observation_shapes[name]):
                raise ValueError(f"{name} must describe exactly one observation of shape {self._observation_shapes[name]}")
            feed[name] = np.ascontiguousarray(arr)
        logits_np, value_np = self._session.run(None, feed)
        return (
            torch.from_numpy(np.ascontiguousarray(logits_np, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(value_np, dtype=np.float32)),
        )


class NativeBnnsPolicyRunner:
    """Direct-to-model Apple BNNS (AMX/SME2) FP32 inference runner for HudImpalaActorCritic.

    Eliminates torch.onnx.export (~400 ms) and ONNX Runtime CPU dispatch (~1.2 ms),
    syncing weights directly in ~1.3 ms and executing B=1 forward passes in ~0.35-0.42 ms
    with <1e-5 fp32 parity against PyTorch and zero Metal GPU queue contention.
    """

    def __init__(self, model: HudImpalaActorCritic, *, parity_atol: float = 1e-4) -> None:
        if not isinstance(model, HudImpalaActorCritic):
            raise TypeError("model must be HudImpalaActorCritic")
        lib = _native_fast.get_lib()
        if lib is None:
            raise RuntimeError("NativeBnnsPolicyRunner requires libdawn_fast")
        self._lib = lib
        self._parity_atol = float(parity_atol)
        self._handle: int | None = None
        self._stamp: Any = None
        self._provider = "AppleBNNSFP32"
        self._has_telemetry = model.telemetry_encoder is not None
        self._cfg = model.config
        self._telemetry_gru: nn.GRU | None = None
        self._lock = threading.Lock()
        self._out_logits = np.empty(3, dtype=np.float32)
        self._out_value = np.empty(1, dtype=np.float32)
        self.sync(model, stamp=None)

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def stamp(self) -> Any:
        return self._stamp

    @property
    def handle(self) -> int | None:
        return self._handle

    def _free_handle(self) -> None:
        if self._handle:
            self._lib.dawn_bnns_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self._free_handle()
        except Exception:
            pass

    def sync(self, model: HudImpalaActorCritic, *, stamp: Any) -> None:
        if self._handle is not None and stamp is not None and stamp == self._stamp:
            return
        cfg = model.config
        self._cfg = cfg
        self._has_telemetry = model.telemetry_encoder is not None
        telemetry_gru = copy.deepcopy(model.telemetry_gru).cpu().eval() if model.telemetry_gru is not None else None
        sd = {k: np.ascontiguousarray(v.detach().cpu().numpy(), dtype=np.float32)
              for k, v in model.state_dict().items()}
        vp = ctypes.c_void_p
        st_w = (vp * 15)()
        st_b = (vp * 15)()
        for s in range(3):
            keys = (
                (f"encoder.{s}.0.weight", f"encoder.{s}.0.bias"),
                (f"encoder.{s}.2.layers.1.weight", f"encoder.{s}.2.layers.1.bias"),
                (f"encoder.{s}.2.layers.3.weight", f"encoder.{s}.2.layers.3.bias"),
                (f"encoder.{s}.3.layers.1.weight", f"encoder.{s}.3.layers.1.bias"),
                (f"encoder.{s}.3.layers.3.weight", f"encoder.{s}.3.layers.3.bias"),
            )
            for i, (wk, bk) in enumerate(keys):
                st_w[s * 5 + i] = sd[wk].ctypes.data
                st_b[s * 5 + i] = sd[bk].ctypes.data
        fuel_w = (vp * 3)()
        fuel_b = (vp * 3)()
        rpm_w = (vp * 3)()
        rpm_b = (vp * 3)()
        for i, idx in enumerate((0, 2, 6)):
            fuel_w[i] = sd[f"fuel_encoder.{idx}.weight"].ctypes.data
            fuel_b[i] = sd[f"fuel_encoder.{idx}.bias"].ctypes.data
            rpm_w[i] = sd[f"rpm_encoder.{idx}.weight"].ctypes.data
            rpm_b[i] = sd[f"rpm_encoder.{idx}.bias"].ctypes.data
        tel_w = (vp * 2)()
        tel_b = (vp * 2)()
        if self._has_telemetry:
            tel_w[0] = sd["telemetry_encoder.0.weight"].ctypes.data
            tel_b[0] = sd["telemetry_encoder.0.bias"].ctypes.data
            tel_w[1] = sd["telemetry_encoder.2.weight"].ctypes.data
            tel_b[1] = sd["telemetry_encoder.2.bias"].ctypes.data

        in_c, in_h, in_w = cfg.input_shape
        new_handle = self._lib.dawn_bnns_create(
            in_c, in_h, in_w,
            cfg.fuel_height, cfg.fuel_width,
            cfg.rpm_height, cfg.rpm_width,
            cfg.depths[0], cfg.depths[1], cfg.depths[2],
            cfg.embedding_dim, cfg.hidden_dim, cfg.hud_embedding_dim,
            1 if self._has_telemetry else 0,
            cfg.telemetry_dim + (cfg.telemetry_hidden_dim if telemetry_gru is not None else 0), cfg.telemetry_hidden_dim,
            st_w, st_b,
            sd["embedding.2.weight"].ctypes.data, sd["embedding.2.bias"].ctypes.data,
            fuel_w, fuel_b,
            rpm_w, rpm_b,
            sd["mlp.0.weight"].ctypes.data, sd["mlp.0.bias"].ctypes.data,
            tel_w if self._has_telemetry else None, tel_b if self._has_telemetry else None,
            sd["policy_head.weight"].ctypes.data, sd["policy_head.bias"].ctypes.data,
            sd["value_head.weight"].ctypes.data, sd["value_head.bias"].ctypes.data,
        )
        if not new_handle:
            raise RuntimeError("failed to initialize Apple BNNS policy filters")

        # Verify numerical parity against PyTorch on a deterministic probe.
        gen = torch.Generator(device="cpu").manual_seed(0)
        probe = {
            "screen": torch.randint(0, 256, (1, *cfg.input_shape), dtype=torch.uint8, generator=gen),
            "fuel": torch.randint(0, 256, (1, 3, cfg.fuel_height, cfg.fuel_width), dtype=torch.uint8, generator=gen),
            "rpm": torch.randint(0, 256, (1, 3, cfg.rpm_height, cfg.rpm_width), dtype=torch.uint8, generator=gen),
        }
        if self._has_telemetry:
            probe["telemetry"] = torch.randn((1, *cfg.observation_shapes["telemetry"]), dtype=torch.float32, generator=gen)
        was_training = model.training
        dev = next(model.parameters()).device
        with torch.inference_mode():
            model.eval()
            ref_logits, ref_value = model({k: v.to(dev) for k, v in probe.items()})
            ref_logits_np = ref_logits.detach().cpu().numpy().reshape(3)
            ref_value_np = ref_value.detach().cpu().numpy().reshape(1)
        if was_training:
            model.train()

        out_l = np.empty(3, dtype=np.float32)
        out_v = np.empty(1, dtype=np.float32)
        scr_np = np.ascontiguousarray(probe["screen"].numpy())
        fuel_np = np.ascontiguousarray(probe["fuel"].numpy())
        rpm_np = np.ascontiguousarray(probe["rpm"].numpy())
        tel_np = np.ascontiguousarray(probe["telemetry"].numpy()) if self._has_telemetry else None
        if tel_np is not None and telemetry_gru is not None:
            tel_np = self._window_features(tel_np, telemetry_gru)
        self._lib.dawn_bnns_forward(
            new_handle,
            scr_np.ctypes.data,
            fuel_np.ctypes.data,
            rpm_np.ctypes.data,
            tel_np.ctypes.data if tel_np is not None else 0,
            out_l.ctypes.data,
            out_v.ctypes.data,
        )
        l_err = float(np.abs(out_l - ref_logits_np).max())
        v_err = float(np.abs(out_v - ref_value_np).max())
        if (not np.isfinite(out_l).all() or not np.isfinite(out_v).all()
                or max(l_err, v_err) > self._parity_atol):
            self._lib.dawn_bnns_free(new_handle)
            raise RuntimeError(f"BNNS parity mismatch: logits_err={l_err:.2e}, value_err={v_err:.2e}")

        with self._lock:
            self._free_handle()
            self._handle = new_handle
            self._telemetry_gru = telemetry_gru
            self._stamp = stamp

    @staticmethod
    def _window_features(telemetry: np.ndarray, gru: nn.GRU) -> np.ndarray:
        """Torch recurrence followed by the native telemetry fully connected layers."""
        with torch.inference_mode():
            window = torch.from_numpy(np.ascontiguousarray(telemetry))
            _, hidden = gru(window)
            return torch.cat((hidden[-1], window[:, -1, :]), dim=-1).numpy()

    def forward_numpy(self, images: Mapping[str, Tensor | np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Zero-copy single-item forward pass returning (logits [1,3], value [1]) float32 numpy arrays."""
        raw_scr = images["screen"]
        raw_fuel = images["fuel"]
        raw_rpm = images["rpm"]
        scr = raw_scr.detach().cpu().numpy() if isinstance(raw_scr, Tensor) else np.asarray(raw_scr)
        fuel = raw_fuel.detach().cpu().numpy() if isinstance(raw_fuel, Tensor) else np.asarray(raw_fuel)
        rpm = raw_rpm.detach().cpu().numpy() if isinstance(raw_rpm, Tensor) else np.asarray(raw_rpm)
        if scr.dtype != np.uint8:
            raise TypeError("screen must have dtype uint8")
        if fuel.dtype != np.uint8:
            raise TypeError("fuel must have dtype uint8")
        if rpm.dtype != np.uint8:
            raise TypeError("rpm must have dtype uint8")
        for name, array in (("screen", scr), ("fuel", fuel), ("rpm", rpm)):
            shape = self._cfg.observation_shapes[name]
            if array.shape not in (shape, (1, *shape)):
                raise ValueError(f"{name} must describe exactly one observation of shape {shape}")
        scr = scr if scr.flags.c_contiguous else np.ascontiguousarray(scr)
        fuel = fuel if fuel.flags.c_contiguous else np.ascontiguousarray(fuel)
        rpm = rpm if rpm.flags.c_contiguous else np.ascontiguousarray(rpm)
        tel_ptr = 0
        if self._has_telemetry:
            raw_tel = images["telemetry"]
            tel = raw_tel.detach().cpu().numpy() if isinstance(raw_tel, Tensor) else np.asarray(raw_tel)
            if tel.dtype != np.float32:
                raise TypeError("telemetry must have dtype float32")
            if not bool(np.isfinite(tel).all()):
                raise ValueError("telemetry must contain finite float32 values")
            shape = self._cfg.observation_shapes["telemetry"]
            if tel.shape == shape:
                tel = tel[None]
            if tel.shape != (1, *shape):
                raise ValueError(f"telemetry must describe exactly one observation of shape {shape}")
            if self._telemetry_gru is not None:
                tel = self._window_features(tel, self._telemetry_gru)
            tel = tel if tel.flags.c_contiguous else np.ascontiguousarray(tel)
            tel_ptr = tel.ctypes.data
        with self._lock:
            self._lib.dawn_bnns_forward(
                self._handle,
                scr.ctypes.data,
                fuel.ctypes.data,
                rpm.ctypes.data,
                tel_ptr,
                self._out_logits.ctypes.data,
                self._out_value.ctypes.data,
            )
            return self._out_logits.reshape(1, 3).copy(), self._out_value.reshape(1).copy()

    def forward(self, images: Mapping[str, Tensor | np.ndarray]) -> tuple[Tensor, Tensor]:
        """Single-item forward pass returning CPU float32 (logits [1,3], value [1])."""
        logits_np, value_np = self.forward_numpy(images)
        return torch.from_numpy(logits_np), torch.from_numpy(value_np)


def resolve_inference_engine() -> str:
    """Return configured inference backend: 'auto', 'bnns', 'onnx_coreml', 'onnx_cpu', or 'torch'."""
    raw = os.environ.get("DAWN_RL_INFERENCE_ENGINE", "auto").strip().lower()
    if raw in {"auto", "bnns", "onnx", "onnx_coreml", "onnx_cpu", "torch"}:
        return raw
    return "auto"


def get_or_sync_onnx_runner(trainer: Any, stamp: Any) -> NativeBnnsPolicyRunner | OnnxPolicyRunner | None:
    """Return a synced native BNNS or ONNX Runtime runner for trainer, or None for PyTorch."""
    mode = resolve_inference_engine()
    if mode == "torch":
        return None
    model = getattr(trainer, "model", None)
    if type(model) is not HudImpalaActorCritic:
        return None
    if any(attr in model.__dict__ for attr in ("forward", "get_action_and_value", "get_action_and_value_from_output")):
        return None

    # Prefer direct-to-model Apple BNNS (AMX/SME2) engine: ~1.3 ms weight sync,
    # ~0.35-0.42 ms B=1 forward, <1e-6 fp32 parity, zero GPU contention.
    if mode in {"auto", "bnns"} and _native_fast.available():
        runner = getattr(trainer, "_bnns_runner", None)
        if runner is None:
            try:
                runner = NativeBnnsPolicyRunner(model)
                trainer._bnns_runner = runner
                runner._stamp = stamp
                return runner
            except Exception:
                if mode == "bnns":
                    return None
        else:
            if runner.stamp != stamp:
                try:
                    runner.sync(model, stamp=stamp)
                except Exception:
                    if mode == "bnns":
                        return None
                    runner = None
            if runner is not None:
                return runner

    if mode == "bnns" or not _onnx_export_available():
        return None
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


__all__ = ["NativeBnnsPolicyRunner", "OnnxPolicyRunner", "get_or_sync_onnx_runner", "resolve_inference_engine"]
