"""Exact, opt-in model snapshots for the read-only network dashboard.

Capture runs an inference-only probe at a stopped-game optimizer boundary. It
is deliberately not a hook in the live driving loop. Every executed operation's
activation values and every parameter are exported, while the webpage fetches
small slices on demand. An activation scalar is not a trainable parameter.

The caller must keep the model quiescent during capture; this recorder cannot
synchronize an unrelated optimizer thread. It never starts gameplay or learning.
"""
from __future__ import annotations

import base64
from collections.abc import Mapping
from datetime import datetime, timezone
from io import BytesIO
import json
import math
from numbers import Real
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import uuid

import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn

from .hud_policy import HUD_MODEL_TYPE, HudImpalaActorCritic
from .policy import ACTION_NAMES, ResidualBlock


def _positive_integer(value, name, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [1, {maximum}]")
    return value


def _metrics(values):
    if values is None:
        return {}
    if not isinstance(values, Mapping) or len(values) > 128:
        raise ValueError("metrics must be a mapping with at most 128 entries")
    result = {}
    for name, value in values.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,80}", name):
            raise ValueError("metric names must be short ASCII identifiers")
        if value is None:
            result[name] = None
        elif isinstance(value, Real) and not isinstance(value, bool):
            parsed = float(value)
            result[name] = value if type(value) is int else (parsed if math.isfinite(parsed) else None)
        # PPO's bool/string bookkeeping is not a numerical measurement.
    return result


def _sample(value):
    defaults = {"description": "One caller-supplied observation; no live capture verified",
                "history_valid_frames": None, "source": "caller observations",
                "weights_status": "unknown"}
    if value is None:
        return defaults
    if not isinstance(value, Mapping) or len(value) > 16:
        raise ValueError("sample must be a small metadata mapping")
    for name, item in value.items():
        if not isinstance(name, str) or len(name) > 80:
            raise ValueError("sample keys must be short strings")
        if name == "history_valid_frames":
            if item is not None and (type(item) is not int or not 0 <= item <= 4):
                raise ValueError("history_valid_frames must be null or an integer in [0,4]")
        elif not isinstance(item, str) or len(item) > 2048:
            raise ValueError("sample metadata must be text of at most 2048 characters")
        defaults[name] = item
    return defaults


def _finite_number(value):
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def _statistics(array):
    flat = array.reshape(-1)
    finite = flat[np.isfinite(flat)].astype(np.float64)
    if finite.size:
        counts, edges = np.histogram(finite, bins=32)
        stats = {"min": float(finite.min()), "max": float(finite.max()),
                 "mean": float(finite.mean()), "std": float(finite.std()),
                 "zero_fraction": float(np.count_nonzero(flat == 0) / flat.size),
                 "histogram": {"counts": counts.tolist(), "edges": edges.tolist()}}
    else:
        stats = {"min": None, "max": None, "mean": None, "std": None,
                 "zero_fraction": 0.0, "histogram": {"counts": [], "edges": []}}
    return {"shape": list(array.shape), "dtype": str(array.dtype), "count": int(array.size),
            "nonfinite_count": int(flat.size - finite.size), **stats}


def _png(tensor):
    pixels = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _location(name):
    if name.startswith(("input.", "normalize.")):
        branch = name.split(".")[1]
        return branch, ("scene-input" if branch == "screen" else f"{branch}-input")
    if name.startswith("encoder."):
        return "screen", f"scene-stage-{name.split('.')[1]}"
    if name.startswith("embedding."):
        return "screen", "scene-projection"
    if name.startswith("fuel_encoder."):
        return "fuel", "fuel-encoder"
    if name.startswith("rpm_encoder."):
        return "rpm", "rpm-encoder"
    if name.startswith(("telemetry_encoder.", "telemetry_gru", "telemetry.newest", "telemetry.concat")):
        return "telemetry", "telemetry-encoder"
    if name == "concat":
        return "shared", "fusion"
    if name.startswith("mlp.") or name == "telemetry.add":
        return "shared", "decision"
    return ("action", "actor") if name == "policy_head" else ("value", "value")


class _GraphProbe:
    """Observe the real forward pass, including non-module data-flow edges."""

    def __init__(self, model, observations, include_gradients):
        self.model, self.observations = model, observations
        self.include_gradients = include_gradients
        self.nodes, self.edges, self.arrays, self.metadata = [], [], {}, {}
        self.producers, self.outputs = {}, {}
        self.references = []  # Prevent tensor identity reuse during graph tracing.
        self.handles = []

    def tensor(self, key, value, kind, node_id):
        array = value.detach().cpu().numpy().copy()
        self.arrays[key] = array
        self.metadata[key] = {**_statistics(array), "kind": kind, "node_id": node_id}

    def node(self, node_id, label, op, output, parents=(), *, module=None):
        if node_id in self.outputs:
            raise ValueError(f"dashboard probe cannot represent repeated execution of {node_id}")
        branch, group = _location(node_id)
        key = f"activation.{node_id}"
        self.tensor(key, output, "activation", node_id)
        node = {"id": node_id, "label": label, "op": op, "branch": branch,
                "group": group, "shape": list(output.shape), "parameter_count": 0,
                "activation_count": output.numel(), "tensors": {"activation": key}}
        if module is not None:
            for name, parameter in module.named_parameters(recurse=False):
                if name not in {"weight", "bias"} and not isinstance(module, nn.GRU):
                    raise ValueError(f"unsupported dashboard parameter: {node_id}.{name}")
                parameter_key = f"parameter.{node_id}.{name}"
                self.tensor(parameter_key, parameter, name, node_id)
                node["tensors"][name] = parameter_key
                node["parameter_count"] += parameter.numel()
                if self.include_gradients and parameter.grad is not None:
                    gradient_key = f"gradient.{node_id}.{name}"
                    self.tensor(gradient_key, parameter.grad, name + "_gradient", node_id)
                    node["tensors"][name + "_gradient"] = gradient_key
            if isinstance(module, nn.Conv2d):
                node["attributes"] = {"in_channels": module.in_channels, "out_channels": module.out_channels,
                                      "kernel_size": list(module.kernel_size), "stride": list(module.stride),
                                      "padding": list(module.padding), "dilation": list(module.dilation),
                                      "groups": module.groups, "padding_mode": module.padding_mode}
            elif isinstance(module, nn.Linear):
                node["attributes"] = {"in_features": module.in_features, "out_features": module.out_features}
            elif isinstance(module, nn.GRU):
                node["attributes"] = {"input_size": module.input_size, "hidden_size": module.hidden_size,
                                      "batch_first": module.batch_first, "num_layers": module.num_layers}
                # The existing inspector selects weight/bias, while GRU names
                # distinguish input and recurrent gates. Publish flat views for
                # that inspector as well as every original named tensor above.
                for kind in ("weight", "bias"):
                    parameters = [(name, parameter) for name, parameter in module.named_parameters(recurse=False)
                                  if name.startswith(kind + "_")]
                    key = f"parameter.{node_id}.{kind}"
                    self.tensor(key, torch.cat([parameter.reshape(-1) for _, parameter in parameters]), kind, node_id)
                    node["tensors"][kind] = key
                    node["attributes"][kind + "_order"] = [name for name, _ in parameters]
                    if self.include_gradients and all(parameter.grad is not None for _, parameter in parameters):
                        key = f"gradient.{node_id}.{kind}"
                        self.tensor(key, torch.cat([parameter.grad.reshape(-1) for _, parameter in parameters]),
                                    kind + "_gradient", node_id)
                        node["tensors"][kind + "_gradient"] = key
            elif isinstance(module, nn.MaxPool2d):
                def pair(value):
                    return list(value) if isinstance(value, tuple) else [value, value]
                node["attributes"] = {"kernel_size": pair(module.kernel_size),
                                      "stride": pair(module.stride or module.kernel_size),
                                      "padding": pair(module.padding),
                                      "dilation": pair(module.dilation),
                                      "ceil_mode": module.ceil_mode}
        self.nodes.append(node)
        for parent, kind in parents:
            if parent not in self.outputs:
                raise ValueError(f"missing producer {parent} for {node_id}")
            self.edges.append({"source": parent, "target": node_id, "kind": kind})
        self.outputs[node_id] = output
        self.producers[id(output)] = node_id
        self.references.append(output)

    def _parent(self, value):
        parent = self.producers.get(id(value))
        if parent is None:
            raise ValueError("unmapped tensor operation; dashboard graph would be incomplete")
        return parent

    def _leaf(self, name):
        def hook(module, inputs, output):
            if len(inputs) != 1 or not isinstance(output, Tensor):
                raise ValueError("unsupported module input/output in dashboard probe")
            self.node(name, name, type(module).__name__, output,
                      [(self._parent(inputs[0]), "data")], module=module)
        return hook

    def _normalization(self, branch):
        def hook(module, inputs):
            self.node(f"normalize.{branch}", f"{branch} / 255", "Normalize", inputs[0],
                      [(f"input.{branch}", "data")])
        return hook

    def _residual(self, name):
        def hook(module, inputs, output):
            tail = f"{name}.layers.{len(module.layers) - 1}"
            self.node(f"{name}.add", "Residual addition", "Add", output,
                      [(self._parent(inputs[0]), "residual"), (tail, "data")])
        return hook

    def _concat(self, module, inputs):
        parents = [f"{name}.{len(getattr(self.model, name)) - 1}"
                   for name in ("embedding", "fuel_encoder", "rpm_encoder")]
        self.node("concat", "Concatenate visual + HUD features", "Concat", inputs[0],
                  [(parent, "data") for parent in parents])

    def _telemetry_add(self, module, inputs):
        mlp_tail = f"mlp.{len(self.model.mlp) - 1}"
        tel_tail = f"telemetry_encoder.{len(self.model.telemetry_encoder) - 1}"
        self.node("telemetry.add", "Telemetry residual addition", "Add", inputs[0],
                  [(mlp_tail, "residual"), (tel_tail, "data")])

    def _gru(self, module, inputs, output):
        sequence, hidden = output
        self.node("telemetry_gru", "Windowed telemetry GRU", "GRU", sequence,
                  [("input.telemetry", "data")], module=module)
        self.node("telemetry_gru.final", "Final window hidden state", "Select", hidden[-1],
                  [("telemetry_gru", "data")])

    def _telemetry_concat(self, module, inputs):
        self.node("telemetry.newest", "Newest telemetry vector", "Select", self.observations["telemetry"][:, -1, :],
                  [("input.telemetry", "data")])
        self.node("telemetry.concat", "Concatenate hidden state + newest telemetry", "Concat", inputs[0],
                  [("telemetry_gru.final", "data"), ("telemetry.newest", "data")])

    def run(self):
        for branch, value in self.observations.items():
            label = f"{branch} telemetry input" if branch == "telemetry" else f"{branch} image input"
            self.node(f"input.{branch}", label, "Input", value)
        try:
            for branch, module in (("screen", self.model.encoder), ("fuel", self.model.fuel_encoder),
                                   ("rpm", self.model.rpm_encoder)):
                self.handles.append(module.register_forward_pre_hook(self._normalization(branch)))
            self.handles.append(self.model.mlp.register_forward_pre_hook(self._concat))
            if self.model.telemetry_encoder is not None:
                self.handles.append(self.model.policy_head.register_forward_pre_hook(self._telemetry_add))
            if self.model.telemetry_gru is not None:
                self.handles.append(self.model.telemetry_encoder.register_forward_pre_hook(self._telemetry_concat))
            for name, module in self.model.named_modules():
                if isinstance(module, nn.GRU):
                    self.handles.append(module.register_forward_hook(self._gru))
                elif isinstance(module, ResidualBlock):
                    self.handles.append(module.register_forward_hook(self._residual(name)))
                elif name and not list(module.children()):
                    self.handles.append(module.register_forward_hook(self._leaf(name)))
            logits, values = self.model(self.observations)
            self.node("value_output", "Squeeze value output", "Squeeze", values, [("value_head", "data")])
            if sum(node["parameter_count"] for node in self.nodes) != self.model.parameter_count:
                raise ValueError("dashboard graph did not cover every model parameter")
            probabilities = logits.softmax(dim=-1)
            return {"action_names": list(ACTION_NAMES),
                    "logits": [_finite_number(v) for v in logits[0].tolist()],
                    "probabilities": [_finite_number(v) for v in probabilities[0].tolist()],
                    "value": _finite_number(values[0].item())}
        finally:
            for handle in self.handles:
                handle.remove()
            self.handles.clear()


class NetworkRecorder:
    """Publish complete model snapshots without starting or modifying training.

    ``capture`` is synchronous and potentially expensive: use at stopped-game
    optimizer boundaries. ``on_ppo_update`` additionally throttles snapshots.
    One recorder owns its directory; concurrent external writers are unsupported.
    """

    def __init__(self, model, run_dir, *, max_snapshots=3, history_limit=256,
                 min_interval_seconds=1.0):
        if not isinstance(model, HudImpalaActorCritic):
            raise TypeError("model must be HudImpalaActorCritic")
        self.model = model
        self.run_dir = Path(run_dir).expanduser().resolve()
        self.max_snapshots = _positive_integer(max_snapshots, "max_snapshots", 20)
        self.history_limit = _positive_integer(history_limit, "history_limit", 1024)
        if isinstance(min_interval_seconds, bool) or not isinstance(min_interval_seconds, Real) or not math.isfinite(min_interval_seconds) or min_interval_seconds < 0:
            raise ValueError("min_interval_seconds must be finite and nonnegative")
        self.min_interval_seconds = float(min_interval_seconds)
        self._last_update_capture = -math.inf
        self._history = []
        self._lock = threading.Lock()

    def capture(self, observations, *, mode="offline", sample=None, metrics=None,
                include_gradients=False):
        if mode not in {"offline", "training", "evaluation"}:
            raise ValueError("mode must be offline, training, or evaluation")
        if not isinstance(include_gradients, bool):
            raise TypeError("include_gradients must be boolean")
        checked_sample, checked_metrics = _sample(sample), _metrics(metrics)
        if not isinstance(observations, Mapping) or set(observations) != set(self.model.config.observation_shapes):
            raise ValueError("observations must contain exactly screen, fuel, and rpm")
        batch_size = None
        device = next(self.model.parameters()).device
        prepared = {}
        dtypes = self.model.config.observation_dtypes
        for name, shape in self.model.config.observation_shapes.items():
            value = observations[name]
            expected_dtype = dtypes[name]
            expected_ndim = len(shape) + 1
            if isinstance(value, np.ndarray):
                value = torch.from_numpy(value.copy())
            if not isinstance(value, Tensor) or value.dtype != expected_dtype:
                raise TypeError(f"{name} must be a {expected_dtype} tensor or NumPy array")
            if value.ndim == len(shape):
                value = value.unsqueeze(0)
            if value.ndim != expected_ndim or value.shape[0] < 1 or tuple(value.shape[1:]) != shape:
                raise ValueError(f"{name} has an invalid observation shape")
            if batch_size is not None and value.shape[0] != batch_size:
                raise ValueError("observation batch sizes differ")
            batch_size = value.shape[0]
            prepared[name] = value[:1].detach().to(device).clone()
        with self._lock:
            started = time.monotonic()
            modes = {module: module.training for module in self.model.modules()}
            cpu_rng = torch.get_rng_state()
            mps_rng = torch.mps.get_rng_state() if device.type == "mps" else None
            cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            probe = _GraphProbe(self.model, prepared, include_gradients)
            try:
                self.model.eval()
                with torch.inference_mode():
                    policy = probe.run()
            finally:
                for module, training in modes.items():
                    module.training = training
                torch.set_rng_state(cpu_rng)
                if mps_rng is not None:
                    torch.mps.set_rng_state(mps_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, device)
            stamp = datetime.now(timezone.utc).isoformat()
            snapshot_id = uuid.uuid4().hex
            notes = ["Activations are from one representative observation (the first batch item).",
                     "Snapshot mode describes the probe source; it does not verify live gameplay or capture rate.",
                     "Activation scalars and trainable parameters are different quantities.",
                     "Inspection runs at an optimizer boundary, not every driving tick."]
            if include_gradients:
                notes.append("Gradients are existing parameter gradients, not gradients of the displayed inference activations.")
            manifest = {"schema_version": 1, "snapshot_id": snapshot_id,
                        "arrays_file": f"snapshot-{snapshot_id}.npz", "created_at_utc": stamp,
                        "mode": mode, "model": {"type": HUD_MODEL_TYPE,
                        "parameter_count": self.model.parameter_count,
                        "activation_value_count": sum(node["activation_count"] for node in probe.nodes)},
                        "sample": checked_sample, "graph": {"nodes": probe.nodes, "edges": probe.edges},
                        "tensors": probe.metadata,
                        "images": {"screen": _png(prepared["screen"][0, -3:]),
                                   "fuel": _png(prepared["fuel"][0]), "rpm": _png(prepared["rpm"][0])},
                        "policy": policy, "metrics": checked_metrics, "notes": notes}
            self._publish(manifest, probe.arrays, started)
            return manifest

    def _publish(self, manifest, arrays, started):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        final_array = self.run_dir / manifest["arrays_file"]
        temporary = []
        published = False
        try:
            descriptor, array_temp = tempfile.mkstemp(prefix=".snapshot-", suffix=".tmp", dir=self.run_dir)
            temporary.append(Path(array_temp))
            with os.fdopen(descriptor, "wb") as stream:
                np.savez_compressed(stream, **arrays)
            os.replace(array_temp, final_array)
            manifest["metrics"]["telemetry_capture_ms"] = (time.monotonic() - started) * 1000
            row = {"created_at_utc": manifest["created_at_utc"], **manifest["metrics"]}
            history = [*self._history, row][-self.history_limit:]
            manifest["history"] = history
            encoded = json.dumps(manifest, allow_nan=False, separators=(",", ":"))
            descriptor, json_temp = tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=self.run_dir)
            temporary.append(Path(json_temp))
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(encoded)
                stream.write("\n")
            os.replace(json_temp, self.run_dir / "latest.json")
            published = True
            self._history = history
        finally:
            for path in temporary:
                path.unlink(missing_ok=True)
            if not published:
                final_array.unlink(missing_ok=True)
        # Cleanup follows publication. A reader that held an older manifest may
        # receive an unavailable-snapshot response and retry current state.
        snapshots = [path for path in self.run_dir.iterdir()
                     if re.fullmatch(r"snapshot-[0-9a-f]{32}\.npz", path.name) and path != final_array]
        snapshots.sort(key=lambda path: path.stat().st_mtime_ns, reverse=True)
        for path in snapshots[self.max_snapshots - 1:]:
            path.unlink(missing_ok=True)

    def on_ppo_update(self, trainer, batch, metrics):
        """Observer callback for a completed update; the trainer handles errors.

        Post-update weights/activations and the last completed minibatch's
        pre-update, clipped parameter gradients are distinct evidence. An update
        with no optimizer steps never exports potentially stale gradients.
        """
        if trainer.model is not self.model:
            raise ValueError("observer recorder must reference this trainer's model")
        if time.monotonic() - self._last_update_capture < self.min_interval_seconds:
            return
        updated = metrics.get("updated") is True and metrics.get("optimizer_steps", 0) > 0
        description = "PPO optimizer-boundary probe of the first stored rollout observation"
        sample = {"description": description, "history_valid_frames": None,
                  "source": "PPO rollout; original source timestamps not supplied",
                  "weights_status": "updated" if updated else "unchanged by this update",
                  "gradient_provenance": ("Last completed minibatch, before optimizer step, after clipping; activations use post-update weights"
                                          if updated else "Not captured: no optimizer step in this update")}
        self.capture(batch.observations, mode="training", sample=sample, metrics=metrics,
                     include_gradients=updated)
        self._last_update_capture = time.monotonic()


__all__ = ["NetworkRecorder"]
