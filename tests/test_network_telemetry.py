import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig
from dawn_rl.network_telemetry import NetworkRecorder
from dawn_rl.policy import ResidualBlock


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def model():
    return HudImpalaActorCritic(HudPolicyConfig(
        image_height=16, image_width=32, depths=(4, 8, 8),
        embedding_dim=32, hidden_dim=16, hud_embedding_dim=8,
        fuel_height=8, fuel_width=32, rpm_height=16, rpm_width=16,
    ))


def observations(model, batch=2):
    return {name: torch.arange(batch * int(np.prod(shape)), dtype=torch.int64)
            .remainder(256).to(torch.uint8).reshape(batch, *shape)
            for name, shape in model.config.observation_shapes.items()}


def arrays(directory, manifest):
    with np.load(directory / manifest["arrays_file"], allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def test_graph_covers_every_leaf_parameter_and_exact_residual_and_fusion_edges(model, tmp_path):
    result = NetworkRecorder(model, tmp_path).capture(observations(model))
    nodes = {node["id"]: node for node in result["graph"]["nodes"]}
    edges = {(edge["source"], edge["target"], edge["kind"]) for edge in result["graph"]["edges"]}
    leaves = {name for name, module in model.named_modules() if name and not list(module.children())}
    assert leaves <= set(nodes)
    assert sum(node["parameter_count"] for node in nodes.values()) == model.parameter_count
    data = arrays(tmp_path, result)
    for name, parameter in model.named_parameters():
        np.testing.assert_array_equal(data["parameter." + name], parameter.detach().numpy())
    for name, module in model.named_modules():
        if isinstance(module, ResidualBlock):
            assert nodes[name + ".add"]["op"] == "Add"
            assert (name + ".layers.3", name + ".add", "data") in edges
            incoming = [edge for edge in edges if edge[1] == name + ".add"]
            assert len(incoming) == 2
            assert sum(edge[2] == "residual" for edge in incoming) == 1
            identity_source = next(edge[0] for edge in incoming if edge[2] == "residual")
            np.testing.assert_allclose(data["activation." + name + ".add"],
                                       data["activation." + identity_source] + data["activation." + name + ".layers.3"])
    assert {edge for edge in edges if edge[1] == "concat"} == {
        ("embedding.3", "concat", "data"),
        ("fuel_encoder.7", "concat", "data"),
        ("rpm_encoder.7", "concat", "data"),
    }
    np.testing.assert_array_equal(data["activation.concat"], np.concatenate([
        data["activation.embedding.3"], data["activation.fuel_encoder.7"], data["activation.rpm_encoder.7"]], axis=-1))
    assert ("mlp.1", "policy_head", "data") in edges
    assert ("mlp.1", "value_head", "data") in edges
    assert ("value_head", "value_output", "data") in edges
    # All edges are topological: this rejects accidental tensor-identity reuse.
    order = {node["id"]: index for index, node in enumerate(result["graph"]["nodes"])}
    assert all(order[source] < order[target] for source, target, _ in edges)


def test_capture_is_numerically_actual_first_sample_and_does_not_invent_temporal_history(model, tmp_path):
    inputs = observations(model)
    result = NetworkRecorder(model, tmp_path).capture(inputs)
    data = arrays(tmp_path, result)
    for name in inputs:
        np.testing.assert_array_equal(data["activation.input." + name], inputs[name][:1].numpy())
        np.testing.assert_array_equal(data["activation.normalize." + name], inputs[name][:1].float().div(255).numpy())
    with torch.inference_mode():
        logits, value = model({name: tensor[:1] for name, tensor in inputs.items()})
    assert result["policy"]["logits"] == pytest.approx(logits[0].tolist())
    assert result["policy"]["value"] == pytest.approx(value[0].item())
    assert result["policy"]["probabilities"] == pytest.approx(logits.softmax(-1)[0].tolist())
    assert result["sample"]["history_valid_frames"] is None
    assert result["sample"]["weights_status"] == "unknown"
    assert all(image.startswith("data:image/png;base64,") for image in result["images"].values())
    for key, meta in result["tensors"].items():
        assert meta["shape"] == list(data[key].shape)
        assert meta["count"] == data[key].size
        assert sum(meta["histogram"]["counts"]) == data[key].size
        assert meta["mean"] == pytest.approx(data[key].astype(np.float64).mean())


def test_default_network_parameter_count_and_activation_shapes(tmp_path):
    model = HudImpalaActorCritic()
    result = NetworkRecorder(model, tmp_path).capture(observations(model, batch=1))
    nodes = {node["id"]: node for node in result["graph"]["nodes"]}
    assert result["model"]["parameter_count"] == 1_626_356
    assert nodes["input.screen"]["shape"] == [1, 12, 72, 160]
    assert nodes["input.fuel"]["shape"] == [1, 3, 16, 96]
    assert nodes["input.rpm"]["shape"] == [1, 3, 48, 64]
    assert nodes["embedding.3"]["shape"] == [1, 256]
    assert nodes["concat"]["shape"] == [1, 320]
    assert nodes["mlp.1"]["shape"] == [1, 128]
    assert result["model"]["activation_value_count"] == sum(node["activation_count"] for node in nodes.values())


def test_probe_preserves_mixed_training_flags_rng_weights_gradients_and_hooks(model, tmp_path):
    model.train()
    model.fuel_encoder.eval()
    inputs = observations(model)
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 0.125)
    modes = {name: module.training for name, module in model.named_modules()}
    weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
    gradients = {name: parameter.grad for name, parameter in model.named_parameters()}
    rng = torch.get_rng_state().clone()
    hook_counts = {name: (len(module._forward_hooks), len(module._forward_pre_hooks)) for name, module in model.named_modules()}
    result = NetworkRecorder(model, tmp_path).capture(inputs, include_gradients=True)
    assert torch.equal(rng, torch.get_rng_state())
    assert modes == {name: module.training for name, module in model.named_modules()}
    assert hook_counts == {name: (len(module._forward_hooks), len(module._forward_pre_hooks)) for name, module in model.named_modules()}
    data = arrays(tmp_path, result)
    for name, parameter in model.named_parameters():
        assert torch.equal(weights[name], parameter)
        assert gradients[name] is parameter.grad
        assert bool((parameter.grad == 0.125).all())
        np.testing.assert_array_equal(data["gradient." + name], parameter.grad.numpy())


def test_forward_failure_removes_hooks_restores_modes_and_does_not_publish(model, tmp_path, monkeypatch):
    def fail(_):
        torch.rand(3)
        raise RuntimeError("probe forward failed")
    model.train()
    inputs = observations(model)
    rng = torch.get_rng_state().clone()
    monkeypatch.setattr(model.rpm_encoder[0], "forward", fail)
    with pytest.raises(RuntimeError, match="probe forward failed"):
        NetworkRecorder(model, tmp_path).capture(inputs)
    assert model.training
    assert torch.equal(rng, torch.get_rng_state())
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in model.modules())
    assert not (tmp_path / "latest.json").exists()


def test_bounded_snapshots_and_history_do_not_remove_unrelated_files(model, tmp_path):
    recorder = NetworkRecorder(model, tmp_path, max_snapshots=2, history_limit=2)
    unrelated = tmp_path / "snapshot-user-data.npz"
    unrelated.write_bytes(b"leave alone")
    inputs = observations(model)
    results = [recorder.capture(inputs, metrics={"episode": index}) for index in range(4)]
    expected_files = {result["arrays_file"] for result in results[-2:]} | {unrelated.name}
    assert {path.name for path in tmp_path.glob("*.npz")} == expected_files
    manifest = json.loads((tmp_path / "latest.json").read_text())
    assert manifest["snapshot_id"] == results[-1]["snapshot_id"]
    assert [row["episode"] for row in manifest["history"]] == [2, 3]
    assert manifest["metrics"]["telemetry_capture_ms"] > 0
    assert not list(tmp_path.glob("*.tmp"))


def test_failed_manifest_publication_preserves_previous_valid_snapshot(model, tmp_path, monkeypatch):
    import dawn_rl.network_telemetry as telemetry
    recorder = NetworkRecorder(model, tmp_path)
    inputs = observations(model)
    previous = recorder.capture(inputs)
    manifest_before = (tmp_path / "latest.json").read_bytes()
    original_replace = telemetry.os.replace
    def fail_manifest(source, target):
        if Path(target).name == "latest.json":
            raise OSError("disk error")
        return original_replace(source, target)
    monkeypatch.setattr(telemetry.os, "replace", fail_manifest)
    with pytest.raises(OSError, match="disk error"):
        recorder.capture(inputs)
    assert (tmp_path / "latest.json").read_bytes() == manifest_before
    assert {path.name for path in tmp_path.glob("*.npz")} == {previous["arrays_file"]}
    assert len(recorder._history) == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_nonfinite_parameters_or_gradients_never_produce_invalid_json(model, tmp_path):
    with torch.no_grad():
        model.policy_head.bias[0] = float("nan")
    model.value_head.bias.grad = torch.full_like(model.value_head.bias, float("inf"))
    result = NetworkRecorder(model, tmp_path).capture(observations(model), include_gradients=True,
                                                     metrics={"loss": float("nan"), "updated": True})
    json.dumps(result, allow_nan=False)
    assert result["tensors"]["parameter.policy_head.bias"]["nonfinite_count"] == 1
    assert result["tensors"]["gradient.value_head.bias"]["nonfinite_count"] == 1
    assert result["policy"]["logits"][0] is None
    assert result["policy"]["probabilities"] == [None, None, None]
    assert result["metrics"]["loss"] is None
    assert "updated" not in result["metrics"]


def test_ppo_observer_throttles_and_excludes_stale_gradients_on_zero_step(model, tmp_path):
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    recorder = NetworkRecorder(model, tmp_path, min_interval_seconds=100)
    trainer = SimpleNamespace(model=model)
    batch = SimpleNamespace(observations=observations(model))
    recorder.on_ppo_update(trainer, batch, {"updated": True, "optimizer_steps": 2, "loss": 0.5})
    first = json.loads((tmp_path / "latest.json").read_text())
    assert first["mode"] == "training"
    assert first["sample"]["history_valid_frames"] is None
    assert any(key.startswith("gradient.") for key in first["tensors"])
    recorder.on_ppo_update(trainer, batch, {"updated": True, "optimizer_steps": 2})
    assert json.loads((tmp_path / "latest.json").read_text())["snapshot_id"] == first["snapshot_id"]
    recorder.min_interval_seconds = 0
    recorder.on_ppo_update(trainer, batch, {"updated": False, "optimizer_steps": 0})
    second = json.loads((tmp_path / "latest.json").read_text())
    assert not any(key.startswith("gradient.") for key in second["tensors"])
    assert "no optimizer step" in second["sample"]["gradient_provenance"]


@pytest.mark.parametrize("changes", [{"screen": None}, {"fuel": np.zeros((3, 8, 32), dtype=np.float32)}])
def test_invalid_observations_fail_before_publication(model, tmp_path, changes):
    with pytest.raises((ValueError, TypeError)):
        NetworkRecorder(model, tmp_path).capture({**observations(model), **changes})
    assert not (tmp_path / "latest.json").exists()


def test_unbatched_numpy_observations_are_supported_and_inputs_are_owned(model, tmp_path):
    inputs = {name: tensor[0].numpy() for name, tensor in observations(model).items()}
    result = NetworkRecorder(model, tmp_path).capture(inputs)
    data = arrays(tmp_path, result)
    inputs["screen"].fill(0)
    assert np.any(data["activation.input.screen"] != 0)


@pytest.mark.parametrize("kwargs", [
    {"max_snapshots": 0}, {"max_snapshots": True}, {"history_limit": 2048},
    {"min_interval_seconds": float("nan")}, {"min_interval_seconds": -1},
])
def test_invalid_recorder_bounds_are_rejected(model, tmp_path, kwargs):
    with pytest.raises(ValueError):
        NetworkRecorder(model, tmp_path, **kwargs)
