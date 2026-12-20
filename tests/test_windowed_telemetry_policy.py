"""Independent telemetry windows across model, learner, checkpoint and runners."""
import numpy as np
import pytest
import torch

from dawn_rl import native_fast
from dawn_rl.fast_inference import NativeBnnsPolicyRunner, OnnxPolicyRunner, _onnx_export_available
from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig, VISUAL_BACKBONE_MODULES
from dawn_rl.network_telemetry import NetworkRecorder
from dawn_rl.ppo import PPOConfig, PPOTrainer, RolloutBatch


@pytest.fixture(scope="module", autouse=True)
def limited_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def model(*, window=4, dimension=7):
    torch.manual_seed(54)
    return HudImpalaActorCritic(HudPolicyConfig(
        image_height=16, image_width=32, depths=(4, 8, 8),
        embedding_dim=32, hidden_dim=16, hud_embedding_dim=8,
        fuel_height=8, fuel_width=32, rpm_height=16, rpm_width=16,
        telemetry_dim=dimension, telemetry_hidden_dim=11, telemetry_window=window,
    ))


def observations(policy, batch=4):
    return {name: (torch.randn((batch, *shape)) if name == "telemetry" else
                   torch.randint(0, 256, (batch, *shape), dtype=torch.uint8))
            for name, shape in policy.config.observation_shapes.items()}


def rollout(trainer):
    inputs = observations(trainer.model, batch=6)
    with torch.no_grad():
        actions, logs, _, values = trainer.model.get_action_and_value(inputs)
    return RolloutBatch(inputs, actions, torch.linspace(-1, 1, 6), values, logs,
                        torch.roll(values, -1), torch.tensor([False] * 5 + [True]),
                        torch.zeros(6, dtype=torch.bool), trainer.policy_version)


def enable_residual(policy):
    with torch.no_grad():
        policy.telemetry_encoder[-1].weight.normal_(std=0.1)
        policy.telemetry_encoder[-1].bias.normal_(std=0.1)


@pytest.mark.parametrize("window", [1, 2, 4, 64])
@pytest.mark.parametrize("dimension", [1, 7, 37])
def test_window_contract_and_legacy_serialization(window, dimension):
    policy = model(window=window, dimension=dimension)
    expected = (dimension,) if window == 1 else (window, dimension)
    assert policy.config.observation_shapes["telemetry"] == expected
    assert policy.config.observation_dtypes["telemetry"] == torch.float32
    assert ("telemetry_window" in policy.config.to_dict()) == (window > 1)
    assert any(name.startswith("telemetry_gru.") for name in policy.state_dict()) == (window > 1)
    assert policy(observations(policy))[0].shape == (4, 3)


@pytest.mark.parametrize("window", [0, -1, 65, True, 2.5, "4"])
def test_invalid_window_rejected(window):
    with pytest.raises(ValueError, match="telemetry_window"):
        HudPolicyConfig(telemetry_dim=7, telemetry_window=window)


def test_disabled_telemetry_requires_legacy_window():
    with pytest.raises(ValueError, match="positive telemetry_dim"):
        HudPolicyConfig(telemetry_window=4)
    assert "telemetry_dim" not in HudPolicyConfig().to_dict()
    assert "telemetry_window" not in HudPolicyConfig().to_dict()


def test_full_window_order_and_no_cross_row_or_cross_call_state():
    policy = model()
    enable_residual(policy)
    inputs = observations(policy)
    inputs["telemetry"][0, :-1] = 0  # Caller-supplied left padding is retained.
    with torch.no_grad():
        _, hidden = policy.telemetry_gru(inputs["telemetry"])
        features = policy.telemetry_features(inputs["telemetry"])
        assert torch.equal(features, torch.cat((hidden[-1], inputs["telemetry"][:, -1]), -1))
        expected = policy(inputs)
        permutation = torch.tensor([3, 0, 2, 1])
        shuffled = policy({name: value[permutation] for name, value in inputs.items()})
        for left, right in zip(expected, shuffled):
            torch.testing.assert_close(left[permutation], right)
        for row in range(4):
            single = policy({name: value[row:row+1] for name, value in inputs.items()})
            for left, right in zip(expected, single):
                torch.testing.assert_close(left[row:row+1], right)
        changed_history = inputs["telemetry"].clone()
        changed_history[:, :-1].add_(2)
        assert not torch.equal(features, policy.telemetry_features(changed_history))
        assert all(torch.equal(a, b) for a, b in zip(expected, policy(inputs)))
        visual = policy.encode_visual(inputs)
        for left, right in zip(expected, policy.forward_from_visual_features(visual, inputs["telemetry"])):
            torch.testing.assert_close(left, right)
    for invalid in (inputs["telemetry"][:, -1], inputs["telemetry"].transpose(1, 2)):
        with pytest.raises(ValueError, match="telemetry"):
            policy({**inputs, "telemetry": invalid})
    with pytest.raises(TypeError, match="telemetry"):
        policy({**inputs, "telemetry": inputs["telemetry"].double()})
    with pytest.raises(ValueError, match="finite"):
        policy({**inputs, "telemetry": inputs["telemetry"] * float("nan")})


@pytest.mark.parametrize("prior_update", [False, True])
def test_visual_checkpoint_upgrade_exact_parity_training_and_resume(tmp_path, prior_update):
    visual = model(window=1, dimension=0)
    base = PPOTrainer(visual, PPOConfig(epochs=2, minibatch_size=3, target_kl=None))
    if prior_update:
        base.update(rollout(base))
    path = base.save_checkpoint(tmp_path / "legacy.pt")
    upgraded = PPOTrainer.upgrade_checkpoint_for_telemetry(
        path, telemetry_dim=7, telemetry_hidden_dim=11, telemetry_window=4,
    )
    assert upgraded.policy_version == base.policy_version
    inputs = observations(upgraded.model)
    with torch.no_grad():
        expected = visual({name: value for name, value in inputs.items() if name != "telemetry"})
        actual = upgraded.model(inputs)
    assert all(torch.equal(a, b) for a, b in zip(expected, actual))
    frozen_prefixes = tuple(name + "." for name in (*VISUAL_BACKBONE_MODULES, "policy_head"))
    assert all(not parameter.requires_grad for name, parameter in upgraded.model.named_parameters()
               if name.startswith(frozen_prefixes))
    assert all(parameter.requires_grad for name, parameter in upgraded.model.named_parameters()
               if name.startswith(("telemetry_gru.", "telemetry_encoder.", "value_head.")))
    decision_ids = {id(p) for p in upgraded.model.decision_parameters(freeze_policy_head=True)}
    assert {id(p) for p in upgraded.model.telemetry_gru.parameters()} <= decision_ids
    before = {name: parameter.detach().clone() for name, parameter in upgraded.model.named_parameters()}
    upgraded.update(rollout(upgraded))
    assert all(torch.equal(before[name], parameter) for name, parameter in upgraded.model.named_parameters()
               if name.startswith(frozen_prefixes))
    assert any(not torch.equal(before[name], parameter) for name, parameter in upgraded.model.named_parameters()
               if name.startswith("telemetry_gru."))
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in upgraded.model.telemetry_gru.parameters())
    assert sum(p.grad.abs().sum().item() for p in upgraded.model.telemetry_gru.parameters()) > 0
    assert len(upgraded.optimizer.state) == len(list(upgraded.model.parameters()))
    restored = PPOTrainer.load_checkpoint(upgraded.save_checkpoint(tmp_path / "window.pt"))
    assert all(not p.requires_grad for p in restored.model.policy_head.parameters())
    assert restored.model.config.telemetry_window == 4
    assert all(torch.equal(value, restored.model.state_dict()[name]) for name, value in upgraded.model.state_dict().items())
    restored.update(rollout(restored))
    PPOTrainer.load_checkpoint(restored.save_checkpoint(tmp_path / "resumed.pt"))
    inference = HudImpalaActorCritic.load_checkpoint(upgraded.model.save_checkpoint(tmp_path / "policy.pt"))
    assert inference.config == upgraded.model.config


def test_empty_adam_window_checkpoint_and_partial_state_validation(tmp_path):
    trainer = PPOTrainer(model(), PPOConfig(epochs=1, minibatch_size=3, target_kl=None))
    trainer.optimizer.state.clear()
    restored = PPOTrainer.load_checkpoint(trainer.save_checkpoint(tmp_path / "empty.pt"))
    restored.update(rollout(restored))
    path = restored.save_checkpoint(tmp_path / "complete.pt")
    PPOTrainer.load_checkpoint(path)
    payload = torch.load(path, weights_only=True)
    del payload["optimizer_state"]["state"][next(iter(payload["optimizer_state"]["state"]))]
    torch.save(payload, tmp_path / "partial.pt")
    with pytest.raises(ValueError, match="cover every parameter"):
        PPOTrainer.load_checkpoint(tmp_path / "partial.pt")


def test_dashboard_covers_gru_parameters_and_window_edges(tmp_path):
    policy = model()
    enable_residual(policy)
    inputs = observations(policy)
    policy(inputs)[0].square().sum().backward()
    result = NetworkRecorder(policy, tmp_path).capture(inputs, include_gradients=True)
    nodes = {node["id"]: node for node in result["graph"]["nodes"]}
    assert nodes["telemetry_gru"]["op"] == "GRU"
    assert sum(node["parameter_count"] for node in nodes.values()) == policy.parameter_count
    with np.load(tmp_path / result["arrays_file"]) as data:
        for name, parameter in policy.telemetry_gru.named_parameters():
            np.testing.assert_array_equal(data["parameter.telemetry_gru." + name], parameter.detach().numpy())
            assert "gradient.telemetry_gru." + name in data
        for kind in ("weight", "bias"):
            expected = np.concatenate([parameter.detach().numpy().reshape(-1)
                                       for name, parameter in policy.telemetry_gru.named_parameters()
                                       if name.startswith(kind + "_")])
            np.testing.assert_array_equal(data[nodes["telemetry_gru"]["tensors"][kind]], expected)
            assert kind + "_gradient" in nodes["telemetry_gru"]["tensors"]
        np.testing.assert_array_equal(data["activation.telemetry.concat"], np.concatenate([
            data["activation.telemetry_gru.final"], data["activation.telemetry.newest"]], -1))


@pytest.mark.parametrize("backend", ["bnns", "onnx"])
def test_nonzero_window_runner_parity_resync_and_validation(backend):
    if backend == "bnns" and not native_fast.available():
        pytest.skip("libdawn_fast unavailable")
    if backend == "onnx" and not _onnx_export_available():
        pytest.skip("onnx/onnxruntime unavailable")
    policy = model()
    enable_residual(policy)
    runner = NativeBnnsPolicyRunner(policy) if backend == "bnns" else OnnxPolicyRunner(policy, prefer_coreml=False)
    inputs = observations(policy, batch=1)
    unbatched = {name: value[0] for name, value in inputs.items()}
    def assert_parity():
        with torch.no_grad():
            expected = policy(inputs)
        for actual_inputs in (inputs, unbatched):
            for left, right in zip(expected, runner.forward(actual_inputs)):
                torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)
    assert_parity()
    with torch.no_grad():
        for parameter in policy.telemetry_gru.parameters():
            parameter.add_(0.1)
        policy.telemetry_encoder[-1].weight.mul_(1.5)
    runner.sync(policy, stamp=1)
    assert_parity()
    with pytest.raises(ValueError, match="telemetry"):
        runner.forward({**unbatched, "telemetry": unbatched["telemetry"][-1]})
    with pytest.raises(ValueError, match="finite"):
        runner.forward({**unbatched, "telemetry": unbatched["telemetry"] * float("nan")})


def test_direct_c_stream_fails_closed_for_windowed_gru():
    from dawn_rl.direct_stream import DirectEmulatorModelStream
    with pytest.raises(ValueError, match="windowed telemetry"):
        DirectEmulatorModelStream(None, None, model())
