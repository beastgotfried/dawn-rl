from dataclasses import asdict

import pytest

torch = pytest.importorskip("torch")

from dawn_rl.policy import ACTION_NAMES, ImpalaActorCritic, PolicyConfig, ResidualBlock


@pytest.fixture(scope="module", autouse=True)
def limited_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def small_policy():
    torch.manual_seed(7)
    return ImpalaActorCritic(PolicyConfig(
        image_height=16, image_width=32, depths=(4, 8, 8),
        embedding_dim=32, hidden_dim=16,
    ))


def pixels(policy, batch=3):
    return torch.randint(0, 256, (batch, *policy.config.input_shape), dtype=torch.uint8)


def test_default_architecture_has_residual_stages_and_fixed_hcr_heads():
    model = ImpalaActorCritic()
    assert model.config.input_shape == (12, 72, 160)
    assert ACTION_NAMES == ("coast", "accelerate", "brake_reverse")
    assert len(model.encoder) == 3
    assert sum(isinstance(module, ResidualBlock) for module in model.modules()) == 6
    assert model.parameter_count == 1_607_124
    with torch.inference_mode():
        logits, values = model(pixels(model, batch=2))
    assert logits.shape == (2, 3)
    assert values.shape == (2,)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(values).all()


@pytest.mark.parametrize("changes", [
    {"frame_stack": 0}, {"frame_stack": True}, {"frame_stack": 4.0},
    {"image_height": -1}, {"image_width": float("inf")},
    {"channels_per_frame": False}, {"embedding_dim": 0}, {"hidden_dim": 1.5},
    {"depths": (16, 32)}, {"depths": (16, 32, 0)}, {"depths": (16, 32, True)},
])
def test_invalid_dimensions_fail_at_configuration(changes):
    with pytest.raises(ValueError):
        PolicyConfig(**changes)


def test_config_round_trip_preserves_architecture():
    config = PolicyConfig(depths=[8, 16, 16])
    assert config.depths == (8, 16, 16)
    assert PolicyConfig(**asdict(config)) == config
    with pytest.raises(TypeError):
        PolicyConfig(num_actions=4)


def test_model_rejects_invalid_input_contract(small_policy):
    valid = pixels(small_policy)
    for invalid in (valid.float(), valid.double(), valid.bool()):
        with pytest.raises(TypeError, match="uint8"):
            small_policy(invalid)
    for invalid in (valid[0], valid[:, :3], valid[:, :, :-1], valid[:0]):
        with pytest.raises(ValueError, match="shape"):
            small_policy(invalid)
    with pytest.raises(TypeError, match="Tensor"):
        small_policy([1, 2, 3])


def test_pixels_are_normalized_once_before_encoder(small_policy):
    captured = []
    handle = small_policy.encoder.register_forward_pre_hook(
        lambda _, args: captured.append(args[0].detach().clone())
    )
    observations = torch.full((1, *small_policy.config.input_shape), 255, dtype=torch.uint8)
    try:
        small_policy(observations)
    finally:
        handle.remove()
    assert captured[0].dtype == torch.float32
    assert torch.equal(captured[0], torch.ones_like(captured[0]))


def test_deterministic_actions_and_log_probabilities_match_logits(small_policy):
    observations = pixels(small_policy)
    with torch.inference_mode():
        logits, expected_values = small_policy(observations)
        actions, log_prob, entropy, values = small_policy.get_action_and_value(
            observations, deterministic=True,
        )
    assert torch.equal(actions, logits.argmax(dim=-1))
    expected_log_prob = logits.log_softmax(dim=-1).gather(1, actions[:, None]).squeeze(1)
    assert torch.allclose(log_prob, expected_log_prob)
    assert torch.allclose(values, expected_values)
    assert entropy.shape == (3,)
    assert (entropy > 0).all()


def test_sampling_explores_all_actions_from_uniform_policy(small_policy):
    with torch.no_grad():
        small_policy.policy_head.weight.zero_()
        small_policy.policy_head.bias.zero_()
    torch.manual_seed(41)
    with torch.inference_mode():
        actions, log_prob, _, _ = small_policy.get_action_and_value(pixels(small_policy, batch=128))
    assert actions.dtype == torch.int64
    assert set(actions.tolist()) == {0, 1, 2}
    assert torch.allclose(log_prob, torch.full((128,), -torch.log(torch.tensor(3.0))))


@pytest.mark.parametrize("action,error", [
    ([0, 1, 2], TypeError),
    (torch.tensor([0.0, 1.0, 2.0]), TypeError),
    (torch.tensor([False, True, False]), TypeError),
    (torch.tensor([[0], [1], [2]]), ValueError),
    (torch.tensor([0, 1]), ValueError),
    (torch.tensor([0, -1, 2]), ValueError),
    (torch.tensor([0, 1, 3]), ValueError),
])
def test_supplied_actions_are_validated(small_policy, action, error):
    with pytest.raises(error):
        small_policy.get_action_and_value(pixels(small_policy), action=action)


def test_policy_and_value_loss_update_encoder_mlp_and_both_heads(small_policy):
    observations = pixels(small_policy, batch=4)
    actions = torch.tensor([0, 1, 2, 1], dtype=torch.int32)
    optimizer = torch.optim.Adam(small_policy.parameters(), lr=1e-3)
    old = {name: parameter.detach().clone() for name, parameter in small_policy.named_parameters()}
    action, log_prob, entropy, value = small_policy.get_action_and_value(observations, actions)
    advantages = torch.tensor([1.0, -0.3, 0.8, -1.2])
    targets = torch.tensor([0.5, -1.0, 1.5, 0.3])
    loss = -(log_prob * advantages).mean() + 0.5 * (value - targets).square().mean() - 0.01 * entropy.mean()
    optimizer.zero_grad()
    loss.backward()
    assert torch.equal(action, actions.long())
    for prefix in ("encoder.", "embedding.", "mlp.", "policy_head.", "value_head."):
        gradients = [p.grad for name, p in small_policy.named_parameters() if name.startswith(prefix)]
        assert gradients and all(g is not None and torch.isfinite(g).all() for g in gradients)
        assert sum(g.abs().sum().item() for g in gradients) > 0
    optimizer.step()
    for prefix in ("encoder.", "embedding.", "mlp.", "policy_head.", "value_head."):
        assert any(
            not torch.equal(old[name], parameter)
            for name, parameter in small_policy.named_parameters() if name.startswith(prefix)
        )


def test_checkpoint_restores_configuration_and_identical_predictions(small_policy, tmp_path):
    observations = pixels(small_policy)
    path = small_policy.save_checkpoint(tmp_path / "nested" / "policy.pt")
    restored = ImpalaActorCritic.load_checkpoint(path)
    assert restored.config == small_policy.config
    assert restored.parameter_count == small_policy.parameter_count
    assert not restored.training
    with torch.inference_mode():
        before = small_policy(observations)
        after = restored(observations)
    assert all(torch.equal(a, b) for a, b in zip(before, after))


@pytest.mark.parametrize("field,value,error", [
    ("format_version", 99, ValueError),
    ("action_names", ["accelerate", "coast", "brake_reverse"], ValueError),
    ("config", {"hidden_dim": -1}, ValueError),
    ("config", {"num_actions": 4}, ValueError),
    ("state_dict", {}, RuntimeError),
])
def test_checkpoint_rejects_incompatible_metadata_or_weights(small_policy, tmp_path, field, value, error):
    path = small_policy.save_checkpoint(tmp_path / "policy.pt")
    payload = torch.load(path, weights_only=True)
    payload[field] = value
    torch.save(payload, path)
    with pytest.raises(error):
        ImpalaActorCritic.load_checkpoint(path)
