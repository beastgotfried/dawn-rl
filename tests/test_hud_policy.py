from dataclasses import asdict

import pytest

torch = pytest.importorskip("torch")

from dawn_rl.hud_policy import HUD_MODEL_TYPE, HudImpalaActorCritic, HudPolicyConfig
from dawn_rl.policy import ImpalaActorCritic, PolicyConfig


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def small_model():
    torch.manual_seed(7)
    return HudImpalaActorCritic(HudPolicyConfig(
        image_height=16, image_width=32, depths=(4, 8, 8),
        embedding_dim=32, hidden_dim=16, hud_embedding_dim=8,
        fuel_height=8, fuel_width=32, rpm_height=16, rpm_width=16,
    ))


def observations(model, batch=3):
    return {
        name: torch.randint(0, 256, (batch, *shape), dtype=torch.uint8)
        for name, shape in model.config.observation_shapes.items()
    }


def test_default_model_has_three_image_branches_and_expected_outputs():
    model = HudImpalaActorCritic()
    assert model.config.observation_shapes == {
        "screen": (12, 72, 160), "fuel": (3, 16, 96), "rpm": (3, 48, 64),
    }
    assert model.mlp[0].in_features == 320
    assert model.parameter_count == 1_626_356
    with torch.inference_mode():
        logits, values = model(observations(model, batch=2))
    assert logits.shape == (2, 3)
    assert values.shape == (2,)
    assert torch.isfinite(logits).all() and torch.isfinite(values).all()


@pytest.mark.parametrize("changes", [
    {"fuel_height": 0}, {"fuel_width": True}, {"rpm_height": -1},
    {"rpm_width": 3.5}, {"hud_embedding_dim": 0}, {"channels_per_frame": 1},
    {"image_height": 0}, {"depths": (16, 32)},
])
def test_config_rejects_invalid_dimensions(changes):
    with pytest.raises(ValueError):
        HudPolicyConfig(**changes)


def test_config_roundtrip_and_wrong_model_config():
    config = HudPolicyConfig(depths=[8, 16, 16])
    assert HudPolicyConfig(**asdict(config)) == config
    with pytest.raises(TypeError, match="HudPolicyConfig"):
        HudImpalaActorCritic(PolicyConfig())


@pytest.mark.parametrize("branch", ["screen", "fuel", "rpm"])
def test_input_validation_identifies_wrong_branch(small_model, branch):
    valid = observations(small_model)
    with pytest.raises(TypeError, match=branch):
        small_model({**valid, branch: valid[branch].float()})
    with pytest.raises(TypeError, match=branch):
        small_model({**valid, branch: []})
    with pytest.raises(ValueError, match=branch):
        small_model({**valid, branch: valid[branch][0]})
    with pytest.raises(ValueError, match=branch):
        small_model({**valid, branch: valid[branch][:, :, :, :-1]})
    with pytest.raises(ValueError, match="batch"):
        small_model({**valid, branch: valid[branch][:2]})


def test_requires_exact_branch_keys_and_nonempty_batch(small_model):
    valid = observations(small_model)
    with pytest.raises(TypeError, match="mapping"):
        small_model(valid["screen"])
    for invalid in ({}, {"screen": valid["screen"]}, {**valid, "boost": valid["fuel"]}):
        with pytest.raises(ValueError, match="exactly"):
            small_model(invalid)
    with pytest.raises(ValueError, match="batch"):
        small_model({name: value[:0] for name, value in valid.items()})


def test_rejects_mixed_devices_before_running_encoder(small_model):
    valid = observations(small_model)
    valid["rpm"] = torch.empty(valid["rpm"].shape, dtype=torch.uint8, device="meta")
    with pytest.raises(ValueError, match="same device"):
        small_model(valid)


def test_each_branch_normalizes_pixels_once(small_model):
    captured = {}
    handles = []
    for name, encoder in (
        ("screen", small_model.encoder),
        ("fuel", small_model.fuel_encoder),
        ("rpm", small_model.rpm_encoder),
    ):
        def capture(_, args, key=name):
            captured[key] = args[0].detach().clone()
        handles.append(encoder.register_forward_pre_hook(capture))
    try:
        small_model({name: torch.full((1, *shape), 255, dtype=torch.uint8)
                     for name, shape in small_model.config.observation_shapes.items()})
    finally:
        for handle in handles:
            handle.remove()
    assert set(captured) == {"screen", "fuel", "rpm"}
    for normalized in captured.values():
        assert normalized.dtype == torch.float32
        assert torch.equal(normalized, torch.ones_like(normalized))


@pytest.mark.parametrize("branch", ["screen", "fuel", "rpm"])
def test_changing_each_input_can_change_the_policy_output(small_model, branch):
    inputs = observations(small_model)
    with torch.inference_mode():
        low, low_values = small_model({**inputs, branch: torch.zeros_like(inputs[branch])})
        high, high_values = small_model({**inputs, branch: torch.full_like(inputs[branch], 255)})
    assert not torch.equal(low, high)
    assert not torch.equal(low_values, high_values)


def test_argmax_and_probabilities_are_per_observation(small_model):
    inputs = observations(small_model)
    with torch.inference_mode():
        logits, expected_values = small_model(inputs)
        actions, log_probs, entropy, values = small_model.get_action_and_value(inputs, deterministic=True)
    probabilities = logits.softmax(dim=-1)
    assert torch.allclose(probabilities.sum(-1), torch.ones(3))
    assert torch.equal(actions, logits.argmax(dim=-1))
    assert torch.allclose(log_probs, probabilities.gather(1, actions[:, None]).log().squeeze(1))
    assert torch.equal(values, expected_values)
    assert entropy.shape == (3,) and (entropy > 0).all()


def test_stochastic_action_path_retains_exploration(small_model):
    with torch.no_grad():
        small_model.policy_head.weight.zero_()
        small_model.policy_head.bias.zero_()
    torch.manual_seed(41)
    with torch.inference_mode():
        actions, log_probs, _, _ = small_model.get_action_and_value(observations(small_model, batch=96))
    assert set(actions.tolist()) == {0, 1, 2}
    assert torch.allclose(log_probs, torch.full((96,), -torch.log(torch.tensor(3.0))))


def test_synthetic_actor_value_loss_updates_all_branches(small_model):
    inputs = observations(small_model, batch=4)
    actions = torch.tensor([0, 1, 2, 1], dtype=torch.int32)
    optimizer = torch.optim.Adam(small_model.parameters(), lr=1e-3)
    old = {name: parameter.detach().clone() for name, parameter in small_model.named_parameters()}
    selected, log_probs, entropy, values = small_model.get_action_and_value(inputs, actions)
    advantages = torch.tensor([1.0, -0.3, 0.8, -1.2])
    targets = torch.tensor([0.5, -1.0, 1.5, 0.3])
    loss = -(log_probs * advantages).mean() + 0.5 * (values - targets).square().mean() - 0.01 * entropy.mean()
    loss.backward()
    prefixes = ("encoder.", "embedding.", "fuel_encoder.", "rpm_encoder.", "mlp.", "policy_head.", "value_head.")
    assert torch.equal(selected, actions.long())
    for prefix in prefixes:
        gradients = [p.grad for name, p in small_model.named_parameters() if name.startswith(prefix)]
        assert gradients and all(g is not None and torch.isfinite(g).all() for g in gradients)
        assert sum(g.abs().sum().item() for g in gradients) > 0
    optimizer.step()
    for prefix in prefixes:
        assert any(not torch.equal(old[name], parameter)
                   for name, parameter in small_model.named_parameters() if name.startswith(prefix))


def test_supplied_action_validation_is_preserved(small_model):
    inputs = observations(small_model)
    with pytest.raises(TypeError, match="integer"):
        small_model.get_action_and_value(inputs, torch.ones(3))
    with pytest.raises(ValueError, match="outside"):
        small_model.get_action_and_value(inputs, torch.tensor([0, 1, 3]))


def test_checkpoint_has_schema_and_preserves_exact_predictions(small_model, tmp_path):
    inputs = observations(small_model)
    path = small_model.save_checkpoint(tmp_path / "nested" / "policy.pt")
    payload = torch.load(path, weights_only=True)
    assert payload["model_type"] == HUD_MODEL_TYPE
    assert payload["observation_schema"]["hud_source"] == "newest_screen_frame"
    restored = HudImpalaActorCritic.load_checkpoint(path)
    assert restored.config == small_model.config
    assert restored.parameter_count == small_model.parameter_count
    assert not restored.training
    with torch.inference_mode():
        expected = small_model(inputs)
        actual = restored(inputs)
    assert all(torch.equal(left, right) for left, right in zip(expected, actual))


@pytest.mark.parametrize("field,value,error", [
    ("format_version", 99, ValueError),
    ("model_type", "visual_only", ValueError),
    ("action_names", ["accelerate", "coast", "brake_reverse"], ValueError),
    ("config", {"fuel_height": 0}, ValueError),
    ("config", [], ValueError),
    ("observation_schema", {}, ValueError),
    ("state_dict", {}, RuntimeError),
    ("state_dict", [], ValueError),
])
def test_checkpoint_rejects_incompatible_data(small_model, tmp_path, field, value, error):
    path = small_model.save_checkpoint(tmp_path / "policy.pt")
    payload = torch.load(path, weights_only=True)
    payload[field] = value
    torch.save(payload, path)
    with pytest.raises(error):
        HudImpalaActorCritic.load_checkpoint(path)


def test_visual_only_checkpoints_are_not_silently_loaded(tmp_path):
    baseline = ImpalaActorCritic(PolicyConfig(
        image_height=16, image_width=32, depths=(4, 8, 8),
        embedding_dim=32, hidden_dim=16,
    ))
    path = baseline.save_checkpoint(tmp_path / "baseline.pt")
    with pytest.raises(ValueError, match="model type"):
        HudImpalaActorCritic.load_checkpoint(path)
