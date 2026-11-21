"""Synthetic learner-to-viewer integration, never a gameplay training run."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dawn_rl.dashboard import SnapshotStore
from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig
from dawn_rl.network_telemetry import NetworkRecorder
from dawn_rl.ppo import PPOConfig, PPOTrainer, RolloutBatch


def test_committed_ppo_update_exports_exact_weights_and_neuron_connections(tmp_path):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        model = HudImpalaActorCritic(HudPolicyConfig(
            image_height=16, image_width=32, depths=(4, 8, 8),
            embedding_dim=32, hidden_dim=16, hud_embedding_dim=8,
            fuel_height=8, fuel_width=32, rpm_height=16, rpm_width=16,
        ))
        images = {key: torch.randint(0, 256, (4, *shape), dtype=torch.uint8)
                  for key, shape in model.config.observation_shapes.items()}
        with torch.inference_mode():
            actions, log_probs, _, values = model.get_action_and_value(images)
        rollout = RolloutBatch(images, actions, torch.tensor([0.1, 0.2, -0.1, 0.3]),
                               values, log_probs, torch.zeros(4),
                               torch.tensor([False, False, False, True]), torch.zeros(4, dtype=torch.bool))
        recorder = NetworkRecorder(model, tmp_path)
        trainer = PPOTrainer(model, PPOConfig(epochs=1, target_kl=None), observer=recorder.on_ppo_update)
        result = trainer.update(rollout)
        assert result["updated"] and "observer_error" not in result
        store = SnapshotStore(tmp_path)
        manifest = store.state()
        identifier = manifest["snapshot_id"]
        assert manifest["mode"] == "training"
        assert manifest["metrics"]["policy_version"] == trainer.policy_version
        assert manifest["sample"]["history_valid_frames"] is None
        assert "post-update" in manifest["sample"]["gradient_provenance"]
        weights = store.tensor(identifier, "parameter.policy_head.weight")
        np.testing.assert_array_equal(weights["values"], model.policy_head.weight.detach().numpy().reshape(-1))
        gradients = store.tensor(identifier, "gradient.policy_head.weight")
        np.testing.assert_array_equal(gradients["values"], model.policy_head.weight.grad.numpy().reshape(-1))
        neuron = store.neuron(identifier, "policy_head", 0)
        reconstructed = neuron["bias"] + sum(edge["contribution"] for edge in neuron["connections"])
        assert reconstructed == pytest.approx(neuron["value"], rel=1e-5, abs=1e-6)
        assert neuron["total_connections"] == model.config.hidden_dim
        assert not neuron["has_more"]
    finally:
        torch.set_num_threads(previous_threads)
