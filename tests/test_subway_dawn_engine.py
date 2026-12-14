"""Unit tests for the native 60 Hz stream / 10 Hz control Dawn-RL Subway Surfers engine (zero SB3)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch

from dawn_rl.subway import (
    SINGLE_STEP_FEATURE_DIM,
    SubwayImpalaActorCritic,
    SubwayPPOConfig,
    SubwayPPOLearner,
    SubwayPolicyConfig,
    SubwayRolloutBatch,
    flip_telemetry_horizontal,
    lane_action_mask,
    load_subway_checkpoint,
    save_subway_checkpoint,
    train_dawn_bc,
)


def test_subway_impala_policy_forward_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    cfg = SubwayPolicyConfig()
    model = SubwayImpalaActorCritic(cfg)
    scr = torch.randint(0, 256, (4, 12, 120, 84), dtype=torch.uint8)
    tel = torch.rand(4, SINGLE_STEP_FEATURE_DIM, dtype=torch.float32)

    logits, values = model(scr, tel)
    assert logits.shape == (4, 5)
    assert values.shape == (4,)
    assert torch.isfinite(logits).all() and torch.isfinite(values).all()

    act, lp, ent, val = model.get_action_and_value(scr, tel, deterministic=True)
    assert act.shape == (4,) and lp.shape == (4,) and ent.shape == (4,) and val.shape == (4,)

    ckpt_path = tmp_path / "subway-test.pt"
    save_subway_checkpoint(ckpt_path, model=model, counters={"policy_version": 7, "optimizer_steps": 42, "transitions_processed": 512})
    reloaded, raw = load_subway_checkpoint(ckpt_path, device="cpu")
    assert raw["counters"]["policy_version"] == 7
    logits2, values2 = reloaded(scr, tel)
    assert torch.allclose(logits, logits2, atol=1e-6)
    assert torch.allclose(values, values2, atol=1e-6)


def test_flip_telemetry_horizontal_swaps_lanes_and_lateral_actions() -> None:
    tel = np.zeros((2, SINGLE_STEP_FEATURE_DIM), dtype=np.float32)
    tel[0, 0] = 1.0  # lane LEFT
    tel[0, 6] = 0.9  # lane 0, depth 0, train
    tel[0, 6 + 72 + 1] = 1.0  # prev action LEFT
    flipped = flip_telemetry_horizontal(tel)
    assert flipped[0, 2] == 1.0 and flipped[0, 0] == 0.0  # lane RIGHT
    assert flipped[0, 6 + 2 * 6 * 4] == 0.9  # lane 2, depth 0, train
    assert flipped[0, 6 + 72 + 2] == 1.0 and flipped[0, 6 + 72 + 1] == 0.0  # prev action RIGHT


def test_dawn_bc_pretrain_and_native_ppo_update_and_resume(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    episode_steps = [8] * 6
    n = sum(episode_steps)
    screens = rng.integers(0, 256, size=(n, 12, 120, 84), dtype=np.uint8)
    telemetry = rng.random((n, SINGLE_STEP_FEATURE_DIM), dtype=np.float32)
    # Keep labels consistent when augmentation mirrors telemetry lanes 0 and 2.
    actions = np.arange(n, dtype=np.int64) % 5
    feature_for_action = (1, 0, 2, 3, 4)  # NOOP, LEFT, RIGHT, JUMP, ROLL
    for i, action in enumerate(actions):
        telemetry[i, :] = 0.0
        telemetry[i, feature_for_action[action]] = 1.0

    observation_meta = {
        "control_hz": 10.0,
        "crop_top_fraction": 0.05,
        "crop_bottom_fraction": 0.02,
        "mask_overlay_band": [0.818, 0.922],
        "obs_width": 84,
        "obs_height": 120,
        "frame_stack": 4,
    }
    ds_path = tmp_path / "demos_20hz.npz"
    np.savez_compressed(
        ds_path,
        screens=screens,
        telemetry=telemetry,
        actions=actions,
        observation_meta=np.asarray(json.dumps(observation_meta)),
    )
    ds_path.with_suffix(".json").write_text(
        json.dumps({"episodes": [
            {"episode": episode + 1, "steps": steps}
            for episode, steps in enumerate(episode_steps)
        ]}),
        encoding="utf-8",
    )

    bc_ckpt = tmp_path / "checkpoint-bc.pt"
    bc_res = train_dawn_bc(
        [ds_path],
        output_checkpoint=bc_ckpt,
        epochs=15,
        batch_size=16,
        learning_rate=1e-3,
        horizontal_flip_aug=True,
        device="cpu",
        seed=0,
    )
    assert Path(bc_res["saved_checkpoint"]).is_file()
    assert bc_res["num_samples"] == n
    assert bc_res["num_train_samples"] + bc_res["num_validation_samples"] == n
    assert bc_res["num_augmented_samples"] == 2 * bc_res["num_train_samples"]
    assert bc_res["val_accuracy"] >= 0.9
    _, bc_raw = load_subway_checkpoint(bc_ckpt, device="cpu")
    assert bc_raw["metadata"]["observation"] == observation_meta
    assert bc_raw["metadata"]["split"] == bc_res["split"]

    # Resume native Dawn-RL PPO learner directly from the BC checkpoint
    learner = SubwayPPOLearner.from_checkpoint(
        bc_ckpt,
        config=SubwayPPOConfig(epochs=2, minibatch_size=16, target_kl=0.05),
        device="cpu",
    )
    before_weights = {k: v.detach().clone() for k, v in learner.model.state_dict().items()}

    with torch.no_grad():
        scr_t = torch.as_tensor(screens, dtype=torch.uint8)
        tel_t = torch.as_tensor(telemetry, dtype=torch.float32)
        act_t, lp_t, _, val_t = learner.model.get_action_and_value(scr_t, tel_t)

    batch = SubwayRolloutBatch(
        screens=scr_t,
        telemetry=tel_t,
        actions=act_t,
        old_log_probs=lp_t,
        values=val_t,
        rewards=torch.full((n,), 0.1, dtype=torch.float32),
        terminated=torch.tensor([i == n - 1 for i in range(n)], dtype=torch.bool),
        truncated=torch.zeros(n, dtype=torch.bool),
        next_values=torch.zeros(n, dtype=torch.float32),
    )
    stats = learner.update(batch, seed=1)
    assert stats["policy_version"] == 2
    assert stats["epochs_completed"] >= 1
    assert all(kl >= 0.0 for kl in stats["epoch_exact_kls"])
    delta = sum((learner.model.state_dict()[k] - before_weights[k]).norm().item() for k in before_weights)
    assert delta > 0.0

    saved_ppo = learner.save(tmp_path / "checkpoint-ppo-0002.pt")
    assert saved_ppo.is_file()
    _, saved_raw = load_subway_checkpoint(saved_ppo, device="cpu")
    assert saved_raw["metadata"]["observation"] == observation_meta


def test_lane_boundary_masking() -> None:
    assert lane_action_mask(0) == [True, False, True, True, True]
    assert lane_action_mask(1) == [True, True, True, True, True]
    assert lane_action_mask(2) == [True, True, False, True, True]

    model = SubwayImpalaActorCritic(SubwayPolicyConfig())
    scr = torch.zeros((1, 12, 120, 84), dtype=torch.uint8)
    tel = torch.zeros((1, SINGLE_STEP_FEATURE_DIM), dtype=torch.float32)

    # Even if raw bias strongly prefers RIGHT (action 2), rightmost lane (lane=2) MUST mask RIGHT to 0.
    with torch.no_grad():
        model.policy_head.bias[:] = torch.tensor([0.0, 0.0, 20.0, 0.0, 0.0])
        m_right = torch.tensor([lane_action_mask(2)], dtype=torch.bool)
        _, probs_r, _ = model.get_action_probs(scr, tel, action_mask=m_right)
        act_r, _, _, _ = model.get_action_and_value(scr, tel, action_mask=m_right, deterministic=True)
        assert float(probs_r[0, 2].item()) == 0.0
        assert int(act_r.item()) != 2

        # Leftmost lane (lane=0) MUST mask LEFT (action 1) to 0.
        model.policy_head.bias[:] = torch.tensor([0.0, 20.0, 0.0, 0.0, 0.0])
        m_left = torch.tensor([lane_action_mask(0)], dtype=torch.bool)
        _, probs_l, _ = model.get_action_probs(scr, tel, action_mask=m_left)
        act_l, _, _, _ = model.get_action_and_value(scr, tel, action_mask=m_left, deterministic=True)
        assert float(probs_l[0, 1].item()) == 0.0
        assert int(act_l.item()) != 1
