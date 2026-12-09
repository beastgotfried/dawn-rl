"""Native Dawn-RL IMPALA ResNet + 3-Lane Telemetry Actor-Critic for Subway Surfers."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from ..policy import ResidualBlock
from .features import SINGLE_STEP_FEATURE_DIM

SUBWAY_MODEL_TYPE = "dawn_subway_impala_actor_critic"
SUBWAY_CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class SubwayPolicyConfig:
    frame_stack: int = 4
    image_height: int = 120
    image_width: int = 84
    channels_per_frame: int = 3
    depths: tuple[int, int, int] = (16, 32, 32)
    embedding_dim: int = 256
    hidden_dim: int = 192
    telemetry_dim: int = SINGLE_STEP_FEATURE_DIM
    telemetry_hidden_dim: int = 128
    num_actions: int = 5
    # The critic also reads the raw grid features. The actor embedding alone is trained to
    # choose actions and keeps too little of what predicts a crash.
    critic_reads_telemetry: bool = True
    # The critic has its own picture encoder. The actor embedding of a cloned bot keeps only
    # what the bot reacts to, and the bot dies from what it does not react to.
    critic_own_encoder: bool = False

    @property
    def screen_shape(self) -> tuple[int, int, int]:
        return (self.frame_stack * self.channels_per_frame, self.image_height, self.image_width)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SubwayPolicyConfig:
        d = dict(raw)
        d.setdefault("critic_reads_telemetry", False)  # checkpoints from before this field
        d.setdefault("critic_own_encoder", False)
        if "depths" in d:
            d["depths"] = tuple(int(v) for v in d["depths"])
        return cls(**d)


def lane_action_mask(lane: int, num_actions: int = 5) -> list[bool]:
    """Return valid action mask preventing lateral swipes into invisible left/right track walls."""
    mask = [True] * num_actions
    if lane <= 0 and num_actions > 1:
        mask[1] = False  # Cannot swipe LEFT from leftmost lane
    if lane >= 2 and num_actions > 2:
        mask[2] = False  # Cannot swipe RIGHT from rightmost lane
    return mask


CRITIC_STATE_PREFIXES = ("critic_trunk.", "value_head.", "critic_encoder.", "critic_visual_head.")


def _picture_encoder(cfg: SubwayPolicyConfig) -> tuple[nn.Sequential, nn.Sequential]:
    """IMPALA picture encoder and the head that maps it to the hidden size."""
    channels = cfg.screen_shape[0]
    stages: list[nn.Module] = []
    for depth in cfg.depths:
        stages.append(
            nn.Sequential(
                nn.Conv2d(channels, depth, kernel_size=3, stride=1, padding=1),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
                ResidualBlock(depth),
                ResidualBlock(depth),
            )
        )
        channels = depth
    encoder = nn.Sequential(*stages, nn.ReLU(), nn.Flatten())
    with torch.no_grad():
        flat_dim = int(encoder(torch.zeros(1, *cfg.screen_shape, dtype=torch.float32)).shape[1])
    head = nn.Sequential(
        nn.Linear(flat_dim, cfg.embedding_dim),
        nn.ReLU(),
        nn.Linear(cfg.embedding_dim, cfg.hidden_dim),
        nn.ReLU(),
    )
    return encoder, head


class SubwayImpalaActorCritic(nn.Module):
    """Dual-branch Dawn-RL policy fusing 4-frame portrait IMPALA CNN with 3-lane telemetry."""

    def __init__(self, config: SubwayPolicyConfig | None = None) -> None:
        super().__init__()
        cfg = config or SubwayPolicyConfig()
        self.config = cfg
        self.encoder, self.visual_head = _picture_encoder(cfg)
        self.critic_encoder: nn.Sequential | None = None
        self.critic_visual_head: nn.Sequential | None = None
        if cfg.critic_own_encoder:
            self.critic_encoder, self.critic_visual_head = _picture_encoder(cfg)

        self.telemetry_encoder: nn.Sequential | None = None
        if cfg.telemetry_dim > 0:
            self.telemetry_encoder = nn.Sequential(
                nn.Linear(cfg.telemetry_dim, cfg.telemetry_hidden_dim),
                nn.ReLU(),
                nn.Linear(cfg.telemetry_hidden_dim, cfg.hidden_dim),
                nn.ReLU(),
            )

        self.trunk = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(),
        )
        # Dedicated critic trunk reading detached shared features so large value-loss
        # gradients during cold-start PPO can never hijack the actor trunk or collapse entropy.
        critic_in = cfg.hidden_dim + (cfg.telemetry_dim if cfg.critic_reads_telemetry else 0)
        self.critic_trunk = nn.Sequential(
            nn.Linear(critic_in, cfg.hidden_dim),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(cfg.hidden_dim, cfg.num_actions)
        self.value_head = nn.Linear(cfg.hidden_dim, 1)

        # Orthogonal initialization matching Dawn-RL / CleanRL PPO best practices
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    def critic_parameters(self) -> list[nn.Parameter]:
        params = list(self.critic_trunk.parameters()) + list(self.value_head.parameters())
        if self.critic_encoder is not None and self.critic_visual_head is not None:
            params += list(self.critic_encoder.parameters()) + list(self.critic_visual_head.parameters())
        return params

    def forward(self, screen: Tensor, telemetry: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if screen.dtype == torch.uint8:
            x = screen.float() / 255.0
        else:
            x = screen.float()
        shared = self.visual_head(self.encoder(x))
        if self.telemetry_encoder is not None and telemetry is not None:
            shared = shared + self.telemetry_encoder(telemetry.float())
        actor_h = self.trunk(shared)
        if self.critic_encoder is not None and self.critic_visual_head is not None:
            critic_x = self.critic_visual_head(self.critic_encoder(x))
        else:
            critic_x = shared.detach()
        if self.config.critic_reads_telemetry:
            grid = telemetry.float() if telemetry is not None else critic_x.new_zeros(critic_x.shape[0], self.config.telemetry_dim)
            critic_x = torch.cat([critic_x, grid], dim=-1)
        critic_h = self.critic_trunk(critic_x)
        logits = self.policy_head(actor_h)
        values = self.value_head(critic_h).squeeze(-1)
        return logits, values

    def act_and_evaluate(
        self,
        screen: Tensor,
        telemetry: Tensor | None = None,
        *,
        action: Tensor | None = None,
        action_mask: Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Single forward pass returning (action, log_prob, entropy, value, probs)."""
        logits, values = self.forward(screen, telemetry)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask.bool(), -1e9)
        probs = torch.softmax(logits, dim=-1)
        dist = Categorical(logits=logits)
        if action is None:
            action = logits.argmax(dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, values, probs

    def get_action_and_value(
        self,
        screen: Tensor,
        telemetry: Tensor | None = None,
        *,
        action: Tensor | None = None,
        action_mask: Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        act, lp, ent, val, _ = self.act_and_evaluate(
            screen, telemetry, action=action, action_mask=action_mask, deterministic=deterministic
        )
        return act, lp, ent, val

    def get_action_probs(
        self,
        screen: Tensor,
        telemetry: Tensor | None = None,
        *,
        action_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return (masked_logits, softmax_probs, values) for decision and HUD overlay."""
        logits, values = self.forward(screen, telemetry)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask.bool(), -1e9)
        probs = torch.softmax(logits, dim=-1)
        return logits, probs, values


def save_subway_checkpoint(
    path: str | Path,
    *,
    model: SubwayImpalaActorCritic,
    optimizer: torch.optim.Optimizer | None = None,
    counters: dict[str, int] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "checkpoint_version": SUBWAY_CHECKPOINT_VERSION,
        "model_type": SUBWAY_MODEL_TYPE,
        "policy_config": model.config.to_dict(),
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "counters": dict(counters or {"policy_version": 0, "optimizer_steps": 0, "transitions_processed": 0}),
        "metadata": dict(metadata or {}),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out)
    return out


def load_subway_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    fresh_critic: bool = False,
) -> tuple[SubwayImpalaActorCritic, dict[str, Any]]:
    raw = torch.load(Path(path), map_location=device, weights_only=False)
    if raw.get("model_type") != SUBWAY_MODEL_TYPE:
        raise ValueError(f"Unsupported checkpoint model_type: {raw.get('model_type')!r}")
    cfg = SubwayPolicyConfig.from_dict(raw["policy_config"])
    state = dict(raw["model_state"])
    if fresh_critic:
        # The stored critic is untrained (BC) or of an older shape: build the current one.
        cfg = replace(cfg, critic_reads_telemetry=cfg.telemetry_dim > 0, critic_own_encoder=True)
        state = {k: v for k, v in state.items() if not k.startswith(CRITIC_STATE_PREFIXES)}
    model = SubwayImpalaActorCritic(cfg).to(device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    # Allow backward-compatible load of older checkpoints without critic_trunk
    allowed = CRITIC_STATE_PREFIXES if fresh_critic else ("critic_trunk.",)
    disallowed_missing = [k for k in missing if not k.startswith(allowed)]
    if disallowed_missing or unexpected:
        raise RuntimeError(f"Checkpoint state mismatch: missing={disallowed_missing}, unexpected={unexpected}")
    return model, raw
