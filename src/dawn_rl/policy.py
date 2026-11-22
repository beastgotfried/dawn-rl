"""Trainable IMPALA-style visual encoder and HCR actor–critic heads.

This is a randomly initialized network, not a pretrained driving policy or an
implementation of distributed IMPALA. It can be used with an actor–critic
trainer such as PPO. Frames must come from a real observation pipeline; the
mock environment's blank images do not teach visual driving.

Install the optional RL dependencies before importing this module. Keeping
PyTorch out of the package's eager imports preserves the device-only setup.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from numbers import Integral
from pathlib import Path
from typing import ClassVar

import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from .hcr import HCRAction


ACTION_NAMES = tuple(action.name.lower() for action in HCRAction)
CHECKPOINT_VERSION = 1


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


@dataclass(frozen=True)
class PolicyConfig:
    """Network dimensions; the action meanings always follow ``HCRAction``.

    Each frame contributes ``channels_per_frame`` consecutive channels. The
    input stack is ordered oldest frame first, newest frame last. The default
    expects four RGB frames at the emulator's landscape aspect ratio.
    """

    frame_stack: int = 4
    image_height: int = 72
    image_width: int = 160
    channels_per_frame: int = 3
    depths: tuple[int, int, int] = (16, 32, 32)
    embedding_dim: int = 256
    hidden_dim: int = 128
    num_actions: ClassVar[int] = len(ACTION_NAMES)

    def __post_init__(self) -> None:
        for name in (
            "frame_stack", "image_height", "image_width", "channels_per_frame",
            "embedding_dim", "hidden_dim",
        ):
            object.__setattr__(self, name, _positive_integer(getattr(self, name), name))
        if not isinstance(self.depths, (tuple, list)) or len(self.depths) != 3:
            raise ValueError("depths must contain exactly three positive integers")
        object.__setattr__(
            self, "depths",
            tuple(_positive_integer(depth, f"depths[{i}]") for i, depth in enumerate(self.depths)),
        )

    @property
    def input_shape(self) -> tuple[int, int, int]:
        """Expected channels, height, width, excluding the batch dimension."""

        return self.frame_stack * self.channels_per_frame, self.image_height, self.image_width


class ResidualBlock(nn.Module):
    """Two spatial convolutions with an identity skip connection."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.ReLU(), nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(), nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, features: Tensor) -> Tensor:
        return features + self.layers(features)


class ImpalaActorCritic(nn.Module):
    """IMPALA-style CNN, a small decision MLP, and policy/value outputs.

    ``forward`` accepts uint8 ``[batch, channels, height, width]`` images and
    returns unnormalized action logits ``[batch, 3]`` and values ``[batch]``.
    Pixel normalization happens exactly once inside the model. No telemetry,
    game score, or frontier-model response is required as an input.
    """

    def __init__(self, config: PolicyConfig | None = None) -> None:
        super().__init__()
        if config is not None and not isinstance(config, PolicyConfig):
            raise TypeError("config must be a PolicyConfig")
        self.config = config if config is not None else PolicyConfig()
        channels, height, width = self.config.input_shape
        stages: list[nn.Module] = []
        for depth in self.config.depths:
            stages.append(nn.Sequential(
                nn.Conv2d(channels, depth, 3, padding=1),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
                ResidualBlock(depth), ResidualBlock(depth),
            ))
            channels = depth
            height, width = (height + 1) // 2, (width + 1) // 2
        self.encoder = nn.Sequential(*stages)
        self.embedding = nn.Sequential(
            nn.Flatten(), nn.ReLU(),
            nn.Linear(channels * height * width, self.config.embedding_dim), nn.ReLU(),
        )
        self.mlp = nn.Sequential(
            nn.Linear(self.config.embedding_dim, self.config.hidden_dim), nn.ReLU(),
        )
        self.policy_head = nn.Linear(self.config.hidden_dim, self.config.num_actions)
        self.value_head = nn.Linear(self.config.hidden_dim, 1)
        # Start near an uninformed action distribution rather than preferring
        # a pedal because of a large random policy bias.
        nn.init.normal_(self.policy_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.policy_head.bias)

    @property
    def parameter_count(self) -> int:
        """Total number of network parameters, including both output heads."""

        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, observations: Tensor) -> tuple[Tensor, Tensor]:
        if not isinstance(observations, Tensor):
            raise TypeError("observations must be a torch.Tensor")
        if observations.dtype != torch.uint8:
            raise TypeError("observations must have dtype torch.uint8; normalization is internal")
        if (
            observations.ndim != 4
            or observations.shape[0] <= 0
            or tuple(observations.shape[1:]) != self.config.input_shape
        ):
            raise ValueError(f"observations must have shape [batch, {self.config.input_shape}] with batch > 0")
        # Only shape/dtype metadata is checked above; there is no CPU copy or
        # scalar read from an accelerator in the inference path.
        pixels = observations.to(dtype=torch.float32).div(255.0)
        features = self.mlp(self.embedding(self.encoder(pixels)))
        return self.policy_head(features), self.value_head(features).squeeze(-1)

    def get_action_and_value(
        self,
        observations: Tensor,
        action: Tensor | None = None,
        *,
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return actions, their log probabilities, entropy, and state values.

        Pass the actions collected during a rollout to evaluate their current
        log probabilities for a policy update. Otherwise actions are sampled,
        or selected by argmax for deterministic evaluation. Supplying actions
        takes precedence over ``deterministic``. This method does not disable
        gradients; callers should use ``torch.inference_mode()`` for acting.
        """

        logits, values = self(observations)
        return self.get_action_and_value_from_output(logits, values, action, deterministic=deterministic)

    def get_action_and_value_from_output(
        self, logits: Tensor, values: Tensor, action: Tensor | None = None, *, deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Finish the identical categorical operation after a pure forward pass.

        Splitting computation permits same-frame visual measurement overlap;
        callers defer this RNG-consuming operation until truncation is known.
        """
        # Default distribution validation would force device-to-host scalar
        # checks. uint8 observations and finite trained weights are the input
        # contract; the setup/learning checks verify numerical finiteness.
        distribution = Categorical(logits=logits, validate_args=False)
        if action is None:
            action = logits.argmax(dim=-1) if deterministic else distribution.sample()
        else:
            if not isinstance(action, Tensor):
                raise TypeError("action must be a torch.Tensor")
            if action.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
                raise TypeError("action must have an integer tensor dtype")
            if action.shape != values.shape:
                raise ValueError("action must have shape [batch]")
            if bool(((action < 0) | (action >= self.config.num_actions)).any()):
                raise ValueError("action contains an index outside the HCR action space")
            action = action.to(device=logits.device, dtype=torch.int64)
        return action, distribution.log_prob(action), distribution.entropy(), values

    def save_checkpoint(self, path: str | Path) -> Path:
        """Save weights and architecture metadata, never a pickled model object.

        This inference checkpoint does not contain optimizer or rollout state
        and does not by itself establish that training has occurred.
        """

        destination = Path(path).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "format_version": CHECKPOINT_VERSION,
            "config": asdict(self.config),
            "action_names": list(ACTION_NAMES),
            "state_dict": {name: tensor.detach().cpu() for name, tensor in self.state_dict().items()},
        }, destination)
        return destination

    @classmethod
    def load_checkpoint(
        cls, path: str | Path, *, map_location: str | torch.device = "cpu",
    ) -> ImpalaActorCritic:
        """Restore a compatible checkpoint with PyTorch's weights-only loader.

        The returned module is in evaluation mode on ``map_location``. Call
        ``train()`` explicitly when continuing learning.
        """

        payload = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("format_version") != CHECKPOINT_VERSION:
            raise ValueError("unsupported policy checkpoint format")
        if payload.get("action_names") != list(ACTION_NAMES):
            raise ValueError("checkpoint action meanings do not match HCRAction")
        config = payload.get("config")
        if not isinstance(config, dict):
            raise ValueError("checkpoint config must be a dictionary")
        try:
            parsed_config = PolicyConfig(**config)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid policy checkpoint configuration") from exc
        state_dict = payload.get("state_dict")
        if not isinstance(state_dict, dict):
            raise ValueError("checkpoint state_dict must be a dictionary")
        model = cls(parsed_config)
        model.load_state_dict(state_dict, strict=True)
        model.to(map_location)
        model.eval()
        return model

