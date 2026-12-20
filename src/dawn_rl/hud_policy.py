"""IMPALA visual policy with synchronized fuel and RPM image branches.

The observation builder must crop ``fuel`` and ``rpm`` from the same source
image as the newest frame in ``screen``. This module verifies tensor contracts,
not capture timestamps or HUD visibility. Gauge crops are images: the model
does not claim to extract calibrated fuel percentages or numeric engine RPM.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ClassVar

import torch
from torch import Tensor, nn

from .policy import ACTION_NAMES, ImpalaActorCritic, PolicyConfig, _positive_integer


HUD_MODEL_TYPE = "hud_impala_actor_critic"
HUD_CHECKPOINT_VERSION = 1
VISUAL_BACKBONE_MODULES: tuple[str, ...] = ("encoder", "embedding", "fuel_encoder", "rpm_encoder", "mlp")
DECISION_MODULES: tuple[str, ...] = ("telemetry_gru", "telemetry_encoder", "policy_head", "value_head")
SYNTHETIC_DECISION_MODULES: tuple[str, ...] = ("telemetry_gru", "telemetry_encoder", "value_head")


@dataclass(frozen=True)
class HudPolicyConfig(PolicyConfig):
    """Image sizes and optional independent telemetry windows.

    W=1 retains the legacy telemetry vector and checkpoint keys. W>1 expects
    float32 [W,D] windows, oldest first and left-zero-padded by the collector.
    The GRU hidden width is telemetry_hidden_dim, with zero initial state for
    every observation; no state is carried between calls or batch rows.
    """

    fuel_height: int = 16
    fuel_width: int = 96
    rpm_height: int = 48
    rpm_width: int = 64
    hud_embedding_dim: int = 32
    telemetry_dim: int = 0
    telemetry_hidden_dim: int = 64
    telemetry_window: int = 1
    course_memory: str | None = None
    observation_keys: ClassVar[tuple[str, ...]] = ("screen", "fuel", "rpm")

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in (
            "fuel_height", "fuel_width", "rpm_height", "rpm_width",
            "hud_embedding_dim", "telemetry_hidden_dim",
        ):
            object.__setattr__(self, name, _positive_integer(getattr(self, name), name))
        if (isinstance(self.telemetry_dim, bool) or not isinstance(self.telemetry_dim, int)
                or self.telemetry_dim < 0):
            raise ValueError("telemetry_dim must be a nonnegative integer")
        if (type(self.telemetry_window) is not int or not 1 <= self.telemetry_window <= 64):
            raise ValueError("telemetry_window must be an integer in [1, 64]")
        if self.telemetry_window > 1 and self.telemetry_dim == 0:
            raise ValueError("telemetry_window > 1 requires positive telemetry_dim")
        if self.course_memory is not None:
            from .hill_memory import COURSE, MEMORY_DIM
            if self.course_memory != COURSE or self.telemetry_dim != MEMORY_DIM or self.telemetry_window <= 1:
                raise ValueError('course memory requires the Trophy Truck telemetry window and course identity')
        if self.channels_per_frame != 3:
            raise ValueError("HUD policy observations must contain RGB images")

    @property
    def observation_shapes(self) -> dict[str, tuple[int, ...]]:
        """Per-branch shapes, excluding the common batch dimension."""

        shapes: dict[str, tuple[int, ...]] = {
            "screen": self.input_shape,
            "fuel": (3, self.fuel_height, self.fuel_width),
            "rpm": (3, self.rpm_height, self.rpm_width),
        }
        if self.telemetry_dim > 0:
            shapes["telemetry"] = ((self.telemetry_dim,) if self.telemetry_window == 1
                                   else (self.telemetry_window, self.telemetry_dim))
        return shapes

    @property
    def observation_dtypes(self) -> dict[str, torch.dtype]:
        """Expected tensor dtype for every observation branch."""

        dtypes = {"screen": torch.uint8, "fuel": torch.uint8, "rpm": torch.uint8}
        if self.telemetry_dim > 0:
            dtypes["telemetry"] = torch.float32
        return dtypes

    def expected_observation_keys(self) -> tuple[str, ...]:
        return ("screen", "fuel", "rpm", "telemetry") if self.telemetry_dim > 0 else self.observation_keys

    def to_dict(self) -> dict[str, object]:
        values = asdict(self)
        if self.course_memory is None:
            values.pop('course_memory')
        if self.telemetry_window == 1:
            values.pop("telemetry_window")
        if values.get("telemetry_dim") == 0 and values.get("telemetry_hidden_dim") == 64:
            values.pop("telemetry_dim", None)
            values.pop("telemetry_hidden_dim", None)
        return values


def _hud_encoder(embedding_dim: int) -> nn.Sequential:
    # A small spatial grid keeps coarse needle/bar position in the projection.
    return nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d((2, 4)), nn.Flatten(),
        nn.Linear(16 * 2 * 4, embedding_dim), nn.ReLU(),
    )


class HudImpalaActorCritic(ImpalaActorCritic):
    """Shared actor--critic using scene history and current-frame HUD crops.

    ``forward`` takes a mapping of uint8 tensors with keys ``screen``, ``fuel``
    and ``rpm``. Default shapes are respectively ``[B,12,72,160]``,
    ``[B,3,16,96]`` and ``[B,3,48,64]``. All branches share a batch and device.
    It returns action logits ``[B,3]`` and expected-return estimates ``[B]``.

    Deterministic acting selects the largest logit at each controller tick;
    softmax normalizes over the three actions, never over time. These scores
    are not calibrated confidence or driving success probabilities.
    """

    def __init__(self, config: HudPolicyConfig | None = None) -> None:
        if config is not None and not isinstance(config, HudPolicyConfig):
            raise TypeError("config must be a HudPolicyConfig")
        parsed = config if config is not None else HudPolicyConfig()
        super().__init__(parsed)
        self.fuel_encoder = _hud_encoder(parsed.hud_embedding_dim)
        self.rpm_encoder = _hud_encoder(parsed.hud_embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(parsed.embedding_dim + 2 * parsed.hud_embedding_dim, parsed.hidden_dim),
            nn.ReLU(),
        )
        # Windows are independent rows, ordered oldest first and left-zero-padded
        # by the collector at episode boundaries. Never retain recurrent state.
        self.telemetry_gru = (nn.GRU(parsed.telemetry_dim, parsed.telemetry_hidden_dim, batch_first=True)
                              if parsed.telemetry_window > 1 else None)
        if parsed.telemetry_dim > 0:
            # Zero-init final projection so warm-starting from a visual-only
            # checkpoint preserves exact step-0 logits and value predictions.
            self.telemetry_encoder: nn.Sequential | None = nn.Sequential(
                nn.Linear(parsed.telemetry_dim + (parsed.telemetry_hidden_dim if self.telemetry_gru is not None else 0),
                          parsed.telemetry_hidden_dim),
                nn.ReLU(),
                nn.Linear(parsed.telemetry_hidden_dim, parsed.hidden_dim),
            )
            nn.init.zeros_(self.telemetry_encoder[-1].weight)
            nn.init.zeros_(self.telemetry_encoder[-1].bias)
        else:
            self.telemetry_encoder = None

    def forward(self, observations: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        expected_keys = self.config.expected_observation_keys()
        if not isinstance(observations, Mapping):
            raise TypeError("observations must be a mapping of screen, fuel, and rpm tensors")
        if set(observations) != set(expected_keys):
            raise ValueError("observations must contain exactly " + ", ".join(expected_keys))
        batch_size = None
        device = None
        dtypes = self.config.observation_dtypes
        for name, expected_shape in self.config.observation_shapes.items():
            tensor = observations[name]
            expected_dtype = dtypes[name]
            if not isinstance(tensor, Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
            if tensor.dtype != expected_dtype:
                raise TypeError(f"{name} must have dtype {expected_dtype}; normalization is internal")
            expected_ndim = len(expected_shape) + 1
            if tensor.ndim != expected_ndim or tensor.shape[0] <= 0 or tuple(tensor.shape[1:]) != expected_shape:
                raise ValueError(f"{name} must have shape [batch, {expected_shape}] with batch > 0")
            if batch_size is None:
                batch_size, device = tensor.shape[0], tensor.device
            elif tensor.shape[0] != batch_size:
                raise ValueError("all observation branches must have the same batch size")
            elif tensor.device != device:
                raise ValueError("all observation branches must be on the same device")
        # Only metadata was inspected above; validation does not copy pixels
        # to the CPU or synchronize the accelerator.
        screen = observations["screen"].to(dtype=torch.float32).div(255.0)
        fuel = observations["fuel"].to(dtype=torch.float32).div(255.0)
        rpm = observations["rpm"].to(dtype=torch.float32).div(255.0)
        visual_features = self.embedding(self.encoder(screen))
        fused = torch.cat((visual_features, self.fuel_encoder(fuel), self.rpm_encoder(rpm)), dim=-1)
        features = self.mlp(fused)
        if self.telemetry_encoder is not None:
            telemetry = observations["telemetry"]
            if not bool(torch.isfinite(telemetry).all()):
                raise ValueError("telemetry must contain finite float32 values")
            features = features + self.telemetry_encoder(self.telemetry_features(telemetry))
        return self.policy_head(features), self.value_head(features).squeeze(-1)

    def telemetry_features(self, telemetry: Tensor) -> Tensor:
        """Prepare residual inputs, restarting the GRU from zero for every row.

        Input validation belongs to the public forward paths. Kept separate so
        native inference can run the GRU in Torch and retain its BNNS CNN/FCs.
        """
        if self.telemetry_gru is None:
            return telemetry
        _, hidden = self.telemetry_gru(telemetry)
        return torch.cat((hidden[-1], telemetry[:, -1, :]), dim=-1)

    def set_visual_backbone_frozen(
        self, frozen: bool = True, *, freeze_policy_head: bool = False,
    ) -> dict[str, int]:
        """Freeze visual CNN (and optionally policy_head) while keeping decision layers trainable."""
        frozen_mods = VISUAL_BACKBONE_MODULES + (("policy_head",) if freeze_policy_head else ())
        trainable_mods = SYNTHETIC_DECISION_MODULES if freeze_policy_head else DECISION_MODULES
        for module_name in frozen_mods:
            module = getattr(self, module_name)
            for parameter in module.parameters():
                parameter.requires_grad = not frozen
            if frozen:
                module.eval()
        for module_name in trainable_mods:
            module = getattr(self, module_name, None)
            if module is not None:
                for parameter in module.parameters():
                    parameter.requires_grad = True
        frozen_count = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        trainable_count = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"frozen_parameters": frozen_count, "trainable_parameters": trainable_count}

    def decision_parameters(self, *, freeze_policy_head: bool = False) -> list[nn.Parameter]:
        """Return trainable parameters for decision-only or telemetry-residual-only updates."""
        modules = SYNTHETIC_DECISION_MODULES if freeze_policy_head else DECISION_MODULES
        params: list[nn.Parameter] = []
        for module_name in modules:
            module = getattr(self, module_name, None)
            if module is not None:
                params.extend(module.parameters())
        return params

    def encode_visual(self, observations: Mapping[str, Tensor]) -> Tensor:
        """Compute the 128-dim fused visual feature vector from screen, fuel, and rpm."""
        screen = observations["screen"].to(dtype=torch.float32).div(255.0)
        fuel = observations["fuel"].to(dtype=torch.float32).div(255.0)
        rpm = observations["rpm"].to(dtype=torch.float32).div(255.0)
        visual_features = self.embedding(self.encoder(screen))
        fused = torch.cat((visual_features, self.fuel_encoder(fuel), self.rpm_encoder(rpm)), dim=-1)
        return self.mlp(fused)

    def forward_from_visual_features(
        self,
        visual_features: Tensor,
        telemetry: Tensor | None = None,
        *,
        max_telemetry_norm: float | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run decision layers directly on precomputed visual features plus telemetry."""
        if not isinstance(visual_features, Tensor) or visual_features.ndim != 2:
            raise ValueError("visual_features must be a 2D float tensor [B, hidden_dim]")
        if visual_features.shape[1] != self.config.hidden_dim:
            raise ValueError(f"visual_features width must match hidden_dim={self.config.hidden_dim}")
        features = visual_features
        if self.telemetry_encoder is not None:
            if telemetry is None:
                raise ValueError("telemetry tensor is required when telemetry_dim > 0")
            expected_shape = (visual_features.shape[0], *self.config.observation_shapes["telemetry"])
            if telemetry.shape != expected_shape:
                raise ValueError(f"telemetry must have shape {expected_shape}")
            if telemetry.dtype != torch.float32 or telemetry.device != visual_features.device:
                raise ValueError("telemetry must be float32 on the visual_features device")
            if not bool(torch.isfinite(telemetry).all()):
                raise ValueError("telemetry must contain finite float32 values")
            tel_out = self.telemetry_encoder(self.telemetry_features(telemetry))
            if max_telemetry_norm is not None and max_telemetry_norm > 0.0:
                norms = tel_out.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                scale = (max_telemetry_norm / norms).clamp_max(1.0)
                tel_out = tel_out * scale
            features = features + tel_out
        return self.policy_head(features), self.value_head(features).squeeze(-1)

    def get_action_and_value(
        self,
        observations: Mapping[str, Tensor],
        action: Tensor | None = None,
        *,
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Sample/evaluate actions for PPO, or choose per-tick argmax for acting.

        Returns actions, log probabilities, entropy, and state values. No
        gradients are disabled here; callers should use inference_mode when
        collecting actions. There is no vote across twenty controller ticks.
        """

        return super().get_action_and_value(observations, action, deterministic=deterministic)

    def save_checkpoint(self, path: str | Path) -> Path:
        """Save inference weights and the explicit HUD observation schema.

        Optimizer, RNG, rollout, preprocessing geometry, and training status
        are not saved; this is not a resumable training checkpoint.
        """

        destination = Path(path).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        schema = {
            "dtype": "uint8",
            "channel_order": "RGB",
            "screen_history": "oldest_to_newest",
            "hud_source": "newest_screen_frame",
            "shapes": {name: list(shape) for name, shape in self.config.observation_shapes.items()},
        }
        if self.config.telemetry_dim > 0:
            schema["telemetry_dtype"] = "float32"
        torch.save({
            "format_version": HUD_CHECKPOINT_VERSION,
            "model_type": HUD_MODEL_TYPE,
            "config": self.config.to_dict(),
            "action_names": list(ACTION_NAMES),
            "observation_schema": schema,
            "state_dict": {name: tensor.detach().cpu() for name, tensor in self.state_dict().items()},
        }, destination)
        return destination

    @classmethod
    def load_checkpoint(
        cls, path: str | Path, *, map_location: str | torch.device = "cpu",
    ) -> HudImpalaActorCritic:
        """Load only matching HUD-policy weights; reject visual-only models."""

        payload = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
        if (
            not isinstance(payload, dict)
            or payload.get("format_version") != HUD_CHECKPOINT_VERSION
            or payload.get("model_type") != HUD_MODEL_TYPE
        ):
            raise ValueError("unsupported HUD policy checkpoint format or model type")
        if payload.get("action_names") != list(ACTION_NAMES):
            raise ValueError("checkpoint action meanings do not match HCRAction")
        config = payload.get("config")
        if not isinstance(config, dict):
            raise ValueError("checkpoint config must be a dictionary")
        try:
            parsed = HudPolicyConfig(**config)
        except (TypeError, ValueError) as error:
            raise ValueError("invalid HUD policy checkpoint configuration") from error
        expected_schema = {
            "dtype": "uint8",
            "channel_order": "RGB",
            "screen_history": "oldest_to_newest",
            "hud_source": "newest_screen_frame",
            "shapes": {name: list(shape) for name, shape in parsed.observation_shapes.items()},
        }
        if parsed.telemetry_dim > 0:
            expected_schema["telemetry_dtype"] = "float32"
        if payload.get("observation_schema") != expected_schema:
            raise ValueError("checkpoint observation schema does not match the HUD policy")
        state_dict = payload.get("state_dict")
        if not isinstance(state_dict, dict):
            raise ValueError("checkpoint state_dict must be a dictionary")
        model = cls(parsed)
        model.load_state_dict(state_dict, strict=True)
        model.to(map_location)
        model.eval()
        return model


__all__ = [
    "DECISION_MODULES",
    "HudImpalaActorCritic",
    "HudPolicyConfig",
    "SYNTHETIC_DECISION_MODULES",
    "VISUAL_BACKBONE_MODULES",
]
