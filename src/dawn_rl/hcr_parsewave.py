"""Inference-only Hill Climb Racing proposals through the configured Pi route.

This module neither drives the emulator nor trains model weights. A caller must
check the observed game state before applying a proposal, and independently
verify that the device is still showing gameplay when the response arrives.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import subprocess
from typing import Any

from .parsewave import ProposalParseError


HCR_PROMPT = """Analyze this Hill Climb Racing 1 screenshot for a short driving decision.
Return exactly one JSON object, with no Markdown or prose, containing these keys:
action: one of "coast", "accelerate", "brake_reverse";
duration_ms: an integer from 100 to 1000;
confidence: a number from 0 to 1;
game_state: one of "gameplay", "paused", "menu", "terminal", "unknown";
distance_m: a nonnegative number or null.
Use the central/top driving distance HUD for distance_m. The number beside the
fuel can or inside the fuel bar is distance to fuel, NOT distance travelled.
Return null when the travelled distance is unreadable or absent. Do not invent
speed, telemetry, distance, or objects hidden behind overlays. A pause overlay
may hide the road: mark game_state "paused" even if the car and HUD are visible.
For paused/menu/terminal/unknown screens, propose "coast" and duration_ms 100;
these proposals are informational and must not be executed. During gameplay,
choose a bounded pedal hold that advances without flipping the car. Both pedals
also affect orientation in the air. A single image cannot reveal velocity
reliably; reduce confidence when motion or terrain is uncertain.
"""

_ACTIONS = frozenset({"coast", "accelerate", "brake_reverse"})
_GAME_STATES = frozenset({"gameplay", "paused", "menu", "terminal", "unknown"})
_FIELDS = frozenset({"action", "duration_ms", "confidence", "game_state", "distance_m"})


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProposalParseError(f"{name} must be a JSON number")
    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise ProposalParseError(f"{name} must be finite") from exc
    if not math.isfinite(number):
        raise ProposalParseError(f"{name} must be finite")
    return number


@dataclass(frozen=True)
class HCRDriveProposal:
    """Validated model output; only gameplay proposals can yield a drive action."""

    action: str
    duration_ms: int
    confidence: float
    game_state: str
    distance_m: float | None

    def __post_init__(self) -> None:
        if not isinstance(self.action, str) or self.action not in _ACTIONS:
            raise ProposalParseError("action must be coast, accelerate, or brake_reverse")
        if type(self.duration_ms) is not int or not 100 <= self.duration_ms <= 1000:
            raise ProposalParseError("duration_ms must be an integer in [100, 1000]")
        confidence = _finite_number(self.confidence, "confidence")
        if not 0.0 <= confidence <= 1.0:
            raise ProposalParseError("confidence must be in [0, 1]")
        if not isinstance(self.game_state, str) or self.game_state not in _GAME_STATES:
            raise ProposalParseError("game_state is not a recognized HCR screen")
        if self.distance_m is not None:
            if _finite_number(self.distance_m, "distance_m") < 0.0:
                raise ProposalParseError("distance_m must be nonnegative or null")

    @property
    def is_executable(self) -> bool:
        """Whether this frame was classified as gameplay, not a freshness check."""

        return self.game_state == "gameplay"

    def executable_action(self) -> tuple[str, int]:
        """Return a pedal command only for gameplay; never perform device I/O."""

        if not self.is_executable:
            raise ProposalParseError(f"cannot drive from a {self.game_state} frame")
        return self.action, self.duration_ms

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> HCRDriveProposal:
        if not isinstance(value, dict) or set(value) != _FIELDS:
            raise ProposalParseError("HCR proposal must contain exactly the five schema fields")
        return cls(**value)


def _final_assistant_message(event: object) -> dict[str, Any] | None:
    """Accept completed assistant events, never arbitrary nested prompt text."""

    if not isinstance(event, dict):
        return None
    message = None
    if event.get("type") == "message_end":
        message = event.get("message")
    elif event.get("type") == "agent_end":
        messages = event.get("messages")
        if isinstance(messages, list):
            message = next(
                (item for item in reversed(messages)
                 if isinstance(item, dict) and item.get("role") == "assistant"),
                None,
            )
    if isinstance(message, dict) and message.get("role") == "assistant":
        return message
    return None


class PiParsewaveHCRClient:
    """Ask the local credential-owning Pi installation for one HCR proposal."""

    def __init__(
        self,
        model: str = "parsewave/gpt-6-astra",
        *,
        timeout_seconds: float = 90.0,
        pi_binary: str = "pi",
    ) -> None:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive and finite")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.pi_binary = pi_binary

    def propose(self, image_path: str | Path) -> HCRDriveProposal:
        image_path = Path(image_path).expanduser().resolve()
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        command = [
            self.pi_binary,
            "--no-session",
            "--no-tools",
            "--no-mcp",
            "--no-skills",
            "--no-prompt-templates",
            "--no-context-files",
            "--model", self.model,
            "--mode", "json",
            "-p", f"@{image_path}", HCR_PROMPT,
        ]
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"pi exited with {completed.returncode}: {completed.stderr.strip()}")
        return HCRDriveProposal.from_dict(self._parse_output(completed.stdout))

    @staticmethod
    def _parse_output(stdout: str) -> dict[str, Any]:
        message = None
        for line in stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            candidate = _final_assistant_message(event)
            if candidate is not None:
                message = candidate
        if message is None:
            raise ProposalParseError("no completed assistant response found in pi output")
        if message.get("stopReason") not in (None, "stop"):
            raise ProposalParseError("final assistant response did not complete normally")
        content = message.get("content")
        if not isinstance(content, list) or any(
            isinstance(block, dict) and block.get("type") == "toolCall" for block in content
        ):
            raise ProposalParseError("final assistant response has invalid content")
        text = "".join(
            block["text"] for block in content
            if isinstance(block, dict) and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ProposalParseError("final assistant response is not one JSON object") from exc
        if not isinstance(payload, dict):
            raise ProposalParseError("final assistant response must be a JSON object")
        return payload
