"""Parsewave/Astra integration seam.

The CLI client intentionally delegates credential handling to the configured
``pi`` installation. It is suitable for the first proof of concept; a
persistent HTTP/RPC worker can replace it later without changing the adapter
interface.
"""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class AstraShotProposal:
    target_id: str | None
    angle_degrees: float
    power: float
    ability_time_seconds: float | None = None
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "AstraShotProposal":
        try:
            angle = float(value["angle_degrees"])
            power = float(value["power"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ProposalParseError("proposal requires numeric angle_degrees and power") from exc
        if not math.isfinite(angle) or not 0.0 <= angle <= 90.0:
            raise ProposalParseError("angle_degrees must be between 0 and 90")
        if not math.isfinite(power) or not 0.0 <= power <= 1.0:
            raise ProposalParseError("power must be between 0 and 1")
        try:
            confidence = float(value.get("confidence", 0.0))
            ability = value.get("ability_time_seconds")
            ability_time = None if ability is None else float(ability)
        except (TypeError, ValueError) as exc:
            raise ProposalParseError("confidence and ability time must be numeric") from exc
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ProposalParseError("confidence must be between 0 and 1")
        if ability_time is not None and (not math.isfinite(ability_time) or ability_time < 0):
            raise ProposalParseError("ability_time_seconds must be finite and nonnegative")
        return cls(
            target_id=value.get("target_id") or value.get("target"),
            angle_degrees=angle,
            power=power,
            ability_time_seconds=ability_time,
            confidence=confidence,
        )


class ProposalParseError(ValueError):
    """Raised when a model response cannot be used as a safe action."""


class AstraClient(Protocol):
    def propose(self, image_path: str | Path, prompt: str | None = None) -> AstraShotProposal:
        ...


class StaticAstraClient:
    """Deterministic client used by tests and offline environment runs."""

    def __init__(self, proposal: AstraShotProposal) -> None:
        self.proposal = proposal
        self.calls: list[tuple[str, str | None]] = []

    def propose(self, image_path: str | Path, prompt: str | None = None) -> AstraShotProposal:
        self.calls.append((str(image_path), prompt))
        return self.proposal


def _find_proposal(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        if "angle_degrees" in value and "power" in value:
            return value
        for child in value.values():
            found = _find_proposal(child)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_proposal(child)
            if found is not None:
                return found
    elif isinstance(value, str):
        # Pi JSONL events contain the model response in text content blocks.
        # Decode the string itself rather than accepting arbitrary prose.
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return None
        if not isinstance(decoded, str):
            return _find_proposal(decoded)
    return None


class PiParsewaveClient:
    """Call a configured Parsewave model through the local ``pi`` CLI.

    ``pi`` owns authentication, so no API key is stored in this repository.
    This process-per-call implementation is deliberately simple and explicit;
    a persistent worker should replace it once latency is measured.
    """

    def __init__(
        self,
        model: str = "parsewave/gpt-6-astra",
        *,
        timeout_seconds: float = 90.0,
        pi_binary: str = "pi",
    ) -> None:
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.pi_binary = pi_binary

    def propose(self, image_path: str | Path, prompt: str | None = None) -> AstraShotProposal:
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        prompt = prompt or (
            "Analyze this Angry Birds screenshot. Return JSON only with keys "
            "target_id, angle_degrees, power, ability_time_seconds, confidence. "
            "angle_degrees must be 0..90 and power must be 0..1."
        )
        command = [
            self.pi_binary,
            "--no-session",
            "--no-tools",
            "--no-mcp",
            "--no-skills",
            "--no-prompt-templates",
            "--no-context-files",
            "--model",
            self.model,
            "--mode",
            "json",
            "-p",
            f"@{image_path}",
            prompt,
        ]
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"pi exited with {completed.returncode}: {completed.stderr.strip()}"
            )
        payload = self._parse_output(completed.stdout)
        return AstraShotProposal.from_dict(payload)

    @staticmethod
    def _parse_output(stdout: str) -> dict[str, Any]:
        # --mode json may emit JSONL events. Search from the end so the final
        # assistant response wins over metadata events.
        for line in reversed([line.strip() for line in stdout.splitlines() if line.strip()]):
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            found = _find_proposal(value)
            if found is not None:
                return found
        raise ProposalParseError("no shot proposal found in pi output")
