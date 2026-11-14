"""JSONL trajectory storage for Astra proposals and environment outcomes."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator


@dataclass
class ShotRecord:
    episode_id: str
    level_id: str
    step: int
    astra_proposal: dict[str, Any]
    action: dict[str, Any]
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)
    before_frame: str | None = None
    after_frame: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TrajectoryStore:
    """Append-only JSONL store so every shot can be replayed or audited."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: ShotRecord) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")

    def read(self) -> Iterator[dict[str, Any]]:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
