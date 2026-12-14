"""Live decision HUD client for the Android overlay app (TCP 127.0.0.1:18555).

The HUD shows the policy's own five action probabilities, the chosen action, the
blocked actions, the tracked lane, the value estimate and the source of the decision.
"""
from __future__ import annotations

import math
import socket
import time
from typing import Sequence

NUM_ACTIONS = 5
PROTOCOL_VERSION = "v2"


def format_overlay_line(
    *,
    action_probs: Sequence[float],
    current_lane: int,
    chosen_action: int,
    value_estimate: float | None,
    tag: str,
    action_mask: Sequence[bool] | None = None,
) -> str:
    """Return one protocol line: v2,pNoop,pLeft,pRight,pJump,pRoll,value,lane,chosen,mask,tag."""
    if len(action_probs) != NUM_ACTIONS:
        raise ValueError(f"action_probs must have {NUM_ACTIONS} elements")
    if action_mask is not None and len(action_mask) != NUM_ACTIONS:
        raise ValueError(f"action_mask must have {NUM_ACTIONS} elements")
    if not 0 <= int(chosen_action) < NUM_ACTIONS:
        raise ValueError(f"chosen_action out of range: {chosen_action}")
    probs = ",".join(f"{min(1.0, max(0.0, float(p))):.4f}" for p in action_probs)
    # Android parses this field with Float.parseFloat, which rejects lowercase "nan".
    value = "NaN" if value_estimate is None or not math.isfinite(value_estimate) else f"{float(value_estimate):.3f}"
    mask = "".join("1" if allowed else "0" for allowed in (action_mask or [True] * NUM_ACTIONS))
    safe_tag = "".join(ch for ch in str(tag) if ch.isascii() and ch.isprintable() and ch != ",")[:24]
    lane = max(0, min(2, int(current_lane)))
    return f"{PROTOCOL_VERSION},{probs},{value},{lane},{int(chosen_action)},{mask},{safe_tag}\n"


class SubwayOverlayClient:
    """Synchronous TCP client that pushes one decision line per call."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 18555,
        *,
        enabled: bool = True,
        retry_delay_seconds: float = 1.0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.enabled = bool(enabled)
        self.retry_delay_seconds = float(retry_delay_seconds)
        if not math.isfinite(self.retry_delay_seconds) or self.retry_delay_seconds < 0.0:
            raise ValueError("retry_delay_seconds must be finite and non-negative")
        self._sock: socket.socket | None = None
        self._next_connect_at = 0.0

    def _ensure_connected(self) -> bool:
        if not self.enabled:
            return False
        if self._sock is not None:
            return True
        now = time.monotonic()
        if now < self._next_connect_at:
            return False
        try:
            s = socket.create_connection((self.host, self.port), timeout=0.2)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.setblocking(False)
            self._sock = s
            self._next_connect_at = 0.0
            return True
        except OSError:
            self._next_connect_at = now + self.retry_delay_seconds
            return False

    def publish(
        self,
        *,
        action_probs: Sequence[float],
        current_lane: int,
        chosen_action: int,
        value_estimate: float | None,
        tag: str = "DAWN-RL",
        action_mask: Sequence[bool] | None = None,
    ) -> bool:
        if not self._ensure_connected():
            return False
        line = format_overlay_line(
            action_probs=action_probs,
            current_lane=current_lane,
            chosen_action=chosen_action,
            value_estimate=value_estimate,
            tag=tag,
            action_mask=action_mask,
        ).encode("ascii")
        assert self._sock is not None
        try:
            self._sock.sendall(line)
            return True
        except OSError:
            self.close()
            self._next_connect_at = time.monotonic() + self.retry_delay_seconds
            return False

    def publish_scripted(self, *, chosen_action: int, current_lane: int, tag: str, action_mask: Sequence[bool] | None = None) -> bool:
        """Show a rule-based decision: it has no probabilities, so only the choice is marked."""
        one_hot = [1.0 if index == int(chosen_action) else 0.0 for index in range(NUM_ACTIONS)]
        return self.publish(
            action_probs=one_hot,
            current_lane=current_lane,
            chosen_action=chosen_action,
            value_estimate=None,
            tag=tag,
            action_mask=action_mask,
        )

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self._next_connect_at = 0.0
