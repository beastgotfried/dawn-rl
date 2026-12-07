"""Live 3-pathway confidence HUD overlay client for Android (TCP 127.0.0.1:18555)."""
from __future__ import annotations

import socket
from typing import Sequence

from .env import ACTION_NAMES


def compute_pathway_confidences(
    action_probs: Sequence[float],
    current_lane: int,
) -> tuple[float, float, float]:
    """Map 5-action probabilities [NOOP, LEFT, RIGHT, JUMP, ROLL] + current lane (0/1/2)
    into exact normalized 3-pathway decision confidences (P_left, P_center, P_right).
    """
    if len(action_probs) < 5:
        raise ValueError("action_probs must have at least 5 elements")
    p_noop = max(0.0, float(action_probs[0]))
    p_left = max(0.0, float(action_probs[1]))
    p_right = max(0.0, float(action_probs[2]))
    p_jump = max(0.0, float(action_probs[3]))
    p_roll = max(0.0, float(action_probs[4]))
    stay = p_noop + p_jump + p_roll

    lane = max(0, min(2, int(current_lane)))
    if lane == 0:
        pl, pc, pr = stay + p_left, p_right, 0.0
    elif lane == 1:
        pl, pc, pr = p_left, stay, p_right
    else:
        pl, pc, pr = 0.0, p_left, stay + p_right

    total = pl + pc + pr
    if total <= 1e-8:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    return (pl / total, pc / total, pr / total)


class SubwayOverlayClient:
    """Non-blocking TCP client pushing 20 Hz 3-pathway confidence updates to com.dawnrl.overlay."""

    def __init__(self, host: str = "127.0.0.1", port: int = 18555, *, enabled: bool = True) -> None:
        self.host = host
        self.port = int(port)
        self.enabled = bool(enabled)
        self._sock: socket.socket | None = None

    def _ensure_connected(self) -> bool:
        if not self.enabled:
            return False
        if self._sock is not None:
            return True
        try:
            s = socket.create_connection((self.host, self.port), timeout=0.2)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.setblocking(False)
            self._sock = s
            return True
        except OSError:
            return False

    def publish(
        self,
        *,
        action_probs: Sequence[float],
        current_lane: int,
        chosen_action: int,
        value_estimate: float,
        tag: str = "DAWN-RL",
    ) -> bool:
        if not self._ensure_connected():
            return False
        p_l, p_c, p_r = compute_pathway_confidences(action_probs, current_lane)
        p_jump = float(action_probs[3])
        p_roll = float(action_probs[4])
        act_name = ACTION_NAMES.get(int(chosen_action), str(chosen_action))
        line = (
            f"{p_l:.4f},{p_c:.4f},{p_r:.4f},{p_jump:.4f},{p_roll:.4f},"
            f"{float(value_estimate):.3f},{int(current_lane)},{act_name},{tag}\n"
        ).encode("ascii", errors="ignore")
        assert self._sock is not None
        try:
            self._sock.sendall(line)
            return True
        except OSError:
            self.close()
            return False

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
