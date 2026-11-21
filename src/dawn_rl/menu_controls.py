"""Bound device commands for lifecycle menus only.

Continuous frames and held driving controls remain on the wrapped native
transport. The executable is explicitly supplied by the owning session; this
adapter never discovers device commands, credentials, or endpoints.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess


class BoundDeviceMenus:
    """Delegate only menu taps to an explicit, device-bound executable."""

    def __init__(self, transport, command: str | Path, *, timeout_seconds: float = 10.0):
        path = Path(command)
        if not path.is_absolute() or not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError("menu command must be an existing absolute executable path")
        if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float))
                or not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
            raise ValueError("menu timeout must be finite and positive")
        self.transport, self.command = transport, str(path)
        self.timeout_seconds = float(timeout_seconds)

    def read_latest(self, timeout_seconds):
        return self.transport.read_latest(timeout_seconds)

    def apply(self, action, *, expires_at, source_sequence_id):
        return self.transport.apply(action, expires_at=expires_at, source_sequence_id=source_sequence_id)

    def release(self):
        return self.transport.release()

    def stats(self):
        return self.transport.stats()

    def diagnostics(self):
        return self.transport.diagnostics()

    def close(self):
        return self.transport.close()

    def tap(self, x: int, y: int):
        if any(type(value) is not int or value < 0 for value in (x, y)):
            raise ValueError("menu coordinates must be nonnegative integers")
        self.transport.release()
        try:
            result = subprocess.run(
                [self.command, "click", str(x), str(y)],
                shell=False, check=False, capture_output=True, text=True,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("bound device menu tap timed out") from None
        except OSError:
            raise RuntimeError("bound device menu command could not be started") from None
        if result.returncode != 0:
            # Command output may contain session details. Keep it out of run
            # logs; the owning interface can provide its own diagnostics.
            raise RuntimeError(f"bound device menu command failed with exit code {result.returncode}")
        if _reports_error(result.stdout) or _reports_error(result.stderr):
            raise RuntimeError("bound device menu command reported an error")


def _reports_error(output: str) -> bool:
    """Recognize whole-output or line-delimited JSON error envelopes."""
    candidates = [output.strip(), *output.splitlines()]
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(payload, dict) and payload.get("isError") is True:
            return True
    return False


__all__ = ["BoundDeviceMenus"]
