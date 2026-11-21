from pathlib import Path
import subprocess

import pytest

from dawn_rl.menu_controls import BoundDeviceMenus


class Transport:
    def __init__(self):
        self.calls = []

    def read_latest(self, timeout):
        self.calls.append(("read_latest", timeout))
        return "frame"

    def apply(self, action, **kwargs):
        self.calls.append(("apply", action, kwargs))
        return {"accepted": True}

    def release(self):
        self.calls.append(("release",))

    def stats(self):
        self.calls.append(("stats",))
        return {"frames": 3}

    def diagnostics(self):
        self.calls.append(("diagnostics",))
        return {"failure_code": "frame_stream_failed"}

    def close(self):
        self.calls.append(("close",))


@pytest.fixture
def executable(tmp_path):
    path = tmp_path / "bound command; literal"
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(0o700)
    return path


def test_stream_and_held_actions_are_forwarded_without_cli(executable, monkeypatch):
    transport = Transport()
    menus = BoundDeviceMenus(transport, executable)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("fast path started a CLI"))
    assert menus.read_latest(.05) == "frame"
    assert menus.apply(1, expires_at=100.1, source_sequence_id=7) == {"accepted": True}
    assert menus.stats() == {"frames": 3}
    assert menus.diagnostics() == {"failure_code": "frame_stream_failed"}
    menus.release()
    menus.close()
    assert transport.calls == [
        ("read_latest", .05), ("apply", 1, {"expires_at": 100.1, "source_sequence_id": 7}),
        ("stats",), ("diagnostics",), ("release",), ("close",),
    ]


def test_menu_tap_releases_then_uses_exact_bound_argv(executable, monkeypatch):
    transport = Transport()
    menus = BoundDeviceMenus(transport, executable, timeout_seconds=3)

    def run(argv, **kwargs):
        assert transport.calls == [("release",)]
        assert argv == [str(executable), "click", "12", "34"]
        assert kwargs == {"shell": False, "check": False, "capture_output": True,
                          "text": True, "timeout": 3.0}
        return subprocess.CompletedProcess(argv, 0, stdout="Clicked\n", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    assert menus.tap(12, 34) is None


@pytest.mark.parametrize("coordinates", [(True, 0), (0, False), (-1, 2), (1.0, 2), (1, "2")])
def test_invalid_coordinates_never_release_or_execute(executable, monkeypatch, coordinates):
    transport = Transport()
    menus = BoundDeviceMenus(transport, executable)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("invalid coordinates executed"))
    with pytest.raises(ValueError, match="coordinates"):
        menus.tap(*coordinates)
    assert not transport.calls


@pytest.mark.parametrize("failure", ["nonzero", "timeout", "spawn", "json", "multiline_json", "stderr_json"])
def test_menu_failures_abort_without_leaking_command_output(executable, monkeypatch, failure):
    transport = Transport()
    menus = BoundDeviceMenus(transport, executable)

    def run(argv, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(argv, 10, output="private-session-detail")
        if failure == "spawn":
            raise OSError("private-session-detail")
        envelope = '{"isError":true,"message":"private-session-detail"}'
        stdout = "private-session-detail" if failure == "nonzero" else envelope
        if failure == "multiline_json":
            stdout = "Diagnostic prefix\n" + envelope + "\n"
        return subprocess.CompletedProcess(argv, 2 if failure == "nonzero" else 0,
                                           stdout="" if failure == "stderr_json" else stdout,
                                           stderr=envelope if failure == "stderr_json" else "")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError) as caught:
        menus.tap(12, 34)
    assert "private-session-detail" not in str(caught.value)
    assert transport.calls == [("release",)]


def test_failed_release_prevents_menu_input(executable, monkeypatch):
    transport = Transport()
    menus = BoundDeviceMenus(transport, executable)
    monkeypatch.setattr(transport, "release", lambda: (_ for _ in ()).throw(RuntimeError("release failed")))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("tap before release confirmation"))
    with pytest.raises(RuntimeError, match="release failed"):
        menus.tap(12, 34)


@pytest.mark.parametrize("timeout", [0, -1, True, float("inf"), float("nan"), "1"])
def test_invalid_timeouts_rejected(executable, timeout):
    with pytest.raises(ValueError, match="timeout"):
        BoundDeviceMenus(Transport(), executable, timeout_seconds=timeout)


def test_command_requires_explicit_absolute_executable(tmp_path, executable):
    for path in [Path("agent-device"), tmp_path / "missing", tmp_path]:
        with pytest.raises(ValueError, match="absolute executable"):
            BoundDeviceMenus(Transport(), path)
    executable.chmod(0o600)
    with pytest.raises(ValueError, match="absolute executable"):
        BoundDeviceMenus(Transport(), executable)
