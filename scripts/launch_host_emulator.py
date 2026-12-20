#!/usr/bin/env python3
"""Launch the hcr1 emulator with Apple Silicon host GPU rendering at 60 Hz.

Device auto-boot can pass ``-gpu auto``, which selects software rendering
(lavapipe) at ~49-52 Hz and violates the 54-66 Hz native capture guard. This
script starts the AVD explicitly with ``-gpu host -feature -Vulkan,-GuestAngle``
and waits until the gRPC token and Android boot are ready.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

EMULATOR_BIN = Path("/opt/homebrew/share/android-commandlinetools/emulator/emulator")
DISCOVERY_DIRS = (
    Path.home() / "Library/Caches/TemporaryItems/avd/running",
    Path.home() / ".android/avd/running",
)


def _find_grpc_info(console_port: int) -> dict | None:
    for directory in DISCOVERY_DIRS:
        if not directory.is_dir():
            continue
        for ini in sorted(directory.glob("pid_*.ini"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                pid = int(ini.stem.split("_")[1])
                os.kill(pid, 0)
            except (ValueError, OSError):
                continue
            values = {}
            for line in ini.read_text().splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    values[k.strip()] = v.strip()
            if values.get("port.serial") == str(console_port) and values.get("grpc.port"):
                return {"pid": pid, "ini": str(ini), "grpc_port": int(values["grpc.port"]),
                        "grpc_token": values.get("grpc.token", ""), "avd": values.get("avd.name", "")}
    return None


def set_landscape(avd: str, port: int) -> None:
    """Set physical orientation on the selected emulator, not Android's app rotation."""
    def console(*args):
        try:
            reply = subprocess.run(['adb', '-s', f'emulator-{port}', 'emu', *args],
                                   capture_output=True, text=True, timeout=5, check=True)
        except (OSError, subprocess.SubprocessError):
            raise RuntimeError('landscape console command failed') from None
        lines = reply.stdout.strip().splitlines()
        if not lines or lines[-1] != 'OK':
            raise RuntimeError('landscape console command not acknowledged')
        return lines[:-1]

    if console('avd', 'name') != [avd]:
        raise RuntimeError('landscape device identity mismatch')
    gravity = (9.77631, 0, 0.812349)
    console('sensor', 'set', 'acceleration', ':'.join(map(str, gravity)))
    lines = console('sensor', 'get', 'acceleration')
    try:
        measured = tuple(map(float, lines[0].split('=', 1)[1].split(':')))
    except (ValueError, IndexError):
        raise RuntimeError('landscape sensor readback unavailable') from None
    if (len(measured) != 3 or not lines[0].startswith('acceleration =')
            or not all(math.isclose(a, b, abs_tol=.01) for a, b in zip(measured, gravity))):
        raise RuntimeError('landscape sensor readback mismatch')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--avd", default="hcr1")
    parser.add_argument("--port", type=int, default=5554)
    parser.add_argument("--grpc-port", type=int, default=8554)
    parser.add_argument("--auth-out", type=Path, required=True)
    parser.add_argument("--log-out", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument('--landscape', action='store_true',
                        help='set and verify the landscape sensor orientation after boot')
    args = parser.parse_args(argv)

    if not EMULATOR_BIN.is_file():
        raise SystemExit(f"emulator binary not found: {EMULATOR_BIN}")
    existing = _find_grpc_info(args.port)
    if existing is not None:
        raise SystemExit(f"emulator already running on port {args.port} (pid {existing['pid']}); stop it first")

    args.log_out.parent.mkdir(parents=True, exist_ok=True)
    args.auth_out.parent.mkdir(parents=True, exist_ok=True)
    argv_cmd = [
        str(EMULATOR_BIN), "-avd", args.avd,
        "-port", str(args.port),
        "-grpc", str(args.grpc_port),
        "-grpc-use-token",
        "-gpu", "host",
        "-feature", "-Vulkan,-GuestAngle",
        "-no-snapshot-load",
        "-no-audio",
        "-no-window",
        "-no-metrics",
        "-no-boot-anim",
    ]
    with args.log_out.open("wb") as log_handle:
        proc = subprocess.Popen(argv_cmd, stdout=log_handle, stderr=subprocess.STDOUT, start_new_session=True)

    deadline = time.monotonic() + args.timeout
    grpc_info = None
    booted = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"emulator exited early with code {proc.returncode}; check {args.log_out}")
        candidate = _find_grpc_info(args.port)
        if candidate and candidate["grpc_token"] and candidate["grpc_port"] == args.grpc_port:
            grpc_info = candidate
            try:
                check = subprocess.run(
                    ["adb", "-s", f"emulator-{args.port}", "shell", "getprop", "sys.boot_completed"],
                    capture_output=True, text=True, timeout=5,
                )
            except subprocess.TimeoutExpired:
                check = None
            if check is not None and check.returncode == 0 and check.stdout.strip() == "1":
                booted = True
                break
        time.sleep(1.0)

    if not booted or not grpc_info:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        raise SystemExit(f"emulator did not finish booting within {args.timeout}s")

    fd = os.open(args.auth_out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(f"Bearer {grpc_info['grpc_token']}\n")
    if args.landscape:
        try:
            set_landscape(args.avd, args.port)
        except RuntimeError as error:
            raise SystemExit(f'{error}; emulator {proc.pid} is running, verify orientation before use') from None
    print(json.dumps({
        "pid": proc.pid,
        "avd": args.avd,
        "serial": f"emulator-{args.port}",
        "grpc_port": grpc_info["grpc_port"],
        "auth_file": str(args.auth_out),
        "booted": True,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
