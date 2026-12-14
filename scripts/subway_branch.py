"""Run one bounded Android snapshot trial. Use only a disposable dawn_branch lab.

Run as python -m scripts.subway_branch. See docs/subway-branch.md for prerequisites.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

import cv2
import numpy as np

from dawn_rl.subway.config import SubwayEnvConfig, SubwayTransportConfig
from dawn_rl.subway.stream import SubwayStreamClient
from dawn_rl.subway.vision import SubwayScreenDetector, SubwayScreenState
from scripts.launch_host_emulator import EMULATOR_BIN, _find_grpc_info

AVD = "dawn_branch"
SERIAL = "emulator-5562"
SWIPES = {
    "left": (860, 960, 420, 960), "right": (420, 960, 860, 960),
    "jump": (540, 1250, 540, 650), "roll": (540, 640, 540, 1400),
}


@dataclass(frozen=True)
class Gate:
    image: np.ndarray
    start: float
    stop: float
    tolerance: float
    action: str


@dataclass(frozen=True)
class Plan:
    snapshot: str
    gates: tuple[Gate, ...]


def _road(rgb: np.ndarray) -> np.ndarray:
    if rgb.shape != (960, 540, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected a 540 x 960 RGB image")
    return cv2.resize(rgb[180:630, 50:490], (110, 112), interpolation=cv2.INTER_AREA)


def load_plan(path: Path) -> Plan:
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or set(raw) != {"snapshot", "gates"}:
        raise ValueError("Expected snapshot and gates")
    key, rows = raw["snapshot"], raw["gates"]
    if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", key):
        raise ValueError("Invalid snapshot name")
    if not isinstance(rows, list) or not 3 <= len(rows) <= 4:
        raise ValueError("Expected two observations and one or two decisions")
    gates: list[Gate] = []
    for i, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != 5:
            raise ValueError("Expected [image, start, stop, tolerance, action]")
        name, start, stop, tolerance, action = row
        if not isinstance(name, str) or not (path.parent / name).resolve().is_relative_to(path.parent.resolve()):
            raise ValueError("Image must be inside the case directory")
        if not all(type(v) in (float, int) and math.isfinite(v) for v in (start, stop, tolerance)):
            raise ValueError("Expected finite numbers")
        if not (-0.05 <= start < stop <= 12 and 0 < tolerance <= 12):
            raise ValueError("Invalid window or tolerance")
        if gates and start <= gates[-1].stop:
            raise ValueError("Overlapping or reversed windows")
        if action not in (("observe",) if i < 2 else (*SWIPES, "noop")):
            raise ValueError("Invalid action")
        bgr = cv2.imread(str(path.parent / name))
        if bgr is None:
            raise ValueError(f"Unreadable reference: {name}")
        image = _road(bgr[:, :, ::-1])
        if gates and cv2.absdiff(image, gates[-1].image).mean() <= tolerance + gates[-1].tolerance:
            raise ValueError("Choose visually distinct checkpoints")
        gates.append(Gate(image, start, stop, tolerance, action))
    return Plan(key, tuple(gates))


class Branch:
    """Consume ordered visual checkpoints. Elapsed time can veto but never trigger a move."""

    def __init__(self, plan: Plan):
        self.gates = plan.gates
        self.index = 0
        self.error: float | None = None

    @property
    def complete(self) -> bool:
        return self.index == len(self.gates)

    def observe(self, rgb: np.ndarray, elapsed: float, *, age: float, gameplay: bool) -> str | None:
        if self.complete:
            return None
        gate = self.gates[self.index]
        if not math.isfinite(elapsed) or elapsed > gate.stop:
            raise RuntimeError(f"missed scene checkpoint {self.index}")
        if not gameplay or elapsed < gate.start or not 0 <= age < 0.055:
            return None
        self.error = float(cv2.absdiff(_road(rgb), gate.image).mean())
        if self.error > gate.tolerance:
            return None
        self.index += 1
        return gate.action


def check_lab(lab: Path, snapshot: str) -> Path:
    home = lab.resolve() / "avd"
    device = home / f"{AVD}.avd"
    ini = home / f"{AVD}.ini"
    paths = [line.strip() for line in ini.read_text().splitlines() if line.strip().lower().startswith("path")]
    if (home.is_relative_to(Path.home() / ".android") or home.is_symlink() or ini.is_symlink()
            or len(paths) != 1 or not paths[0].startswith("path=") or Path(paths[0][5:]).resolve() != device):
        raise ValueError("Expected the private dawn_branch AVD only")
    if device.is_symlink() or any(
        p.is_symlink() or (p.is_file() and p.stat().st_nlink != 1) for p in device.rglob("*")
    ):
        raise ValueError("The disposable AVD must not contain links")
    config = (device / "config.ini").read_text().splitlines()
    for line in config:
        _, _, value = line.partition("=")
        if value.strip().startswith(("/", "~")) or ".." in Path(value.strip()).parts:
            raise ValueError("External paths are not permitted in the private AVD configuration")
    if "fastboot.forceColdBoot=no" not in config:
        raise ValueError("Create a new snapshot without forced cold boot")
    if not (device / "snapshots" / snapshot / "snapshot.pb").is_file():
        raise ValueError("Missing snapshot")
    return home


def verify_restore(log: str, snapshot: str) -> None:
    if f"Successfully loaded snapshot '{snapshot}'" not in log:
        raise RuntimeError("No confirmation of the requested snapshot restore")


def _adb(*args: str) -> str:
    return subprocess.check_output(["adb", "-s", SERIAL, *args], text=True, timeout=4).strip()


def _verify_device() -> None:
    _adb("wait-for-device")
    if (_adb("emu", "avd", "name").splitlines() != [AVD, "OK"]
            or _adb("shell", "settings", "get", "global", "airplane_mode_on") != "1"
            or _adb("shell", "ip", "route")
            or "com.kiloo.subwaysurf/" not in _adb("shell", "dumpsys window | grep mCurrentFocus")):
        raise RuntimeError("Expected the offline Subway lab")


def _record(
    client: SubwayStreamClient, proc: subprocess.Popen, plan: Plan, config: SubwayEnvConfig,
    output: Path, log: Path, execute: bool,
) -> dict:
    detector = SubwayScreenDetector(config.detection, ref_width=540, ref_height=960)
    branch = Branch(plan if execute else Plan(plan.snapshot, plan.gates[:3]))
    client.start()
    start = time.monotonic()
    previous = -1
    frames = []
    with (output / "frames.jsonl").open("x") as trace:
        # A second collision can precede the revive screen by more than a second.
        for tick in range(math.ceil((plan.gates[-1].stop + 5) * 30)):
            due = start + tick / 30
            if time.monotonic() - due > 1 / 30:
                continue
            time.sleep(max(0, due - time.monotonic()))
            if proc.poll() is not None:
                raise RuntimeError("Lab exited during replay")
            frame = client.latest()[0]
            age = time.monotonic() - frame.captured_at
            if age > 0.75:
                raise RuntimeError("Frame stream stopped")
            if frame.sequence_id == previous:
                continue
            previous = frame.sequence_id
            elapsed = frame.captured_at - start
            state = detector.classify(frame.rgb).state
            action = branch.observe(frame.rgb, elapsed, age=age, gameplay=state == SubwayScreenState.GAMEPLAY)
            row = {"index": len(frames), "elapsed": elapsed, "state": state.value}
            if action is not None:
                if branch.index == 1:
                    verify_restore(log.read_text(errors="replace"), plan.snapshot)
                    _verify_device()
                row.update(checkpoint=branch.index, mae=branch.error)
                if action != "observe":
                    move = action if execute else "noop"
                    row.update(request=move, sent=time.monotonic() - start)
                    if row["sent"] - elapsed >= 0.055 or proc.poll() is not None:
                        raise RuntimeError("Stale decision")
                    if move != "noop":
                        client._send_swipe_blocking(*SWIPES[move])
                    row["ack"] = time.monotonic() - start
            if not cv2.imwrite(str(output / f"{len(frames):03}.jpg"), frame.rgb[:, :, ::-1]):
                raise OSError("Could not save frame")
            trace.write(json.dumps(row, allow_nan=False) + "\n")
            frames.append(row)
    if not branch.complete or not frames or frames[-1]["elapsed"] < plan.gates[-1].stop + 2.5:
        raise RuntimeError("Incomplete replay")
    return {"snapshot": plan.snapshot, "mode": "execute" if execute else "control",
            "frames": len(frames), "matches": [f for f in frames if "checkpoint" in f]}


def run(lab: Path, plan: Plan, config: SubwayEnvConfig, output: Path, execute: bool) -> dict:
    home = check_lab(lab, plan.snapshot)
    if output.resolve().is_relative_to(home):
        raise ValueError("Keep trial output outside the disposable AVD")
    devices = subprocess.check_output(["adb", "devices"], text=True, timeout=5)
    if SERIAL in devices or _find_grpc_info(5562):
        raise RuntimeError("Lab port already in use")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    log = output / "emulator.log"
    args = [str(EMULATOR_BIN), "-avd", AVD, "-skin", "1080x1920", "-gpu", "host", "-no-audio",
            "-no-window", "-no-metrics", "-no-boot-anim", "-snapshot", plan.snapshot,
            "-force-snapshot-load", "-no-snapshot-save", "-port", "5562", "-grpc", "8562",
            "-grpc-use-token", "-no-sim", "-wifi-user-mode-options", "restrict=on",
            "-network-user-mode-options", "restrict=on"]
    with log.open("x") as stream, tempfile.TemporaryDirectory() as work:
        proc = subprocess.Popen(args, env=dict(os.environ, ANDROID_AVD_HOME=str(home)), stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and proc.poll() is None:
                info = _find_grpc_info(5562)
                if info and info["pid"] == proc.pid and info["grpc_port"] == 8562 and info["grpc_token"]:
                    break
                time.sleep(0.015)
            else:
                raise RuntimeError("No matching lab process. Inspect the private emulator log.")
            auth = Path(work) / "lab.auth"
            auth.write_text(info["grpc_token"])
            transport = SubwayTransportConfig(endpoint="127.0.0.1:8562", authorization_file=str(auth),
                                               auto_discover_token=False, capture_height=960, display_height=1920)
            client = SubwayStreamClient(transport, config.observation, config.ui)
            try:
                result = _record(client, proc, plan, config, output, log, execute)
            finally:
                client.close()
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=20)
    pending = output / "result.tmp"
    pending.write_text(json.dumps(result, indent=2, allow_nan=False))
    pending.rename(output / "result.json")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lab", "plan", "config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="Send the planned swipes instead of a no-input control")
    args = parser.parse_args()
    try:
        result = run(args.lab, load_plan(args.plan), SubwayEnvConfig.from_file(args.config), args.output, args.execute)
    except Exception as exc:
        # gRPC exceptions can include authorization headers.
        message = str(exc) if type(exc) in (ValueError, RuntimeError) else type(exc).__name__
        parser.exit(1, f"Stopped: {message}\n")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
