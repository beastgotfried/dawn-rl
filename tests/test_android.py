from pathlib import Path
import subprocess

import pytest

from dawn_rl.android import (
    AgentDeviceTransport,
    DryRunTransport,
    FrameDifferenceDetector,
    DriveButtonCalibration,
    SlingCalibration,
    execute_drive_action,
    execute_shot,
)
from dawn_rl.hcr import HCRAction


def test_agent_device_transport_builds_safe_commands(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def fake_runner(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if command[1] == "screenshot":
            Path(command[2]).write_bytes(b"png")
        return subprocess.CompletedProcess(command, 0, "", "")

    transport = AgentDeviceTransport(binary="agent-device", runner=fake_runner)
    screenshot = transport.capture_screenshot(tmp_path / "frame.png")
    transport.drag((500, 1000), (430, 1070), 250)
    transport.tap((800, 600))

    assert screenshot.read_bytes() == b"png"
    assert calls == [
        ["agent-device", "screenshot", str(screenshot)],
        ["agent-device", "gesture", "pan", "500", "1000", "-70", "70", "250"],
        ["agent-device", "press", "800", "600"],
    ]


def test_agent_device_transport_builds_hold_command() -> None:
    calls: list[list[str]] = []

    def fake_runner(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    transport = AgentDeviceTransport(binary="agent-device", runner=fake_runner)
    transport.hold((2100, 900), 160)

    assert calls == [
        ["agent-device", "gesture", "tap", "2100", "900", "--hold-ms", "160"]
    ]


def test_calibration_maps_upward_launch_to_left_down_pullback() -> None:
    calibration = SlingCalibration(500, 1000, 200, 1080, 2400)
    endpoint = calibration.pullback_for_shot(45, 0.5)
    assert endpoint == (429, 1071)


def test_execute_shot_records_a_dry_run_drag(tmp_path: Path) -> None:
    transport = DryRunTransport()
    calibration = SlingCalibration(500, 1000, 200, 1080, 2400)
    endpoint = execute_shot(transport, calibration, angle_degrees=0, power=1.0)
    assert endpoint == (300, 1000)
    assert transport.events[-1] == (
        "drag",
        {"start": (500, 1000), "end": (300, 1000), "duration_ms": 250},
    )
    frame = transport.capture_screenshot(tmp_path / "frame.png")
    assert frame.exists()
    assert frame.read_bytes().startswith(b"\x89PNG")


def test_execute_drive_action_maps_buttons_and_allows_coast() -> None:
    transport = DryRunTransport()
    calibration = DriveButtonCalibration(
        brake_reverse=(320, 900),
        accelerate=(2080, 900),
        screen_width=2400,
        screen_height=1080,
    )

    assert execute_drive_action(
        transport, calibration, "accelerate", duration_ms=160
    ) == (2080, 900)
    assert calibration.point_for(HCRAction.ACCELERATE) == (2080, 900)
    assert execute_drive_action(transport, calibration, "coast", duration_ms=160) is None
    assert execute_drive_action(
        transport, calibration, "brake_reverse", duration_ms=160
    ) == (320, 900)
    assert transport.events[-2:] == [
        ("hold", {"point": (2080, 900), "duration_ms": 160}),
        ("hold", {"point": (320, 900), "duration_ms": 160}),
    ]


def test_drive_calibration_rejects_off_screen_points_and_bad_actions() -> None:
    with pytest.raises(ValueError):
        DriveButtonCalibration((0, 0), (2400, 100), 2400, 1080)
    calibration = DriveButtonCalibration((100, 900), (2200, 900), 2400, 1080)
    with pytest.raises(ValueError):
        calibration.point_for("fly")
    with pytest.raises(ValueError):
        execute_drive_action(DryRunTransport(), calibration, "accelerate", duration_ms=0)


def test_frame_difference_detector(tmp_path: Path) -> None:
    transport = DryRunTransport()
    first = transport.capture_screenshot(tmp_path / "first.png")
    second = transport.capture_screenshot(tmp_path / "second.png")
    assert FrameDifferenceDetector().is_settled(first, second)
