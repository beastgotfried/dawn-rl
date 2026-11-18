from datetime import datetime, timedelta
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import pytest

from dawn_rl.android import DriveButtonCalibration, DryRunTransport
from dawn_rl.hcr import HCRAction
from dawn_rl.hcr_device import capture_drive_step, load_calibration, main


@pytest.fixture
def calibration() -> DriveButtonCalibration:
    return DriveButtonCalibration((350, 880), (2100, 880), 2400, 1080)


@pytest.fixture
def transport() -> DryRunTransport:
    buffer = BytesIO()
    Image.new("RGB", (2400, 1080), color="green").save(buffer, format="PNG")
    return DryRunTransport(frame_bytes=buffer.getvalue())


def test_captures_action_frames_and_real_metadata(tmp_path, transport, calibration):
    output = tmp_path / "rollout"
    record = capture_drive_step(
        transport, calibration, output_dir=output,
        action=HCRAction.ACCELERATE, duration_ms=160,
    )

    saved = json.loads((output / "transition.json").read_text())
    assert saved == record
    assert record["action"] == "accelerate"
    assert record["requested_duration_ms"] == 160
    assert record["control_point"] == [2100, 880]
    assert record["elapsed_wall_seconds"] >= record["action_elapsed_wall_seconds"] >= 0
    assert datetime.fromisoformat(record["started_at_utc"]).utcoffset() == timedelta(0)
    assert datetime.fromisoformat(record["completed_at_utc"]) >= datetime.fromisoformat(record["started_at_utc"])
    assert "reward" not in record and "telemetry" not in record
    for key in ("before_frame", "after_frame"):
        with Image.open(record[key]) as frame:
            assert frame.size == (2400, 1080)
    assert [kind for kind, _ in transport.events] == ["screenshot", "hold", "screenshot"]
    assert transport.events[1][1] == {"point": (2100, 880), "duration_ms": 160}


@pytest.mark.parametrize("action,point", [("coast", None), ("brake_reverse", [350, 880])])
def test_coast_and_brake_use_the_same_capture_contract(tmp_path, transport, calibration, action, point):
    record = capture_drive_step(
        transport, calibration, output_dir=tmp_path / "run", action=action, duration_ms=120,
    )
    assert record["control_point"] == point
    assert transport.events[1][0] == ("wait" if action == "coast" else "hold")
    assert transport.events[1][1]["duration_ms"] == 120


def test_wrong_resolution_refuses_input_and_preserves_diagnostic_frame(tmp_path, calibration):
    transport = DryRunTransport()  # Default fixture is a 1x1 PNG.
    output = tmp_path / "wrong-resolution"
    with pytest.raises(ValueError, match="screenshot dimensions"):
        capture_drive_step(transport, calibration, output_dir=output, action="accelerate")
    assert [kind for kind, _ in transport.events] == ["screenshot"]
    assert (output / "before.png").exists()
    assert not (output / "after.png").exists()
    assert not (output / "transition.json").exists()


@pytest.mark.parametrize("duration", [0, -1, 10001, 12.5, float("nan"), float("inf"), True])
def test_invalid_duration_fails_before_device_or_file_activity(tmp_path, transport, calibration, duration):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        capture_drive_step(transport, calibration, output_dir=output, action="coast", duration_ms=duration)
    assert transport.events == []
    assert not output.exists()


@pytest.mark.parametrize("action", ["fly", "ACCELERATE", 1, True, None])
def test_invalid_action_fails_before_device_or_file_activity(tmp_path, transport, calibration, action):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        capture_drive_step(transport, calibration, output_dir=output, action=action)
    assert transport.events == []
    assert not output.exists()


def test_existing_directory_is_never_overwritten(tmp_path, transport, calibration):
    existing = tmp_path / "run"
    existing.mkdir()
    marker = existing / "before.png"
    marker.write_bytes(b"old frame")
    with pytest.raises(FileExistsError):
        capture_drive_step(transport, calibration, output_dir=existing, action="accelerate")
    assert marker.read_bytes() == b"old frame"
    assert transport.events == []


def test_loads_validated_local_calibration(tmp_path):
    path = tmp_path / "calibration.json"
    payload = {
        "screen_width": 2400, "screen_height": 1080,
        "brake_reverse": [350, 880], "accelerate": [2100, 880],
        "package": "com.fingersoft.hillclimb",
    }
    path.write_text(json.dumps(payload))
    assert load_calibration(path).point_for(HCRAction.BRAKE_REVERSE) == (350, 880)
    payload["accelerate"] = [2400, 880]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="inside the screen"):
        load_calibration(path)


@pytest.mark.parametrize("payload", [[], {}, {"screen_width": 2400}])
def test_rejects_incomplete_calibration(tmp_path, payload):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_calibration(path)


def test_cli_requires_explicit_live_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("DAWN_RL_AGENT_DEVICE", "/bound/agent-device")
    with pytest.raises(SystemExit) as failure:
        main(["--calibration", str(tmp_path / "missing.json"), "--output-dir", str(tmp_path / "run"), "--action", "coast"])
    assert failure.value.code == 2
    assert not (tmp_path / "run").exists()


def test_cli_requires_bound_device_command(tmp_path, monkeypatch):
    monkeypatch.delenv("DAWN_RL_AGENT_DEVICE", raising=False)
    with pytest.raises(SystemExit) as failure:
        main(["--live", "--calibration", str(tmp_path / "missing.json"), "--output-dir", str(tmp_path / "run"), "--action", "coast"])
    assert failure.value.code == 2
    assert not (tmp_path / "run").exists()


def test_cli_wires_bound_transport_and_prints_record(tmp_path, monkeypatch, capsys, transport):
    import dawn_rl.hcr_device as module

    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({
        "screen_width": 2400, "screen_height": 1080,
        "brake_reverse": [350, 880], "accelerate": [2100, 880],
    }))
    binaries = []

    def fake_transport(*, binary):
        binaries.append(binary)
        return transport

    monkeypatch.setenv("DAWN_RL_AGENT_DEVICE", "/bound/agent-device")
    monkeypatch.setattr(module, "AgentDeviceTransport", fake_transport)
    assert main([
        "--live", "--calibration", str(path), "--output-dir", str(tmp_path / "run"),
        "--action", "accelerate", "--duration-ms", "160",
    ]) == 0
    assert binaries == ["/bound/agent-device"]
    record = json.loads(capsys.readouterr().out)
    assert record["action"] == "accelerate"
    assert Path(record["after_frame"]).is_file()
