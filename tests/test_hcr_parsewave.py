import json
from pathlib import Path
import subprocess

import pytest

from dawn_rl.hcr_parsewave import HCRDriveProposal, PiParsewaveHCRClient
from dawn_rl.parsewave import ProposalParseError


def proposal(**updates):
    return {
        "action": "accelerate", "duration_ms": 200, "confidence": 0.8,
        "game_state": "gameplay", "distance_m": 22.0, **updates,
    }


def completed_event(payload, *, role="assistant", stop_reason="stop"):
    return json.dumps({
        "type": "message_end",
        "message": {
            "role": role, "stopReason": stop_reason,
            "content": [{"type": "text", "text": json.dumps(payload)}],
        },
    })


def test_gameplay_proposal_provides_validated_control():
    result = HCRDriveProposal.from_dict(proposal())
    assert result.is_executable
    assert result.executable_action() == ("accelerate", 200)
    assert result.to_dict() == proposal()


@pytest.mark.parametrize("state", ["paused", "menu", "terminal", "unknown"])
def test_non_gameplay_proposal_cannot_produce_control(state):
    result = HCRDriveProposal.from_dict(proposal(game_state=state, distance_m=None))
    assert not result.is_executable
    with pytest.raises(ProposalParseError, match="cannot drive"):
        result.executable_action()


@pytest.mark.parametrize("updates", [
    {"action": "jump"}, {"action": []},
    {"duration_ms": 99}, {"duration_ms": 1001}, {"duration_ms": 200.0},
    {"duration_ms": True}, {"duration_ms": "200"},
    {"confidence": float("nan")}, {"confidence": float("inf")},
    {"confidence": -0.1}, {"confidence": 1.1}, {"confidence": True},
    {"distance_m": -1}, {"distance_m": float("nan")},
    {"distance_m": float("inf")}, {"distance_m": "22"}, {"distance_m": False},
    {"game_state": "ad"}, {"game_state": []}, {"invented_speed": 10},
])
def test_invalid_schema_fields_are_rejected(updates):
    with pytest.raises(ProposalParseError):
        HCRDriveProposal.from_dict(proposal(**updates))


def test_missing_fields_and_direct_invalid_construction_are_rejected():
    with pytest.raises(ProposalParseError):
        HCRDriveProposal.from_dict({"action": "coast"})
    with pytest.raises(ProposalParseError):
        HCRDriveProposal("accelerate", 10000, 0.9, "gameplay", 0)


def test_parser_uses_only_last_completed_assistant_text():
    output = "\n".join([
        completed_event(proposal(distance_m=1)),
        completed_event(proposal(distance_m=999), role="user"),
        json.dumps({"type": "message_update", "assistantMessageEvent": {
            "type": "text_delta", "delta": json.dumps(proposal(distance_m=888)),
        }}),
        completed_event(proposal(distance_m=22)),
    ])
    assert PiParsewaveHCRClient._parse_output(output) == proposal(distance_m=22)


def test_parser_accepts_final_agent_event():
    message = json.loads(completed_event(proposal()))["message"]
    output = json.dumps({"type": "agent_end", "messages": [message]})
    assert PiParsewaveHCRClient._parse_output(output) == proposal()


@pytest.mark.parametrize("output", [
    json.dumps(proposal()),
    completed_event(proposal(), role="user"),
    completed_event(proposal(), stop_reason="length"),
    completed_event(proposal()) + "\n" + completed_event("invalid final response"),
])
def test_parser_never_falls_back_to_prompt_or_partial_response(output):
    with pytest.raises(ProposalParseError):
        PiParsewaveHCRClient._parse_output(output)


def test_client_builds_inference_only_cli_call(tmp_path: Path, monkeypatch):
    frame = tmp_path / "frame with spaces.png"
    frame.write_bytes(b"png")
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, completed_event(proposal()), "")

    monkeypatch.setattr("dawn_rl.hcr_parsewave.subprocess.run", fake_run)
    result = PiParsewaveHCRClient(pi_binary="custom-pi", timeout_seconds=12).propose(frame)
    assert result.executable_action() == ("accelerate", 200)
    command, kwargs = calls[0]
    assert command[0] == "custom-pi"
    assert command[1:7] == [
        "--no-session", "--no-tools", "--no-mcp", "--no-skills",
        "--no-prompt-templates", "--no-context-files",
    ]
    assert f"@{frame.resolve()}" in command
    assert "parsewave/gpt-6-astra" in command
    assert kwargs["timeout"] == 12
    assert kwargs.get("shell", False) is False


def test_client_reports_process_failure(tmp_path: Path, monkeypatch):
    frame = tmp_path / "frame.png"
    frame.write_bytes(b"png")
    monkeypatch.setattr(
        "dawn_rl.hcr_parsewave.subprocess.run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 1, "", "route unavailable"),
    )
    with pytest.raises(RuntimeError, match="route unavailable"):
        PiParsewaveHCRClient().propose(frame)


def test_client_requires_existing_frame(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        PiParsewaveHCRClient().propose(tmp_path / "missing.png")
