from pathlib import Path

import pytest

from dawn_rl.parsewave import (
    AstraShotProposal,
    PiParsewaveClient,
    ProposalParseError,
    StaticAstraClient,
)


def test_static_client_is_deterministic(tmp_path: Path):
    proposal = AstraShotProposal("pig-a", 42.0, 0.78, confidence=0.8)
    client = StaticAstraClient(proposal)
    result = client.propose(tmp_path / "frame.png", "test")

    assert result == proposal
    assert client.calls == [(str(tmp_path / "frame.png"), "test")]


def test_proposal_validation_rejects_unsafe_ranges():
    with pytest.raises(ProposalParseError):
        AstraShotProposal.from_dict({"angle_degrees": 120, "power": 0.5})
    with pytest.raises(ProposalParseError):
        AstraShotProposal.from_dict({"angle_degrees": 30, "power": 2})
    with pytest.raises(ProposalParseError):
        AstraShotProposal.from_dict({"angle_degrees": 30, "power": float("nan")})


def test_pi_jsonl_text_event_parsing():
    output = '\n'.join([
        '{"type":"session","id":"example"}',
        '{"type":"message_end","message":{"role":"assistant","content":[{"type":"text","text":"{\\"angle_degrees\\":42,\\"power\\":0.78}"}]}}',
    ])
    assert PiParsewaveClient._parse_output(output) == {
        "angle_degrees": 42, "power": 0.78
    }
