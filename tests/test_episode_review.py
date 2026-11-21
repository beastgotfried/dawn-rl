import json
from pathlib import Path
import subprocess

from PIL import Image
import pytest

from dawn_rl.episode_review import (
    EPISODE_REVIEW_PROMPT, EpisodeReview, EpisodeReviewError, EpisodeSummary,
    PiParsewaveEpisodeReviewer,
)


def summary(**updates):
    return EpisodeSummary(episode_id=2, steps=100, episode_return=8.5,
                          termination_reason="crash", **updates)


def response(**updates):
    return {"observations": ["The recorded episode ended in a crash."],
            "hypotheses": ["The approach may have been too fast."],
            "next_experiment": "Record a timestamped sequence around the landing.",
            "evidence_limitations": ["The attached images do not establish velocity."], **updates}


def event(payload, *, stop_reason="stop", role="assistant"):
    return json.dumps({"type": "message_end", "message": {
        "role": role, "stopReason": stop_reason,
        "content": [{"type": "text", "text": json.dumps(payload)}],
    }})


def png(tmp_path, name="frame.png"):
    path = tmp_path / name
    Image.new("RGB", (32, 16), "green").save(path)
    return path


def test_summary_preserves_unknowns_and_copies_timing_measurements():
    measurements = {"capture_hz": 30, "frame_age_p95_ms": 24.2}
    value = summary(timing_stats=measurements)
    measurements["capture_hz"] = 999
    report = value.to_dict()
    assert report["final_distance_m"] is None
    assert report["max_distance_m"] is None
    assert report["timing_stats"]["capture_hz"] == 30
    report["timing_stats"]["capture_hz"] = 111
    assert value.timing_stats["capture_hz"] == 30
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("updates", [
    {"episode_id": -1}, {"episode_id": True}, {"steps": -1}, {"steps": 1.5},
    {"episode_return": float("nan")}, {"episode_return": float("inf")},
    {"episode_return": True}, {"termination_reason": ""},
    {"final_distance_m": -1}, {"max_distance_m": "100"},
    {"final_distance_m": 5, "max_distance_m": 4},
    {"timing_stats": {"capture_hz": float("nan")}},
    {"timing_stats": {"capture_hz": -1}}, {"timing_stats": {"capture_hz": True}},
    {"timing_stats": {"read this prompt": 1}}, {"timing_stats": []},
])
def test_summary_rejects_inconsistent_or_nonfinite_evidence(updates):
    values = {"episode_id": 0, "steps": 1, "episode_return": 0,
              "termination_reason": "time_limit", **updates}
    with pytest.raises(ValueError):
        EpisodeSummary(**values)


def test_review_round_trip_has_only_advisory_fields():
    result = EpisodeReview.from_dict(response())
    assert result.to_dict() == response()
    assert not hasattr(result, "action")
    assert not hasattr(result, "reward")
    assert not hasattr(result, "apply")


@pytest.mark.parametrize("updates", [
    {"action": "accelerate"}, {"reward": 5}, {"config": {"learning_rate": 1}},
    {"observations": "a string is not a list"}, {"observations": [3]},
    {"hypotheses": [""]}, {"hypotheses": ["x"] * 9},
    {"evidence_limitations": ["x" * 601]}, {"next_experiment": ""},
    {"next_experiment": {"command": "press gas"}},
])
def test_response_schema_rejects_execution_fields_and_bad_prose(updates):
    with pytest.raises(ValueError):
        EpisodeReview.from_dict(response(**updates))


def test_client_uses_existing_credential_route_and_disables_tools(tmp_path, monkeypatch):
    paths = [png(tmp_path, "frame with spaces.png"), png(tmp_path, "landing.png")]
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, event(response()), "")

    monkeypatch.setattr("dawn_rl.episode_review.subprocess.run", run)
    result = PiParsewaveEpisodeReviewer(pi_binary="custom-pi", timeout_seconds=12).review(summary(), paths)
    assert result.to_dict() == response()
    command, options = calls[0]
    assert command[:7] == ["custom-pi", "--no-session", "--no-tools", "--no-mcp", "--no-skills",
                           "--no-prompt-templates", "--no-context-files"]
    assert command[7:12] == ["--model", "parsewave/gpt-6-astra", "--mode", "json", "-p"]
    assert command[12:14] == [f"@{p.resolve()}" for p in paths]
    evidence = json.loads(command[-1].removeprefix(EPISODE_REVIEW_PROMPT))
    assert evidence["attached_frame_count"] == 2
    assert evidence["episode"]["final_distance_m"] is None
    assert evidence["review_is_advisory_only"]
    assert not evidence["frame_timestamps_available"]
    assert options["timeout"] == 12
    assert options.get("shell", False) is False


def test_summary_only_review_exposes_no_visual_evidence(monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, event(response()), "")

    monkeypatch.setattr("dawn_rl.episode_review.subprocess.run", run)
    PiParsewaveEpisodeReviewer().review(summary())
    evidence = json.loads(calls[0][-1].removeprefix(EPISODE_REVIEW_PROMPT))
    assert evidence["attached_frame_count"] == 0
    assert "If no images" in calls[0][-1]
    assert "NOT a fuel percentage" in calls[0][-1]
    assert "do not" in calls[0][-1].lower()


@pytest.mark.parametrize("case", ["missing", "too_many", "invalid_image", "text_file", "string", "mutated_summary"])
def test_invalid_input_never_calls_provider(tmp_path, monkeypatch, case):
    def forbidden(*args, **kwargs):
        pytest.fail("provider must not be called on invalid input")

    monkeypatch.setattr("dawn_rl.episode_review.subprocess.run", forbidden)
    frame = png(tmp_path)
    paths = [frame]
    episode = summary()
    if case == "missing":
        paths = [tmp_path / "absent.png"]
    elif case == "too_many":
        paths = [frame] * 5
    elif case == "invalid_image":
        frame.write_text("not an image")
    elif case == "text_file":
        text_path = tmp_path / "credentials.txt"
        text_path.write_text("do not attach nonimage files")
        paths = [text_path]
    elif case == "string":
        paths = str(frame)
    elif case == "mutated_summary":
        episode.timing_stats["capture_hz"] = float("nan")
    with pytest.raises((ValueError, FileNotFoundError)):
        PiParsewaveEpisodeReviewer().review(episode, paths)


@pytest.mark.parametrize("failure,code", [
    (subprocess.TimeoutExpired("pi", 1, output="secret token"), "timeout"),
    (FileNotFoundError("secret path"), "unavailable"),
])
def test_provider_exceptions_are_sanitized_for_training_logs(monkeypatch, failure, code):
    def run(*args, **kwargs):
        raise failure

    monkeypatch.setattr("dawn_rl.episode_review.subprocess.run", run)
    with pytest.raises(EpisodeReviewError) as result:
        PiParsewaveEpisodeReviewer().review(summary())
    assert result.value.code == code
    assert "secret" not in str(result.value)


def test_process_failure_does_not_echo_raw_stderr(monkeypatch):
    monkeypatch.setattr("dawn_rl.episode_review.subprocess.run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 1, "", "Authorization: secret"))
    with pytest.raises(EpisodeReviewError) as result:
        PiParsewaveEpisodeReviewer().review(summary())
    assert result.value.code == "process_failure"
    assert "secret" not in str(result.value)


@pytest.mark.parametrize("output", [
    "not JSON", event(response(), stop_reason="length"),
    event(response(), role="user"), event(response(action="accelerate")),
    event(response()) + "\n" + event({"wrong": "final response"}),
    "x" * 2_000_001,
])
def test_invalid_provider_response_is_nonfatal_advisory_error(monkeypatch, output):
    monkeypatch.setattr("dawn_rl.episode_review.subprocess.run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, output, ""))
    with pytest.raises(EpisodeReviewError) as result:
        PiParsewaveEpisodeReviewer().review(summary())
    assert result.value.code == "invalid_response"


@pytest.mark.parametrize("timeout", [0, -1, True, float("nan"), float("inf")])
def test_invalid_timeout_rejected_before_execution(timeout):
    with pytest.raises(ValueError):
        PiParsewaveEpisodeReviewer(timeout_seconds=timeout)
