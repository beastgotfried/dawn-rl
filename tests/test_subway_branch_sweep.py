"""The sweep must stop unless three controls support bounded action exploration."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts import subway_branch_sweep as sweep_module
from scripts.subway_branch_sweep import ACTIONS, main, sweep


def make_case(tmp_path: Path) -> tuple[Path, Path]:
    rows = []
    windows = [(-0.05, 0.5), (0.6, 1.1), (1.2, 1.7), (1.8, 2.3)]
    for index, (action, (start, stop)) in enumerate(zip(("observe", "observe", "left", "right"), windows)):
        name = f"{index}.png"
        image = np.full((960, 540, 3), 50 * index, np.uint8)
        assert cv2.imwrite(str(tmp_path / name), image)
        rows.append([name, start, stop, 8, action])
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"snapshot": "case_snapshot", "gates": rows}))
    config = tmp_path / "config.json"
    config.write_text("{}")
    return plan, config


class FakeTrial:
    def __init__(self, overrides: dict[int, dict] | None = None):
        self.overrides = overrides or {}
        self.calls: list[dict] = []

    def __call__(self, lab, plan, config, output, execute):
        index = len(self.calls)
        action = plan.gates[-1].action if execute else "noop"
        self.calls.append({"plan": plan, "output": output, "execute": execute, "action": action})
        spec = self.overrides.get(index, {})
        output.mkdir(parents=True, exist_ok=False)
        if "error" in spec:
            raise RuntimeError(spec["error"])
        (output / "emulator.log").write_text(
            f"Successfully loaded snapshot '{spec.get('restored_snapshot', plan.snapshot)}'"
        )
        matches = [
            {"index": 0, "elapsed": 0.1, "state": "gameplay", "checkpoint": 1, "mae": 1.0},
            {"index": 1, "elapsed": 0.8, "state": "gameplay", "checkpoint": 2, "mae": 1.0},
            {"index": 2, "elapsed": spec.get("decision_at", 1.3), "state": "gameplay", "checkpoint": 3,
             "mae": 1.0, "request": spec.get("request", action), "sent": spec.get("decision_at", 1.3) + 0.01, "ack": spec.get("decision_at", 1.3) + 0.02},
        ]
        status = spec.get("status", "confirmed_failure")
        decision_at = matches[-1]["elapsed"]
        post = []
        if not spec.get("no_post_decision"):
            if status == "confirmed_failure":
                failure_at = decision_at + spec.get("failure_elapsed", 0.7)
                post = [
                    {"elapsed": failure_at, "state": "revive"},
                    {"elapsed": failure_at + 0.1, "state": "results"},
                    {"elapsed": 4.3, "state": "results"},
                ]
            elif status == "censored":
                post = [{"elapsed": 2.0, "state": "gameplay"}, {"elapsed": 4.3, "state": "gameplay"}]
            elif status == "still_observed":
                post = [{"elapsed": 2.0, "state": "gameplay"}, {"elapsed": 4.3, "state": "title"}]
            elif status == "single_failure":
                post = [{"elapsed": 2.0, "state": "revive"}, {"elapsed": 4.3, "state": "revive"}]
                if spec.get("not_repeated"):
                    post = post[:1] + [{"elapsed": 4.3, "state": "title"}]
        if spec.get("duplicate_request"):
            matches[0]["request"] = "jump"
        if spec.get("stale"):
            matches[-1].update(sent=decision_at + 0.15, ack=decision_at + 0.16)
        frames = matches + post
        for frame_index, frame in enumerate(frames):
            frame["index"] = frame_index
        if not spec.get("omit_trace"):
            (output / "frames.jsonl").write_text("".join(json.dumps(row) + "\n" for row in frames))
        returned_matches = matches[:-1] if spec.get("missing_match") else matches
        if spec.get("reordered_matches"):
            returned_matches = [matches[0], matches[2], matches[1]]
        return {
            "snapshot": spec.get("snapshot", plan.snapshot),
            "mode": "execute" if execute else "control",
            "frames": len(frames),
            "matches": returned_matches,
        }


def run_sweep(tmp_path: Path, fake: FakeTrial, *, release=None):
    plan, config = make_case(tmp_path)
    return sweep(tmp_path / "lab", plan, config, tmp_path / "sweep", True,
                 trial=fake, release=release or (lambda: None))


def test_preview_is_read_only_and_has_seven_plans(tmp_path: Path, capsys):
    plan, config = make_case(tmp_path)
    output = tmp_path / "new-output"
    main(["--lab", str(tmp_path / "missing-lab"), "--plan", str(plan),
          "--config", str(config), "--output", str(output)])
    preview = json.loads(capsys.readouterr().out)
    assert preview["status"] == "preview"
    assert [row["action"] for row in preview["trials"]] == ["noop"] * 3 + list(ACTIONS)
    assert all(row["gates"] == 3 for row in preview["trials"])
    assert not output.exists()


def test_execute_rejects_existing_or_avd_output_before_access(tmp_path: Path):
    plan, config = make_case(tmp_path)
    for output in (tmp_path, tmp_path / "lab" / "avd" / "sweep"):
        fake = FakeTrial()
        with pytest.raises(ValueError, match="new|outside"):
            sweep(tmp_path / "lab", plan, config, output, True,
                  trial=fake, release=lambda: pytest.fail("release called"))
        assert not fake.calls


def test_controls_gate_four_single_action_trials_and_cap(tmp_path: Path):
    fake = FakeTrial({3: {"status": "censored"}, 4: {"status": "censored"}})
    summary = run_sweep(tmp_path, fake)
    assert summary["status"] == "completed"
    assert len(fake.calls) == 7
    assert [call["action"] for call in fake.calls] == ["noop"] * 3 + list(ACTIONS)
    assert [call["execute"] for call in fake.calls] == [False] * 3 + [True] * 4
    for call in fake.calls:
        assert len(call["plan"].gates) == 3
        assert call["plan"].snapshot == "case_snapshot"
        assert call["plan"].gates[-1].action == call["action"]
        assert call["output"].is_dir()
    saved = json.loads((tmp_path / "sweep" / "summary.json").read_text())
    assert saved == summary
    assert saved["automatic_promotion"] is False
    assert saved["trials"][3]["evidence"]["status"] == "censored"
    assert "reward" not in saved


@pytest.mark.parametrize("override", [{"status": "censored"}, {"status": "single_failure", "not_repeated": True}])
def test_controls_require_repeated_confirmed_failure(tmp_path: Path, override):
    fake = FakeTrial({1: override})
    summary = run_sweep(tmp_path, fake)
    assert summary["status"] == "stopped"
    assert len(fake.calls) == 2
    assert "confirmed failure" in summary["stop_reason"]
    assert not any(call["execute"] for call in fake.calls)


def test_control_failure_times_must_agree_relative_to_match(tmp_path: Path):
    fake = FakeTrial({1: {"decision_at": 1.4, "failure_elapsed": 0.65},
                      2: {"failure_elapsed": 1.4}})
    summary = run_sweep(tmp_path, fake)
    assert summary["status"] == "stopped"
    assert len(fake.calls) == 3
    assert "timing" in summary["stop_reason"]
    assert summary["control_failure_spread_seconds"] == pytest.approx(0.75)


@pytest.mark.parametrize("override", [{"snapshot": "other"}, {"restored_snapshot": "other"},
                                      {"missing_match": True}, {"reordered_matches": True},
                                      {"duplicate_request": True}, {"stale": True}])
def test_snapshot_or_visual_mismatch_blocks_actions(tmp_path: Path, override):
    fake = FakeTrial({1: override})
    summary = run_sweep(tmp_path, fake)
    assert summary["status"] == "stopped"
    assert len(fake.calls) == 2
    assert not any(call["execute"] for call in fake.calls)


@pytest.mark.parametrize("override", [{"no_post_decision": True}, {"omit_trace": True},
                                      {"status": "still_observed"}, {"status": "single_failure", "not_repeated": True}])
def test_missing_or_uncertain_action_evidence_stops_without_retry(tmp_path: Path, override):
    fake = FakeTrial({3: override})
    summary = run_sweep(tmp_path, fake)
    assert summary["status"] == "stopped"
    assert len(fake.calls) == 4
    assert fake.calls[-1]["action"] == "left"
    assert summary["trials"][3]["stop_reason"]
    assert not (tmp_path / "sweep" / "right").exists()


def test_failed_trial_and_release_failure_stop_sequence(tmp_path: Path):
    fake = FakeTrial({3: {"error": "trial failed"}})
    summary = run_sweep(tmp_path, fake)
    assert len(fake.calls) == 4
    assert summary["trials"][3]["stop_reason"] == "trial failed"
    assert (tmp_path / "sweep" / "left").is_dir()

    class ReleaseFailure:
        def __init__(self):
            self.calls = 0

        def __call__(self):
            self.calls += 1
            raise RuntimeError("offline serial retained")

    release = ReleaseFailure()
    other = tmp_path / "other"
    other.mkdir()
    fake = FakeTrial()
    summary = run_sweep(other, fake, release=release)
    assert len(fake.calls) == 1
    assert release.calls == 1
    assert "offline serial retained" in summary["stop_reason"]


def test_release_wait_accepts_transient_offline_without_kill(monkeypatch):
    responses = iter(["emulator-5562\toffline\n", "emulator-5562\toffline\n", ""])
    commands = []

    def devices(command, **kwargs):
        commands.append(command)
        return responses.__next__()

    clock = iter(range(20))
    monkeypatch.setattr(sweep_module.subprocess, "check_output", devices)
    monkeypatch.setattr(sweep_module, "_find_grpc_info", lambda port: None)
    monkeypatch.setattr(sweep_module, "time", SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda _: None))
    sweep_module._wait_for_lab_release()
    assert commands == [["adb", "devices"]] * 3
