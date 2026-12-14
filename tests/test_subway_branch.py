"""A different scene, stale frame, or wrong AVD must never authorize a swipe."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from scripts import subway_branch as replay
from scripts.subway_branch import Branch, check_lab, load_plan, verify_restore


def screen(value: int) -> np.ndarray:
    return np.full((960, 540, 3), value, np.uint8)


def case(tmp_path: Path, move: str = "left") -> Path:
    rows = []
    for i, action in enumerate(("observe", "observe", move, "right")):
        name = f"{i}.png"
        assert cv2.imwrite(str(tmp_path / name), screen(50 * i))
        rows.append([name, i, i + 0.6, 8, action])
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"snapshot": "test", "gates": rows}))
    return path


def test_match_moving_scene_once_per_decision(tmp_path: Path):
    plan = load_plan(case(tmp_path))
    branch = Branch(plan)
    assert branch.observe(screen(0), 0.1, age=0.01, gameplay=True) == "observe"
    assert branch.observe(screen(50), 1.1, age=0.01, gameplay=True) == "observe"
    assert branch.observe(screen(100), 2.0, age=0.12, gameplay=True) is None
    assert branch.observe(screen(100), 2.1, age=0.01, gameplay=False) is None
    assert branch.observe(screen(150), 2.2, age=0.01, gameplay=True) is None
    frame = screen(103)
    frame[:180] = 255
    assert branch.observe(frame, 2.3, age=0.01, gameplay=True) == "left"
    assert branch.observe(frame, 2.4, age=0.01, gameplay=True) is None
    assert not branch.complete
    assert branch.observe(screen(150), 3.2, age=0.01, gameplay=True) == "right"
    assert branch.complete
    assert branch.observe(screen(150), 3.3, age=0.01, gameplay=True) is None


def test_skip_or_late_restore_aborts_before_action(tmp_path: Path):
    branch = Branch(load_plan(case(tmp_path)))
    assert branch.observe(screen(100), 0.3, age=0.01, gameplay=True) is None
    with pytest.raises(RuntimeError, match="missed"):
        branch.observe(screen(100), 2.1, age=0.01, gameplay=True)
    assert not branch.complete


@pytest.mark.parametrize("bad", ["tap", "hoverboard", "revive", "double_tap"])
def test_only_standard_moves(tmp_path: Path, bad: str):
    with pytest.raises(ValueError):
        load_plan(case(tmp_path, bad))


def test_no_repeated_static_screen_as_motion_proof(tmp_path: Path):
    path = case(tmp_path)
    data = json.loads(path.read_text())
    data["gates"][1][0] = "0.png"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="distinct"):
        load_plan(path)


def test_reject_foreign_avd_before_launch(tmp_path: Path):
    home = tmp_path / "avd"
    home.mkdir()
    (home / "dawn_branch.ini").write_text("path=/other/avd/hcr1.avd\n")
    with pytest.raises(ValueError, match="private"):
        check_lab(tmp_path, "test")


@pytest.mark.parametrize("restored", [True, False])
def test_unverified_process_cannot_send_input(tmp_path: Path, monkeypatch, restored: bool):
    plan = load_plan(case(tmp_path))
    log = tmp_path / "emulator.log"
    log.write_text("Successfully loaded snapshot 'test'" if restored else "Boot completed")
    frame = SimpleNamespace(sequence_id=1, rgb=screen(0), captured_at=1.0)
    client = Mock()
    client.latest.return_value = (frame, None)
    proc = Mock()
    proc.poll.return_value = None
    monkeypatch.setattr(replay, "time", SimpleNamespace(monotonic=lambda: 1.0, sleep=lambda _: None))
    monkeypatch.setattr(replay, "_adb", lambda *args: "hcr1\\nOK")
    monkeypatch.setattr(replay.SubwayScreenDetector, "classify", lambda *args: SimpleNamespace(
        state=replay.SubwayScreenState.GAMEPLAY,
    ))
    with pytest.raises(RuntimeError, match="offline" if restored else "restore"):
        replay._record(client, proc, plan, replay.SubwayEnvConfig(), tmp_path, log, True)
    client._send_swipe_blocking.assert_not_called()
    assert not (tmp_path / "result.json").exists()


def test_require_exact_success_not_just_load_request():
    verify_restore("Successfully loaded snapshot 'case1' using 712 ms", "case1")
    for log in ("Loading snapshot 'case1'...", "Successfully loaded snapshot 'case11'", "Boot completed"):
        with pytest.raises(RuntimeError, match="restore"):
            verify_restore(log, "case1")
