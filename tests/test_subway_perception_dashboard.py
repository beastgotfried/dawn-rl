import json
import os
from pathlib import Path

import pytest

from dawn_rl.subway import dashboard


NOW = 2_000_000.0


def metric(precision=0.5, recall=0.25, f1=0.333333, positives=4, predictions=2):
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "positives": positives,
        "predictions": predictions,
    }


def epoch_row(epoch=1, **changes):
    row = {
        "epoch": epoch,
        "epochs": 3,
        "train_loss": 1.25 - epoch * 0.1,
        "val_loss": 1.5 - epoch * 0.1,
        "lane_accuracy": 0.75,
        "metrics": {
            "blocked": metric(),
            "jump": None,
            "roll": metric(0.0, 0.0, 0.0, 0, 0),
            "coin": metric(),
            "roof": None,
            "ramp": metric(),
        },
        "wall_seconds": 12.5 * epoch,
    }
    row.update(changes)
    return row


def fresh_file(path: Path, text: str, *, age=1.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.utime(path, (NOW - age, NOW - age))
    return path


def collect(
    tmp_path: Path, *, pipeline="[phase] capture\n", record="", rows="", vision=False, age=1.0, vision_age=2.0,
):
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    fresh_file(run_dir / "record.log", record, age=age)
    pipeline_log = fresh_file(tmp_path / "pipeline.log", pipeline, age=age)
    progress = fresh_file(tmp_path / "perception.jsonl", rows, age=age)
    vision_path = tmp_path / "vision.jpg"
    if vision:
        fresh_file(vision_path, b"\xff\xd8\xff\xd9".decode("latin-1"), age=vision_age)
    return dashboard.collect_state(
        run_dir=run_dir,
        bc_progress=tmp_path / "bc.jsonl",
        pipeline_log=pipeline_log,
        test_dir=tmp_path / "test",
        baselines=[],
        vision_path=vision_path,
        now=NOW,
        perception_progress=progress,
    )


def record_line(episode, steps, *, episodes=20):
    return (
        f"[record ep {episode:2d}/{episodes}] steps={steps:4d} surv=13.70s "
        "start_score=10 route=rr actions={'noop': 3}\n"
    )


def test_legacy_dashboard_state_is_unchanged_without_perception_flag(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    pipeline = fresh_file(tmp_path / "pipeline.log", "[phase] PPO train\n")
    state = dashboard.collect_state(
        run_dir=run_dir,
        bc_progress=tmp_path / "bc.jsonl",
        pipeline_log=pipeline,
        test_dir=tmp_path / "test",
        baselines=[],
        vision_path=tmp_path / "vision.jpg",
        now=NOW,
    )
    assert set(state) == {"phase", "pipeline_log", "bc", "test", "ppo", "baselines", "vision_age_seconds"}
    assert "perception" not in state
    assert "PPO UPDATES" in dashboard._PAGE


def test_capture_summary_does_not_double_count_native_lines_or_dropped_runs(tmp_path):
    summary = {
        "kept_episodes": 2,
        "dropped_episodes": 3,
        "total_transitions": 270,
        "frame_stack": 4,
        "episodes": [{"steps": 135}, {"steps": 135}],
    }
    record = (
        record_line(1, 135)
        + record_line(1, 135)
        + "[record attempt 4] DROPPED surv=1.00s (< 5.00s)\n"
        + record_line(2, 135)
        + json.dumps(summary, indent=2)
        + "\n"
    )
    perception = collect(tmp_path, record=record)["perception"]
    capture = perception["capture"]
    assert capture["kept_episodes"] == 2
    assert capture["frame_stack_samples"] == 270
    assert capture["target_episodes"] == 20
    assert capture["completed"] is True
    assert perception["phase"]["kind"] == "capture"


def test_capture_counts_distinct_native_lines_before_final_summary(tmp_path):
    record = record_line(1, 135) + record_line(1, 135) + record_line(2, 100).replace("surv=13.70", "surv= 3.70")
    record += "[record attempt 8] DROPPED resumed run (start_score=50, route=rr)\n"
    capture = collect(tmp_path, record=record)["perception"]["capture"]
    assert capture["kept_episodes"] == 2
    assert capture["frame_stack_samples"] == 235
    assert capture["target_episodes"] == 20
    assert capture["completed"] is False


def test_training_state_preserves_metrics_support_and_untested_values(tmp_path):
    first = epoch_row(1, device="mps:0", optimizer_steps=42)
    second = epoch_row(
        2,
        lane_accuracy=None,
        metrics={
            "blocked": metric(None, None, None, 0, 0),
            "jump": None,
            "roll": metric(0.0, 0.0, 0.0, 0, 0),
        },
    )
    rows = "\n".join([
        "",
        json.dumps(first),
        '{"epoch": 2, "train_loss":',
        json.dumps({"epoch": 99, "epochs": 3}),
        json.dumps(second),
        '{"epoch": 3,',
    ])
    perception = collect(tmp_path, rows=rows)["perception"]
    history = perception["training"]["history"]
    assert len(history) == 2
    assert history[0]["device"] == "mps:0"
    assert history[0]["optimizer_steps"] == 42
    latest = history[-1]
    assert latest["epoch"] == 2 and latest["epochs"] == 3
    assert latest["lane_accuracy"] is None
    assert latest["metrics"]["blocked"] == metric(None, None, None, 0, 0)
    assert latest["metrics"]["jump"] is None
    assert latest["metrics"]["roof"] is None
    assert latest["metrics"]["roll"]["precision"] == 0.0
    assert latest["metrics"]["roll"]["positives"] == 0


def test_training_reader_uses_bounded_tail_and_ignores_partial_last_row(tmp_path):
    old = json.dumps(epoch_row(1))
    latest = json.dumps(epoch_row(3, lane_accuracy=1.0))
    rows = old + "\n" + "#" * 1_100_000 + "\n" + latest + "\n" + '{"epoch": 4,'
    history = collect(tmp_path, rows=rows)["perception"]["training"]["history"]
    assert [row["epoch"] for row in history] == [3]
    assert history[0]["lane_accuracy"] == 1.0


@pytest.mark.parametrize("phase,kind", [
    ("[phase] capture frames\n", "capture"),
    ("[phase] train perception\n", "training"),
    ("[phase] completed\n", "completed"),
    ("[phase] stopped by KeyboardInterrupt\n", "stopped"),
])
def test_phase_comes_from_pipeline_log(tmp_path, phase, kind):
    perception = collect(tmp_path, pipeline=phase, rows=json.dumps(epoch_row()) + "\n")["perception"]
    assert perception["phase"]["kind"] == kind
    assert perception["phase"]["text"] == phase.strip().split("] ", 1)[-1]


def test_stale_capture_and_vision_are_not_live(tmp_path):
    perception = collect(tmp_path, record=record_line(1, 135), vision=True)["perception"]
    stale = collect(tmp_path, record=record_line(1, 135), vision=True, age=300, vision_age=300)["perception"]
    assert stale["phase"]["kind"] == "capture"
    assert stale["phase"]["active"] is False
    assert stale["phase"]["stale"] is True
    assert stale["capture"]["stale"] is True
    assert stale["vision"]["stale"] is True
    assert stale["vision"]["available"] is True
    assert perception["phase"]["active"] is True


def test_phase_log_does_not_need_a_heartbeat_during_long_stages(tmp_path):
    collect(tmp_path, pipeline="[phase] capture frames\n", record=record_line(1, 135), age=300, vision_age=1, vision=True)
    files = dict(run_dir=tmp_path / 'run', bc_progress=tmp_path / 'bc.jsonl', pipeline_log=tmp_path / 'pipeline.log',
                 test_dir=tmp_path, baselines=[], vision_path=tmp_path / 'vision.jpg', now=NOW,
                 perception_progress=tmp_path / 'perception.jsonl')
    assert dashboard.collect_state(**files)['perception']['phase']['active']
    fresh_file(files['pipeline_log'], '[phase] training on MPS\n', age=250)
    fresh_file(files['perception_progress'], json.dumps(epoch_row()) + '\n')
    assert dashboard.collect_state(**files)['perception']['phase']['active']
    fresh_file(files['pipeline_log'], '[phase] completed\n')
    assert not dashboard.collect_state(**files)['perception']['phase']['active']


def test_missing_inputs_have_explicit_empty_states(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    state = dashboard.collect_state(
        run_dir=run_dir,
        bc_progress=tmp_path / "bc.jsonl",
        pipeline_log=tmp_path / "missing.log",
        test_dir=tmp_path / "test",
        baselines=[],
        vision_path=tmp_path / "missing.jpg",
        now=NOW,
        perception_progress=tmp_path / "missing.jsonl",
    )
    perception = state["perception"]
    assert perception["phase"]["kind"] == "idle"
    assert perception["phase"]["active"] is False
    assert perception["capture"]["kept_episodes"] == 0
    assert perception["capture"]["frame_stack_samples"] == 0
    assert perception["training"]["history"] == []
    assert perception["vision"]["available"] is False
    assert perception["vision"]["modified_at"] is None


def test_dedicated_page_has_no_log_injection_or_early_image_request(tmp_path):
    page = dashboard._PERCEPTION_PAGE
    assert "Objective A" in page
    assert "heuristic teacher" in page
    assert "NOT gameplay improvement" in page
    assert "Rule detector view" in page
    assert "NOT learned output" in page
    assert "innerHTML" not in page
    assert "s.pipeline_log.join('\\n')" in page
    assert "s.pipeline_log.join('\n')" not in page
    image_tag = page.split('<img id="vision"', 1)[1].split(">", 1)[0]
    assert "src=" not in image_tag
    assert "PPO UPDATES" not in page
