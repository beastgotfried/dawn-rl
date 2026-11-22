"""Evidence is tied to selected outcomes and cannot become a control authority."""
from collections import deque
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pytest

from dawn_rl.hcr import HCRAction
from dawn_rl.live_cli import read_configuration
from dawn_rl.live_env import LiveEnvironmentError, LiveRaceEnv
from dawn_rl.trajectory_evidence import TrajectoryEvidenceConfig, TrajectoryEvidenceRecorder
from test_live_env import clocked_env


@pytest.fixture
def evidence_env(clocked_env, monkeypatch):
    import dawn_rl.live_env as module
    env, now, snapshot = clocked_env
    monkeypatch.setattr(module.time, "perf_counter", time.perf_counter, raising=False)
    env._trajectory_evidence = TrajectoryEvidenceRecorder(TrajectoryEvidenceConfig(enabled=True))
    env._trajectory_record_times = deque(maxlen=2048)
    env._trajectory_record_errors = 0
    env._diagnostic_export_ready = env._close_release_failed = False
    pixels = np.zeros((540, 1200, 3), np.uint8)
    pixels[90:386, 64:600] = (7, 19, 231)
    original_latest = env.capture.latest
    def latest(**kwargs):
        result = original_latest(**kwargs)
        return replace(result, diagnostic_pixels=pixels)
    env.capture.latest = latest
    return env, now, snapshot, pixels


def test_archive_binds_actual_selected_outcome_and_accepted_action(evidence_env, tmp_path):
    env, _, _, pixels = evidence_env
    _, reward, terminal, truncated, info = env.step(HCRAction.ACCELERATE)
    assert reward == 1.0 and not terminal and not truncated
    assert env._trajectory_evidence.summary()["retained_frames"] == 1
    with pytest.raises(LiveEnvironmentError, match="confirmed stopped"):
        env.save_trajectory_evidence(tmp_path/"active")
    assert not (tmp_path/"active").exists()
    env._halted = True
    archived = env.save_trajectory_evidence(tmp_path/"stopped")
    frame = archived["frames"][0]
    metadata = frame["metadata"]
    assert metadata["captured_at"] == info["observation_captured_at"]
    assert metadata["source_sequence_id"] == info["source_sequence_id"]
    assert metadata["source_sequence_id"] != info["action_source_sequence_id"]
    assert metadata["action"] == int(HCRAction.ACCELERATE)
    assert metadata["index"] == 0 and metadata["episode_id"] == env._episode
    from PIL import Image
    assert np.array_equal(np.asarray(Image.open(tmp_path/"stopped"/frame["file"])), pixels[90:386,64:600])


def test_logging_error_cannot_replace_real_transition(evidence_env):
    env, _, _, _ = evidence_env
    def fail(*args):
        raise OSError("do not persist arbitrary error contents")
    env._trajectory_evidence.record = fail
    _, reward, terminal, truncated, info = env.step(HCRAction.ACCELERATE)
    assert reward == 1.0 and not terminal and not truncated and info["action_accepted"]
    assert env._trajectory_record_errors == 1
    assert env.transport.releases == 0


def test_rejected_action_has_no_trajectory_frame(evidence_env):
    env, _, _, _ = evidence_env
    env.transport.bad_action = 2
    with pytest.raises(LiveEnvironmentError, match="acknowledged"):
        env.step(HCRAction.ACCELERATE)
    assert env._trajectory_evidence.summary()["retained_frames"] == 0
    assert env.transport.releases == 1


def test_deferred_distance_is_not_archived_as_a_trusted_measurement(evidence_env):
    env, _, snapshot, pixels = evidence_env
    sample = replace(snapshot(2, 100.0), diagnostic_pixels=pixels)
    env._record_trajectory_evidence(sample, HCRAction.COAST,
        {"reward_deferred":True,"distance_m":2.,"distance_confidence":1.})
    summary = env._trajectory_evidence.summary()
    assert summary["retained_frames"] == 0
    assert summary["counts"]["missing_or_invalid_distance"] == 1


def test_failed_release_cannot_authorize_archive_even_after_prior_halt(evidence_env, tmp_path):
    env, _, _, _ = evidence_env
    env._halted = env._diagnostic_export_ready = True
    env._close_release_failed = True
    with pytest.raises(LiveEnvironmentError, match="confirmed stopped"):
        env.save_trajectory_evidence(tmp_path/"failed-release")
    assert not (tmp_path/"failed-release").exists()


def test_disabled_archive_is_explicit_and_never_writes(clocked_env, tmp_path):
    env, _, _ = clocked_env
    result = env.save_trajectory_evidence(tmp_path/"disabled")
    assert result == {"available":False,"reason":"trajectory_evidence_disabled"}
    assert not (tmp_path/"disabled").exists()


def test_optional_configuration_is_validated_without_changing_other_settings(tmp_path):
    source = Path("configs/hcr-live-10hz-visual-v5.json")
    original = json.loads(source.read_text())
    candidate = {**original,"trajectory_evidence":{"enabled":True}}
    path = tmp_path/"candidate.json"
    path.write_text(json.dumps(candidate))
    loaded = read_configuration(path)
    assert {k:v for k,v in loaded.items() if k != "trajectory_evidence"} == original
    candidate["trajectory_evidence"]["max_bytes"] = 1024*1024*1024
    path.write_text(json.dumps(candidate))
    with pytest.raises(ValueError, match="budget"):
        read_configuration(path)


def test_launcher_exports_unique_collections_and_does_not_claim_learning(evidence_env, tmp_path, monkeypatch):
    spec=importlib.util.spec_from_file_location("trajectory_launcher",Path("scripts/hcr_monitor/launch_recovered_training.py"))
    launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
    env, _, _, _ = evidence_env
    env.step(HCRAction.ACCELERATE)
    env._halted = True
    monkeypatch.setattr(launcher,"_export_capture_diagnostics",lambda *a,**kw:{"available":True})
    records=[]
    for passed in [True,False]:
        launcher._record_collection_profile(tmp_path,env,{"passed":passed},gc_events=[],inference=[],
            image_copy=[],collections=records,diagnostic_errors=[])
    for index,record in enumerate(records):
        archive=record["trajectory_evidence"]
        assert Path(archive["manifest_file"]).is_file()
        assert Path(archive["directory"]).name == f"collection-{index:04d}"
        assert archive["training_status"] == "not_asserted_by_diagnostic_archive"
        assert archive["collection_passed"] is (index==0)
        assert archive["retained_frames"] == 1
    assert records[0]["trajectory_evidence"]["directory"] != records[1]["trajectory_evidence"]["directory"]


def test_launcher_image_export_failure_is_diagnostic(evidence_env, tmp_path, monkeypatch):
    spec=importlib.util.spec_from_file_location("trajectory_launcher_failure",Path("scripts/hcr_monitor/launch_recovered_training.py"))
    launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
    env, _, _, _ = evidence_env
    def fail(*args):
        raise OSError("private error contents")
    env.save_trajectory_evidence=fail
    monkeypatch.setattr(launcher,"_export_capture_diagnostics",lambda *a,**kw:{"available":False})
    record={"passed":False}
    launcher._record_collection_profile(tmp_path,env,record,gc_events=[],inference=[],image_copy=[],
        collections=[],diagnostic_errors=[])
    assert record["trajectory_evidence"] == {"available":False,"error_type":"OSError"}
    assert "private error" not in (tmp_path/"runtime-profile.json").read_text()


def test_failed_halt_archive_waits_for_confirmed_close(evidence_env, tmp_path):
    spec=importlib.util.spec_from_file_location("trajectory_launcher_cleanup",Path("scripts/hcr_monitor/launch_recovered_training.py"))
    launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
    env, _, _, _ = evidence_env
    env.step(HCRAction.ACCELERATE)
    records=[{"passed":False,"trajectory_evidence":{"available":False,"error_type":"RuntimeError"}}]
    env._closed=False
    launcher._record_final_trajectory_evidence(tmp_path,env,records)
    assert not (tmp_path/"trajectory-evidence-final.json").exists()
    env._closed=env._diagnostic_export_ready=True
    launcher._record_final_trajectory_evidence(tmp_path,env,records)
    report=json.loads((tmp_path/"trajectory-evidence-final.json").read_text())
    assert report["export_complete"] and report["retained_frames"] == 1
    assert report["collection_passed"] is False and report["collection_index"] == 0
    assert report["training_status"] == "not_asserted_by_diagnostic_archive"
    assert records[0]["trajectory_evidence"]["available"] is False


def test_final_archive_does_not_duplicate_successful_collection(evidence_env, tmp_path):
    spec=importlib.util.spec_from_file_location("trajectory_launcher_no_duplicate",Path("scripts/hcr_monitor/launch_recovered_training.py"))
    launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
    env, _, _, _ = evidence_env
    env._closed=env._diagnostic_export_ready=True
    launcher._record_final_trajectory_evidence(tmp_path,env,[{"trajectory_evidence":{"export_complete":True}}])
    assert not (tmp_path/"trajectory-evidence-final.json").exists()


def test_probe_archive_can_retain_failed_collection_after_release(evidence_env, tmp_path):
    spec=importlib.util.spec_from_file_location("trajectory_probe",Path("scripts/native_pipeline_probe.py"))
    probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)
    env, _, _, _ = evidence_env
    env.step(HCRAction.ACCELERATE)
    with pytest.raises(LiveEnvironmentError, match="confirmed stopped"):
        probe.export_trajectory_evidence(env,tmp_path/"too-early")
    env._closed=env._diagnostic_export_ready=True
    report=probe.export_trajectory_evidence(env,tmp_path/"released")
    assert report["export_complete"] and report["retained_frames"] == 1
    assert report["optimizer_updates"] == 0 and report["coverage_complete"] is False
