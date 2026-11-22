"""Small offline synthetic adversarial checks, never native evidence or admission."""
from __future__ import annotations

from collections import defaultdict
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

from PIL import Image

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "audit_native_trajectory_archive.py"
spec = importlib.util.spec_from_file_location("trajectory_auditor", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def fixture(folder):
    config = {"trajectory_evidence": {"enabled": True, "sample_hz": 5.0,
        "pin_first_tilt_window": True, "pin_window_seconds": 2.0, "pin_abs_angle_deg": 45.0,
        "regions": [[0.0, 30.0], [120.0, 180.0], [500.0, 550.0]], "max_bytes": 100663296}}
    frames, rows, perception, regions = [], [], defaultdict(list), []
    for index, distance in enumerate((10.0, 150.0, 517.0)):
        path = folder / f"frame-{index+1:06d}.png"
        image = Image.new("RGB", audit.CROP_SIZE, (index+17, 47, 89))
        image.save(path)
        metadata = {"stream_epoch": 0, "source_sequence_id": index*6+100,
                    "captured_at": 100.0+index/10, "observation_generation": 1,
                    "history_invalidations": 0, "action": 1, "index": index,
                    "state": "gameplay", "state_confidence": .95, "distance_m": distance,
                    "distance_confidence": .97, "body_angle_deg": 1.0, "episode_id": 1}
        frames.append({"file": path.name, "metadata": metadata, "region_index": index,
                       "recorder_ordinal": index+1, "recorder_continuity_segment": 0,
                       "retention": "rolling_tail", "png_sha256": audit.digest(path),
                       "crop_rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest()})
        row = {target: metadata[source] for target, source in zip(audit.OUTCOME_FIELDS, audit.IDENTITY_FIELDS)}
        row.update(index=index, action=1, distance_m=distance, distance_confidence=.97,
                   body_angle_deg=1.0, rollout_index=0, policy_version=244)
        rows.append(row)
        perception[audit.metadata_key(metadata)].append({k: metadata[k] for k in
                ("state", "state_confidence", "distance_m", "distance_confidence")})
        regions.append({"index": index, "distance_bounds_m_inclusive": config["trajectory_evidence"]["regions"][index],
                        "retained_frames": 1, "rolling_tail_frames": 1, "pinned_frames": 0,
                        "capacity_frames": 70, "pin_capacity_frames": 35,
                        "counts": {"eligible_calls": 1, "sampled": 1},
                        "pin": {"status": "not_triggered", "triggered": False,
                            "pre_window_omitted_capacity": 0, "post_window_omitted_capacity": 0,
                            "trigger_frame_retained": False, "capacity_truncated": False,
                            "post_window_observation_finished": False, "interrupted_at_export": False}})
    manifest = {"kind": "bounded_source_scene_crops", "enabled": True, "export_complete": True,
                "native_shape_hwc": audit.NATIVE_SHAPE, "crop_xyxy": audit.CROP_XYXY,
                "coverage_complete": False, "periodic_sample_hz_upper_bound": 5.0,
                "pin_first_tilt_window": True, "pin_window_seconds_each_side": 2.0,
                "pin_abs_angle_deg": 45.0, "retained_frames": 3,
                "retained_crop_bytes": 3*audit.CROP_BYTES, "high_water_crop_bytes": 3*audit.CROP_BYTES,
                "max_owned_crop_bytes": 100663296, "counts": {"observed_calls": 3, "sampled": 3},
                "regions": regions, "frames": frames}
    return manifest, rows, perception, config


def main():
    cases = []
    with tempfile.TemporaryDirectory(prefix="synthetic-contract-", dir=HERE) as temporary:
        folder = Path(temporary)
        original = fixture(folder)

        def run(name, mutate=None, expected_error=None, expected_missing=0):
            manifest, rows, perception, config = copy.deepcopy(original)
            if mutate:
                mutate(manifest, rows, perception, config)
            checks = audit.Checks()
            result = audit.audit_manifest(manifest, folder, rows, perception, config, checks.check)
            if expected_error:
                passed = checks.errors[expected_error] > 0
            else:
                passed = not checks.errors and result["perception_corroboration"]["missing_frames"] == expected_missing
            cases.append({"case": name, "passed": passed, "expected_error": expected_error,
                          "actual_errors": dict(checks.errors), "missing_perception_frames": result["perception_corroboration"]["missing_frames"]})
            if not passed:
                raise AssertionError(cases[-1])

        run("exact_synthetic_archive")

        def late_terminal(manifest, rows, perception, config):
            row = rows[-1]
            row["pre_terminal_visual_reward_evidence"] = copy.deepcopy(row)
            row["late_terminal"] = True
            row["outcome_source_sequence_id"] += 6
            row["outcome_observation_captured_at"] += .1
            row["outcome_observation_generation"] += 1
            row["distance_m"] = None
            row["distance_confidence"] = 0.0
            row["body_angle_deg"] = None
        run("exact_pre_terminal_gameplay_join", late_terminal)
        run("bounded_trace_missing_is_coverage_gap", lambda m,r,p,c: p.clear(), expected_missing=3)
        run("wrong_action_rejected", lambda m,r,p,c: m["frames"][0]["metadata"].update(action=2),
            "exact_action_index_distance_pose_join")
        run("wrong_index_rejected", lambda m,r,p,c: m["frames"][0]["metadata"].update(index=2),
            "exact_action_index_distance_pose_join")
        run("wrong_distance_rejected", lambda m,r,p,c: m["frames"][0]["metadata"].update(distance_m=11.0),
            "exact_action_index_distance_pose_join")
        run("wrong_generation_rejected", lambda m,r,p,c: m["frames"][0]["metadata"].update(observation_generation=99),
            "unique_exact_transition_join")
        run("duplicate_join_rejected", lambda m,r,p,c: r.append(copy.deepcopy(r[0])), "unique_exact_transition_join")
        run("wrong_png_hash_rejected", lambda m,r,p,c: m["frames"][0].update(png_sha256="0"*64), "exact_png_sha256")
        run("wrong_raw_hash_rejected", lambda m,r,p,c: m["frames"][0].update(crop_rgb_sha256="0"*64), "exact_decoded_rgb_sha256")
        run("wrong_geometry_rejected", lambda m,r,p,c: m.update(crop_xyxy=[0,0,536,296]), "exact_scene_crop_geometry")
        run("copy_error_rejected", lambda m,r,p,c: m["counts"].update(copy_allocation_failed=1), "zero_recorder_data_or_copy_errors")
        run("unfinalized_pin_rejected", lambda m,r,p,c: m["regions"][0]["pin"].update(status="collecting"), "explicit_final_pin_status")
        run("different_numeric_confidence_rejected", lambda m,r,p,c: m["frames"][0]["metadata"].update(state_confidence=.99),
            "exact_perception_state_distance_confidence")
        run("missing_numeric_confidence_rejected", lambda m,r,p,c: m["frames"][0]["metadata"].pop("state_confidence"),
            "eligible_measured_gameplay")
    report = {"kind": "offline_synthetic_auditor_contract_checks", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
              "passed": all(c["passed"] for c in cases), "cases": cases,
              "auditor_sha256": audit.digest(SCRIPT), "contract_script_sha256": audit.digest(__file__),
              "scope": "Synthetic metadata and solid-color PNGs check offline auditor behavior only. No device, native timing, policy learning, or hill evidence."}
    path = HERE / "archive-auditor-contract-checks.json"
    path.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({"passed": report["passed"], "cases": len(cases), "report": str(path.relative_to(audit.ROOT))}))


if __name__ == "__main__":
    main()
