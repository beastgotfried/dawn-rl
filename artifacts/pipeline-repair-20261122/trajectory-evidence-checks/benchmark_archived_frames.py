"""Offline recorder checks using hash-bound archived native RGB frames.

No device, trainer, preview, authorization, or production configuration access.
Numeric state confidence was not retained by this old archive. The default
records that eligibility gap. An explicit calibration option re-derives state
confidence on the original pixels and labels it as a new offline measurement.
This never supplies retrospective historical confidence or live admission.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET = ROOT / "artifacts/vision-prototype-v2-20261122/native-validation-reserved"


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def ref(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return {"path": str(path.relative_to(ROOT)), "sha256": sha(raw), "bytes": len(raw)}


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def identity(row):
    return (row["stream_epoch"], row["sequence_id"], row["timestamp"], row["generation"], row["invalidations"])


def outcome_identity(row):
    return tuple(row[k] for k in ("outcome_stream_epoch", "outcome_source_sequence_id",
                                  "outcome_observation_captured_at", "outcome_observation_generation",
                                  "outcome_history_invalidations"))


def timing(values):
    values = sorted(values)
    def percentile(p):
        if not values:
            return None
        index = (len(values) - 1) * p
        lower = int(index)
        fraction = index - lower
        return values[lower] * (1 - fraction) + values[min(lower + 1, len(values) - 1)] * fraction
    return {"samples": len(values), "mean_ms": statistics.fmean(values) if values else None,
            "p50_ms": percentile(.5), "p95_ms": percentile(.95), "p99_ms": percentile(.99),
            "max_ms": max(values) if values else None}


def load_pixels(path):
    with Image.open(path) as image:
        require(image.mode == "RGB" and image.size == (1200, 540), "Not original native RGB1200x540")
        pixels = np.array(image, copy=True)
    require(pixels.shape == (540, 1200, 3) and pixels.dtype == np.uint8, "Unexpected native pixel array")
    pixels.flags.writeable = False
    return pixels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recompute-state", type=Path,
                        help="Explicit calibration for new offline state measurements; never historical confidence")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--pin-first-tilt-window", action="store_true",
                        help="Exercise optional diagnostic pinning; never a reward or contact claim")
    args = parser.parse_args()
    require(1 <= args.iterations <= 20, "Benchmark iterations must be1..20")
    dataset = args.dataset.resolve()
    out = args.output.resolve()
    require(not out.exists(), "Use an absent benchmark output directory")
    events_path, report_path = dataset / "event-images.json", dataset / "report.json"
    events, archive = json.loads(events_path.read_text()), json.loads(report_path.read_text())
    require(isinstance(events, list) and events, "Archived frame manifest is empty")
    require(archive["scope"] == "native_visual_rewards_no_learning", "Unknown source lineage")
    require(archive.get("optimizer_updates") == 0, "Expected diagnostic source archive")
    transitions = defaultdict(list)
    for cycle_index, cycle in enumerate(archive["cycles"]):
        for row in cycle["transitions"]:
            transitions[outcome_identity(row)].append((cycle_index, row))
    bound_sources = [ref(events_path), ref(report_path), ref(Path(__file__)),
                     ref(ROOT / "src/dawn_rl/trajectory_evidence.py")]
    from dawn_rl.trajectory_evidence import TrajectoryEvidenceConfig, TrajectoryEvidenceRecorder
    from dawn_rl import trajectory_evidence
    vision = None
    rederived_refs = []
    if args.recompute_state is not None:
        from dawn_rl.race_vision import RaceCalibration, RaceVision
        from dawn_rl import race_vision
        calibration = args.recompute_state.resolve()
        vision = RaceVision(RaceCalibration.load(calibration))
        rederived_refs = [ref(calibration), ref(Path(race_vision.__file__))]
    # Broad regions are exclusively a benchmark override, not an operating
    # recommendation or modification of the recorder's default target regions.
    config = TrajectoryEvidenceConfig(enabled=True, regions=((0.0, 10000.0),),
                                      pin_first_tilt_window=args.pin_first_tilt_window)
    disabled_config = TrajectoryEvidenceConfig(enabled=False, regions=config.regions)
    missing, exclusions, entries, checks = Counter(), Counter(), [], []
    groups = defaultdict(list)
    seen = set()
    for event_index, original in enumerate(events):
        key = identity(original)
        require(key not in seen, "Duplicate archived frame identity")
        seen.add(key)
        image_path = (ROOT / original["image"]).resolve()
        require(image_path.is_relative_to(dataset), "Archived PNG path leaves the selected dataset")
        image_ref = ref(image_path)
        require(image_ref["sha256"] == original["image_sha256"], "Archived native PNG hash differs")
        pixels = load_pixels(image_path)
        matches = transitions.get(key, [])
        require(len(matches) == 1, "Archived PNG has no unique exact transition binding")
        cycle_index, transition = matches[0]
        require(transition.get("distance_m") == original.get("distance_m"), "Bound distance disagrees")
        require(transition.get("body_angle_deg") == original.get("body_angle_deg"), "Bound pitch disagrees")
        metadata = {
            "captured_at": original["timestamp"], "source_sequence_id": original["sequence_id"],
            "stream_epoch": original["stream_epoch"], "observation_generation": original["generation"],
            "history_invalidations": original["invalidations"], "state": original["state"],
            "distance_m": original.get("distance_m"), "episode_id": original["episode_id"],
            "policy_version": transition["policy_version"], "index": transition["index"],
            "action": transition["action"], "body_angle_deg": original.get("body_angle_deg"),
        }
        # Confidence is joined only by the full source identity including time.
        if number(transition.get("distance_confidence")):
            metadata["distance_confidence"] = transition["distance_confidence"]
        else:
            missing["distance_confidence"] += 1
        state_confidence = original.get("state_confidence", transition.get("state_confidence"))
        if number(state_confidence):
            metadata["state_confidence"] = state_confidence
        else:
            missing["state_confidence"] += 1
        rederived = None
        if vision is not None:
            reading = vision.analyze(pixels)
            rederived = {"state": reading.state, "state_confidence": reading.state_confidence,
                         "distance_m": reading.distance_m, "distance_confidence": reading.confidence,
                         "scope": "New offline measurements on exact archived PNG pixels; not retained historical metadata"}
            if reading.state == original["state"]:
                metadata["state_confidence"] = reading.state_confidence
        reasons = []
        if original.get("state_confident") is not True:
            reasons.append("archived_state_not_confident")
        if original.get("progress_deferred") is not False or transition.get("reward_deferred") is not False:
            reasons.append("archived_distance_deferred")
        if original.get("visual_reward_suppressed") is not None:
            reasons.append("archived_visual_reward_suppressed")
        if rederived is not None and rederived["state"] != original["state"]:
            reasons.append("offline_state_disagrees_with_archive")
        for field in ("state_confidence", "distance_confidence"):
            if not number(metadata.get(field)):
                reasons.append("missing_numeric_" + field)
            elif metadata[field] < .9:
                reasons.append("low_" + field)
        if not number(metadata.get("distance_m")):
            reasons.append("missing_distance")
        if reasons:
            exclusions.update(reasons)
        entry = {"event_image_index": event_index, "image": image_ref, "source_identity": list(key),
                 "source_geometry": [1200, 540], "original_metadata": original,
                 "transition_join": {"cycle_index": cycle_index, "index": transition["index"],
                                     "policy_version": transition["policy_version"],
                                     "distance_confidence": transition.get("distance_confidence")},
                 "recorder_metadata": metadata, "offline_rederived": rederived,
                 "eligibility_exclusions": reasons}
        entries.append(entry)
        groups[(original["episode_id"], original["stream_epoch"])].append(entry)
    out.mkdir(parents=True)
    timings = defaultdict(list)
    cycles = []
    exports = []
    exported_frames = 0
    for iteration in range(args.iterations):
        for context, group_entries in sorted(groups.items()):
            recorder = TrajectoryEvidenceRecorder(config)
            disabled = TrajectoryEvidenceRecorder(disabled_config)
            for entry in group_entries:
                pixels = load_pixels(ROOT / entry["image"]["path"])
                original_pixel_hash = sha(pixels.tobytes())
                # Do not fill missing source fields. The strict path submits
                # genuine incomplete metadata and measures its rejection only.
                metadata = dict(entry["recorder_metadata"])
                if entry["eligibility_exclusions"]:
                    # Existing source-state/missing confidence guards remain
                    # visible; do not benchmark an invalid frame as eligible.
                    metadata.pop("state_confidence", None)
                previous = recorder.summary()["counts"].get("sampled", 0)
                wall = time.perf_counter_ns()
                cpu = time.thread_time_ns()
                recorder.record(pixels, metadata)
                cpu_ms = (time.thread_time_ns() - cpu) / 1e6
                wall_ms = (time.perf_counter_ns() - wall) / 1e6
                sampled = recorder.summary()["counts"].get("sampled", 0) > previous
                category = "selected_crop_copy" if sampled else "skipped_or_ineligible"
                timings["record_wall_ms"].append(wall_ms)
                timings["record_calling_thread_cpu_ms"].append(cpu_ms)
                timings[category + "_wall_ms"].append(wall_ms)
                wall = time.perf_counter_ns()
                disabled.record(pixels, metadata)
                timings["disabled_record_wall_ms"].append((time.perf_counter_ns() - wall) / 1e6)
                require(sha(pixels.tobytes()) == original_pixel_hash and not pixels.flags.writeable,
                        "Recorder altered caller-owned archived pixels")
            summary = recorder.summary()
            cycles.append({"iteration": iteration, "episode_id": context[0], "stream_epoch": context[1],
                           "input_frames": len(group_entries), "summary": summary})
            if iteration != 0:
                continue
            destination = out / f"export-episode-{context[0]}-epoch-{context[1]}"
            wall = time.perf_counter_ns()
            exported = recorder.export(destination, stopped=True)
            export_ms = (time.perf_counter_ns() - wall) / 1e6
            timings["export_wall_ms"].append(export_ms)
            require(exported["retained_frames"] == len(exported["frames"]), "Export frame count disagrees")
            by_sequence = {e["recorder_metadata"]["source_sequence_id"]: e for e in group_entries}
            x0, y0, x1, y1 = exported["crop_xyxy"]
            for frame in exported["frames"]:
                archived = by_sequence[frame["metadata"]["source_sequence_id"]]
                require(frame["metadata"] == archived["recorder_metadata"], "Export source metadata changed")
                pixels = load_pixels(ROOT / archived["image"]["path"])
                expected = np.array(pixels[y0:y1, x0:x1], copy=True)
                png = (destination / frame["file"]).read_bytes()
                require(sha(png) == frame["png_sha256"], "Exported PNG bytes differ from manifest")
                require(sha(expected.tobytes()) == frame["crop_rgb_sha256"], "Retained crop array differs from source pixels")
                with Image.open(io.BytesIO(png)) as image:
                    decoded = np.array(image, copy=True)
                require(np.array_equal(decoded, expected), "PNG crop is not exact unscaled source crop")
                independent_png = io.BytesIO()
                Image.fromarray(expected).save(independent_png, format="PNG")
                require(independent_png.getvalue() == png, "PNG bytes differ from independent exact-crop encoding")
                exported_frames += 1
            exports.append({"episode_id": context[0], "stream_epoch": context[1], "export_wall_ms": export_ms,
                            "manifest": ref(destination / "manifest.json"), "verified_exact_crops": len(exported["frames"])})
    for source in [*bound_sources, *rederived_refs]:
        require(ref(ROOT / source["path"])["sha256"] == source["sha256"],
                "Benchmark source changed during execution: " + source["path"])
    source_snapshots = []
    for source in bound_sources:
        if source["path"].endswith(("trajectory_evidence.py", "benchmark_archived_frames.py")):
            snapshot = out / ("source-" + Path(source["path"]).name)
            snapshot.write_bytes((ROOT / source["path"]).read_bytes())
            source_snapshots.append(ref(snapshot))
    result = {
        "schema_version": 1, "kind": "offline_archived_native_frame_recorder_benchmark",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "explicit_offline_state_recomputation" if vision else "strict_original_metadata",
        "dataset": {"path": str(dataset.relative_to(ROOT)), "archive_started_at_utc": archive.get("started_at_utc"),
                    "archive_reported_passed": archive.get("passed"), "event_image_count": len(events),
                    "png_hashes_verified": len(entries), "unique_exact_transition_joins": len(entries),
                    "source_geometry_rgb": [1200, 540, 3], "original_missing_numeric_fields": dict(missing),
                    "eligible_input_frames": sum(not e["eligibility_exclusions"] for e in entries),
                    "eligibility_exclusions": dict(exclusions), "archive_frame_selection": "Sparse event-triggered images; not a continuous source recording"},
        "source_evidence": [*bound_sources, *rederived_refs],
        "preserved_source_snapshots": source_snapshots,
        "benchmark_config": {"enabled": config.enabled, "sample_hz": config.sample_hz,
                             "max_bytes": config.max_bytes, "regions": config.regions,
                             "pin_first_tilt_window": config.pin_first_tilt_window,
                             "pin_window_seconds": config.pin_window_seconds,
                             "pin_abs_angle_deg": config.pin_abs_angle_deg,
                             "region_override_scope": "Broad0..10000m coverage benchmark, explicitly different from default operating regions"},
        "iterations": args.iterations,
        "timing": {name: timing(values) for name, values in timings.items()},
        "integrity": {"checks_passed": True, "input_buffers_unchanged": True,
                      "exported_exact_crop_count": exported_frames,
                      "lossless_decoded_png_equals_source_crop": exported_frames > 0,
                      "png_bytes_match_manifest_and_independent_encoding": exported_frames > 0,
                      "sample_copy_benchmark_available": exported_frames > 0},
        "status": "offline_checks_passed_no_native_admission" if exported_frames else "insufficient_historical_eligibility_metadata_no_sample_copy_benchmark",
        "exports": exports, "cycles": cycles,
        "limitations": ["No live native pipeline, lease, frame-age or scheduling admission is established by this isolated benchmark.",
                        "PNG decode, metadata join, optional state inference, hashing and correctness checks occur outside record() timing.",
                        "Repeated offline calls use decoded warm frames without simultaneous live pipeline contention; long-run scheduling tails remain unmeasured.",
                        "Export encoding/disk timing is measured separately with caller-asserted stopped=True; no device operation occurs.",
                        "Wall minus calling-thread CPU is not evidence of a specific host/producer/transport cause.",
                        "These older frames do not cover run026/027 target trajectories and do not validate a reward or contact estimator.",
                        "Numeric state confidence missing from the archive is never filled by treating state_confident=true as1.0."]}
    (out / "dataset-provenance.json").write_text(json.dumps({"entries": entries}, indent=2, allow_nan=False) + "\n")
    result["dataset_provenance"] = ref(out / "dataset-provenance.json")
    (out / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = ["# Archived native-frame recorder check", "", f"Mode: {result['mode']}.",
             f"Status: {result['status']}.", "",
             f"Verified {len(entries)} source PNG hashes and exact transition joins; all source images are unscaled RGB1200×540.",
             f"Historical missing numeric fields: {dict(missing)}. Eligible inputs: {result['dataset']['eligible_input_frames']}.",
             f"Verified {exported_frames} exported crops against original arrays, decoded PNG pixels, manifest hashes and independently encoded PNG bytes.", "",
             "| Operation | Samples | Mean ms | p95 ms | Maximum ms |", "|---|---:|---:|---:|---:|"]
    for name, values in result["timing"].items():
        def fmt(v): return "unavailable" if v is None else f"{v:.6f}"
        lines.append(f"| {name} | {values['samples']} | {fmt(values['mean_ms'])} | {fmt(values['p95_ms'])} | {fmt(values['max_ms'])} |")
    lines += ["", *["- " + text for text in result["limitations"]]]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"report": str((out / "report.json").relative_to(ROOT)), "status": result["status"],
                      "eligible_inputs": result["dataset"]["eligible_input_frames"], "exact_crops": exported_frames,
                      "record_wall": result["timing"]["record_wall_ms"]}, indent=2))


if __name__ == "__main__":
    main()
