"""Offline audit of a completed, evidence-enabled native no-learning canary.

Does not connect to the device, load Torch, read authorization, or modify the
canary. Run the separate native/reward auditor first. Timing admission, archive
integrity and target-hill coverage remain separate conclusions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = Path(__file__).resolve().parent
NATIVE_SHAPE = [540, 1200, 3]
CROP_XYXY = [64, 90, 600, 386]
CROP_SIZE = (536, 296)
CROP_BYTES = 536 * 296 * 3
IDENTITY_FIELDS = ("stream_epoch", "source_sequence_id", "captured_at",
                   "observation_generation", "history_invalidations")
OUTCOME_FIELDS = ("outcome_stream_epoch", "outcome_source_sequence_id",
                  "outcome_observation_captured_at", "outcome_observation_generation",
                  "outcome_history_invalidations")
PIN_STATUSES = {"disabled", "not_triggered", "window_elapsed", "interrupted",
                "capacity_unavailable", "incomplete_at_export"}
ERROR_COUNTERS = {"copy_allocation_failed", "unsupported_pixels", "invalid_metadata",
                  "invalid_source_identity", "invalid_source_time", "invalid_optional_metadata",
                  "nonmonotonic_source"}


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def nonnegative_integer(value):
    return type(value) is int and value >= 0


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference(path):
    path = Path(path).resolve()
    return {"path": str(path.relative_to(ROOT)), "sha256": digest(path),
            "bytes": path.stat().st_size}


def resolve_root(value):
    path = Path(value)
    path = (path if path.is_absolute() else ROOT / path).resolve()
    path.relative_to(ROOT)
    return path


def read_json(path):
    return json.loads(Path(path).read_text())


def outcome_key(row):
    return tuple(row.get(name) for name in OUTCOME_FIELDS)


def metadata_key(row):
    return tuple(row.get(name) for name in IDENTITY_FIELDS)


def transition_index(rows):
    """Keep both real gameplay outcome and later terminal extension identities."""
    index = defaultdict(list)
    for row in rows:
        index[outcome_key(row)].append((row, row, "outcome"))
        preceding = row.get("pre_terminal_visual_reward_evidence")
        if row.get("late_terminal") is True and isinstance(preceding, dict):
            index[outcome_key(preceding)].append((row, preceding, "pre_terminal_gameplay"))
    return index


class Checks:
    def __init__(self):
        self.errors = Counter()
        self.examples = []

    def check(self, condition, name, **context):
        if not condition:
            self.errors[name] += 1
            if len(self.examples) < 50:
                self.examples.append({"check": name, **context})
        return bool(condition)

    def result(self):
        return {"passed": not self.errors, "error_count": sum(self.errors.values()),
                "error_counts": dict(self.errors), "error_examples": self.examples}


def audit_manifest(manifest, folder, rows, perception, config, check):
    """Independently inspect bytes and exact scalar joins; no recorder imports."""
    frames = manifest.get("frames", [])
    settings = config["trajectory_evidence"]
    regions = manifest.get("regions", [])
    check(manifest.get("kind") == "bounded_source_scene_crops"
          and manifest.get("enabled") is True and manifest.get("export_complete") is True,
          "complete_enabled_archive")
    check(manifest.get("native_shape_hwc") == NATIVE_SHAPE
          and manifest.get("crop_xyxy") == CROP_XYXY, "exact_scene_crop_geometry")
    check(manifest.get("coverage_complete") is False, "honest_bounded_coverage")
    check(manifest.get("periodic_sample_hz_upper_bound") == settings["sample_hz"]
          and manifest.get("pin_first_tilt_window") == settings["pin_first_tilt_window"]
          and manifest.get("pin_window_seconds_each_side") == settings["pin_window_seconds"]
          and manifest.get("pin_abs_angle_deg") == settings["pin_abs_angle_deg"],
          "exact_acquisition_configuration")
    check(manifest.get("retained_frames") == len(frames)
          and manifest.get("retained_crop_bytes") == len(frames)*CROP_BYTES,
          "archive_count_and_byte_arithmetic")
    retained, peak, budget = (manifest.get(k) for k in
                             ("retained_crop_bytes", "high_water_crop_bytes", "max_owned_crop_bytes"))
    check(all(nonnegative_integer(v) for v in (retained, peak, budget))
          and retained <= peak <= budget == settings["max_bytes"] <= 96*1024*1024,
          "owned_crop_memory_bound")
    counts = manifest.get("counts", {})
    check(all(nonnegative_integer(v) for v in counts.values()), "integer_recorder_counters")
    check(counts.get("observed_calls") == len(rows), "one_logger_observation_per_executed_transition")
    check(not any(counts.get(k, 0) for k in ERROR_COUNTERS), "zero_recorder_data_or_copy_errors")
    check(counts.get("sampled", 0)-counts.get("evicted", 0) == len(frames),
          "sampled_evicted_retained_arithmetic")
    check(len(regions) == len(settings["regions"]), "configured_region_count")
    index = transition_index(rows)
    ordinals, keys, names, png_refs, joins, seen_regions = set(), set(), set(), [], [], defaultdict(list)
    perception_gaps, perception_corroborated = [], 0
    previous_ordinal = 0
    for frame in frames:
        name, metadata = frame.get("file"), frame.get("metadata", {})
        context = {"frame": name}
        valid_name = isinstance(name, str) and Path(name).name == name and name.endswith(".png")
        if not check(valid_name, "local_png_filename", **context):
            continue
        ordinal, region_id = frame.get("recorder_ordinal"), frame.get("region_index")
        check(nonnegative_integer(ordinal) and ordinal > previous_ordinal
              and ordinal not in ordinals, "strict_unique_recorder_ordinal", **context)
        if nonnegative_integer(ordinal):
            previous_ordinal = ordinal
        ordinals.add(ordinal)
        check(name not in names, "unique_png_filename", **context)
        names.add(name)
        check(nonnegative_integer(frame.get("recorder_continuity_segment")),
              "explicit_continuity_segment", **context)
        key = metadata_key(metadata)
        check(key not in keys, "unique_retained_source_identity", **context)
        keys.add(key)
        check(all(nonnegative_integer(metadata.get(k)) for k in IDENTITY_FIELDS if k != "captured_at")
              and number(metadata.get("captured_at")) and metadata["captured_at"] >= 0,
              "complete_exact_source_identity", **context)
        check(metadata.get("state") == "gameplay"
              and all(number(metadata.get(k)) and .9 <= metadata[k] <= 1
                      for k in ("state_confidence", "distance_confidence"))
              and number(metadata.get("distance_m")) and metadata["distance_m"] >= 0,
              "eligible_measured_gameplay", **context)
        matches = index.get(key, [])
        if check(len(matches) == 1, "unique_exact_transition_join", **context):
            row, outcome, kind = matches[0]
            check(metadata.get("index") == row.get("index")
                  and metadata.get("action") == row.get("action")
                  and metadata.get("distance_m") == outcome.get("distance_m")
                  and metadata.get("body_angle_deg") == outcome.get("body_angle_deg"),
                  "exact_action_index_distance_pose_join", **context)
            if "distance_confidence" in outcome:
                check(metadata.get("distance_confidence") == outcome["distance_confidence"],
                      "exact_transition_distance_confidence", **context)
            if metadata.get("policy_version") is not None:
                check(metadata["policy_version"] == row.get("policy_version"),
                      "exact_optional_policy_identity", **context)
            joins.append({"file": name, "rollout_index": row.get("rollout_index"),
                          "index": row.get("index"), "policy_version": row.get("policy_version"),
                          "join_kind": kind, "source_identity": list(key),
                          "action": row.get("action"), "distance_m": outcome.get("distance_m")})
        observations = perception.get(key, [])
        if not observations:
            perception_gaps.append({"file": name, "source_identity": list(key),
                                    "reason": "exact_source_identity_absent_from_bounded_perception_trace"})
        elif check(len(observations) == 1, "unique_perception_confidence_join", **context):
            observation = observations[0]
            check(all(metadata.get(k) == observation.get(k) for k in
                      ("state", "state_confidence", "distance_m", "distance_confidence")),
                  "exact_perception_state_distance_confidence", **context)
            perception_corroborated += 1
        valid_region = nonnegative_integer(region_id) and region_id < len(regions)
        if check(valid_region, "valid_region_index", **context):
            bounds = regions[region_id].get("distance_bounds_m_inclusive", [])
            check(len(bounds) == 2 and number(metadata.get("distance_m"))
                  and bounds[0] <= metadata["distance_m"] <= bounds[1], "crop_inside_region", **context)
            seen_regions[region_id].append(frame)
        check(frame.get("retention") in ("rolling_tail", "first_tilt_window"),
              "explicit_retention_kind", **context)
        image_path = (folder / name).resolve()
        check(image_path.parent == folder.resolve(), "png_within_archive", **context)
        if not check(image_path.is_file(), "png_exists", **context):
            continue
        check(digest(image_path) == frame.get("png_sha256"), "exact_png_sha256", **context)
        try:
            with Image.open(image_path) as image:
                check(image.format == "PNG" and image.mode == "RGB" and image.size == CROP_SIZE,
                      "unscaled_rgb_png_geometry", **context)
                pixels = image.tobytes()
            check(len(pixels) == CROP_BYTES
                  and hashlib.sha256(pixels).hexdigest() == frame.get("crop_rgb_sha256"),
                  "exact_decoded_rgb_sha256", **context)
        except (OSError, ValueError):
            check(False, "png_decode_failure", **context)
        png_refs.append(reference(image_path))
    check({p.name for p in folder.glob("*.png")} == names, "no_unmanifested_pngs")
    coverage = []
    for i, region in enumerate(regions):
        region_frames = seen_regions[i]
        pinned = [f for f in region_frames if f.get("retention") == "first_tilt_window"]
        pin = region.get("pin", {})
        check(region.get("index") == i and region.get("distance_bounds_m_inclusive") == settings["regions"][i],
              "exact_region_configuration", region=i)
        check(region.get("retained_frames") == len(region_frames)
              and region.get("pinned_frames") == len(pinned)
              and region.get("rolling_tail_frames") == len(region_frames)-len(pinned)
              and len(region_frames) <= region.get("capacity_frames", -1)
              and len(pinned) <= region.get("pin_capacity_frames", -1), "region_count_capacity", region=i)
        check(pin.get("status") in PIN_STATUSES and type(pin.get("triggered")) is bool,
              "explicit_final_pin_status", region=i)
        check(all(nonnegative_integer(pin.get(k)) for k in
                  ("pre_window_omitted_capacity", "post_window_omitted_capacity"))
              and all(type(pin.get(k)) is bool for k in
                      ("capacity_truncated", "post_window_observation_finished", "interrupted_at_export")),
              "explicit_pin_coverage_and_omissions", region=i)
        if pin.get("triggered"):
            check(all(number(pin.get(k)) for k in ("trigger_captured_at", "requested_pre_start_captured_at",
                      "requested_post_end_captured_at")) and pin.get("status") not in ("disabled", "not_triggered"),
                  "explicit_trigger_window", region=i)
            triggers = [f for f in pinned if f["metadata"]["captured_at"] == pin.get("trigger_captured_at")
                        and f["metadata"]["source_sequence_id"] == pin.get("trigger_source_sequence_id")]
            check(pin.get("trigger_frame_retained") is bool(triggers)
                  and len(triggers) <= 1, "honest_trigger_frame_retention", region=i)
            stamp = pin.get("trigger_captured_at")
            if number(stamp):
                check(pin.get("requested_pre_start_captured_at") == stamp-settings["pin_window_seconds"]
                      and pin.get("requested_post_end_captured_at") == stamp+settings["pin_window_seconds"],
                      "exact_requested_pin_time_window", region=i)
            for trigger in triggers:
                angle = trigger["metadata"].get("body_angle_deg")
                check(number(angle) and angle == pin.get("trigger_body_angle_deg")
                      and abs(angle) >= settings["pin_abs_angle_deg"], "exact_eligible_tilt_trigger", region=i)
            for frame in pinned:
                check(pin.get("requested_pre_start_captured_at", math.inf)
                      <= frame["metadata"]["captured_at"] <= pin.get("requested_post_end_captured_at", -math.inf)
                      and frame.get("recorder_continuity_segment") == pin.get("recorder_continuity_segment"),
                      "pinned_frame_inside_same_contiguous_window", region=i, frame=frame["file"])
        else:
            check(not pinned, "no_pinned_frames_without_trigger", region=i)
        distances = [f["metadata"]["distance_m"] for f in region_frames]
        stamps = [f["metadata"]["captured_at"] for f in pinned]
        coverage.append({"region_index": i, "distance_bounds_m_inclusive": region.get("distance_bounds_m_inclusive"),
                         "retained_frames": len(region_frames), "pinned_frames": len(pinned),
                         "measured_distance_min_m": min(distances, default=None),
                         "measured_distance_max_m": max(distances, default=None),
                         "pinned_first_captured_at": min(stamps, default=None),
                         "pinned_last_captured_at": max(stamps, default=None),
                         "pin": pin, "counts": region.get("counts", {}),
                         "coverage_complete": False})
    return {"frames": len(frames), "exact_transition_joins": len(joins), "joins": joins,
            "image_evidence": png_refs, "regions": coverage, "recorder_counts": counts,
            "perception_corroboration": {"matched_frames": perception_corroborated,
                "missing_frames": len(perception_gaps), "missing": perception_gaps,
                "scope": "Missing rows are bounded-trace coverage gaps, not invented confidence or automatic invalid-input conclusions."}}


def audit_native_summary(path, canary, required_paths, report, check):
    if not check(path.is_file(), "independent_native_summary_exists"):
        return {"passed": False, "status": "not_evaluated"}
    summary = read_json(path)
    check(summary.get("kind") == "independent_native_v2_canary_audit"
          and resolve_root(summary["canary"]) == canary, "native_summary_canary_identity")
    check(summary.get("passed") is True and summary.get("error_count") == 0,
          "independent_native_checks_passed")
    check(summary.get("initial_counters") == report.get("initial_counters")
          and summary.get("final_counters") == report.get("final_counters")
          and summary.get("expected_action_lease_seconds") == .25, "native_summary_counter_lease_identity")
    bound = set()
    for item in summary.get("evidence", []):
        path_item = resolve_root(item["path"])
        # Read only known report/config/transition/checkpoint/calibration evidence.
        if check(path_item in required_paths, "native_summary_known_evidence_path"):
            check(reference(path_item) == item, "native_summary_exact_evidence_hash")
            bound.add(path_item)
    check(bound == required_paths, "native_summary_all_required_evidence_bound")
    for name, expected in summary.get("audit_source_sha256", {}).items():
        source = resolve_root(name)
        check(source.suffix == ".py" and digest(source) == expected, "native_auditor_source_unchanged")
    reward_ref = summary.get("reward_audit", {})
    reward_path = canary / "independent-reward-audit.json"
    check(reward_path.is_file() and reference(reward_path) == reward_ref, "reward_replay_hash_bound")
    reward = read_json(reward_path)
    check(reward.get("passed") is True and reward.get("fully_verified") is True,
          "independent_reward_fully_verified")
    return {"passed": summary.get("passed"), "summary": reference(path),
            "reward": reference(reward_path), "episodes": summary.get("episodes"),
            "scope": summary.get("scope"), "limitations": summary.get("limitations")}


def audit(canary):
    acquisition, native = Checks(), Checks()
    check = acquisition.check
    report_path, config_path = canary / "report.json", canary / "configuration.json"
    report, config = read_json(report_path), read_json(config_path)
    if not report.get("completed_at_utc") or "final_counters" not in report:
        raise ValueError("Canary is not final; wait for independent confirmation of process exit")
    check(report.get("kind") == "native_pipeline_no_learning", "native_no_learning_scope")
    check(config.get("trajectory_evidence", {}).get("enabled") is True, "evidence_enabled")
    check(report.get("optimizer_updates") == 0 and report.get("initial_counters") == report.get("final_counters"),
          "zero_optimizer_updates_unchanged_counters")
    check(report.get("environment_closed") is True, "closed_environment_before_audit")
    check(not report.get("diagnostic_error_types"), "zero_diagnostic_export_errors")
    check(digest(config_path) == report.get("config_sha256") == digest(resolve_root(report["config"])),
          "exact_configuration_hash")
    current_sources = {str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / "src/dawn_rl").glob("*.py"))}
    check(current_sources == report.get("source_sha256"), "exact_native_source_hashes")
    required_paths = {report_path, config_path, resolve_root(report["checkpoint"]),
                      resolve_root(config["race_calibration"])}
    perception, perception_refs, perception_coverage = defaultdict(list), [], []
    for item in report.get("perception_traces", []):
        path = canary / item["file"]
        check(path.resolve().parent == canary and digest(path) == item["sha256"], "perception_trace_hash_bound")
        trace = read_json(path)
        check(trace.get("available") is True, "perception_trace_available")
        for row in trace.get("entries", []):
            key = (item["stream_epoch"], row.get("sequence_id"), row.get("captured_at"),
                   row.get("generation"), row.get("invalidations"))
            perception[key].append(row)
        perception_refs.append(reference(path))
        perception_coverage.append({"epoch": item["stream_epoch"], "entries": len(trace.get("entries", [])),
                                    "overwritten": trace.get("overwritten"), "total_recorded": trace.get("total_recorded")})
    episodes, all_rows, all_manifests, images, joins = [], [], set(), [], []
    for episode in report.get("episodes", []):
        index, metrics = episode["index"], episode.get("metrics", {})
        path = canary / f"transitions-{index:02d}.jsonl"
        required_paths.add(path)
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        all_rows.extend(rows)
        check(metrics.get("halt_confirmed") is True, "halt_confirmed_before_export", collection=index)
        check(metrics.get("trajectory_evidence_record_errors") == 0, "zero_live_logger_errors", collection=index)
        check(all(number(metrics.get(k)) and metrics[k] >= 0 for k in
                  ("trajectory_evidence_record_p95_ms", "trajectory_evidence_record_max_ms")),
              "measured_live_logger_latency", collection=index)
        archive_ref = episode.get("trajectory_evidence", {})
        manifest_path = canary / "trajectory-evidence" / f"collection-{index:04d}" / "manifest.json"
        check(resolve_root(archive_ref.get("manifest_file", ".")) == manifest_path,
              "explicit_collection_manifest_reference", collection=index)
        check(manifest_path.is_file() and digest(manifest_path) == archive_ref.get("manifest_sha256"),
              "exact_manifest_hash", collection=index)
        manifest = read_json(manifest_path)
        all_manifests.add(manifest_path)
        check(archive_ref.get("export_complete") is True and archive_ref.get("optimizer_updates") == 0
              and archive_ref.get("coverage_complete") is False
              and archive_ref.get("retained_frames") == manifest.get("retained_frames")
              and archive_ref.get("counts") == manifest.get("counts"), "matching_archive_reference", collection=index)
        metric_archive = metrics.get("trajectory_evidence", {})
        for key in ("retained_frames", "retained_crop_bytes", "high_water_crop_bytes", "counts"):
            check(metric_archive.get(key) == manifest.get(key), "matching_live_archive_metrics", collection=index, field=key)
        result = audit_manifest(manifest, manifest_path.parent, rows, perception, config,
                                lambda condition, label, **context: check(condition, label, collection=index, **context))
        images.extend(result.pop("image_evidence"))
        joins.extend(result.pop("joins"))
        result.update(collection=index, manifest=reference(manifest_path), transitions=reference(path),
                      record_p95_ms=metrics.get("trajectory_evidence_record_p95_ms"),
                      record_max_ms=metrics.get("trajectory_evidence_record_max_ms"))
        episodes.append(result)
    check(bool(images), "nonempty_native_archive")
    check(not report.get("final_trajectory_evidence"), "no_unjoined_partial_failure_archive")
    discovered = {p.resolve() for p in (canary / "trajectory-evidence").glob("*/manifest.json")}
    check(discovered == all_manifests, "no_unreported_archive_manifest")
    check(len(all_rows) == sum(e.get("metrics", {}).get("transitions", 0) for e in report.get("episodes", [])),
          "exact_transition_total")
    native_result = audit_native_summary(canary / "independent-native-summary.json", canary,
                                        required_paths, report, native.check)
    measured = [r["distance_m"] for r in all_rows if number(r.get("distance_m")) and not r.get("reward_deferred")]
    target_crops = [j for j in joins if 500 <= j["distance_m"] <= 550]
    target = {"bounds_m_inclusive": [500, 550], "target_mark_m": 517,
              "measured_transition_count": sum(500 <= m <= 550 for m in measured),
              "archived_crop_count": len(target_crops),
              "reached_target_mark": any(m >= 517 for m in measured),
              "maximum_measured_distance_m": max(measured, default=None),
              "coverage_complete": False, "required_for_logger_latency_admission": False,
              "hill_mechanism_conclusion": "not_established",
              "reason": "A crop archive and scalar joins do not establish wheel contact, traction, airborne state, or action causality."}
    return {"schema_version": 1, "kind": "independent_native_trajectory_archive_audit",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(), "canary": str(canary.relative_to(ROOT)),
            "passed": not acquisition.errors and not native.errors,
            "acquisition_integrity": acquisition.result(),
            "native_timing_and_reward": {**native_result, **native.result()},
            "target_hill_coverage": target, "episodes": episodes,
            "perception_coverage": perception_coverage, "transition_count": len(all_rows),
            "verified_crop_count": len(images), "exact_transition_join_count": len(joins),
            "evidence": [reference(p) for p in sorted(required_paths)]+perception_refs+images,
            "frame_transition_joins": joins, "audit_source": reference(__file__),
            "limitations": ["Root must independently confirm exact process exit before running this offline audit.",
                "PNG hashes and raw decoded hashes establish archive integrity; full native frames were not retained for independent crop-origin reconstruction.",
                "State and distance confidence are cross-checked where the bounded perception trace retains that exact source identity; missing rows remain explicit coverage gaps, never reconstructed confidence.",
                "The first-tilt pin is only a sampling trigger, not proof of airborne motion or unsafe posture.",
                "Bounded, subsampled, region-filtered crops cannot establish complete episode coverage.",
                "Native canary success does not guarantee two-hour stability or policy improvement."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Absent directory under trajectory-evidence-checks")
    args = parser.parse_args()
    canary = resolve_root(args.canary)
    output = resolve_root(args.output)
    output.relative_to(OUTPUT_ROOT)
    if output.exists():
        raise ValueError("Audit output must be an absent directory")
    report = audit(canary)
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    lines = ["# Independent native trajectory archive audit", "",
             f"Canary: `{report['canary']}`", "",
             f"Acquisition integrity passed: **{report['acquisition_integrity']['passed']}**. "
             f"Native timing/reward checks passed: **{report['native_timing_and_reward']['passed']}**.", "",
             f"Verified crops: {report['verified_crop_count']}; exact transition joins: "
             f"{report['exact_transition_join_count']}; transitions: {report['transition_count']}.", "",
             f"Hill-region crops: {report['target_hill_coverage']['archived_crop_count']}; "
             f"maximum measured distance: {report['target_hill_coverage']['maximum_measured_distance_m']} m. "
             "Reaching 517 m is not required to admit logging latency. Hill mechanism remains unestablished.", "",
             "| Collection | Crops | Record p95 ms | Record max ms |", "|---|---:|---:|---:|"]
    lines.extend(f"| {e['collection']} | {e['frames']} | {e['record_p95_ms']} | {e['record_max_ms']} |"
                 for e in report["episodes"])
    lines.extend(["", "Pin status, region counts, omissions, evictions and exact joins are retained in report.json.", ""])
    lines.extend("- "+item for item in report["limitations"])
    (output / "report.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({"passed": report["passed"], "acquisition_integrity": report["acquisition_integrity"],
        "native_timing_and_reward_passed": report["native_timing_and_reward"]["passed"],
        "verified_crop_count": report["verified_crop_count"], "target_hill_coverage": report["target_hill_coverage"],
        "report": str((output / "report.json").relative_to(ROOT))}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
