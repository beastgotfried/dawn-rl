#!/usr/bin/env python3
"""Read-only, hash-bound comparison of spatial OCR padding on archived full frames.

Calibration source images are fitting data, not held-out accuracy evidence.
The five additional labels below were manually read from the complete saved
native frames on 2026-12-02. They are selected diagnostic controls, not a random
or preregistered validation sample. No source pixels are resized or synthesized.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from dawn_rl.race_vision import RaceCalibration, RaceVision, _components, _crop


ROOT = Path(__file__).resolve().parents[1]
MANUAL_DIAGNOSTICS = (
    ("artifacts/hcr-10hz-029/failure-frames/previous.png",
     "8336865b83943fee9ddc0940d298a9dfe42d63c8cde57beeffe1bbf143d566ce", "gameplay", 472,
     "Travelled HUD reads 472m; separate fuel-distance HUD reads 68m."),
    ("artifacts/hcr-10hz-029/failure-frames/current.png",
     "1dc2cc40dc83afccff126233afedd878b167fbb6f8e0efdd664528eb07eef84c", "gameplay", 472,
     "Travelled HUD reads 472m; separate fuel-distance HUD reads 68m."),
    ("artifacts/hcr-10hz-029/post-failure-cleanup-20261122T155415Z/stopped.png",
     "ac9d3cb5130c684de223ab638bc3691089794c5d28c8341ce5b022315b06dbb0", "paused", None,
     "PAUSED modal over dimmed 475m background; no live distance may be returned."),
    ("artifacts/pipeline-repair-20261122/native-10hz-stability-001/failure-frames/halt_menu_frame.png",
     "a9243aa7b8873d33192a0608ab7c15ce20d27a0f394797f4a5db3a41d9bb4b2f", "terminal", None,
     "Second Chance/Get Revived modal and inverted car; travelled HUD is partly obscured."),
    ("artifacts/pipeline-repair-20261122/native-10hz-headroom-001/failure-frames/current.png",
     "15cbc4d58e279319ce064cdb587d2f12f8e01fc6668f145ba01cb17d2dbc9ed6", "gameplay", 381,
     "Travelled HUD reads 381m; separate fuel-distance HUD reads 69m."),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archived_path(source: str) -> Path:
    match = re.search(r"(artifacts/[^\s]+\.png)", source)
    if not match:
        raise ValueError(f"calibration sample has no resolvable archived PNG: {source!r}")
    path = (ROOT / match.group(1)).resolve()
    if not path.is_relative_to(ROOT / "artifacts"):
        raise ValueError("sample path escapes artifacts")
    return path


def sample_record(path: Path, label: dict, visions: dict[str, RaceVision],
                  expected_hash: str | None = None) -> dict:
    record = {"source": str(path.relative_to(ROOT)), **label}
    if not path.is_file():
        return {**record, "excluded": "source image unavailable"}
    record["source_sha256"] = sha256(path)
    if expected_hash is not None and record["source_sha256"] != expected_hash:
        raise ValueError(f"reviewed source hash changed: {path}")
    with Image.open(path) as image:
        record["source_size_wh"] = list(image.size)
        baseline = visions["baseline"].calibration
        if image.size != (baseline.width, baseline.height):
            return {**record, "excluded": "not exact calibrated native full-frame geometry; no resampling"}
        frame = np.array(image.convert("RGB"))
    components = _components(_crop(frame, baseline.distance_roi), baseline.white_threshold)
    left, top, right, bottom = baseline.distance_roi
    record["core_component_bboxes_xyxy"] = [list(c[:4]) for c in components]
    record["core_components_touch_roi_boundary"] = any(
        c[0] == 0 or c[1] == 0 or c[2] == right-left or c[3] == bottom-top for c in components)
    record["predictions"] = {}
    for name, vision in visions.items():
        result = vision.analyze(frame)
        prediction = asdict(result)
        if "expected_distance_m" in label:
            prediction["distance_label_correct"] = result.distance_m == label["expected_distance_m"]
        if "expected_state" in label:
            prediction["state_label_correct"] = result.state == label["expected_state"]
        record["predictions"][name] = prediction
    return record


def summarize(records: list[dict]) -> dict:
    included = [record for record in records if "predictions" in record]
    summary = {"label_records": len(records), "included_label_records": len(included),
               "included_unique_images": len({r["source"] for r in included}),
               "excluded": dict(Counter(r["excluded"] for r in records if "excluded" in r)),
               "core_boundary_touch_records": sum(r["core_components_touch_roi_boundary"] for r in included)}
    for name in ("baseline", "padded"):
        predicates = [r["predictions"][name] for r in included]
        summary[name] = {"distance_label_records": sum("distance_label_correct" in p for p in predicates),
                         "distance_labels_correct": sum(p.get("distance_label_correct", False) for p in predicates),
                         "positive_distance_records": sum(r.get("expected_distance_m") is not None for r in included),
                         "positive_distance_correct": sum(r.get("expected_distance_m") is not None and
                             r["predictions"][name]["distance_label_correct"] for r in included),
                         "negative_distance_controls": sum("expected_distance_m" in r and r["expected_distance_m"] is None for r in included),
                         "negative_distance_controls_abstained": sum("expected_distance_m" in r and r["expected_distance_m"] is None and
                             r["predictions"][name]["distance_m"] is None for r in included),
                         "state_label_records": sum("state_label_correct" in p for p in predicates),
                         "state_labels_correct": sum(p.get("state_label_correct", False) for p in predicates),
                         "numeric_false_readings": sum("expected_distance_m" in r and
                             r["predictions"][name]["distance_m"] is not None and
                             not r["predictions"][name]["distance_label_correct"] for r in included)}
    summary["correct_distance_gain"] = summary["padded"]["distance_labels_correct"] - summary["baseline"]["distance_labels_correct"]
    summary["distance_or_state_changes"] = sum(any(
        r["predictions"]["baseline"][field] != r["predictions"]["padded"][field]
        for field in ("distance_m", "state")) for r in included)
    return summary


def historical_gap_diagnosis() -> dict:
    run = ROOT / "artifacts/hcr-10hz-029"
    events = run / "events.jsonl"
    transitions = []
    with events.open() as stream:
        for line in stream:
            event = json.loads(line)
            if event.get("event") == "transition" and event.get("policy_version") == 277:
                transitions.append(event)
    gaps = []
    for missing, entries in itertools.groupby(enumerate(transitions), key=lambda pair: pair[1].get("distance_m") is None):
        if not missing:
            continue
        group = list(entries)
        first, last = group[0][0], group[-1][0]
        gaps.append({"first_transition_index": transitions[first]["index"],
                     "last_transition_index": transitions[last]["index"], "transitions": len(group),
                     "previous_trusted_m": transitions[first-1].get("distance_m") if first else None,
                     "next_trusted_m": transitions[last+1].get("distance_m") if last+1 < len(transitions) else None,
                     "maximum_deferred_seconds": max(r.get("reward_deferred_seconds", 0) for _, r in group),
                     "raw_distance_missing_on_all": all(r.get("raw_distance_m") is None for _, r in group),
                     "contains_terminal": any(r.get("terminated") for _, r in group)})
    sizes: Counter = Counter()
    full_frames = []
    for path in sorted(run.rglob("*.png")):
        with Image.open(path) as image:
            sizes[f"{image.width}x{image.height}"] += 1
            if image.size == (1200, 540):
                full_frames.append({"source": str(path.relative_to(ROOT)), "sha256": sha256(path)})
    return {"events_source": str(events.relative_to(ROOT)), "events_sha256": sha256(events),
            "behavior_policy_version": 277, "transitions": len(transitions),
            "maximum_trusted_distance_m": max((r["distance_m"] for r in transitions if r.get("distance_m") is not None), default=None),
            "missing_distance_groups": gaps, "archived_png_counts_by_size": dict(sizes),
            "available_native_full_frames": full_frames,
            "conclusion": "The nonterminal gap is between 496 m and 520 m, not the terminal 767 m sample. "
                          "Only two 472 m failure frames and a paused screen retain the full native HUD. "
                          "Scene-only trajectory crops cannot diagnose the gap's glyph segmentation, ambiguity, "
                          "occlusion, threshold or clipping cause. Spatial padding cannot be claimed to repair it."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "configs/calibrations/hcr1-1200x540-v5.json")
    parser.add_argument("--padded", type=Path, default=ROOT / "configs/calibrations/hcr1-1200x540-v6-ocr-padding.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = {name: json.loads(path.read_text()) for name, path in (("baseline", args.baseline), ("padded", args.padded))}
    without_padding = [{k: v for k, v in value.items() if k != "distance_padding_pixels"} for value in values.values()]
    if without_padding[0] != without_padding[1]:
        raise ValueError("replay requires calibrations identical except spatial padding")
    visions = {name: RaceVision(RaceCalibration.load(path)) for name, path in (("baseline", args.baseline), ("padded", args.padded))}
    fitting = []
    for sample in values["baseline"]["labelled_samples"]:
        labels = {"label_basis": "existing calibration fitting metadata; not held-out"}
        if "travelled_distance_text" in sample:
            labels["expected_distance_m"] = float(sample["travelled_distance_text"][:-1])
        if "state" in sample:
            labels["expected_state"] = sample["state"]
            if sample["state"] != "gameplay":
                labels["expected_distance_m"] = None
        fitting.append(sample_record(archived_path(sample["source"]), labels, visions, sample.get("source_sha256")))
    diagnostics = [sample_record(ROOT / path,
        {"label_basis": "manually inspected full native frame 2026-12-02; selected diagnostic control, not a representative holdout",
         "expected_state": state, "expected_distance_m": distance, "manual_review": review}, visions, digest)
        for path, digest, state, distance, review in MANUAL_DIAGNOSTICS]
    report = {"schema_version": 1, "kind": "archived_full_frame_ocr_padding_replay",
              "scope": "Offline frozen-image replay only; no native-device operation or driving-improvement claim.",
              "source_sha256": {"script": sha256(Path(__file__)), "race_vision": sha256(ROOT / "src/dawn_rl/race_vision.py")},
              "calibrations": {name: {"path": str(path.resolve().relative_to(ROOT)), "sha256": sha256(path),
                  "distance_padding_pixels": values[name].get("distance_padding_pixels", 0)}
                  for name, path in (("baseline", args.baseline), ("padded", args.padded))},
              "calibration_fitting_subset": {"summary": summarize(fitting), "records": fitting},
              "selected_manual_diagnostics": {"summary": summarize(diagnostics), "records": diagnostics},
              "historical_policy277_gap": historical_gap_diagnosis(),
              "limitations": ["Fitting records cannot establish generalization; selected diagnostics are correlated and not representative.",
                              "Non-native geometry is excluded rather than resized. Historical raw pixels remain unchanged.",
                              "No labelled native clipping failure is available in this subset, so no native accuracy gain is demonstrated.",
                              "Padding addresses missing source pixels outside an ROI only; it does not solve unseen glyphs, occlusion, motion blur, threshold aliasing or state confusion.",
                              "No timing, policy evaluation or gamma/lambda tuning is performed by this replay."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "calibration_fitting_subset": report["calibration_fitting_subset"]["summary"],
                      "selected_manual_diagnostics": report["selected_manual_diagnostics"]["summary"]}, indent=2))


if __name__ == "__main__":
    main()
