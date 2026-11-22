"""Optional bounded source-frame crops for reviews after controls have stopped.

The live method copies selected RGB pixels and a small allowlisted metadata
record. It never encodes images, hashes buffers, writes files, estimates contact,
or assigns rewards. The caller owns the stopped-state gate and episode lifetime.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np


MAX_PIXEL_BYTES = 96 * 1024 * 1024
NATIVE_SHAPE = (540, 1200, 3)
SCENE_CROP = (64, 90, 600, 386)
CROP_BYTES = (SCENE_CROP[2] - SCENE_CROP[0]) * (SCENE_CROP[3] - SCENE_CROP[1]) * 3
MAX_OBSERVED_CALL_GAP_SECONDS = 0.25
_CONTEXT = ("stream_epoch", "observation_generation", "history_invalidations")
_INTEGER_FIELDS = ("source_sequence_id", *_CONTEXT)
_OPTIONAL_INTEGERS = ("policy_version", "episode_id", "index")


def _number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _integer(value):
    return type(value) is int and 0 <= value < 2**63


@dataclass(frozen=True)
class TrajectoryEvidenceConfig:
    enabled: bool = False
    max_bytes: int = MAX_PIXEL_BYTES
    sample_hz: float = 5.0
    regions: tuple[tuple[float, float], ...] = ((0.0, 30.0), (120.0, 180.0), (480.0, 550.0))
    pin_first_tilt_window: bool = False
    pin_window_seconds: float = 2.0
    pin_abs_angle_deg: float = 45.0

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("trajectory evidence enabled must be a boolean")
        if type(self.max_bytes) is not int or not 0 < self.max_bytes <= MAX_PIXEL_BYTES:
            raise ValueError("trajectory evidence pixel budget must be a positive integer at most 96 MiB")
        if not _number(self.sample_hz) or not 0 < self.sample_hz <= 60:
            raise ValueError("trajectory evidence sample_hz must be finite and in (0,60]")
        if type(self.pin_first_tilt_window) is not bool:
            raise ValueError("trajectory evidence pin_first_tilt_window must be a boolean")
        if not _number(self.pin_window_seconds) or not 0 < self.pin_window_seconds <= 10:
            raise ValueError("trajectory evidence pin_window_seconds must be finite and in (0,10]")
        if not _number(self.pin_abs_angle_deg) or not 0 < self.pin_abs_angle_deg <= 180:
            raise ValueError("trajectory evidence pin_abs_angle_deg must be finite and in (0,180]")
        if not isinstance(self.regions, (tuple, list)) or not 1 <= len(self.regions) <= 16:
            raise ValueError("trajectory evidence needs one to 16 bounded distance regions")
        regions = []
        for region in self.regions:
            if (not isinstance(region, (tuple, list)) or len(region) != 2
                    or not all(_number(value) for value in region)
                    or not 0 <= region[0] < region[1]):
                raise ValueError("trajectory evidence regions need increasing finite nonnegative bounds")
            lower, upper = map(float, region)
            if regions and lower <= regions[-1][1]:
                raise ValueError("trajectory evidence regions must be ordered and nonoverlapping")
            regions.append((lower, upper))
        if self.max_bytes < len(regions) * CROP_BYTES:
            raise ValueError("trajectory evidence pixel budget must hold at least one crop per region")
        object.__setattr__(self, "regions", tuple(regions))


def _metadata(value):
    """Return plain JSON scalars only. Never serialize arbitrary caller fields."""
    if not isinstance(value, dict):
        return None, "invalid_metadata"
    if value.get("state") != "gameplay":
        return None, "ineligible_state"
    if not all(_integer(value.get(key)) for key in _INTEGER_FIELDS):
        return None, "invalid_source_identity"
    if not _number(value.get("captured_at")) or value["captured_at"] < 0:
        return None, "invalid_source_time"
    for key in ("state_confidence", "distance_confidence"):
        if not _number(value.get(key)) or not 0.9 <= value[key] <= 1.0:
            return None, "unconfident_evidence"
    if not _number(value.get("distance_m")) or value["distance_m"] < 0:
        return None, "missing_or_invalid_distance"
    clean = {key: value[key] for key in (
        "captured_at", *_INTEGER_FIELDS, "state", "state_confidence", "distance_m", "distance_confidence")}
    for key in _OPTIONAL_INTEGERS:
        if key in value:
            if value[key] is not None and not _integer(value[key]):
                return None, "invalid_optional_metadata"
            clean[key] = value[key]
    if "body_angle_deg" in value:
        angle = value["body_angle_deg"]
        if angle is not None and (not _number(angle) or not -180 <= angle <= 180):
            return None, "invalid_optional_metadata"
        clean["body_angle_deg"] = angle
    if "action" in value:
        action = value["action"]
        if action is not None and (type(action) is not int or action not in (0, 1, 2)):
            return None, "invalid_optional_metadata"
        clean["action"] = action
    return clean, None


class TrajectoryEvidenceRecorder:
    """One episode's bounded sampled scene evidence, with explicit coverage loss.

    Instantiate a fresh recorder for each episode/collection after exporting the
    previous one. Its pixel budget is split equally across distance regions; an
    active region cannot evict another region's evidence. Metadata is bounded by
    the fixed field count and frame capacity. ``max_bytes`` bounds owned crop
    pixels, not interpreter overhead or the caller's original full frame.

    Optional first-tilt pinning preserves a sampled local window once per region.
    It is an acquisition trigger, not a risk classifier. At most half a region's
    capacity is pinned; the rest continues as a rolling tail. Small budgets may
    truncate the requested window, with explicit counters in the manifest.
    """

    def __init__(self, config: TrajectoryEvidenceConfig | None = None):
        self.config = config if config is not None else TrajectoryEvidenceConfig()
        if not isinstance(self.config, TrajectoryEvidenceConfig):
            raise TypeError("trajectory evidence requires TrajectoryEvidenceConfig")
        self._capacity = self.config.max_bytes // (len(self.config.regions) * CROP_BYTES)
        self._rings = [deque() for _ in self.config.regions]
        self._pin_capacity = self._capacity // 2 if self.config.pin_first_tilt_window else 0
        self._pinned = [[] for _ in self.config.regions]
        self._pin_states = [{"status": "not_triggered" if self.config.pin_first_tilt_window else "disabled",
                             "triggered": False, "pre_window_omitted_capacity": 0,
                             "post_window_omitted_capacity": 0, "trigger_frame_retained": False}
                            for _ in self.config.regions]
        self._last_selected = [None for _ in self.config.regions]
        self._last_source = None
        self._segment = 0
        self._accepted = 0
        self._retained_bytes = 0
        self._high_water_bytes = 0
        self._counts = Counter()
        self._region_counts = [Counter() for _ in self.config.regions]

    def _break_temporal_evidence(self, reason="temporal_break"):
        for state in self._pin_states:
            if state["status"] == "collecting":
                state.update(status="interrupted", end_reason=reason)
        if self._last_source is not None:
            self._segment += 1
            self._counts["temporal_breaks"] += 1
        self._last_source = None
        self._last_selected = [None for _ in self.config.regions]

    def _begin_pin(self, region, metadata):
        """Move prior crops, never copy or alias them into a second owner."""
        state = self._pin_states[region]
        stamp = metadata["captured_at"]
        state.update(triggered=True, status="collecting", trigger_captured_at=stamp,
                     trigger_source_sequence_id=metadata["source_sequence_id"],
                     trigger_body_angle_deg=metadata["body_angle_deg"],
                     recorder_continuity_segment=self._segment,
                     requested_pre_start_captured_at=stamp-self.config.pin_window_seconds,
                     requested_post_end_captured_at=stamp+self.config.pin_window_seconds)
        self._counts["pin_triggers"] += 1
        self._region_counts[region]["pin_triggers"] += 1
        if not self._pin_capacity:
            state.update(status="capacity_unavailable", end_reason="no_half_capacity_slot")
            return
        ring = self._rings[region]
        prior = [entry for entry in ring if entry[1] == self._segment
                 and stamp-self.config.pin_window_seconds <= entry[2]["captured_at"] <= stamp]
        # Reserve the trigger itself and at least half the remaining pin slots
        # for later sampled frames when a small budget truncates the window.
        pre_limit = (self._pin_capacity-1)//2
        selected = prior[-pre_limit:] if pre_limit else []
        selected_ordinals = {entry[0] for entry in selected}
        state["pre_window_omitted_capacity"] = len(prior)-len(selected)
        if selected:
            self._rings[region] = deque(entry for entry in ring if entry[0] not in selected_ordinals)
            self._pinned[region].extend(selected)
            state["first_pinned_captured_at"] = selected[0][2]["captured_at"]
        state["pinned_pre_frames"] = len(selected)

    def _advance_pins(self, stamp, region):
        for index, state in enumerate(self._pin_states):
            if state["status"] != "collecting":
                continue
            if stamp > state["requested_post_end_captured_at"]:
                state.update(status="window_elapsed", end_reason="requested_source_time_elapsed")
            elif region != index:
                state.update(status="interrupted", end_reason="distance_region_exit")

    def record(self, pixels, metadata) -> None:
        """Copy a selected crop only; no hashing, encoding, disk IO, or inference."""
        if not self.config.enabled:
            return
        self._counts["observed_calls"] += 1
        clean, rejection = _metadata(metadata)
        if rejection is not None:
            self._counts[rejection] += 1
            self._break_temporal_evidence(rejection)
            return
        if (not isinstance(pixels, np.ndarray) or pixels.shape != NATIVE_SHAPE
                or pixels.dtype != np.uint8):
            self._counts["unsupported_pixels"] += 1
            self._break_temporal_evidence("unsupported_pixels")
            return
        context = tuple(clean[key] for key in _CONTEXT)
        stamp, sequence = clean["captured_at"], clean["source_sequence_id"]
        if self._last_source is not None:
            old_context, old_stamp, old_sequence = self._last_source
            if context != old_context:
                self._counts["source_context_changes"] += 1
                self._break_temporal_evidence("source_context_changed")
            elif stamp <= old_stamp or sequence <= old_sequence:
                self._counts["nonmonotonic_source"] += 1
                self._break_temporal_evidence("nonmonotonic_source")
                return
            elif stamp - old_stamp > MAX_OBSERVED_CALL_GAP_SECONDS:
                self._counts["source_time_gaps"] += 1
                self._break_temporal_evidence("source_time_gap")
        self._last_source = (context, stamp, sequence)
        region = next((i for i, (lower, upper) in enumerate(self.config.regions)
                       if lower <= clean["distance_m"] <= upper), None)
        self._advance_pins(stamp, region)
        if region is None:
            self._counts["outside_regions"] += 1
            return
        counters = self._region_counts[region]
        counters["eligible_calls"] += 1
        state = self._pin_states[region]
        angle = clean.get("body_angle_deg")
        trigger = (self.config.pin_first_tilt_window and not state["triggered"]
                   and angle is not None and abs(angle) >= self.config.pin_abs_angle_deg)
        if trigger:
            self._begin_pin(region, clean)
        last = self._last_selected[region]
        if last is not None and stamp - last < 1.0 / self.config.sample_hz:
            if trigger and self._pin_capacity:
                counters["pin_trigger_sample_overrides"] += 1
                self._counts["pin_trigger_sample_overrides"] += 1
            else:
                counters["rate_limited"] += 1
                self._counts["rate_limited"] += 1
                return
        ring = self._rings[region]
        # Evict before copying, so a full ring does not transiently exceed its
        # owned pixel budget by one frame. No observer receives buffer aliases.
        if len(ring) + len(self._pinned[region]) == self._capacity:
            ring.popleft()
            self._retained_bytes -= CROP_BYTES
            counters["evicted"] += 1
            self._counts["evicted"] += 1
        x0, y0, x1, y1 = SCENE_CROP
        try:
            crop = np.array(pixels[y0:y1, x0:x1], copy=True, order="C")
        except MemoryError:
            self._counts["copy_allocation_failed"] += 1
            counters["copy_allocation_failed"] += 1
            if state["status"] == "collecting":
                state.update(status="interrupted", end_reason="copy_allocation_failed")
            return
        crop.flags.writeable = False
        self._accepted += 1
        entry = (self._accepted, self._segment, clean, crop)
        if state["status"] == "collecting" and len(self._pinned[region]) < self._pin_capacity:
            self._pinned[region].append(entry)
            if trigger:
                state["trigger_frame_retained"] = True
                state.setdefault("first_pinned_captured_at", stamp)
            else:
                state["pinned_post_frames"] = state.get("pinned_post_frames", 0)+1
            state["last_pinned_captured_at"] = stamp
        else:
            ring.append(entry)
            if state["status"] == "collecting":
                state["post_window_omitted_capacity"] += 1
        self._last_selected[region] = stamp
        self._retained_bytes += crop.nbytes
        self._high_water_bytes = max(self._high_water_bytes, self._retained_bytes)
        counters["sampled"] += 1
        self._counts["sampled"] += 1

    def summary(self) -> dict:
        return {
            "schema_version": 1, "kind": "bounded_source_scene_crops",
            "enabled": self.config.enabled,
            "native_shape_hwc": list(NATIVE_SHAPE), "crop_xyxy": list(SCENE_CROP),
            "sample_hz_upper_bound_per_contiguous_context": None if self.config.pin_first_tilt_window else self.config.sample_hz,
            "periodic_sample_hz_upper_bound": self.config.sample_hz,
            "maximum_extra_trigger_samples_per_region": 1 if self.config.pin_first_tilt_window else 0,
            "pin_first_tilt_window": self.config.pin_first_tilt_window,
            "pin_window_seconds_each_side": self.config.pin_window_seconds,
            "pin_abs_angle_deg": self.config.pin_abs_angle_deg,
            "pin_scope": "Sampling trigger only, not risk, contact or reward; first eligible high-tilt frame may override the periodic sampler once per region",
            "maximum_observed_call_gap_seconds": MAX_OBSERVED_CALL_GAP_SECONDS,
            "max_owned_crop_bytes": self.config.max_bytes,
            "retained_crop_bytes": self._retained_bytes,
            "high_water_crop_bytes": self._high_water_bytes,
            "retained_frames": sum(len(ring)+len(pinned) for ring, pinned in zip(self._rings, self._pinned)),
            "counts": dict(self._counts),
            "regions": [{"index": i, "distance_bounds_m_inclusive": list(bounds),
                         "capacity_frames": self._capacity,
                         "retained_frames": len(self._rings[i])+len(self._pinned[i]),
                         "rolling_tail_frames": len(self._rings[i]), "pinned_frames": len(self._pinned[i]),
                         "pin_capacity_frames": self._pin_capacity,
                         "pin": {**self._pin_states[i],
                                 "capacity_truncated": (self._pin_states[i]["pre_window_omitted_capacity"] > 0
                                     or self._pin_states[i]["post_window_omitted_capacity"] > 0
                                     or self._pin_states[i]["status"] == "capacity_unavailable"),
                                 "post_window_observation_finished": self._pin_states[i]["status"] == "window_elapsed"},
                         "counts": dict(self._region_counts[i])}
                        for i, bounds in enumerate(self.config.regions)],
            "coverage_complete": False,
            "coverage_scope": "Distance-filtered, source-time-subsampled bounded rings; evictions and gaps are not reconstructable",
            "pixel_scope": "Exact unscaled RGB scene crops; neither full source images nor model observations",
            "measurement_scope": "Image geometry only; no terrain, contact, airborne state, action causality or reward conclusion",
            "memory_scope": "Budget covers owned crop arrays; Python metadata and caller-owned source frames are separate",
        }

    def export(self, directory: str | Path, *, stopped: bool) -> dict:
        """Encode retained crops only after the caller confirms stopped controls.

        This is a caller assertion, not an independent device verification.
        Export never clears evidence, starts capture, or mutates input buffers.
        """
        if stopped is not True:
            raise RuntimeError("trajectory export requires explicitly confirmed stopped controls")
        path = Path(directory)
        if path.exists() or path.is_symlink():
            raise FileExistsError("trajectory export requires an absent output directory")
        # Imports and all allocation/encoding/disk work below are off the live
        # collection path. An exception leaves an explicitly incomplete export:
        # manifest.json is written only after all images succeed.
        import hashlib
        import json
        from PIL import Image

        path.mkdir(parents=True, exist_ok=False)
        retained = sorted((ordinal, segment, index, metadata, pixels, "rolling_tail")
                          for index, ring in enumerate(self._rings)
                          for ordinal, segment, metadata, pixels in ring)
        retained.extend((ordinal, segment, index, metadata, pixels, "first_tilt_window")
                        for index, pinned in enumerate(self._pinned)
                        for ordinal, segment, metadata, pixels in pinned)
        retained.sort(key=lambda entry: entry[0])
        frames = []
        for ordinal, segment, region, metadata, pixels, retention in retained:
            name = f"frame-{ordinal:06d}.png"
            image_path = path / name
            Image.fromarray(pixels).save(image_path, format="PNG")
            frames.append({"file": name, "region_index": region,
                           "retention": retention,
                           "recorder_ordinal": ordinal, "recorder_continuity_segment": segment,
                           "metadata": dict(metadata),
                           "crop_rgb_sha256": hashlib.sha256(pixels.tobytes(order="C")).hexdigest(),
                           "png_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest()})
        report = {**self.summary(), "export_complete": True,
                  "stopped_gate": "Caller explicitly asserted stopped=True; no independent device operation",
                  "frames": frames}
        for region in report["regions"]:
            pin = region["pin"]
            pin["interrupted_at_export"] = pin["status"] == "collecting"
            if pin["interrupted_at_export"]:
                pin.update(status="incomplete_at_export", end_reason="export_before_requested_post_end")
        with (path / "manifest.json").open("x") as output:
            output.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return report


__all__ = ["TrajectoryEvidenceConfig", "TrajectoryEvidenceRecorder"]
