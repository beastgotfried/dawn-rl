"""Offline HCR1 fuel measurement v2b and conservative refill-event tracker.

No OCR, game calls, source changes, or rewards. Caller owns screen recognition,
episode identity, and stream continuity. Coordinates use normalized 1200x540.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from PIL import Image

INTERIOR = (174, 10, 310, 34)
CROP = (168, 4, 318, 40)
ROWS = (10, 11, 12, 13, 32, 33)
# Eight calibrated gauge columns exceed the largest retained non-refill rise
# (half a column) by 16x. This is a conservative resolution margin, not an
# estimated pickup probability. See pipeline-repair-20261122/rewards/report.md.
FULL_TOPUP_MINIMUM_INCREASE = 8 / 136
FULL_TOPUP_MINIMUM_FRACTION = 134 / 136


def _gauge(rgb: np.ndarray) -> np.ndarray | None:
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        return None
    if rgb.shape == (540, 1200, 3):
        return rgb[CROP[1]:CROP[3], CROP[0]:CROP[2]]
    if rgb.shape == (1080, 2400, 3):
        patch = rgb[CROP[1]*2:CROP[3]*2, CROP[0]*2:CROP[2]*2]
        return np.asarray(Image.fromarray(patch).resize(
            (CROP[2]-CROP[0], CROP[3]-CROP[1]), Image.Resampling.BILINEAR))
    return None


def estimate(rgb: np.ndarray, known_gameplay: bool = True) -> dict[str, Any]:
    """Measure visible fuel fill; accept zero/full only with valid gauge evidence.

    ``known_gameplay`` must come from the authoritative screen-state classifier.
    This localized detector cannot independently distinguish a central overlay
    that leaves the entire HUD visible. Template/OCR matching is not duplicated.
    """
    result: dict[str, Any] = {"accepted": False, "reason": None,
        "fill_end_x": None, "fill_fraction": None,
        "interior_bbox_xyxy": list(INTERIOR), "quality": {}}
    if known_gameplay is not True:
        result["reason"] = "not_known_gameplay"
        return result
    patch = _gauge(rgb)
    if patch is None:
        result["reason"] = "unsupported_rgb_geometry"
        return result
    # Rows 35-36 are within the dark border, away from row34's antialiased fill.
    top = patch[3:5, 9:139]
    bottom = patch[31:33, 9:139]
    sides = patch[8:28, [3, 144]]
    top_dark = float((top.max(-1) < 100).mean())
    bottom_dark = float((bottom.max(-1) < 100).mean())
    side_dark = float((sides.max(-1) < 100).mean())
    result["quality"].update(top_rail_dark_fraction=top_dark,
        bottom_rail_dark_fraction=bottom_dark, side_rail_dark_fraction=side_dark)
    if min(top_dark, bottom_dark) < 0.95 or side_dark < 0.85:
        result["reason"] = "gauge_border_not_recognized"
        return result
    pixels = patch[[y-CROP[1] for y in ROWS], INTERIOR[0]-CROP[0]:INTERIOR[2]-CROP[0]].astype(np.int16)
    high, low = pixels.max(-1), pixels.min(-1)
    colored = (high > 150) & (high-low > 85) & (pixels[..., 2] < 100)
    cyan = ((pixels[..., 2] > 140) & (pixels[..., 1] > 130)
            & (pixels[..., 2]-pixels[..., 0] > 30))
    filled = colored.sum(0) >= 2
    empty = cyan.sum(0) >= 2
    found = np.flatnonzero(filled)
    end = int(found[-1])+1 if found.size else 0
    prefix = float(filled[:end].mean()) if end else 1.0
    suffix = float(empty[end:].mean()) if end < 136 else 1.0
    raw_suffix = suffix
    transition_width = 0
    blend_support = 0
    fractional_fill = 0.0
    # Bilinear normalization can produce exactly one mixed boundary column.
    # Recognize it only as a convex blend of its actual colored/cyan neighbors;
    # do not relax border, state, prefix or remaining-suffix consistency checks.
    if 0 < end < 135 and not empty[end] and empty[end+1]:
        left = pixels[:, end-1].astype(np.float64)
        middle = pixels[:, end].astype(np.float64)
        right = pixels[:, end+1].astype(np.float64)
        direction = right-left
        denominator = (direction*direction).sum(axis=1)
        alpha = ((middle-left)*direction).sum(axis=1)/np.maximum(denominator,1)
        residual = np.abs(middle-(left+alpha[:,None]*direction)).max(axis=1)
        consistent = (colored[:,end-1] & cyan[:,end+1] & (denominator > 1000)
                      & (alpha >= 0.1) & (alpha <= 0.9) & (residual <= 8))
        blend_support = int(consistent.sum())
        if blend_support >= 4:
            transition_width = 1
            fractional_fill = float(np.median(1-alpha[consistent]))
            suffix = float(empty[end+1:].mean())
    measured_width = end+fractional_fill
    anchored = bool(filled[:min(3, end)].all()) if end else True
    result["quality"].update(colored_prefix_coverage=prefix,
        cyan_suffix_coverage=suffix, cyan_suffix_coverage_before_transition=raw_suffix,
        boundary_transition_width_px=transition_width,
        boundary_blend_support_rows=blend_support,
        boundary_fractional_fill_px=fractional_fill, anchored_left=anchored,
        endpoint_support_rows=int(colored[:,end-1].sum()) if end else 0,
        filled_width_px=measured_width)
    if not anchored or prefix < 0.95 or suffix < 0.95:
        result["reason"] = "fill_or_empty_region_not_consistent"
        return result
    result.update(accepted=True, reason="validated_empty" if end == 0 else (
        "validated_full" if end == 136 else "validated_partial"),
        fill_end_x=INTERIOR[0]+measured_width, fill_fraction=measured_width/136)
    return result


@dataclass
class RefuelTracker:
    """Emit once for a sustained fuel rise within explicitly continuous gameplay.

    No distance reading is required: Lucky Fuel can obscure distance. A missing
    fuel reading is different and clears the baseline. Callers must never
    synthesize continuity, episode IDs, or timestamps when their source is lost.
    Output is an event observation, not a numeric reward.
    """
    minimum_increase: float = 0.25
    confirmation_samples: int = 3
    minimum_confirmation_seconds: float = 0.15
    maximum_confirmation_seconds: float = 1.0
    maximum_gap_seconds: float = 0.25
    rearm_depletion: float = 0.25
    allow_full_topups: bool = True

    def __post_init__(self) -> None:
        if not (0 < self.minimum_increase <= 1 and 0 < self.rearm_depletion <= 1):
            raise ValueError("increase and rearm_depletion must be in (0,1]")
        if type(self.confirmation_samples) is not int or self.confirmation_samples < 2:
            raise ValueError("at least two confirmation samples required")
        if not (0 < self.minimum_confirmation_seconds <= self.maximum_confirmation_seconds
                and 0 < self.maximum_gap_seconds <= self.maximum_confirmation_seconds):
            raise ValueError("invalid confirmation/gap bounds")
        if type(self.allow_full_topups) is not bool:
            raise ValueError("allow_full_topups must be boolean")
        self.reset()

    def reset(self) -> None:
        """Clear all tracking; the next valid reading only initializes a baseline."""
        self._identity = None
        self._timestamp = None
        self._sequence = None
        self._fuel = None
        self._pending = None
        self._armed = True
        self._rearm_at = None
        self._event_number = 0
        self._baseline_samples = []

    def _seed(self, identity: tuple[Any, Any], timestamp: float,
              sequence_id: int, fuel: float) -> None:
        self.reset()
        self._identity, self._timestamp = identity, timestamp
        self._sequence, self._fuel = sequence_id, fuel
        self._baseline_samples = [(timestamp, fuel)]

    def _remember(self, timestamp: float, fuel: float) -> None:
        self._baseline_samples = [(t, v) for t, v in self._baseline_samples
                                  if timestamp-t <= self.maximum_gap_seconds]
        self._baseline_samples.append((timestamp, fuel))

    def update(self, measurement: dict[str, Any], *, timestamp: float,
               episode_id: str | int, stream_id: str | tuple, sequence_id: int,
               state: str, stream_contiguous: bool) -> dict[str, Any] | None:
        """All identity/state/continuity arguments are mandatory; returns an event or None."""
        fuel = measurement.get("fill_fraction") if isinstance(measurement, dict) else None
        episode_valid = ((isinstance(episode_id, str) and bool(episode_id))
                         or (type(episode_id) is int and episode_id >= 0))
        stream_valid = ((isinstance(stream_id, str) and bool(stream_id))
                        or (isinstance(stream_id, tuple) and bool(stream_id)
                            and all((isinstance(v, str) and bool(v))
                                    or (type(v) is int and v >= 0) for v in stream_id)))
        valid = (isinstance(measurement, dict) and measurement.get("accepted") is True
            and isinstance(fuel, (float, int)) and not isinstance(fuel, bool)
            and math.isfinite(fuel) and 0 <= fuel <= 1
            and isinstance(timestamp, (float, int)) and not isinstance(timestamp, bool)
            and math.isfinite(timestamp) and timestamp >= 0
            and isinstance(sequence_id, int) and not isinstance(sequence_id, bool) and sequence_id >= 0
            and episode_valid and stream_valid
            and state == "gameplay" and type(stream_contiguous) is bool)
        if not valid:
            self.reset()
            return None
        fuel, timestamp = float(fuel), float(timestamp)
        identity = (episode_id, stream_id)
        # A valid sample after an explicit boundary can seed a new baseline,
        # but never compare across the boundary or retain pending confirmation.
        if stream_contiguous is False:
            self._seed(identity, timestamp, sequence_id, fuel)
            return None
        if self._identity != identity or self._timestamp is None:
            self._seed(identity, timestamp, sequence_id, fuel)
            return None
        delta = timestamp - self._timestamp
        if delta <= 0 or sequence_id <= self._sequence:
            self.reset()
            return None
        if delta > self.maximum_gap_seconds:
            self._seed(identity, timestamp, sequence_id, fuel)
            return None
        self._timestamp, self._sequence = timestamp, sequence_id
        if not self._armed:
            if fuel <= self._rearm_at:
                self._armed = True
            self._fuel = fuel
            self._remember(timestamp, fuel)
            return None
        event = None
        if self._pending is not None:
            pending = self._pending
            elapsed = timestamp-pending["start"]
            if (fuel-pending["baseline"] < pending["threshold"]-1e-12
                    or (pending["mode"] == "full_topup" and fuel < FULL_TOPUP_MINIMUM_FRACTION)
                    or elapsed > self.maximum_confirmation_seconds):
                self._pending = None
            else:
                pending["samples"] += 1
                pending["minimum"] = min(pending["minimum"], fuel)
                if (pending["samples"] >= self.confirmation_samples
                        and elapsed >= self.minimum_confirmation_seconds):
                    self._event_number += 1
                    event = {"kind": "refuel", "episode_id": episode_id,
                        "stream_id": stream_id, "sequence_id": sequence_id,
                        "event_number": self._event_number, "timestamp": timestamp,
                        "baseline_fraction": pending["baseline"],
                        "minimum_sustained_fraction": pending["minimum"],
                        "minimum_sustained_increase": pending["minimum"]-pending["baseline"],
                        "confirmation_samples": pending["samples"],
                        "confirmation_seconds": elapsed,
                        "detector_version": 2 if self.allow_full_topups else 1,
                        "detection_mode": pending["mode"]}
                    self._pending = None
                    self._armed = False
                    depletion = min(self.rearm_depletion, FULL_TOPUP_MINIMUM_INCREASE) if self.allow_full_topups else self.rearm_depletion
                    self._rearm_at = max(0.0, fuel-depletion)
        elif fuel-self._fuel >= self.minimum_increase-1e-12:
            self._pending = {"start": timestamp, "baseline": self._fuel,
                             "minimum": fuel, "samples": 1,
                             "threshold": self.minimum_increase, "mode": "large_rise"}
        elif self.allow_full_topups and fuel >= FULL_TOPUP_MINIMUM_FRACTION:
            # A one-frame low reading must not manufacture a small top-up.
            # Require three preceding continuous, stable readings spanning at
            # least .1s; compare against their maximum, not their lowest value.
            baseline = self._baseline_samples
            if (len(baseline) >= 3 and baseline[-1][0]-baseline[0][0] >= .1-1e-12
                    and max(v for _, v in baseline)-min(v for _, v in baseline) <= 2/136
                    and fuel-max(v for _, v in baseline) >= FULL_TOPUP_MINIMUM_INCREASE-1e-12):
                self._pending = {"start": timestamp, "baseline": max(v for _, v in baseline),
                                 "minimum": fuel, "samples": 1,
                                 "threshold": FULL_TOPUP_MINIMUM_INCREASE, "mode": "full_topup"}
        self._fuel = fuel
        self._remember(timestamp, fuel)
        return event
