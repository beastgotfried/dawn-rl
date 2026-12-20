"""Calibrated HCR1 screen state, travelled-distance pixels, and episode rewards.

No emulator calls, subprocess OCR, LLM judgements, or privileged game state are
used here. Calibration is a local artifact built from explicitly labelled real
frames. Missing glyphs/states remain missing; a matching score is not a calibrated
probability. A distance reader must not be trained on its own OCR guesses.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from . import native_fast as _native_fast

STATES = frozenset({"gameplay", "paused", "terminal", "menu", "promotion", "bonus", "unknown"})
GLYPH_SIZE = (20, 32)
PATCH_SIZE = (32, 16)
# Exact bit counts let all labelled masks be compared in one NumPy operation
# instead of running two reductions per template for every recognized glyph.
_BYTE_POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1, dtype=np.uint8)
_BYTE_POPCOUNT.flags.writeable = False


def _finite(value: float, name: str, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")
    return float(value)


def _roi(value: Sequence[int], width: int, height: int) -> tuple[int, int, int, int]:
    if len(value) != 4 or any(type(v) is not int for v in value):
        raise ValueError("ROI must contain four integers")
    left, top, right, bottom = value
    if not 0 <= left < right <= width or not 0 <= top < bottom <= height:
        raise ValueError("ROI must be inside the calibrated frame")
    return left, top, right, bottom


def _rgb(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.shape != (height, width, 3):
        raise ValueError(f"frame must be RGB uint8 with calibrated shape {(height, width, 3)}")
    return frame


def _crop(frame: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    l, t, r, b = roi
    return frame[t:b, l:r]


@dataclass(frozen=True)
class RaceReading:
    state: str
    distance_m: float | None
    confidence: float
    terminal_reason: str | None = None
    detail: str = ""
    state_confidence: float | None = None

    def __post_init__(self):
        if self.state not in STATES:
            raise ValueError("invalid race state")
        if self.distance_m is not None:
            object.__setattr__(self, "distance_m", _finite(self.distance_m, "distance_m"))
        confidence = _finite(self.confidence, "confidence")
        if confidence > 1:
            raise ValueError("confidence must be in [0,1]")
        object.__setattr__(self, "confidence", confidence)
        state_confidence = confidence if self.state_confidence is None else _finite(self.state_confidence, "state_confidence")
        if state_confidence > 1:
            raise ValueError("state_confidence must be in [0,1]")
        object.__setattr__(self, "state_confidence", state_confidence)
        if self.terminal_reason is not None and self.state != "terminal":
            raise ValueError("terminal_reason requires terminal state")
        if self.state in {"unknown", "menu", "promotion", "bonus", "paused"} and self.distance_m is not None:
            raise ValueError("non-driving screens cannot report travelled distance")


@dataclass(frozen=True)
class GlyphTemplate:
    character: str
    mask: np.ndarray
    aspect: float

    def __post_init__(self):
        if self.character not in "0123456789m" or len(self.character) != 1:
            raise ValueError("glyph must be one digit or m")
        if not isinstance(self.mask, np.ndarray) or self.mask.shape != GLYPH_SIZE[::-1] or self.mask.dtype != bool or not self.mask.any():
            raise ValueError("glyph mask must be nonempty bool [32,20]")
        _finite(self.aspect, "glyph aspect", 1e-6)
        owned = self.mask.copy()
        owned.flags.writeable = False
        object.__setattr__(self, "mask", owned)


@dataclass(frozen=True)
class StatePatch:
    roi: tuple[int, int, int, int]
    pixels: np.ndarray

    def __post_init__(self):
        if not isinstance(self.pixels, np.ndarray) or self.pixels.shape != (PATCH_SIZE[1], PATCH_SIZE[0], 3) or self.pixels.dtype != np.uint8:
            raise ValueError("state patch must be RGB uint8 [16,32,3]")
        pixels = self.pixels.copy()
        pixels.flags.writeable = False
        object.__setattr__(self, "pixels", pixels)


@dataclass(frozen=True)
class StateTemplate:
    state: str
    patches: tuple[StatePatch, ...]
    max_error: float = 0.055
    terminal_reason: str | None = None

    def __post_init__(self):
        if self.state not in STATES - {"unknown"} or not self.patches:
            raise ValueError("state template requires a known state and patches")
        if not 0 < _finite(self.max_error, "max_error") < 0.5:
            raise ValueError("max_error must be in (0,0.5)")
        if self.terminal_reason is not None and self.state != "terminal":
            raise ValueError("terminal_reason requires terminal template")


@dataclass
class RaceCalibration:
    width: int = 1200
    height: int = 540
    distance_roi: tuple[int, int, int, int] = (340, 34, 620, 72)
    white_threshold: int = 190
    glyph_max_error: float = 0.09
    glyph_min_margin: float = 0.035
    glyphs: list[GlyphTemplate] = field(default_factory=list)
    states: list[StateTemplate] = field(default_factory=list)
    labelled_samples: list[dict] = field(default_factory=list)
    # Native source pixels, not extra waiting time or synthetic glyph borders.
    # Zero preserves the historical calibrated reader exactly.
    distance_padding_pixels: int = 0

    def __post_init__(self):
        if type(self.width) is not int or type(self.height) is not int or min(self.width, self.height) <= 0:
            raise ValueError("calibration geometry must be positive integers")
        self.distance_roi = _roi(self.distance_roi, self.width, self.height)
        if type(self.distance_padding_pixels) is not int or not 0 <= self.distance_padding_pixels <= 16:
            raise ValueError("distance padding must be an integer in [0,16] native pixels")
        if type(self.white_threshold) is not int or not 0 < self.white_threshold < 255:
            raise ValueError("white threshold must be an integer in (0,255)")
        if not 0 < _finite(self.glyph_max_error, "glyph_max_error") < 0.5:
            raise ValueError("glyph_max_error must be in (0,0.5)")
        if not 0 < _finite(self.glyph_min_margin, "glyph_min_margin") < 1:
            raise ValueError("glyph_min_margin must be in (0,1)")
        for template in self.states:
            for patch in template.patches:
                _roi(patch.roi, self.width, self.height)

    @property
    def missing_digits(self) -> tuple[str, ...]:
        found = {g.character for g in self.glyphs}
        return tuple(digit for digit in "0123456789" if digit not in found)

    @property
    def missing_states(self) -> tuple[str, ...]:
        found = {s.state for s in self.states}
        return tuple(state for state in ("gameplay", "paused", "menu", "terminal", "bonus", "promotion") if state not in found)

    @property
    def ready(self) -> bool:
        return not self.missing_digits and not self.missing_states and any(g.character == "m" for g in self.glyphs)

    def add_distance_sample(self, frame: np.ndarray, text: str, *, source: str = "explicitly labelled frame") -> None:
        _rgb(frame, self.width, self.height)
        if not text.endswith("m") or not text[:-1].isdigit() or len(text) > 8:
            raise ValueError("label must be explicit travelled-distance digits followed by m")
        components = _components(_crop(frame, self.distance_roi), self.white_threshold)
        # Tiny crown highlights are filtered by area; larger decoration is not
        # silently discarded to make an incorrect label fit.
        if len(components) != len(text):
            raise ValueError(f"label has {len(text)} glyphs but frame has {len(components)} components")
        additions = [GlyphTemplate(char, component[4], component[5]) for char, component in zip(text, components)]
        self.glyphs.extend(additions)
        self.labelled_samples.append({"source": source, "travelled_distance_text": text})

    def add_state_sample(self, frame: np.ndarray, state: str, rois: Sequence[Sequence[int]], *, source: str,
                         max_error: float = 0.055, terminal_reason: str | None = None) -> None:
        _rgb(frame, self.width, self.height)
        patches = []
        for raw in rois:
            roi = _roi(raw, self.width, self.height)
            pixels = np.asarray(Image.fromarray(_crop(frame, roi)).resize(PATCH_SIZE, Image.Resampling.BILINEAR)).copy()
            patches.append(StatePatch(roi, pixels))
        self.states.append(StateTemplate(state, tuple(patches), max_error, terminal_reason))
        self.labelled_samples.append({"source": source, "state": state, "rois": [list(p.roi) for p in patches]})

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        value = {"format_version": 1, "width": self.width, "height": self.height,
                 "distance_roi": list(self.distance_roi), "white_threshold": self.white_threshold,
                 "glyph_max_error": self.glyph_max_error, "glyph_min_margin": self.glyph_min_margin,
                 "glyphs": [{"character": g.character, "aspect": g.aspect,
                             "mask": ["".join("1" if p else "0" for p in row) for row in g.mask]} for g in self.glyphs],
                 "states": [{"state": s.state, "max_error": s.max_error, "terminal_reason": s.terminal_reason,
                             "patches": [{"roi": list(p.roi), "pixels": p.pixels.tolist()} for p in s.patches]} for s in self.states],
                 "labelled_samples": self.labelled_samples}
        if self.distance_padding_pixels:
            value["distance_padding_pixels"] = self.distance_padding_pixels
        destination.write_text(json.dumps(value, separators=(",", ":")) + "\n")
        return destination

    @classmethod
    def load(cls, path: str | Path) -> RaceCalibration:
        source = Path(path)
        if source.stat().st_size > 16 * 1024 * 1024:
            raise ValueError("race calibration exceeds 16 MiB")
        value = json.loads(source.read_text())
        if not isinstance(value, dict) or value.pop("format_version", None) != 1:
            raise ValueError("unsupported race calibration")
        glyphs = []
        for g in value.pop("glyphs"):
            rows = g["mask"]
            if len(rows) != 32 or any(not isinstance(row, str) or len(row) != 20 or set(row) - {"0", "1"} for row in rows):
                raise ValueError("invalid serialized glyph mask")
            glyphs.append(GlyphTemplate(g["character"], np.array([[p == "1" for p in row] for row in rows]), g["aspect"]))
        states = []
        for s in value.pop("states"):
            patches = []
            for p in s["patches"]:
                pixels = np.asarray(p["pixels"])
                if pixels.dtype.kind not in "ui" or np.any(pixels < 0) or np.any(pixels > 255):
                    raise ValueError("invalid state patch pixels")
                patches.append(StatePatch(tuple(p["roi"]), pixels.astype(np.uint8)))
            states.append(StateTemplate(s["state"], tuple(patches), s["max_error"], s["terminal_reason"]))
        return cls(glyphs=glyphs, states=states, **value)


def _components(rgb: np.ndarray, threshold: int, *, minimum_area: int | None = None) -> list[tuple]:
    """Exact four-connected white interiors using packed-row flood filling.

    Horizontal bit expansion replaces per-pixel Python neighbor visits. Only
    shared columns link adjacent rows, preserving the original connectivity,
    area cutoff, discovery order, and nearest-neighbor glyph normalization.
    """
    mask = rgb.min(axis=2) > threshold
    height, width = mask.shape
    rows = [int.from_bytes(row, 'little') for row in np.packbits(mask, axis=1, bitorder='little')]
    minimum_area = max(6, int(height * height * 0.011)) if minimum_area is None else minimum_area
    result = []
    for y in range(height):
        while rows[y]:
            pending = [(y, rows[y] & -rows[y])]
            component = {}
            while pending:
                cy, seed = pending.pop()
                span = seed & rows[cy]
                if not span:
                    continue
                while True:
                    expanded = (span | (span << 1) | (span >> 1)) & rows[cy]
                    if expanded == span:
                        break
                    span = expanded
                rows[cy] ^= span
                component[cy] = component.get(cy, 0) | span
                if cy and span & rows[cy - 1]:
                    pending.append((cy - 1, span & rows[cy - 1]))
                if cy + 1 < height and span & rows[cy + 1]:
                    pending.append((cy + 1, span & rows[cy + 1]))
            if sum(row.bit_count() for row in component.values()) < minimum_area:
                continue
            left = min((row & -row).bit_length() - 1 for row in component.values())
            right = max(row.bit_length() for row in component.values())
            top, bottom = min(component), max(component) + 1
            row_bytes = (right - left + 7) // 8
            packed = b''.join((component.get(row, 0) >> left).to_bytes(row_bytes, 'little') for row in range(top, bottom))
            interior = np.unpackbits(np.frombuffer(packed, dtype=np.uint8).reshape(bottom - top, row_bytes),
                                     axis=1, bitorder='little')[:, :right - left] * 255
            normalized = np.asarray(Image.fromarray(interior).resize(GLYPH_SIZE, Image.Resampling.NEAREST)) > 127
            result.append((left, top, right, bottom, normalized, (right - left) / (bottom - top)))
    return sorted(result, key=lambda component: component[0])


_DEFAULT_COMPONENTS = _components

class RaceVision:
    def __init__(self, calibration: RaceCalibration):
        if not isinstance(calibration, RaceCalibration):
            raise TypeError("calibration must be RaceCalibration")
        self.calibration = calibration
        self._bank_templates: tuple[GlyphTemplate, ...] = ()
        self._packed_masks = np.empty((0, GLYPH_SIZE[0] * GLYPH_SIZE[1] // 8), dtype=np.uint8)
        self._bank_aspects: tuple[float, ...] = ()
        self._aspect_indices = np.empty(0, dtype=np.intp)
        self._bank_characters: tuple[str, ...] = ()
        self._character_order = np.empty(0, dtype=np.intp)
        self._character_starts = np.empty(0, dtype=np.intp)
        self._state_bank_templates: tuple[StateTemplate, ...] = ()
        self._state_bank_entries: tuple[tuple[StateTemplate, float, tuple[tuple[tuple[int, int, int, int], np.ndarray], ...]], ...] = ()
        self._native_state_matcher: _native_fast.NativeStateMatcher | None = None

    def _state_bank(self):
        templates = tuple(self.calibration.states)
        if (len(templates) != len(self._state_bank_templates)
                or any(cur is not cached for cur, cached in zip(templates, self._state_bank_templates))):
            scale = float(255 * PATCH_SIZE[0] * PATCH_SIZE[1] * 3)
            self._state_bank_entries = tuple(
                (template, template.max_error * scale,
                 tuple((tuple(patch.roi), patch.pixels.astype(np.int16)) for patch in template.patches))
                for template in templates
            )
            self._state_bank_templates = templates
            self._native_state_matcher = None
            if _native_fast.available() and self._state_bank_entries:
                try:
                    self._native_state_matcher = _native_fast.NativeStateMatcher(
                        self.calibration.width, self.calibration.height, self._state_bank_entries
                    )
                except Exception:
                    self._native_state_matcher = None
        return self._state_bank_entries

    def _glyph_bank(self) -> tuple[tuple[GlyphTemplate, ...], np.ndarray]:
        # Calibration tools may append, replace, or reorder frozen templates
        # after construction. Observe those edits without stale cached scores.
        templates = tuple(self.calibration.glyphs)
        if (len(templates) != len(self._bank_templates)
                or any(current is not cached for current, cached in zip(templates, self._bank_templates))):
            masks = np.stack([template.mask.reshape(-1) for template in templates]) if templates else np.empty(
                (0, GLYPH_SIZE[0] * GLYPH_SIZE[1]), dtype=bool)
            self._packed_masks = np.packbits(masks, axis=1)
            # Many labelled samples have identical glyph dimensions. Compute
            # each scalar math.log penalty once, retaining the exact original
            # arithmetic and first-seen character order for tied scores.
            self._bank_aspects = tuple(dict.fromkeys(template.aspect for template in templates))
            aspect_indices = {aspect: index for index, aspect in enumerate(self._bank_aspects)}
            self._aspect_indices = np.array([aspect_indices[template.aspect] for template in templates], dtype=np.intp)
            self._bank_characters = tuple(dict.fromkeys(template.character for template in templates))
            groups = [[index for index, template in enumerate(templates) if template.character == character]
                      for character in self._bank_characters]
            self._character_order = np.array([index for group in groups for index in group], dtype=np.intp)
            self._character_starts = np.array([sum(map(len, groups[:index])) for index in range(len(groups))], dtype=np.intp)
            self._bank_templates = templates
        return self._bank_templates, self._packed_masks

    def _match_packed_components(self, n_found: int, boxes: np.ndarray, packed_arr: np.ndarray) -> tuple[float | None, float, str]:
        if not 2 <= n_found <= 8:
            return None, 0.0, "travelled-distance glyph segmentation failed"
        templates, packed_masks = self._glyph_bank()
        if not templates:
            return None, 0.0, "no labelled distance glyphs"
        text, scores = "", []
        for idx in range(n_found):
            errors = _native_fast.match_glyph_bank_native(packed_arr[idx], packed_masks)
            if errors is None:
                return None, 0.0, "travelled-distance glyph segmentation failed"
            bw = int(boxes[idx, 2]) - int(boxes[idx, 0])
            bh = int(boxes[idx, 3]) - int(boxes[idx, 1])
            aspect_val = bw / bh
            penalties = np.array([0.1 * abs(math.log(aspect_val / aspect)) for aspect in self._bank_aspects])
            errors = errors.astype(np.float64) + penalties[self._aspect_indices]
            character_errors = np.minimum.reduceat(errors[self._character_order], self._character_starts)
            ranked = sorted(((character, float(error)) for character, error in zip(self._bank_characters, character_errors)),
                            key=lambda pair: pair[1])
            char, error = ranked[0]
            margin = ranked[1][1] - error if len(ranked) > 1 else 0.0
            if error > self.calibration.glyph_max_error or margin < self.calibration.glyph_min_margin:
                return None, 0.0, "unrecognised or ambiguous travelled-distance glyph"
            text += char
            scores.append(1.0 - error)
        if not text.endswith("m") or not text[:-1].isdigit() or (len(text) > 2 and text.startswith("0")):
            return None, 0.0, "travelled-distance suffix/order check failed"
        return float(int(text[:-1])), min(scores), "labelled glyph-template match"

    def _distance(self, frame: np.ndarray) -> tuple[float | None, float, str]:
        cfg = self.calibration
        left, top, right, bottom = cfg.distance_roi
        core_width, core_height = right - left, bottom - top
        min_area = max(6, int(core_height * core_height * 0.011))
        if (_native_fast.available()
                and _components is _DEFAULT_COMPONENTS
                and "_match_distance_components" not in self.__dict__):
            ext = _native_fast.extract_distance_glyphs_native(
                frame, cfg.distance_roi, cfg.white_threshold, min_area, max_glyphs=16,
            )
            if ext is not None:
                n_found, boxes, _aspects, packed_arr = ext
                baseline = self._match_packed_components(n_found, boxes, packed_arr)
                padding = cfg.distance_padding_pixels
                if not padding:
                    return baseline
                clipped = any(
                    int(boxes[i, 0]) == 0 or int(boxes[i, 1]) == 0
                    or int(boxes[i, 2]) == core_width or int(boxes[i, 3]) == core_height
                    for i in range(min(n_found, len(boxes)))
                )
                if baseline[0] is not None and not clipped:
                    return baseline
                expanded = (max(0, left - padding), max(0, top - padding),
                            min(cfg.width, right + padding), min(cfg.height, bottom + padding))
                p_ext = _native_fast.extract_distance_glyphs_native(
                    frame, expanded, cfg.white_threshold, min_area, max_glyphs=16,
                )
                if p_ext is not None:
                    pn, pboxes, _paspects, ppacked = p_ext
                    ew, eh = expanded[2] - expanded[0], expanded[3] - expanded[1]
                    l, t, r, b = left - expanded[0], top - expanded[1], right - expanded[0], bottom - expanded[1]
                    if any(int(pboxes[i, 2]) <= l or int(pboxes[i, 0]) >= r
                           or int(pboxes[i, 3]) <= t or int(pboxes[i, 1]) >= b
                           for i in range(min(pn, len(pboxes)))):
                        return None, 0.0, "padded distance components outside calibrated anchor"
                    if any(int(pboxes[i, 0]) == 0 or int(pboxes[i, 1]) == 0
                           or int(pboxes[i, 2]) == ew or int(pboxes[i, 3]) == eh
                           for i in range(min(pn, len(pboxes)))):
                        return None, 0.0, "travelled-distance glyph remains clipped after padding"
                    result = self._match_packed_components(pn, pboxes, ppacked)
                    if result[0] is None:
                        return result
                    if baseline[0] is not None and baseline[0] != result[0]:
                        return None, 0.0, "core and padded distance readings disagree"
                    return result[0], result[1], f"labelled glyph-template match; source ROI padded {padding}px"
        components = _components(_crop(frame, cfg.distance_roi), cfg.white_threshold)
        baseline = self._match_distance_components(components)
        padding = cfg.distance_padding_pixels
        if not padding:
            return baseline
        clipped = any(c[0] == 0 or c[1] == 0 or c[2] == core_width or c[3] == core_height
                      for c in components)
        # Already complete, recognized core pixels need no broader search.
        if baseline[0] is not None and not clipped:
            return baseline
        expanded = (max(0, left-padding), max(0, top-padding),
                    min(cfg.width, right+padding), min(cfg.height, bottom+padding))
        crop = _crop(frame, expanded)
        padded = _components(crop, cfg.white_threshold,
                             minimum_area=max(6, int(core_height*core_height*0.011)))
        l, t, r, b = left-expanded[0], top-expanded[1], right-expanded[0], bottom-expanded[1]
        # Padding may complete a glyph crossing a calibrated boundary. It must
        # never import a different HUD number or silently drop a leading digit.
        if any(c[2] <= l or c[0] >= r or c[3] <= t or c[1] >= b for c in padded):
            return None, 0.0, "padded distance components outside calibrated anchor"
        if any(c[0] == 0 or c[1] == 0 or c[2] == crop.shape[1] or c[3] == crop.shape[0]
               for c in padded):
            return None, 0.0, "travelled-distance glyph remains clipped after padding"
        result = self._match_distance_components(padded)
        if result[0] is None:
            return result
        if baseline[0] is not None and baseline[0] != result[0]:
            return None, 0.0, "core and padded distance readings disagree"
        return result[0], result[1], f"labelled glyph-template match; source ROI padded {padding}px"

    def _match_distance_components(self, components: list[tuple]) -> tuple[float | None, float, str]:
        if not 2 <= len(components) <= 8:
            return None, 0.0, "travelled-distance glyph segmentation failed"
        templates, packed_masks = self._glyph_bank()
        text, scores = "", []
        for component in components:
            if not templates:
                return None, 0.0, "no labelled distance glyphs"
            packed = np.packbits(component[4])
            union = _BYTE_POPCOUNT[np.bitwise_or(packed, packed_masks)].sum(axis=1)
            difference = _BYTE_POPCOUNT[np.bitwise_xor(packed, packed_masks)].sum(axis=1)
            errors = difference / np.maximum(1, union)
            penalties = np.array([0.1 * abs(math.log(component[5] / aspect)) for aspect in self._bank_aspects])
            errors += penalties[self._aspect_indices]
            character_errors = np.minimum.reduceat(errors[self._character_order], self._character_starts)
            ranked = sorted(((character, float(error)) for character, error in zip(self._bank_characters, character_errors)),
                            key=lambda pair: pair[1])
            char, error = ranked[0]
            margin = ranked[1][1] - error if len(ranked) > 1 else 0.0
            if error > self.calibration.glyph_max_error or margin < self.calibration.glyph_min_margin:
                return None, 0.0, "unrecognised or ambiguous travelled-distance glyph"
            text += char
            scores.append(1.0 - error)
        if not text.endswith("m") or not text[:-1].isdigit() or (len(text) > 2 and text.startswith("0")):
            return None, 0.0, "travelled-distance suffix/order check failed"
        return float(int(text[:-1])), min(scores), "labelled glyph-template match"

    def analyze(self, frame: np.ndarray) -> RaceReading:
        cfg = self.calibration
        _rgb(frame, cfg.width, cfg.height)
        bank = self._state_bank()
        candidates = []
        if self._native_state_matcher is not None:
            errs = self._native_state_matcher.match(frame)
            for idx, (template, _max_sum, _patch_entries) in enumerate(bank):
                err = float(errs[idx])
                if err >= 0.0:
                    candidates.append((template, err))
        else:
            current_patches = {}
            inv_scale = 1.0 / float(255 * PATCH_SIZE[0] * PATCH_SIZE[1] * 3)
            for template, max_sum, patch_entries in bank:
                errors = []
                for roi, ref_pixels in patch_entries:
                    current = current_patches.get(roi)
                    if current is None:
                        current = np.asarray(Image.fromarray(_crop(frame, roi)).resize(
                            PATCH_SIZE, Image.Resampling.BILINEAR), dtype=np.int16)
                        current_patches[roi] = current
                    diff_sum = int(np.abs(current - ref_pixels).sum())
                    if diff_sum > max_sum:
                        break
                    errors.append(diff_sum * inv_scale)
                else:
                    candidates.append((template, max(errors)))
        # A known overlay can leave the background HUD intact. Its positively
        # matched template therefore overrides gameplay anchors. Conflicting
        # overlay classes still fail closed rather than guessing precedence.
        overlays = [(template, error) for template, error in candidates if template.state != "gameplay"]
        if overlays:
            candidates = overlays
        states = {template.state for template, _ in candidates}
        if not states or len(states) != 1:
            return RaceReading("unknown", None, 0.0, detail="no unique calibrated screen state")
        # The lower Second Chance body may remain visible when a toast covers
        # its heading/close control. A matching ready template is the stronger
        # evidence, even if the body-only match has a lower pixel error.
        ready_revive = [(template, error) for template, error in candidates
                        if template.terminal_reason == "revive_prompt"]
        if ready_revive and any(template.terminal_reason == "revive_prompt_obscured"
                                for template, _ in candidates):
            candidates = ready_revive
        template, error = min(candidates, key=lambda item: item[1])
        if template.state not in {"gameplay", "terminal"}:
            return RaceReading(template.state, None, 1.0 - error, detail="calibrated screen-patch match")
        distance, confidence, detail = self._distance(frame)
        if template.state == "terminal":
            # A terminal overlay may hide the travelled-distance HUD entirely.
            # The reward module then applies only its known terminal penalty.
            return RaceReading("terminal", distance, min(1.0 - error, confidence), template.terminal_reason or "terminal", detail,
                               state_confidence=1.0 - error)
        return RaceReading("gameplay", distance, min(1.0 - error, confidence), detail=detail,
                           state_confidence=1.0 - error)


class RewardUnavailable(ValueError):
    """An observation cannot produce a trustworthy transition reward."""


class ProgressReward:
    def __init__(self, *, distance_scale: float = 1.0, terminal_penalty: float = -5.0,
                 max_speed_mps: float = 100.0, quantization_slack_m: float = 1.0,
                 min_confidence: float = 0.9, max_gap_seconds: float = 0.25,
                 missing_grace_seconds: float = 0.0, version: int = 1):
        if type(version) is not int or version not in (1, 2):
            raise ValueError("unknown progress reward version")
        self.version = version
        self.max_distance_m = None
        self.last_info = {}
        self.distance_scale = _finite(distance_scale, "distance_scale")
        if isinstance(terminal_penalty, bool) or not math.isfinite(terminal_penalty) or terminal_penalty > 0:
            raise ValueError("terminal_penalty must be finite and nonpositive")
        self.terminal_penalty = float(terminal_penalty)
        self.max_speed_mps = _finite(max_speed_mps, "max_speed_mps", 1e-6)
        self.quantization_slack_m = _finite(quantization_slack_m, "quantization_slack_m")
        self.min_confidence = _finite(min_confidence, "min_confidence")
        if self.min_confidence > 1:
            raise ValueError("min_confidence must be <= 1")
        self.max_gap_seconds = _finite(max_gap_seconds, "max_gap_seconds", 1e-6)
        self.missing_grace_seconds = _finite(missing_grace_seconds, "missing_grace_seconds")
        self.distance_m: float | None = None
        self.timestamp: float | None = None  # Last observed frame, including deferred readings.
        self.measured_at: float | None = None  # Last actual trusted distance reading.
        self.deferred = False
        self.deferred_seconds = 0.0
        self.finished = False

    def reset(self, reading: RaceReading, timestamp: float) -> None:
        timestamp = _finite(timestamp, "timestamp")
        if (reading.state != "gameplay" or reading.distance_m is None
                or reading.confidence < self.min_confidence or reading.state_confidence < self.min_confidence):
            raise RewardUnavailable("reset requires readable high-confidence gameplay distance")
        self.distance_m, self.timestamp, self.finished = reading.distance_m, timestamp, False
        self.measured_at, self.deferred, self.deferred_seconds = timestamp, False, 0.0
        self.max_distance_m = reading.distance_m
        self.last_info = {}

    def advance(self, reading: RaceReading, timestamp: float, *, contiguous=True) -> float:
        timestamp = _finite(timestamp, "timestamp")
        if self.distance_m is None or self.timestamp is None or self.finished:
            raise RewardUnavailable("reward episode must be reset before advancing")
        dt = timestamp - self.timestamp
        if not 0 < dt <= self.max_gap_seconds:
            raise RewardUnavailable("reward timestamp is repeated, reversed, or too far from previous frame")
        if reading.state not in {"gameplay", "terminal"} or reading.state_confidence < self.min_confidence:
            raise RewardUnavailable("reward requires high-confidence gameplay or terminal state")
        if type(contiguous) is not bool:
            raise ValueError("progress continuity must be explicit")
        if self.version == 2:
            self.last_info = dict(reward_progress_version=2, progress_max_before_m=self.max_distance_m,
                progress_max_distance_m=self.max_distance_m, progress_new_max_m=0.0,
                progress_scale=self.distance_scale, progress_contiguous=contiguous,
                progress_distance_trusted=False)
        assert self.measured_at is not None
        measured_dt = timestamp - self.measured_at
        if reading.distance_m is None or reading.confidence < self.min_confidence:
            if reading.state == "terminal":
                # No progress is imputed under a terminal overlay. Retain the
                # last measured distance; unmeasurable final progress is omitted.
                self.timestamp, self.finished = timestamp, True
                self.deferred, self.deferred_seconds = False, 0.0
                return self.terminal_penalty
            if self.missing_grace_seconds <= 0 or measured_dt > self.missing_grace_seconds:
                raise RewardUnavailable("travelled distance is unreadable beyond the configured grace period")
            # Explicit sparse reward: zero is a deferred reward, NOT a measured
            # zero displacement. A following trusted measurement awards the
            # accumulated signed delta once. Screen-state confidence and source
            # cadence must remain valid throughout this interval.
            self.timestamp = timestamp
            self.deferred, self.deferred_seconds = True, measured_dt
            return 0.0
        # A late resumed measurement must not bypass the missing-data deadline.
        if self.deferred and measured_dt > self.missing_grace_seconds:
            raise RewardUnavailable("distance measurement resumed after the configured grace period")
        delta = reading.distance_m - self.distance_m
        if abs(delta) > self.max_speed_mps * measured_dt + self.quantization_slack_m:
            raise RewardUnavailable("travelled-distance jump exceeds the configured physical bound")
        if self.version == 2:
            # Resumed OCR or source changes establish a new frontier without
            # paying for an unobserved interval. The old frontier never resets.
            progress = (max(0.0, reading.distance_m - self.max_distance_m)
                        if contiguous and not self.deferred and reading.state == "gameplay" else 0.0)
            self.max_distance_m = max(self.max_distance_m, reading.distance_m)
            self.last_info.update(progress_max_distance_m=self.max_distance_m,
                                  progress_new_max_m=progress, progress_distance_trusted=True)
            delta = progress
        self.distance_m, self.timestamp, self.measured_at = reading.distance_m, timestamp, timestamp
        self.deferred, self.deferred_seconds = False, 0.0
        self.finished = reading.state == "terminal"
        return delta * self.distance_scale + (self.terminal_penalty if self.finished else 0.0)



@dataclass(frozen=True)
class ResetAction:
    kind: str
    point: tuple[int, int] | None
    reason: str


class ResetPlanner:
    """Bounded pure planner; the caller observes a new frame after every tap.

    Coordinates are in ORIGINAL 2400x1080 input space, not stream pixels.
    No terminal/promotion/bonus tap is invented when its calibration is absent.
    Bonus dismissal selects its observed close control, never an ad/reward CTA.
    """
    def __init__(self, *, start=(1798, 730), pause=(2234, 80), restart=(1260, 470),
                 start_regular: tuple[int, int] | None = None,
                 terminal_restart: tuple[int, int] | None = None,
                 bonus_dismiss: tuple[int, int] | None = None,
                 retry_interval_seconds: float = 1.0, timeout_seconds: float = 20.0,
                 max_taps: int = 12, reset_distance_tolerance_m: float = 1.0):
        self.points = {"menu": start, "gameplay": pause, "paused": restart,
                       "promotion": start_regular, "terminal": terminal_restart,
                       "bonus": bonus_dismiss}
        for point in self.points.values():
            if point is not None and (len(point) != 2 or any(type(v) is not int or v < 0 for v in point)):
                raise ValueError("reset coordinates must be nonnegative integer pairs")
        self.retry_interval = _finite(retry_interval_seconds, "retry interval", 1e-6)
        self.timeout = _finite(timeout_seconds, "timeout", 1e-6)
        if type(max_taps) is not int or max_taps <= 0:
            raise ValueError("max_taps must be positive integer")
        self.max_taps = max_taps
        self.tolerance = _finite(reset_distance_tolerance_m, "reset distance tolerance")
        self.begin()

    def begin(self):
        self.started_at: float | None = None
        self.last_tap: float | None = None
        self.last_read: float | None = None
        self.taps = 0

    def next(self, reading: RaceReading, now: float) -> ResetAction:
        now = _finite(now, "now")
        if self.last_read is not None and now <= self.last_read:
            raise ValueError("reset planner requires increasing observation timestamps")
        self.last_read = now
        if self.started_at is None:
            self.started_at = now
        if now - self.started_at > self.timeout:
            return ResetAction("blocked", None, "reset timed out")
        if reading.state == "gameplay" and reading.distance_m is not None and reading.confidence >= 0.9 and reading.distance_m <= self.tolerance:
            return ResetAction("ready", None, "verified gameplay near zero travelled metres")
        if self.last_tap is not None and now - self.last_tap < self.retry_interval:
            return ResetAction("wait", None, "waiting for previous UI transition")
        if reading.state == "unknown" or reading.confidence < 0.9:
            return ResetAction("wait", None, "screen state is not calibrated/confident")
        if self.taps >= self.max_taps:
            return ResetAction("blocked", None, "reset tap budget exhausted")
        point = self.points.get(reading.state)
        if point is None:
            return ResetAction("blocked", None, f"no calibrated reset action for {reading.state}")
        self.taps += 1
        self.last_tap = now
        return ResetAction("tap", tuple(point), f"advance reset from {reading.state}")


def build_archived_calibration(archive: str | Path, *, menu_frame: str | Path | None = None) -> RaceCalibration:
    """Seed only visually checked labels from the recorded 2400x1080 setup.

    This intentionally does NOT create missing digits or a terminal template.
    Live labelled examples must complete them before a training readiness pass.
    """
    root = Path(archive)
    calibration = RaceCalibration()
    def load(name: str | Path) -> np.ndarray:
        with Image.open(name) as image:
            if image.size != (2400, 1080):
                raise ValueError("archived reference must be the verified 2400x1080 layout")
            return np.asarray(image.convert("RGB").resize((1200, 540), Image.Resampling.BILINEAR)).copy()
    samples = {"accelerate-smoke/before.png": "0m", "accelerate-smoke/after.png": "6m",
               "brake-smoke/before.png": "11m", "brake-smoke/after.png": "20m",
               "coast-smoke/before.png": "20m", "coast-smoke/after.png": "20m", "gas-1000.png": "28m"}
    for name, label in samples.items():
        path = root / name
        if path.is_file():
            calibration.add_distance_sample(load(path), label, source=str(path))
    # Small fixed UI marks, excluding terrain, distances and changing fuel fill.
    calibration.add_state_sample(load(root / "gas-1000.png"), "gameplay",
                                 [(1097, 20, 1136, 60), (118, 5, 153, 40)],
                                 source=str(root / "gas-1000.png"))
    calibration.add_state_sample(load(root / "paused-calibration.png"), "paused",
                                 [(585, 45, 675, 74), (603, 218, 690, 247)],
                                 source=str(root / "paused-calibration.png"))
    if menu_frame is not None:
        calibration.add_state_sample(load(menu_frame), "menu",
                                     [(562, 72, 702, 98), (851, 347, 939, 382)], source=str(menu_frame))
    return calibration


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed local HCR1 race calibration from explicitly labelled archived frames")
    parser.add_argument("--archive", type=Path, default=Path("artifacts/hcr1"))
    parser.add_argument("--menu-frame", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    calibration = build_archived_calibration(args.archive, menu_frame=args.menu_frame)
    calibration.save(args.output)
    print(json.dumps({"calibration": str(args.output), "ready": calibration.ready,
                      "missing_digits": list(calibration.missing_digits), "missing_states": list(calibration.missing_states),
                      "labelled_samples": len(calibration.labelled_samples), "live_validated": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
