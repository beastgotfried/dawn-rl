"""Native Apple Silicon (BNNS AMX + NEON) accelerator bindings for Dawn-RL.

Compiles ``src/dawn_rl/_native/dawn_fast.c`` on demand into ``libdawn_fast.dylib``
on macOS arm64. Falls back cleanly (``available() == False``) on unsupported
platforms or if compilation fails.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
import subprocess
import threading
from typing import Any

import numpy as np

_NATIVE_DIR = Path(__file__).resolve().parent / "_native"
_SOURCE_PATH = _NATIVE_DIR / "dawn_fast.c"
_DYLIB_PATH = _NATIVE_DIR / "libdawn_fast.dylib"

_LOAD_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None
_LOAD_ATTEMPTED = False


class DawnPoseResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int),
        ("body_cx", ctypes.c_float),
        ("body_cy", ctypes.c_float),
        ("body_length", ctypes.c_float),
        ("body_ratio", ctypes.c_float),
        ("body_area", ctypes.c_int),
        ("body_bbox", ctypes.c_int * 4),
        ("wheel_cx", ctypes.c_float * 4),
        ("wheel_cy", ctypes.c_float * 4),
        ("wheel_r", ctypes.c_float * 4),
        ("wheel_ring", ctypes.c_float * 4),
        ("wheel_out", ctypes.c_float * 4),
        ("wheel_score", ctypes.c_float * 4),
        ("wheel_axial", ctypes.c_int * 4),
        ("wheel_normal", ctypes.c_int * 4),
        ("winner_side", ctypes.c_int),
        ("body_angle_deg", ctypes.c_float),
        ("sem_ax", ctypes.c_float),
        ("sem_ay", ctypes.c_float),
        ("ground_valid", ctypes.c_int),
        ("has_rear_clr", ctypes.c_int),
        ("has_front_clr", ctypes.c_int),
        ("rear_clr", ctypes.c_float),
        ("front_clr", ctypes.c_float),
        ("has_slope_under", ctypes.c_int),
        ("has_slope_ahead", ctypes.c_int),
        ("slope_under_deg", ctypes.c_float),
        ("slope_ahead_deg", ctypes.c_float),
        ("valid_terrain_fraction", ctypes.c_float),
    ]


def _compile_if_needed() -> bool:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    if not _SOURCE_PATH.is_file():
        return False
    needs_build = (
        not _DYLIB_PATH.is_file()
        or _DYLIB_PATH.stat().st_mtime < _SOURCE_PATH.stat().st_mtime
    )
    if not needs_build:
        return True
    tmp_out = _DYLIB_PATH.with_suffix(f".tmp.{os.getpid()}.dylib")
    cmd = [
        "clang", "-O3", "-mcpu=native", "-shared", "-fPIC",
        "-Wno-deprecated-declarations",
        "-framework", "Accelerate",
        str(_SOURCE_PATH), "-o", str(tmp_out),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if res.returncode != 0:
            tmp_out.unlink(missing_ok=True)
            return False
        os.replace(tmp_out, _DYLIB_PATH)
        return True
    except Exception:
        tmp_out.unlink(missing_ok=True)
        return False


def _configure_signatures(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    ci = ctypes.c_int

    # HUD preprocessor
    lib.dawn_hud_prep_create.argtypes = [ci] * 16
    lib.dawn_hud_prep_create.restype = vp
    lib.dawn_hud_prep_free.argtypes = [vp]
    lib.dawn_hud_prep_free.restype = None
    lib.dawn_hud_prep_run.argtypes = [vp, vp, vp, vp, vp]
    lib.dawn_hud_prep_run.restype = None

    # State matcher
    lib.dawn_state_matcher_create.argtypes = [ci, ci, ci, vp, ci, vp, vp, vp, vp]
    lib.dawn_state_matcher_create.restype = vp
    lib.dawn_state_matcher_free.argtypes = [vp]
    lib.dawn_state_matcher_free.restype = None
    lib.dawn_state_matcher_run.argtypes = [vp, vp, vp]
    lib.dawn_state_matcher_run.restype = None

    # Distance glyph extractor & matcher
    lib.dawn_extract_distance_glyphs.argtypes = [vp, ci, ci, ci, ci, ci, ci, ci, ci, vp, vp, vp]
    lib.dawn_extract_distance_glyphs.restype = ci
    lib.dawn_match_glyph_bank.argtypes = [vp, vp, ci, vp]
    lib.dawn_match_glyph_bank.restype = None

    # Pose + ground estimator
    lib.dawn_estimate_pose_and_ground.argtypes = [vp, ctypes.POINTER(DawnPoseResult)]
    lib.dawn_estimate_pose_and_ground.restype = None

    # BNNS policy inference
    lib.dawn_bnns_create.argtypes = [ci] * 16 + [vp] * 16
    lib.dawn_bnns_create.restype = vp
    lib.dawn_bnns_free.argtypes = [vp]
    lib.dawn_bnns_free.restype = None
    lib.dawn_bnns_forward.argtypes = [vp, vp, vp, vp, vp, vp, vp]
    lib.dawn_bnns_forward.restype = None

    # Direct zero-copy raw-frame -> model forward
    lib.dawn_direct_prep_and_infer.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp]
    lib.dawn_direct_prep_and_infer.restype = None


def get_lib() -> ctypes.CDLL | None:
    global _LIB, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED:
        return _LIB
    with _LOAD_LOCK:
        if _LOAD_ATTEMPTED:
            return _LIB
        _LOAD_ATTEMPTED = True
        if os.environ.get("DAWN_RL_DISABLE_NATIVE_FAST", "").strip() in {"1", "true", "yes"}:
            return None
        if not _compile_if_needed():
            return None
        try:
            lib = ctypes.CDLL(str(_DYLIB_PATH))
            _configure_signatures(lib)
            _LIB = lib
        except Exception:
            _LIB = None
        return _LIB


def available() -> bool:
    return get_lib() is not None


class NativeHudPreprocessor:
    """Single-pass NEON preprocessor matching HudObservationBuilder."""

    def __init__(
        self,
        src_w: int, src_h: int,
        fuel_roi: tuple[int, int, int, int],
        rpm_roi: tuple[int, int, int, int],
        scene_w: int = 160, scene_h: int = 72,
        fuel_w: int = 96, fuel_h: int = 16,
        rpm_w: int = 64, rpm_h: int = 48,
    ) -> None:
        lib = get_lib()
        if lib is None:
            raise RuntimeError("libdawn_fast is unavailable")
        self._lib = lib
        self._scene_shape = (3, scene_h, scene_w)
        self._fuel_shape = (3, fuel_h, fuel_w)
        self._rpm_shape = (3, rpm_h, rpm_w)
        self._handle = lib.dawn_hud_prep_create(
            src_w, src_h,
            fuel_roi[0], fuel_roi[1], fuel_roi[2], fuel_roi[3],
            rpm_roi[0], rpm_roi[1], rpm_roi[2], rpm_roi[3],
            scene_w, scene_h, fuel_w, fuel_h, rpm_w, rpm_h,
        )
        if not self._handle:
            raise RuntimeError("failed to initialize DawnHudPrep")
        self._lock = threading.Lock()

    @property
    def handle(self) -> int:
        return self._handle

    def run(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        src = frame if frame.flags.c_contiguous else np.ascontiguousarray(frame)
        scene = np.empty(self._scene_shape, dtype=np.uint8)
        fuel = np.empty(self._fuel_shape, dtype=np.uint8)
        rpm = np.empty(self._rpm_shape, dtype=np.uint8)
        with self._lock:
            self._lib.dawn_hud_prep_run(
                self._handle,
                src.ctypes.data,
                scene.ctypes.data,
                fuel.ctypes.data,
                rpm.ctypes.data,
            )
        return scene, fuel, rpm

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib is not None:
            self._handle = None
            lib.dawn_hud_prep_free(handle)


class NativeStateMatcher:
    """Compiled C/NEON state-patch matcher with per-frame ROI deduplication & early exit."""

    def __init__(self, frame_w: int, frame_h: int, state_bank_entries: tuple[Any, ...]) -> None:
        lib = get_lib()
        if lib is None:
            raise RuntimeError("libdawn_fast is unavailable")
        self._lib = lib
        self._num_templates = len(state_bank_entries)
        roi_to_idx: dict[tuple[int, int, int, int], int] = {}
        unique_rois: list[int] = []
        tmpl_counts: list[int] = []
        tmpl_max_sums: list[int] = []
        all_patch_indices: list[int] = []
        all_ref_pixels: list[np.ndarray] = []

        for _tmpl, max_sum, patch_entries in state_bank_entries:
            tmpl_counts.append(len(patch_entries))
            tmpl_max_sums.append(int(max_sum))
            for roi, ref_int16 in patch_entries:
                idx = roi_to_idx.get(roi)
                if idx is None:
                    idx = len(roi_to_idx)
                    roi_to_idx[roi] = idx
                    unique_rois.extend(roi)
                all_patch_indices.append(idx)
                all_ref_pixels.append(np.ascontiguousarray(ref_int16.astype(np.uint8)))

        rois_arr = np.asarray(unique_rois, dtype=np.int32)
        counts_arr = np.asarray(tmpl_counts, dtype=np.int32)
        maxs_arr = np.asarray(tmpl_max_sums, dtype=np.int32)
        pidx_arr = np.asarray(all_patch_indices, dtype=np.int32)
        refs_arr = (
            np.ascontiguousarray(np.concatenate([p.reshape(-1) for p in all_ref_pixels]))
            if all_ref_pixels
            else np.empty(0, dtype=np.uint8)
        )
        self._handle = lib.dawn_state_matcher_create(
            frame_w, frame_h,
            len(roi_to_idx), rois_arr.ctypes.data if rois_arr.size else 0,
            self._num_templates,
            counts_arr.ctypes.data if counts_arr.size else 0,
            maxs_arr.ctypes.data if maxs_arr.size else 0,
            pidx_arr.ctypes.data if pidx_arr.size else 0,
            refs_arr.ctypes.data if refs_arr.size else 0,
        )
        if not self._handle:
            raise RuntimeError("failed to initialize DawnStateMatcher")
        self._out = np.empty(self._num_templates, dtype=np.float32)
        self._lock = threading.Lock()

    def match(self, frame: np.ndarray) -> np.ndarray:
        src = frame if frame.flags.c_contiguous else np.ascontiguousarray(frame)
        with self._lock:
            self._lib.dawn_state_matcher_run(self._handle, src.ctypes.data, self._out.ctypes.data)
            return self._out.copy()

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib is not None:
            self._handle = None
            lib.dawn_state_matcher_free(handle)


def extract_distance_glyphs_native(
    frame: np.ndarray,
    roi: tuple[int, int, int, int],
    white_threshold: int,
    minimum_area: int,
    max_glyphs: int = 16,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray] | None:
    lib = get_lib()
    if lib is None:
        return None
    src = frame if frame.flags.c_contiguous else np.ascontiguousarray(frame)
    boxes = np.empty((max_glyphs, 4), dtype=np.int32)
    aspects = np.empty(max_glyphs, dtype=np.float32)
    packed = np.empty((max_glyphs, 80), dtype=np.uint8)
    n = lib.dawn_extract_distance_glyphs(
        src.ctypes.data, src.shape[1],
        roi[0], roi[1], roi[2], roi[3],
        white_threshold, minimum_area, max_glyphs,
        boxes.ctypes.data, aspects.ctypes.data, packed.ctypes.data,
    )
    if n < 0:
        return None
    return int(n), boxes[: min(n, max_glyphs)], aspects[: min(n, max_glyphs)], packed[: min(n, max_glyphs)]


def match_glyph_bank_native(glyph_packed_80: np.ndarray, bank_packed_80: np.ndarray) -> np.ndarray | None:
    lib = get_lib()
    if lib is None:
        return None
    g = np.ascontiguousarray(glyph_packed_80, dtype=np.uint8)
    b = np.ascontiguousarray(bank_packed_80, dtype=np.uint8)
    out = np.empty(b.shape[0], dtype=np.float32)
    lib.dawn_match_glyph_bank(g.ctypes.data, b.ctypes.data, b.shape[0], out.ctypes.data)
    return out


def estimate_pose_and_ground_native(rgb_1200x540: np.ndarray) -> DawnPoseResult | None:
    lib = get_lib()
    if lib is None:
        return None
    src = rgb_1200x540 if rgb_1200x540.flags.c_contiguous else np.ascontiguousarray(rgb_1200x540)
    res = DawnPoseResult()
    lib.dawn_estimate_pose_and_ground(src.ctypes.data, ctypes.byref(res))
    return res


__all__ = [
    "DawnPoseResult",
    "NativeHudPreprocessor",
    "NativeStateMatcher",
    "available",
    "estimate_pose_and_ground_native",
    "extract_distance_glyphs_native",
    "get_lib",
    "match_glyph_bank_native",
]
