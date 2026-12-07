"""Exact regression evidence for wheel-grid arithmetic and winner ordering."""
import json
from pathlib import Path

import numpy as np
import pytest

from dawn_rl.pose_vision import _HYPOTHESIS_SIDES, _wheel_hypothesis, _wheel_search


GOLDEN = json.loads(Path(__file__).with_name("pose_wheel_golden.json").read_text())


def inputs(case):
    yy, xx = np.indices((148, 268))
    pattern = case["mask_pattern"]
    mask = (np.zeros((148, 268), bool) if pattern == "empty" else
            np.ones((148, 268), bool) if pattern == "full" else
            (xx * 7 + yy * 11) % 23 < 9)
    axis = np.array(case["axis"])
    return (mask, np.array([64., 90.]), np.array(case["center"]), axis,
            np.array([-axis[1], axis[0]]), case["body_length"])


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda case: case["name"])
def test_wheel_grid_preserves_frozen_outputs_exactly(case):
    # Frozen before the optimization: includes first-winner ties, both image
    # edges, distinct radii, rotation, and the smallest supported body length.
    # Deliberately no approximate comparison: no numeric changes are intended.
    assert _wheel_search(*inputs(case), _HYPOTHESIS_SIDES) == case["expected"]


@pytest.mark.parametrize("side", range(4))
def test_single_hypothesis_retains_batch_order_and_exact_values(side):
    case = GOLDEN["cases"][2]
    axial, normal = _HYPOTHESIS_SIDES[side]
    assert _wheel_hypothesis(*inputs(case), int(axial), int(normal)) == case["expected"][side]


def _make_blue_garage_frame(*, add_red_canister: bool = False) -> np.ndarray:
    """Synthetic 1200x540 frame with a light-blue Garage car, dark tires, and optional red canister."""
    rgb = np.full((540, 1200, 3), (125, 205, 250), dtype=np.uint8)  # sky
    rgb[330:352, :, :] = (95, 185, 55)   # grass
    rgb[352:, :, :] = (120, 82, 42)      # dirt
    # Light-blue Garage body (~150x30 px, area ~4500, ratio >> 3)
    rgb[262:292, 200:350, :] = (20, 175, 230)
    # Two dark charcoal tires (R=36 < 60) underneath body
    yy, xx = np.ogrid[:540, :1200]
    for wx, wy, wr in ((232, 312, 19), (318, 312, 19)):
        d2 = (xx - wx) ** 2 + (yy - wy) ** 2
        rgb[(d2 >= (wr * 0.55) ** 2) & (d2 <= wr ** 2)] = (36, 44, 42)
        rgb[d2 < (wr * 0.55) ** 2] = (150, 155, 160)
    if add_red_canister:
        # Large red fuel canister (> 900 px) inside SCENE=(64, 90, 600, 386)
        rgb[255:295, 420:460, :] = (220, 35, 30)
    return rgb


def test_blue_garage_dark_tires_and_red_canister_fallback(monkeypatch):
    from dawn_rl import native_fast, pose_vision

    rgb = _make_blue_garage_frame(add_red_canister=True)
    native_res = pose_vision.estimate(rgb, known_gameplay=True)
    assert native_res["pose_accepted"] is True
    assert native_res["complete_wheel_pair"] is True
    assert abs(native_res["body_angle_deg"]) < 5.0
    assert native_res["ground"]["ground_valid"] is True

    monkeypatch.setattr(pose_vision._native_fast, "estimate_pose_and_ground_native", lambda _rgb: None)
    py_res = pose_vision.estimate(rgb, known_gameplay=True)
    assert py_res["pose_accepted"] is True
    assert py_res["complete_wheel_pair"] is True
    assert abs(py_res["body_angle_deg"] - native_res["body_angle_deg"]) < 0.1
    assert py_res["ground"]["ground_valid"] is True

    # Blank sky frame must abstain (both Python fallback and native C).
    blank = np.full((540, 1200, 3), (125, 205, 250), dtype=np.uint8)
    assert pose_vision.estimate(blank, known_gameplay=True)["pose_accepted"] is False
    monkeypatch.undo()
    assert pose_vision.estimate(blank, known_gameplay=True)["pose_accepted"] is False
    if native_fast.available():
        assert native_fast.estimate_pose_and_ground_native(blank).status == 1
