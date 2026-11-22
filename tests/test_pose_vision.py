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
