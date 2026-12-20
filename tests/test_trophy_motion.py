"""Synthetic camera/vehicle motion contracts for TrophyMotion."""
import numpy as np
import pytest

from dawn_rl.trophy_motion import TrophyMotion, cv2


pytestmark = pytest.mark.skipif(cv2 is None,
                                reason='optional OpenCV fast extra')


def pose(x=600.0, y=300.0, radius=18.0):
    return {
        'pose_accepted': True,
        'body_component': {
            'center': [x, y], 'length_px': 150.0,
            'bbox': [x - 75.0, y - 25.0, x + 75.0, y + 25.0],
        },
        'body_axis_endpoints': [[x - 75.0, y], [x + 75.0, y]],
        'wheel_centers': [
            {'identity': 'rear', 'center': [x - 55.0, y + 20.0], 'radius_px': radius},
            {'identity': 'front', 'center': [x + 55.0, y + 20.0], 'radius_px': radius},
        ],
    }


def scene(camera_x=0, truck_x=0, *, hud_x=None):
    """A textured scene with a simple truck and an independently moving HUD."""
    rng = np.random.default_rng(42)
    base = rng.integers(20, 220, size=(540, 1200, 1), dtype=np.uint8)
    rgb = np.repeat(base, 3, axis=2)
    # Large coloured blocks provide stable, trackable corners after downsample.
    for y in range(80, 460, 45):
        for x in range(40, 1160, 70):
            rgb[y:y + 24, x:x + 26] = (80, 145, 210)
    # The scene layer follows the camera.  The truck is overlaid afterward so
    # its additional ``truck_x`` displacement is relative to that layer.
    rgb = np.roll(rgb, camera_x, axis=1)
    # The truck is a solid, deliberately masked rectangle.
    x0, x1 = 525 + camera_x + truck_x, 675 + camera_x + truck_x
    rgb[275:325, max(0, x0):min(1200, x1)] = (240, 120, 25)
    for cx in (545 + camera_x + truck_x, 655 + camera_x + truck_x):
        yy, xx = np.ogrid[:540, :1200]
        tire = (xx - cx) ** 2 + (yy - 325) ** 2 <= 18 ** 2
        rgb[tire] = (45, 45, 45)
    if hud_x is not None:
        # This is intentionally outside the scene mask and must not become a
        # camera estimate or a tire-motion signal.
        rgb[490:520, max(0, hud_x):min(1200, hud_x + 80)] = (250, 250, 250)
    return rgb


def test_stationary_truck_with_camera_pan_and_zoom_is_zero():
    motion = TrophyMotion()
    assert motion.update(scene(), pose(), 0.0) is None
    first = motion.update(scene(camera_x=8), pose(x=608), .1)
    assert first == pytest.approx(0.0, abs=.12)
    zoom = cv2.getRotationMatrix2D((608, 300), 0., 1.02)
    second = motion.update(cv2.warpAffine(scene(camera_x=8), zoom, (1200, 540)), pose(x=608), .2)
    assert second == pytest.approx(0., abs=.3)


def test_fixed_camera_reversing_truck_is_negative():
    motion = TrophyMotion()
    assert motion.update(scene(), pose(), 1.0) is None
    value = motion.update(scene(truck_x=-9), pose(x=591), 1.1)
    assert value is not None
    assert value < -3.0
    assert value == pytest.approx(-5.0, abs=1.2)


def test_moving_hud_does_not_leak_into_camera_or_vehicle_motion():
    motion = TrophyMotion()
    assert motion.update(scene(hud_x=100), pose(), 2.0) is None
    value = motion.update(scene(hud_x=700), pose(), 2.1)
    assert value == pytest.approx(0.0, abs=.12)


def test_no_texture_missing_pose_bad_timing_and_reset_abstain():
    motion = TrophyMotion()
    blank = np.zeros((540, 1200, 3), dtype=np.uint8)
    assert motion.update(blank, pose(), 0.0) is None
    assert motion.update(scene(), None, .1) is None
    assert motion.update(scene(), pose(), .1) is None
    assert motion.update(scene(), pose(), .1) is None
    motion.reset()
    assert motion.update(scene(), pose(), 1.0) is None
