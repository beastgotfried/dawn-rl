"""Behavioral contracts for the opt-in frozen Countryside control heuristic."""
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw

import dawn_rl.countryside_assist as module
from dawn_rl.countryside_assist import CountrysideAssist
from dawn_rl.hcr import HCRAction

GAS = HCRAction.ACCELERATE
BRAKE = HCRAction.BRAKE_REVERSE
COAST = HCRAction.COAST


def truck(angle=0):
    image = Image.new('RGB', (1200, 540))
    ImageDraw.Draw(image).polygon([(115, 214), (315, 230), (115, 246)], fill=(253, 172, 17))
    return np.array(image.rotate(angle, center=(210, 230)))


@pytest.fixture
def scene(monkeypatch):
    pytest.importorskip('cv2')
    evidence = {'angle': 20., 'deck': None, 'hill': None}
    monkeypatch.setattr(module, 'pitch', lambda rgb: evidence['angle'])
    monkeypatch.setattr(module, 'extended_pitch', lambda rgb: None)
    monkeypatch.setattr(module, 'deck', lambda rgb: evidence['deck'])
    monkeypatch.setattr(module, 'climb', lambda rgb, angle: evidence['hill'])
    return evidence


def stalled(scene, *, below=False):
    scene['deck'] = (80, 500, -1.5 if below else 0., 0.)
    assist = CountrysideAssist()
    commands = [assist.correct(truck(), 1 + n / 10, 1080., COAST) for n in range(10)]
    assert commands[-1] == BRAKE
    return assist


def test_opencv_is_optional_until_image_analysis():
    subprocess.run([sys.executable, '-c',
                    "import sys; sys.modules['cv2'] = None; "
                    "from dawn_rl.countryside_assist import CountrysideAssist; CountrysideAssist()"],
                   check=True)


def test_real_paint_flat_steep_and_no_pose():
    pytest.importorskip('cv2')
    assist = CountrysideAssist()
    assert assist.correct(truck(), 1., 20., BRAKE) == GAS
    assert assist.correct(truck(50), 1.1, 21., GAS) == BRAKE
    assert assist.correct(np.zeros((540, 1200, 3), np.uint8), 1.2, 22., COAST) == COAST
    assert assist.last is None and not assist.history


def test_stuck_bridge_reverses_then_rearms_without_repeated_reverse(scene):
    assist = stalled(scene)
    assert assist.attempt == 1 and assist.events['reset'] == 1
    assert assist.correct(truck(), 2., 1080., GAS) == BRAKE
    commands = [assist.correct(truck(), 2.1 + n / 10, 1080., COAST) for n in range(11)]
    assert commands[-1] == GAS
    assert assist.attempt == 1


def test_rear_below_deck_triggers_recovery_before_generic_stall(scene):
    scene['angle'] = 0.  # Generic stalled-pitch trigger requires angle > 5.
    assist = stalled(scene, below=True)
    assert assist.trap >= 3 and assist.events['below']
    scene['deck'] = (80, 500, None, 0.)
    assist.correct(truck(), 2., 1080., COAST)
    assert assist.trap == 0


def test_deck_geometry_measures_rear_below_surface_and_rejects_missing_wheels():
    pytest.importorskip('cv2')
    image = Image.new('RGB', (1200, 540))
    draw = ImageDraw.Draw(image)
    draw.rectangle((80, 270, 500, 273), fill=(188, 156, 120))
    for x, y in ((160, 300), (290, 210)):
        draw.ellipse((x - 20, y - 20, x + 20, y + 20), outline=(75, 75, 75), width=5)
    result = module.deck(np.array(image))
    assert result[:2] == (80, 500)
    assert result[2] < -1.0 and result[3] > 1.0
    image = Image.new('RGB', (1200, 540))
    ImageDraw.Draw(image).rectangle((80, 270, 500, 273), fill=(188, 156, 120))
    assert module.deck(np.array(image)) == (80, 500, None, None)


@pytest.mark.parametrize('distance', [None, float('nan'), float('inf'), -1, True, '1080'])
def test_invalid_distance_clears_recovery_and_defers_to_policy(scene, distance):
    assist = stalled(scene)
    assert assist.correct(truck(), 2., distance, COAST) == COAST
    assert assist.record is None and assist.last_gain is None
    assert assist.reverse_to == assist.rearm == assist.back_until == 0
    assert assist.correct(truck(), 2.1, 1080., BRAKE) == GAS


@pytest.mark.parametrize('timestamp', [None, float('nan'), float('inf'), -1, True, 1.9, 1.8])
def test_invalid_or_nonincreasing_time_discards_recovery(scene, timestamp):
    assist = stalled(scene)
    assert assist.correct(truck(), timestamp, 1080., COAST) == COAST
    assert assist.last is None and assist.reverse_to == 0


@pytest.mark.parametrize('rgb', [None, np.zeros((540, 1199, 3), np.uint8),
                                 np.zeros((540, 1200, 3), float)])
def test_invalid_frame_discards_recovery(scene, rgb):
    assist = stalled(scene)
    assert assist.correct(rgb, 2., 1080., COAST) == COAST
    assert assist.last is None and assist.reverse_to == 0


def test_lost_pose_and_temporal_gap_do_not_resume_old_reverse(scene):
    assist = stalled(scene)
    scene['angle'] = None
    assert assist.correct(truck(), 2., 1080., COAST) == COAST
    scene['angle'] = 20.
    assert assist.correct(truck(), 2.1, 1080., BRAKE) == GAS
    assist = stalled(scene)
    assert assist.correct(truck(), 2.3, 1080., BRAKE) == GAS
    assert assist.record[1] == 0 and len(assist.history) == 1
    assert assist.attempt == 0 and assist.reverse_to == 0


@pytest.mark.parametrize('distance, angle, expected', [
    (915., 50., BRAKE), (915., 40., COAST), (915., 30., GAS),
    (1005., 40., BRAKE), (1005., 28., COAST), (1005., 15., GAS),
    (1025., 50., GAS),
])
def test_course_approach_windows(scene, distance, angle, expected):
    scene['angle'] = angle
    assert CountrysideAssist().correct(truck(), 1., distance, COAST) == expected


def test_hill_contact_and_bridge_alignment(scene):
    scene['angle'] = 30.
    scene['deck'] = (80, 500, 0., 0.)
    assert CountrysideAssist().correct(truck(), 1., 1080., COAST) == BRAKE
    scene['hill'] = (300, 200, 30, 1., 40)
    assert CountrysideAssist().correct(truck(), 1., 1080., COAST) == GAS


def test_nonfinite_pose_invalidates_instead_of_dispatching_recovery(scene):
    assist = stalled(scene)
    scene['angle'] = float('nan')
    assert assist.correct(truck(), 2., 1080., COAST) == COAST
    assert assist.last is None and assist.reverse_to == 0


def test_extended_pose_requires_a_recent_valid_pose(scene, monkeypatch):
    monkeypatch.setattr(module, 'extended_pitch', lambda rgb: 20.)
    assist = CountrysideAssist()
    scene['angle'] = None
    assert assist.correct(truck(), 1., 50., COAST) == COAST
    scene['angle'] = 20.
    assert assist.correct(truck(), 1.1, 51., COAST) == GAS
    scene['angle'] = None
    assert assist.correct(truck(), 1.2, 52., COAST) == GAS
    assert assist.correct(truck(), 1.5, 53., COAST) == COAST
