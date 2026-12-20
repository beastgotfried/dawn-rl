"""Deterministic Trophy Truck evidence tests; no saved game frames required."""
import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

from dawn_rl import trophy_vision

pytestmark = pytest.mark.skipif(trophy_vision.cv2 is None, reason='optional OpenCV fast extra')


def frame(angle=0, *, missing=(), terrain='grass', occluded=(), scale=1.):
    rgb = np.full((540, 1200, 3), (145, 225, 255), np.uint8)
    if terrain == 'grass':
        rgb[345:359] = (95, 185, 55)
        rgb[359:] = (120, 82, 42)
    elif terrain == 'bridge':
        rgb[345:354] = (179, 144, 107)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))

    def world(x, y):
        return (280+scale*(c*x+s*y), 255+scale*(-s*x+c*y))

    # Paint PCA is offset 5.5 degrees from the chassis on the actual sprite.
    p = math.radians(5.5)
    corners = [(x*math.cos(p)-y*math.sin(p), x*math.sin(p)+y*math.cos(p))
               for x, y in [(-100, -12), (100, -12), (100, 12), (-100, 12)]]
    draw.polygon([world(x, y) for x, y in corners], fill=(253, 172, 17))
    centers = {}
    for identity, x in [('rear', -68), ('front', 68)]:
        wx, wy = world(x, 45)
        centers[identity] = (wx, wy)
        if identity in missing:
            continue
        radius = 23*scale
        draw.ellipse((wx-radius, wy-radius, wx+radius, wy+radius), fill=(74, 74, 74))
        hub = radius*.48
        draw.ellipse((wx-hub, wy-hub, wx+hub, wy+hub), fill=(190, 160, 80))
        if identity in occluded:
            draw.rectangle((wx-radius-1, wy, wx+radius+1, wy+radius+1), fill=(145, 225, 255))
    return np.array(image), centers


def angle_error(a, b):
    return abs((a-b+180) % 360-180)


@pytest.mark.parametrize('angle', [0, 45, 89, 135, 179, -179, -135, -89, -45])
def test_direction_and_actual_wheel_identity_through_full_rotation(angle):
    rgb, centers = frame(angle, terrain=None)
    result = trophy_vision.estimate(rgb, known_gameplay=True)
    assert result['pose_accepted'], result
    assert result['complete_wheel_pair']
    assert angle_error(result['body_angle_deg'], angle) < 1.5
    assert result['rotation_rate_deg_s'] is None
    assert result['confidence_is_calibrated'] is False
    for wheel in result['wheel_centers']:
        assert np.linalg.norm(np.array(wheel['center'])-centers[wheel['identity']]) < 2
        assert abs(wheel['radius_px']-23) < 2
    assert not result['ground']['ground_valid']
    assert not result['ground']['airborne']


@pytest.mark.parametrize('scale', [.7, 1., 1.5])
def test_sprite_scale(scale):
    result = trophy_vision.estimate(frame(20, terrain=None, scale=scale)[0], known_gameplay=True)
    assert result['pose_accepted'] and result['complete_wheel_pair']


@pytest.mark.parametrize('missing', [('front',), ('rear',), ('front', 'rear')])
def test_missing_wheel_never_filled_from_body_geometry(missing):
    result = trophy_vision.estimate(frame(missing=missing)[0], known_gameplay=True)
    assert result['pose_accepted'] is (len(missing) == 1)
    assert result['complete_wheel_pair'] is False
    if result['pose_accepted']:
        assert len(result['wheel_centers']) == 1
        assert result['wheel_centers'][0]['identity'] not in missing
        for identity in missing:
            assert result['ground'][identity+'_clearance_radii'] is None
        assert not result['ground']['airborne']
        assert not result['ground']['single_wheel_contact']


def test_occluded_half_tire_abstains_instead_of_reporting_contact():
    result = trophy_vision.estimate(frame(occluded=('rear',))[0], known_gameplay=True)
    assert result['pose_accepted']
    assert [w['identity'] for w in result['wheel_centers']] == ['front']
    assert result['ground']['rear_clearance_radii'] is None
    assert not result['ground']['single_wheel_contact']


@pytest.mark.parametrize('terrain', ['grass', 'bridge'])
def test_observed_ground_and_bridge_clearance(terrain):
    result = trophy_vision.estimate(frame(terrain=terrain)[0], known_gameplay=True)
    ground = result['ground']
    assert ground['ground_valid'] and ground['complete_clearance_pair']
    assert ground['airborne']
    assert ground['front_clearance_radii'] == pytest.approx((345-300-23)/23, abs=.10)
    assert ground['rear_clearance_radii'] == pytest.approx((345-300-23)/23, abs=.10)
    assert abs(ground['terrain_slope_under_deg']) < .01


def test_sky_is_not_an_observed_surface_or_contact():
    result = trophy_vision.estimate(frame(terrain=None)[0], known_gameplay=True)
    ground = result['ground']
    assert not ground['ground_valid']
    assert ground['front_clearance_radii'] is ground['rear_clearance_radii'] is None
    assert ground['terrain_slope_under_deg'] is None


def test_slope_and_single_wheel_geometry_require_both_observed_clearances():
    rgb, _ = frame(terrain=None)
    yy, xx = np.indices(rgb.shape[:2])
    surface = 345-.2*(xx-280)
    rgb[(yy >= surface) & (yy < surface+14)] = (95, 185, 55)
    rgb[yy >= surface+14] = (120, 82, 42)
    result = trophy_vision.estimate(rgb, known_gameplay=True)
    ground = result['ground']
    assert result['complete_wheel_pair'] and ground['complete_clearance_pair']
    assert ground['terrain_slope_under_deg'] == pytest.approx(math.degrees(math.atan(.2)), abs=.3)
    assert ground['terrain_slope_ahead_deg'] == pytest.approx(math.degrees(math.atan(.2)), abs=.3)
    assert ground['single_wheel_contact']
    assert not ground['airborne']
    assert ground['contact_is_image_heuristic']


def test_inverted_roof_on_bridge_is_not_classified_airborne_from_tires_alone():
    rgb, _ = frame(180, terrain=None)
    # Roof paint reaches y=277. Tires point upward; a deck just underneath
    # the roof must not imply airborne body geometry.
    rgb[280:290] = (179, 144, 107)
    result = trophy_vision.estimate(rgb, known_gameplay=True)
    assert result['pose_accepted']
    assert result['ground']['complete_clearance_pair']
    assert not result['ground']['airborne']
    assert result['ground']['roof_contact']


def test_partial_wheel_or_inverted_roof_is_not_inferred_flight_by_the_shaper():
    from dawn_rl.visual_reward import VisualRewardConfig, VisualRewardShaper

    shaper = VisualRewardShaper(VisualRewardConfig(pose_detector_version=2, air_balance_cost_per_second=1))
    inverted, _ = frame(180, terrain=None)
    inverted[280:290] = (179, 144, 107)
    for i, rgb in enumerate((frame(missing=('rear',))[0], inverted)):
        reward = shaper.observe(rgb, state='gameplay', timestamp=1+i*.1, sequence_id=i, episode_id=1,
                                stream_epoch=0, generation=0, invalidations=0, distance_m=1+i)
        assert shaper.last_info['ground_valid']
        assert not shaper.last_info['airborne']
        assert shaper.last_info['air_balance_phase'] == 'unknown'
        assert shaper.last_info['front_clearance_radii'] > .65
        assert reward == 0


def test_single_tire_above_asymmetric_body_does_not_invert_the_truck():
    rgb, _ = frame(missing=('front', 'rear'), terrain=None)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    draw.polygon([(200, 245), (385, 267), (200, 275)], fill=(253, 172, 17))
    draw.ellipse((328, 200, 366, 238), fill=(74, 74, 74))
    result = trophy_vision.estimate(np.asarray(image), known_gameplay=True)
    assert not result['pose_accepted']


def test_deep_penetration_is_missing_clearance_even_with_explicit_wheel_pose():
    rgb, _ = frame(terrain=None)
    pose = trophy_vision.estimate(rgb, known_gameplay=True)
    rgb[285:299] = (95, 185, 55)
    rgb[299:] = (120, 82, 42)
    ground = trophy_vision._ground(rgb, pose)
    assert not ground['ground_valid']
    assert ground['front_clearance_radii'] is ground['rear_clearance_radii'] is None
    assert not ground['single_wheel_contact']


def test_contradictory_terrain_penetration_is_not_clamped_to_contact():
    rgb, _ = frame(terrain=None)
    rgb[285:295] = (95, 185, 55)
    rgb[295:] = (120, 82, 42)
    result = trophy_vision.estimate(rgb, known_gameplay=True)
    assert not result['pose_accepted']
    assert result['ground'] is None


def test_gameplay_and_input_validation_fail_closed():
    rgb, _ = frame()
    assert not trophy_vision.estimate(rgb)['pose_accepted']
    for invalid in [None, rgb.astype(float), rgb[:, ::2], rgb[..., 0]]:
        result = trophy_vision.estimate(invalid, known_gameplay=True)
        assert not result['pose_accepted'] and result['wheel_centers'] is None


def test_blank_and_orange_body_without_tires_abstain():
    blank = np.full((540, 1200, 3), (145, 225, 255), np.uint8)
    assert not trophy_vision.estimate(blank, known_gameplay=True)['pose_accepted']
    result = trophy_vision.estimate(frame(missing=('rear', 'front'))[0], known_gameplay=True)
    assert not result['pose_accepted']


def test_body_clipping_abstains():
    rgb, _ = frame(terrain=None)
    clipped = np.full_like(rgb, (145, 225, 255))
    clipped[:, :1000] = rgb[:, 200:]
    assert not trophy_vision.estimate(clipped, known_gameplay=True)['pose_accepted']
