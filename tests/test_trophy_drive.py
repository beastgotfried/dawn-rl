from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from dawn_rl.hcr import HCRAction
from dawn_rl.live_env import TerminalBeforeDispatch
from scripts.drive_trophy_truck import PitchAssist, choose_action, drive, pitch


def truck(angle):
    image = Image.new('RGB', (1200, 540))
    ImageDraw.Draw(image).polygon([(115, 214), (315, 230), (115, 246)], fill=(253, 172, 17))
    return np.array(image.rotate(angle, center=(210, 230)))


def decision(state='gameplay', count=4):
    reading = SimpleNamespace(state=state, state_confidence=1.0, distance_m=45.0, confidence=1.0)
    return SimpleNamespace(reading=reading, valid_frames=count, captured_at=100.0,
                           diagnostic_pixels=truck(0), sequence_id=12, invalidations=1, generation=2)


@pytest.mark.parametrize('state', ['unknown', 'menu', 'terminal', 'paused'])
def test_no_inference_on_other_screens(state):
    with pytest.raises(ValueError, match='gameplay'):
        choose_action(decision(state), {}, None, PitchAssist(), 100.01, .04)


def test_stale_and_incomplete_histories_cannot_run_inference():
    with pytest.raises(ValueError, match='history'):
        choose_action(decision(count=3), {}, None, PitchAssist(), 100.01, .04)
    with pytest.raises(ValueError, match='stale'):
        choose_action(decision(), {}, None, PitchAssist(), 100.05, .04)


def test_intervening_unknown_blocks_inference_before_dispatch():
    sample = decision()
    latest = decision('unknown')
    latest.invalidations += 1
    env = SimpleNamespace(_decision=sample, config=SimpleNamespace(frame_timeout_seconds=.25),
                          reset=lambda: ({}, {'distance_m': 0, 'source_sequence_id': 12}),
                          capture=SimpleNamespace(latest=lambda **kwargs: latest))
    with pytest.raises(ValueError, match='discontinuous'):
        drive(env, None, {})


def test_good_decision_retains_evidence_without_the_capture_trace(monkeypatch):
    import scripts.drive_trophy_truck as driver
    monkeypatch.setattr(driver, 'pitch', lambda rgb: None)
    monkeypatch.setattr(driver, 'time', SimpleNamespace(monotonic=lambda: 100.01))
    sample = decision()
    sample.frame_sequence_ids = (6, 8, 10, 12)
    runner = SimpleNamespace(forward_numpy=lambda images: (np.array([[0, 1, 0]]), np.array([1])))
    env = SimpleNamespace(_decision=sample, config=SimpleNamespace(frame_timeout_seconds=.25),
                          timing=SimpleNamespace(max_frame_age_seconds=.04),
                          reset=lambda: ({}, {'distance_m': 0, 'source_sequence_id': 12}),
                          capture=SimpleNamespace(latest=lambda **kwargs: sample),
                          step=lambda action: ({}, -5, True, False, {'distance_m': None,
                                                'source_age_at_schedule_ms': 12, 'lease_expirations': 0}))
    report = {'actions': [], 'inferences': []}
    drive(env, runner, report)
    assert report['result'] == 'terminal'
    assert report['inferences'] == [{'sequence': 12, 'state': 'gameplay', 'confidence': 1.0,
                                     'history': (6, 8, 10, 12)}]
    assert report['actions'][0]['action'] == HCRAction.ACCELERATE

    def terminal_before_dispatch(action):
        raise TerminalBeforeDispatch(-5, {'distance_m': None})

    env.step = terminal_before_dispatch
    report = {'actions': [], 'inferences': []}
    drive(env, runner, report)
    assert report['cancelled_before_dispatch'] == {'sequence': 12, 'action': HCRAction.ACCELERATE}
    assert not report['actions']


def test_assist_controls_pitch_and_defers_to_policy_without_a_body():
    pytest.importorskip('cv2')
    assert pitch(truck(40)) == pytest.approx(45.5, abs=1)
    assert pitch(truck(-30)) == pytest.approx(-24.5, abs=1)
    assist = PitchAssist()
    assert assist.correct(truck(0), 1.0, 10, HCRAction.BRAKE_REVERSE) == HCRAction.ACCELERATE
    assert assist.correct(truck(50), 1.1, 11, HCRAction.ACCELERATE) == HCRAction.BRAKE_REVERSE
    assert assist.correct(np.zeros_like(truck(0)), 1.2, None, HCRAction.COAST) == HCRAction.COAST
