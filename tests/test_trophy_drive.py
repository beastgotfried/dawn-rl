import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from dawn_rl.hcr import HCRAction
from dawn_rl.live_env import GameplayGap, TerminalBeforeDispatch
from scripts.drive_trophy_truck import PitchAssist, choose_action, drive, pitch, resume_after_gap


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
    stale = decision()
    stale.frame_sequence_ids = (6, 8, 10, 12)
    with pytest.raises(ValueError, match='stale'):
        choose_action(stale, {}, None, PitchAssist(), 100.05, .04)


@pytest.mark.parametrize('history', [(6, 8, 8, 12), (6, 10, 8, 12), (6, 8, 10, 11), (6, 8, True, 12)])
def test_invalid_history_blocks_inference_before_decision(history):
    sample = decision()
    sample.frame_sequence_ids = history
    with pytest.raises(ValueError, match='history'):
        choose_action(sample, {}, None, PitchAssist(), 100.01, .04)


def test_slow_assist_cannot_dispatch_an_expired_decision(monkeypatch):
    import scripts.drive_trophy_truck as driver
    sample = decision()
    sample.frame_sequence_ids = (6, 8, 10, 12)
    now = [100.01]
    monkeypatch.setattr(driver, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    def slow(*args):
        now[0] += .04
        return HCRAction.ACCELERATE
    monkeypatch.setattr(driver.CountrysideAssist, 'correct', slow)
    env = SimpleNamespace(_decision=sample, config=SimpleNamespace(frame_timeout_seconds=.25),
                          timing=SimpleNamespace(max_frame_age_seconds=.04),
                          reset=lambda: ({}, {'distance_m': 0, 'source_sequence_id': 12}),
                          capture=SimpleNamespace(latest=lambda **kwargs: sample),
                          step=lambda *a, **k: pytest.fail('stale action reached dispatch'))
    runner = SimpleNamespace(forward_numpy=lambda images: (np.array([[0, 1, 0]]), np.array([1])))
    with pytest.raises(ValueError, match='stale'):
        drive(env, runner, {'actions': [], 'inferences': []}, countryside_assist=True)


def test_intervening_unknown_blocks_inference_before_dispatch():
    sample = decision()
    latest = decision('unknown')
    latest.invalidations += 1
    env = SimpleNamespace(_decision=sample, config=SimpleNamespace(frame_timeout_seconds=.25),
                          reset=lambda: ({}, {'distance_m': 0, 'source_sequence_id': 12}),
                          capture=SimpleNamespace(latest=lambda **kwargs: latest))
    with pytest.raises(ValueError, match='discontinuous'):
        drive(env, None, {})


@pytest.mark.parametrize('age,expirations', [(40., 0), (12., 1), (12., None)])
def test_frozen_driver_rejects_late_or_expired_receipts(monkeypatch, age, expirations):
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
                          step=lambda *a, **k: ({}, -5, True, False, {'distance_m': None,
                              'source_age_at_schedule_ms': age, 'lease_expirations': expirations}))
    with pytest.raises(ValueError, match='action receipt'):
        drive(env, runner, {'actions': [], 'inferences': []})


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
                          step=lambda action, *, release_on_history_loss: ({}, -5, True, False, {'distance_m': None,
                                                'source_age_at_schedule_ms': 12, 'lease_expirations': 0}))
    report = {'actions': [], 'inferences': []}
    drive(env, runner, report)
    assert report['result'] == 'terminal'
    assert report['inferences'] == [{'sequence': 12, 'state': 'gameplay', 'confidence': 1.0,
                                     'history': (6, 8, 10, 12)}]
    assert report['actions'][0]['action'] == HCRAction.ACCELERATE

    def terminal_before_dispatch(action, *, release_on_history_loss):
        assert release_on_history_loss is True
        raise TerminalBeforeDispatch(-5, {'distance_m': None})

    env.step = terminal_before_dispatch
    report = {'actions': [], 'inferences': []}
    drive(env, runner, report)
    assert report['cancelled_before_dispatch'] == {'sequence': 12, 'action': HCRAction.ACCELERATE}
    assert not report['actions']


@pytest.mark.parametrize('fault', [
    None, 'unknown', 'invalidated', 'expired', 'earlier_expiry', 'rejected', 'late', 'jump',
    'repeat_sequence', 'unordered_time', 'wrong_head', 'bool_action', 'future', 'nonfinite',
])
def test_frozen_driver_requires_released_pedals_and_new_history(monkeypatch, fault):
    import scripts.drive_trophy_truck as driver
    from dawn_rl.race_vision import ProgressReward, RaceReading

    monkeypatch.setattr(driver, 'time', SimpleNamespace(monotonic=lambda: 100.2))
    gap = decision(count=1)
    early, fresh = decision(), decision()
    early.sequence_id, early.frame_timestamps = 19, (100.0, 100.04, 100.08, 100.11)
    early.frame_sequence_ids = (12, 14, 16, 19)
    fresh.sequence_id, fresh.frame_timestamps = 24, (100.08, 100.11, 100.15, 100.18)
    fresh.frame_sequence_ids = (20, 21, 22, 24)
    early.captured_at, fresh.captured_at = 100.11, 100.18
    if fault == 'unknown':
        early.reading.state = 'unknown'
    elif fault == 'invalidated':
        fresh.invalidations += 1
    elif fault == 'jump':
        fresh.reading.distance_m = 700
    elif fault == 'repeat_sequence':
        fresh.frame_sequence_ids = (20, 22, 22, 24)
    elif fault == 'unordered_time':
        fresh.frame_timestamps = (100.08, 100.15, 100.11, 100.18)
    elif fault == 'wrong_head':
        fresh.frame_sequence_ids = (20, 21, 22, 23)
    queue = iter([early, fresh])
    release = dict(accepted=fault != 'rejected', applied_action=False if fault == 'bool_action' else 0,
                   accepted_at={'future': 100.3, 'nonfinite': float('nan')}.get(fault, 100.05),
                   lease_expirations=int(fault in ('expired', 'earlier_expiry')))
    gap = GameplayGap(gap, {'accepted_at': 99.96}, release_receipt=release,
                      interrupted_until=100.05 if fault == 'late' else None)
    reward = ProgressReward()
    reward.reset(RaceReading('gameplay', 44, 1), 99.9)
    env = SimpleNamespace(capture=SimpleNamespace(latest=lambda **kwargs: next(queue)),
                          config=SimpleNamespace(frame_timeout_seconds=.25, max_episode_seconds=180),
                          timing=SimpleNamespace(max_frame_age_seconds=.04, control_hz=10),
                          _episode_started=90., _lease_expirations=int(fault == 'earlier_expiry'),
                          reward=reward, visual_reward=None,
                          _decision=None, _copy_images=lambda sample: {}, _info=lambda sample: {})
    if fault:
        with pytest.raises(ValueError):
            resume_after_gap(env, gap)
        assert env._decision is None and reward.distance_m == 44
    else:
        resume_after_gap(env, gap)
        assert env._decision is fresh and reward.distance_m == 45
        assert env._next_tick == pytest.approx(100.3)


def test_failed_release_preserves_inference_log_but_not_images(tmp_path):
    from scripts.drive_trophy_truck import close_and_report

    def fail():
        raise RuntimeError('private diagnostic')

    env = SimpleNamespace(close=fail, metrics=fail, transport=SimpleNamespace(diagnostics=fail))
    report = {'result': 'terminal', 'inferences': [{'sequence': 42}]}
    with pytest.raises(RuntimeError, match='private diagnostic'):
        close_and_report(env, tmp_path, report)
    saved = json.loads((tmp_path / 'report.json').read_text())
    assert saved['inferences'] == report['inferences']
    assert saved['result'] == 'failed' and saved['closed'] is False
    assert saved['episode_outcome'] == 'terminal' and saved['uninterrupted'] is False
    assert 'private diagnostic' not in str(saved)
    assert not list(tmp_path.glob('*.png'))


def test_assist_controls_pitch_and_defers_to_policy_without_a_body():
    pytest.importorskip('cv2')
    assert pitch(truck(40)) == pytest.approx(45.5, abs=1)
    assert pitch(truck(-30)) == pytest.approx(-24.5, abs=1)
    assist = PitchAssist()
    assert assist.correct(truck(0), 1.0, 10, HCRAction.BRAKE_REVERSE) == HCRAction.ACCELERATE
    assert assist.correct(truck(50), 1.1, 11, HCRAction.ACCELERATE) == HCRAction.BRAKE_REVERSE
    assert assist.correct(np.zeros_like(truck(0)), 1.2, None, HCRAction.COAST) == HCRAction.COAST


def test_countryside_opt_in_is_recorded_and_recreated_after_gap(monkeypatch):
    import scripts.drive_trophy_truck as driver

    sample = decision()
    sample.frame_sequence_ids = (6, 8, 10, 12)
    instances = []

    class Assist:
        record = ('diagnostic',)

        def __init__(self):
            instances.append(self)
            self.calls = 0

        def correct(self, rgb, timestamp, distance, policy):
            self.calls += 1
            return HCRAction.COAST

    monkeypatch.setattr(driver, 'CountrysideAssist', Assist)
    monkeypatch.setattr(driver, 'time', SimpleNamespace(monotonic=lambda: 100.01))
    monkeypatch.setattr(driver, 'resume_after_gap',
                        lambda env, gap: ({}, {'distance_m': 45., 'source_sequence_id': 12}, 100.005))
    calls = []

    def step(action, *, release_on_history_loss):
        assert release_on_history_loss and action == HCRAction.COAST
        calls.append(action)
        if len(calls) == 1:
            raise GameplayGap(sample, {'accepted_at': 100.001})
        return {}, 0, True, False, {'distance_m': 46., 'source_age_at_schedule_ms': 12,
                                    'lease_expirations': 0}

    env = SimpleNamespace(_decision=sample, reward=SimpleNamespace(distance_m=45.),
                          config=SimpleNamespace(frame_timeout_seconds=.25),
                          timing=SimpleNamespace(max_frame_age_seconds=.04),
                          reset=lambda: ({}, {'distance_m': 45., 'source_sequence_id': 12}),
                          capture=SimpleNamespace(latest=lambda **kwargs: sample), step=step)
    runner = SimpleNamespace(forward_numpy=lambda images: (np.array([[0, 1, 0]]), np.array([1])))
    report = {'actions': [], 'inferences': []}
    drive(env, runner, report, countryside_assist=True)
    assert len(instances) == 2 and [a.calls for a in instances] == [1, 1]
    assert report['mode'] == 'countryside-assist'
    assert len(report['assist_prototype_sha256']) == 64
    assert report['actions'][0]['policy'] == HCRAction.ACCELERATE
    assert report['actions'][0]['action'] == HCRAction.COAST
    assert 'assist_record' not in report['actions'][0]
    assert len(report['source_interruptions']) == 1
