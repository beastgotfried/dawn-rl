"""Deterministic checks of the explicitly authorized250ms source lease.

The real024 timing is arithmetic evidence, not a simulated native success.
Existing environment/held-pedal mocks exercise unchanged rejection behavior.
"""
from dataclasses import replace
import json
from pathlib import Path

import pytest

from dawn_rl.emulator_stream import HeldPedals
from dawn_rl.hcr import HCRAction
from dawn_rl.live_env import LiveEnvironmentError
from dawn_rl.realtime import TimingConfig
from test_live_env import clocked_env
from test_emulator_stream import FakeTouch, config as transport_config


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/hcr-10hz-024"
NEW_CONFIG = ROOT / "configs/hcr-live-10hz-visual-v5.json"
OLD_CONFIG = ROOT / "configs/hcr-live-10hz-visual-v4.json"


def failure_evidence():
    # The tracked timeline preserves the original timestamps without the private run logs.
    return json.loads((RUN / 'failure-timeline-analysis.json').read_text())


def set_profile(env, maximum=.25):
    env.timing = TimingConfig(capture_hz=60, history_hz=30, control_hz=10,
        max_frame_age_seconds=.08, max_action_age_seconds=maximum, max_history_gap_seconds=.075)
    env.config = replace(env.config, max_visual_selection_age_seconds=.04)


def actual_pre_dispatch(clocked_env, maximum):
    env, now, snapshot = clocked_env
    path = failure_evidence()['critical_path']
    set_profile(env, maximum)
    previous, current = path['selected_policy_frame'], path['current_pre_dispatch_frame']
    env._decision = snapshot(previous['sequence_id'], previous['captured_at'])
    env.capture.sample = snapshot(current['sequence_id'], current['captured_at'])
    env.reward.reset(env._decision.reading, env._decision.captured_at)
    env._episode_started = path['failure_latched_at']-1
    env._next_tick = path['next_control_tick']
    env._held_action = HCRAction.ACCELERATE
    env._held_until = path['prior_lease_origin_frame']['captured_at']+maximum
    now[0] = path['failure_latched_at']
    return env, now, snapshot


def test_candidate_changes_exactly_two_lease_settings():
    old, new = json.loads(OLD_CONFIG.read_text()), json.loads(NEW_CONFIG.read_text())
    assert old['transport']['max_action_age_seconds'] == old['timing']['max_action_age_seconds'] == .2
    expected = json.loads(OLD_CONFIG.read_text())
    expected['transport']['max_action_age_seconds'] = .25
    expected['timing']['max_action_age_seconds'] = .25
    assert new == expected
    assert new['timing']['max_frame_age_seconds'] == .08
    assert new['environment']['max_visual_selection_age_seconds'] == .04
    assert new['timing']['control_hz'] == 10
    assert new['timing']['max_history_gap_seconds'] == .075
    assert new['transport']['source_uncertainty_seconds'] == .002


def test_recorded024_failure_remains_failure_with_no_invented_learning():
    timeline = failure_evidence()
    error, path = timeline['failure'], timeline['critical_path']
    assert timeline['kind'] == 'read_only_startup_lease_failure_timeline'
    assert error['training_started'] is False and not error['checkpoint_files_present']
    assert error['collection_failure']['completed_partial_steps'] == 13
    assert error['diagnostic'] == 'previous held-action lease expired between decisions'
    assert all(not (RUN / name).exists() for name in
        ('status.json', 'events.jsonl', 'checkpoint-initial.pt', 'checkpoint-latest.pt'))
    start, end = path['policy_inference']
    assert (end-start)*1000 == pytest.approx(41.99425, abs=.00001)
    assert path['held_until'] == path['prior_lease_origin_frame']['captured_at'] + .2
    assert (path['held_until']-end)*1000 == pytest.approx(.77585367, abs=.00001)
    assert path['held_until'] < path['failure_latched_at'] < path['next_control_tick']
    assert 0 < start-path['selected_policy_frame']['captured_at'] < .08
    # Projection of unchanged recorded work only: no inference/ACK was rerun.
    proposed_old_lease = path['held_until']+.05
    assert (proposed_old_lease-path['failure_latched_at'])*1000 == pytest.approx(49.82610365, abs=.00001)
    assert proposed_old_lease > path['next_control_tick']


def test_original200ms_guard_still_rejects_recorded_expiry(clocked_env):
    env, _, _ = actual_pre_dispatch(clocked_env, .2)
    with pytest.raises(LiveEnvironmentError, match='expired between decisions'):
        env.step(HCRAction.ACCELERATE)
    assert env.transport.applied == [] and env.transport.releases == 1


def test_250ms_profile_covers_recorded_pre_dispatch_time_without_moving_slot(clocked_env):
    env, now, _ = actual_pre_dispatch(clocked_env, .25)
    previous = env._decision
    slot = env._next_tick
    _, _, terminated, truncated, info = env.step(HCRAction.ACCELERATE)
    assert not terminated and not truncated
    assert info['action_accepted'] is True
    assert info['action_source_sequence_id'] == previous.sequence_id
    assert info['action_lease_expires_at'] == pytest.approx(previous.captured_at+.25)
    assert now[0] == pytest.approx(slot)
    assert env._next_tick == pytest.approx(slot+.1)
    assert len(env.transport.applied) == 1 and env.transport.releases == 0


def test_new_250ms_lease_still_expires_before_a_later_control_slot(clocked_env):
    env, now, _ = actual_pre_dispatch(clocked_env, .25)
    now[0] = env._held_until+.001
    env._next_tick = now[0]+.05
    with pytest.raises(LiveEnvironmentError, match='expired between decisions'):
        env.step(HCRAction.ACCELERATE)
    assert env.transport.applied == [] and env.transport.releases == 1


def test_100ms_slot_rejects_even_with_250ms_lease_remaining(clocked_env):
    env, now, _ = actual_pre_dispatch(clocked_env, .25)
    now[0] = env._next_tick+.001
    assert now[0] < env._held_until
    with pytest.raises(LiveEnvironmentError, match='missed its 10 Hz action slot'):
        env.step(HCRAction.ACCELERATE)
    assert env.transport.applied == [] and env.transport.releases == 1


def test_new_lease_expiring_during_acknowledgement_is_rejected(clocked_env):
    env, now, _ = actual_pre_dispatch(clocked_env, .25)
    env.transport.ack_delay = env._held_until-now[0]+.001
    with pytest.raises(LiveEnvironmentError, match='replacement acknowledgement'):
        env.step(HCRAction.ACCELERATE)
    assert len(env.transport.applied) == 1 and env.transport.releases == 1


def test_fresh_latest_frame_cannot_rescue_a_stale_policy_source(clocked_env):
    env, now, snapshot = clocked_env
    set_profile(env)
    env._next_tick = now[0]+.1
    env._decision = snapshot(1, now[0]-.251)
    env.capture.sample = snapshot(99, now[0]-.001)
    with pytest.raises(LiveEnvironmentError, match='source image is stale'):
        env.step(HCRAction.ACCELERATE)
    assert env.transport.applied == [] and env.transport.releases == 1


def test_transport_accepts250ms_and_rejects_any_larger_configured_lease():
    assert transport_config(max_action_age_seconds=.25).max_action_age_seconds == .25
    with pytest.raises(ValueError, match='250 ms'):
        transport_config(max_action_age_seconds=.250001)


def test_transport_expiry_is_bound_to_original_capture_not_current_dispatch_time():
    now = [10.0]
    client = FakeTouch()
    pedals = HeldPedals(client, transport_config(max_action_age_seconds=.25), clock=lambda: now[0])
    source = 9.9
    assert pedals.apply(HCRAction.ACCELERATE, expires_at=source+.25,
                        source_sequence_id=1, source_captured_at=source)['accepted']
    # Newer sequence alone cannot give an old source frame a new250ms lease.
    assert not pedals.apply(HCRAction.ACCELERATE, expires_at=now[0]+.25,
                            source_sequence_id=2, source_captured_at=source)['accepted']
    assert pedals.action == HCRAction.COAST


def test_same_source_sequence_cannot_renew_the_250ms_lease():
    now = [10.0]
    client = FakeTouch()
    pedals = HeldPedals(client, transport_config(max_action_age_seconds=.25), clock=lambda: now[0])
    arguments = dict(expires_at=10.15, source_sequence_id=7, source_captured_at=9.9)
    assert pedals.apply(HCRAction.ACCELERATE, **arguments)['accepted']
    now[0] += .02
    assert not pedals.apply(HCRAction.ACCELERATE, **arguments)['accepted']
    assert pedals.action == HCRAction.COAST


def test_physical_watchdog_releases_on_new_250ms_source_deadline():
    now = [10.0]
    client = FakeTouch()
    pedals = HeldPedals(client, transport_config(max_action_age_seconds=.25), clock=lambda: now[0])
    assert pedals.apply(HCRAction.ACCELERATE, expires_at=10.15,
                        source_sequence_id=1, source_captured_at=9.9)['accepted']
    now[0] = 10.149
    pedals.tick()
    assert pedals.action == HCRAction.ACCELERATE
    now[0] = 10.151
    pedals.tick()
    assert pedals.action == HCRAction.COAST and pedals.lease_expirations == 1
    assert client.events[-1] == 'release'
