"""Retained-record analysis must never turn a multi-race batch into one race."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/analyze_training_window.py'
SPEC = importlib.util.spec_from_file_location('training_window_episode_analysis', SCRIPT)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def transition(index, distance, *, episode=0, terminal=False, truncated=False, legacy=False):
    row = dict(event='transition', rollout_index=0, index=index, policy_version=264,
               reward=distance / 10, reward_progress=distance / 10,
               reward_terminal=0., reward_refuel=0., reward_stall=0., reward_topple_risk=0.,
               distance_m=distance, distance_confidence=.99,
               outcome_observation_captured_at=100 + index * .1,
               terminated=terminal, truncated=truncated)
    if not legacy:
        row['batch_episode_index'] = episode
        row['episode_transition_index'] = index % 2
    return row


def episode_summary(episode=0, *, legacy=False, truncated=False):
    row = dict(event='episode_collected', rollout_index=0, batch_episode_index=episode,
               collected_steps=2, collection_seconds=1., episode_seconds=.8, halt_seconds=.2,
               termination_reason='rollout_limit' if truncated else 'terminal',
               action_selection_mode='stochastic', behavior_policy_version=264)
    if legacy:
        row.pop('batch_episode_index')
        row['event'] = 'rollout_collected'
    return row


def update(*, legacy=False, exact=True):
    count = 2 if legacy else 4
    row = dict(event='update_completed', rollout_index=0, rollout_steps=count, optimizer_steps=2,
               optimizer_exposures=4, unique_rows_optimized=2, epochs_completed=0,
               epochs_started=1, policy_version=265, behavior_policy_version=264,
               early_stop_kl=.03)
    if exact:
        row['optimizer_row_exposures'] = [2, 2] if legacy else [2, 0, 2, 0]
    return row


def events(*, legacy=False, exact=True, truncated=False):
    rows = [transition(0, 400, legacy=legacy), transition(1, 550, terminal=True, legacy=legacy)]
    if legacy:
        rows.extend([episode_summary(legacy=True), update(legacy=True, exact=exact)])
    else:
        rows.extend([transition(2, 200, episode=1),
                     transition(3, 300, episode=1, terminal=not truncated, truncated=truncated)])
        first, second = episode_summary(), episode_summary(1, truncated=truncated)
        rows.extend([first, second,
                     dict(event='rollout_collected', metric_scope='multi_episode_batch', rollout_index=0,
                          collected_steps=4, episode_metrics=[first, second], collection_seconds=2.,
                          behavior_policy_version=264), update(exact=exact)])
    rows.append(dict(event='run_finished', status='completed', elapsed_seconds=10.))
    return rows


def run_dir(tmp_path, rows, *, status=None, name='run'):
    directory = tmp_path / name
    directory.mkdir()
    (directory / 'configuration.json').write_text(json.dumps({
        'reward': {'min_confidence': .9}, 'ppo': {'minibatch_size': 2}}))
    state = dict(status='completed', updates_completed=1, started_at_utc='2026-12-02T00:00:00+00:00',
                 elapsed_seconds=10., environment_closed=True, collection_retries=0)
    state.update(status or {})
    (directory / 'status.json').write_text(json.dumps(state))
    (directory / 'events.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return directory


def test_multi_episode_batch_keeps_distances_rewards_and_update_totals_separate(tmp_path):
    record = analysis.read_run(run_dir(tmp_path, events(truncated=True)))
    assert not record['warnings']
    assert len(record['rollouts']) == 2 and len(record['optimizer_batches']) == 1
    first, second = record['rollouts']
    assert [(row['rollout_index'], row['batch_episode_index']) for row in record['rollouts']] == [(0, 0), (0, 1)]
    assert [row['max_trusted_distance_m'] for row in record['rollouts']] == [550, 300]
    assert [row['episode_return'] for row in record['rollouts']] == [95, 50]
    assert first['terminal'] and not first['truncated']
    assert not second['terminal'] and second['truncated']
    assert [row['submitted_rows'] for row in record['rollouts']] == [2, 2]
    assert [row['optimizer_exposures'] for row in record['rollouts']] == [2, 2]
    assert [row['unique_rows_optimized'] for row in record['rollouts']] == [1, 1]
    batch = record['optimizer_batches'][0]
    assert batch['optimizer_exposures'] == 4 and batch['unique_rows_optimized'] == 2
    assert 'episode_return' not in batch and 'max_trusted_distance_m' not in batch
    summary = analysis.summarize([record])
    assert summary['submitted_optimizer_batches'] == summary['checkpointed_updates'] == 1
    assert summary['submitted_episode_segments'] == summary['completed_collections'] == 2
    assert summary['submitted_rows'] == summary['optimizer_exposures'] == 4
    assert summary['unique_rows_optimized'] == 2 and summary['epochs_completed'] == 0
    assert summary['kl_stopped_updates'] == 1
    assert summary['distance']['samples'] == 1 and summary['distance']['mean_m'] == 550
    assert summary['censored_distance']['samples'] == 1 and summary['censored_distance']['mean_m'] == 300
    assert summary['legacy_all_segment_distance']['mean_m'] == 425
    assert summary['distance']['terminal_rollouts'] == summary['distance']['truncated_rollouts'] == 1
    assert summary['total_return'] == summary['reward_components']['reward_progress'] == 145


def test_high_censored_distance_never_improves_primary_terminal_statistics(tmp_path):
    rows = events(truncated=True)
    rows[3]['distance_m'] = 9999
    record = analysis.read_run(run_dir(tmp_path, rows))
    summary = analysis.summarize([record])
    assert summary['distance']['mean_m'] == summary['distance']['best_m'] == 550
    assert summary['distance']['crossings']['550'] == dict(count=1, known_distance_denominator=1, rate=1.)
    assert summary['censored_distance']['best_m'] == 9999
    assert summary['censored_distance']['by_termination_reason']['rollout_limit']['episodes'] == 1
    assert summary['legacy_all_segment_distance']['mean_m'] == (550+9999)/2
    assert summary['distance']['first10_mean_m'] is None
    assert summary['distance']['last10_mean_m'] is None
    assert not summary['distance']['disjoint_comparison_available']


@pytest.mark.parametrize('count', [9, 10, 19, 20, 25, 30])
def test_terminal_trend_batches_are_full_nonoverlapping_and_exclude_remainder(tmp_path, count):
    rows = []
    for race in range(count):
        race_events = events(legacy=True)[:-1]
        for event in race_events:
            event['rollout_index'] = race
            if event['event'] == 'transition':
                event['distance_m'] = race+1
                event['policy_version'] += race
            elif event['event'] == 'update_completed':
                event['policy_version'] += race
                event['behavior_policy_version'] += race
        rows.extend(race_events)
    rows.append(dict(event='run_finished', status='completed', elapsed_seconds=10.))
    record = analysis.read_run(run_dir(tmp_path, rows, status={'updates_completed': count}))
    distance = analysis.summarize([record])['distance']
    groups = distance['disjoint_terminal_batches']
    assert len(groups) == count//10
    assert all(group['episodes'] == group['samples'] == 10 for group in groups)
    identities = [tuple(row.values()) for group in groups for row in group['race_identities']]
    assert len(identities) == len(set(identities)) == (count//10)*10
    assert distance['terminal_remainder']['episodes'] == count%10
    assert distance['first10_mean_m'] == (5.5 if count >= 10 else None)
    assert distance['last10_mean_m'] == ((count//10-1)*10+5.5 if count >= 20 else None)
    assert distance['disjoint_comparison_available'] is (count >= 20)
    if count == 25:
        assert distance['last10_mean_m'] == 15.5
        assert distance['terminal_remainder']['mean_m'] == 23


def test_missing_terminal_distance_does_not_shift_races_between_trend_groups(tmp_path):
    rows = []
    for race in range(20):
        race_events = events(legacy=True)[:-1]
        for event in race_events:
            event['rollout_index'] = race
            if event['event'] == 'transition':
                event['distance_m'] = None if race == 2 else race+1
        rows.extend(race_events)
    rows.append(dict(event='run_finished', status='completed', elapsed_seconds=10.))
    record = analysis.read_run(run_dir(tmp_path, rows, status={'updates_completed': 20}))
    distance = analysis.summarize([record])['distance']
    assert [group['samples'] for group in distance['disjoint_terminal_batches']] == [9, 10]
    assert distance['first10_mean_m'] is None and distance['last10_mean_m'] == 15.5
    assert distance['terminal_remainder']['episodes'] == 0
    assert not distance['disjoint_comparison_available']


def test_legacy_single_race_records_keep_prior_totals(tmp_path):
    record = analysis.read_run(run_dir(tmp_path, events(legacy=True, exact=False)))
    assert not record['warnings'] and len(record['rollouts']) == 1
    summary = analysis.summarize([record])
    assert summary['submitted_rollouts'] == summary['submitted_optimizer_batches'] == 1
    assert summary['submitted_episode_segments'] == 1
    assert summary['distance']['mean_m'] == summary['distance']['best_m'] == 550
    assert summary['optimizer_exposures'] == 4 and summary['submitted_rows'] == 2
    assert record['rollouts'][0]['optimizer_exposures'] == 4


def test_missing_per_row_exposures_never_duplicate_batch_total_onto_each_race(tmp_path):
    record = analysis.read_run(run_dir(tmp_path, events(exact=False)))
    assert all(row['optimizer_exposures'] is None for row in record['rollouts'])
    assert all(row['unique_rows_optimized'] is None for row in record['rollouts'])
    summary = analysis.summarize([record])
    assert summary['optimizer_exposures'] == 4 and summary['unique_rows_optimized'] == 2
    assert summary['checkpointed_updates'] == 1


def test_checkpoint_publication_failure_attaches_one_committed_batch_to_two_races(tmp_path):
    rows = [row for row in events() if row['event'] != 'update_completed']
    rows[-1]['status'] = 'failed'
    state = dict(status='failed', last_update=update())
    record = analysis.read_run(run_dir(tmp_path, rows, status=state))
    assert not record['warnings']
    assert all(row['submitted_to_ppo'] and not row['checkpointed_update'] for row in record['rollouts'])
    summary = analysis.summarize([record])
    assert summary['submitted_optimizer_batches'] == 1 and summary['checkpointed_updates'] == 0
    assert summary['optimizer_exposures'] == 4 and summary['submitted_episode_segments'] == 2


@pytest.mark.parametrize('bad_evidence', [None, 'low_confidence', 'missing_confidence', 'deferred',
                                        'legacy_visual', 'missing_provenance', 'wrong_epoch', 'future_time'])
def test_late_terminal_keeps_pre_terminal_trusted_peak_without_fabricating_death_distance(tmp_path, bad_evidence):
    rows = events(legacy=True)
    terminal = rows[1]
    terminal.update(distance_m=None, distance_confidence=0., late_terminal=True,
                    outcome_source_sequence_id=3, outcome_stream_epoch=1,
                    pre_terminal_distance_evidence=dict(
                        distance_m=767., distance_confidence=.99, reward_deferred=False,
                        outcome_observation_captured_at=100.05,
                        outcome_source_sequence_id=2, outcome_stream_epoch=1))
    evidence = terminal['pre_terminal_distance_evidence']
    if bad_evidence == 'low_confidence':
        evidence['distance_confidence'] = .8
    elif bad_evidence == 'missing_confidence':
        evidence.pop('distance_confidence')
    elif bad_evidence == 'deferred':
        evidence['reward_deferred'] = True
    elif bad_evidence == 'legacy_visual':
        terminal['pre_terminal_visual_reward_evidence'] = terminal.pop('pre_terminal_distance_evidence')
    elif bad_evidence == 'missing_provenance':
        evidence.pop('outcome_source_sequence_id')
    elif bad_evidence == 'wrong_epoch':
        evidence['outcome_stream_epoch'] = 9
    elif bad_evidence == 'future_time':
        evidence['outcome_observation_captured_at'] = 200.
    record = analysis.read_run(run_dir(tmp_path, rows))
    race = record['rollouts'][0]
    assert race['max_trusted_distance_m'] == (767 if bad_evidence is None else 400)
    assert race['terminal_distance_m'] is None
    assert race['terminal_blind_seconds'] == pytest.approx(.05 if bad_evidence is None else .1)
    assert race['accepted_rows'] == 2 and race['episode_return'] == 95


@pytest.mark.parametrize('mutation', [
    'missing_scope', 'missing_summaries', 'duplicate_episode', 'missing_episode_identity',
    'wrong_exposure_count', 'wrong_exposure_total', 'duplicate_row_index', 'duplicate_update',
    'cross_episode_policy', 'mixed_batch_policies', 'mismatched_behavior_summary',
    'missing_episode_transition_identity', 'missing_completed_boundary', 'invalid_exposure_total',
])
def test_ambiguous_or_corrupt_multi_episode_records_fail_closed(tmp_path, mutation):
    rows = events()
    batch = next(row for row in rows if row['event'] == 'rollout_collected')
    update_event = next(row for row in rows if row['event'] == 'update_completed')
    if mutation == 'missing_scope':
        batch.pop('metric_scope')
    elif mutation == 'missing_summaries':
        batch.pop('episode_metrics')
    elif mutation == 'duplicate_episode':
        batch['episode_metrics'] = [batch['episode_metrics'][0]] * 2
    elif mutation == 'missing_episode_identity':
        next(row for row in rows if row['event'] == 'episode_collected').pop('batch_episode_index')
    elif mutation == 'wrong_exposure_count':
        update_event['optimizer_row_exposures'] = [2, 2]
    elif mutation == 'wrong_exposure_total':
        update_event['optimizer_row_exposures'] = [1, 0, 1, 0]
    elif mutation == 'duplicate_row_index':
        rows[2]['index'] = 1
    elif mutation == 'duplicate_update':
        rows.insert(-1, copy.deepcopy(update_event))
    elif mutation == 'cross_episode_policy':
        rows[1]['policy_version'] = 999
    elif mutation == 'mixed_batch_policies':
        rows[2]['policy_version'] = rows[3]['policy_version'] = 999
    elif mutation == 'mismatched_behavior_summary':
        update_event['behavior_policy_version'] = 999
    elif mutation == 'missing_completed_boundary':
        rows[3]['terminated'] = False
    elif mutation == 'invalid_exposure_total':
        update_event.pop('optimizer_row_exposures')
        update_event['optimizer_exposures'] = -1
    else:
        rows[2].pop('batch_episode_index')
    with pytest.raises(ValueError):
        analysis.read_run(run_dir(tmp_path, rows))


def test_final_export_csv_and_html_make_batch_episode_identity_explicit(tmp_path, monkeypatch):
    baseline = run_dir(tmp_path, events(legacy=True), name='baseline')
    selected = run_dir(tmp_path, events(), name='selected')
    output = tmp_path / 'export'
    monkeypatch.setattr(analysis, 'BASELINE', [baseline])
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), '--runs', str(selected), '--output', str(output), '--final'])
    assert analysis.main() == 0
    report = json.loads((output / 'comparison.json').read_text())
    assert report['schema_version'] == 2 and report['export_stage'] == 'FINAL RECORD EXPORT'
    with (output / 'rollouts.csv').open() as stream:
        races = list(csv.DictReader(stream))
    with (output / 'optimizer-batches.csv').open() as stream:
        batches = list(csv.DictReader(stream))
    assert len(races) == 3 and len(batches) == 2
    assert [row['batch_episode_index'] for row in races if row['cohort'] == 'selected'] == ['0', '1']
    assert 'batch : episode' in (output / 'index.html').read_text()
    assert 'Submitted optimizer batches' in (output / 'report.md').read_text()
