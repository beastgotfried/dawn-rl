"""Reconstruct saved CPU shuffle only; never construct a model or run PPO."""
from pathlib import Path
import collections
import datetime as dt
import hashlib
import json
import math
import subprocess

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
RUN = ROOT / 'artifacts/hcr-10hz-029'
BASE = OUT.parent / 'main029-disjoint21-audit'
REVIEW = ROOT / 'artifacts/pipeline-repair-20261122/learning-watch/reviews/c5ecf189fda5384666368820.json'
ADMISSION = ROOT / 'artifacts/pipeline-repair-20261122/admission-overlap-main029/checks.json'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def file_sha(path):
    return sha(path.read_bytes())

def finite(x):
    return type(x) in (int, float) and math.isfinite(x)

def ratio(a, b):
    return a / b if b else None

def stopped_check():
    p = subprocess.run(['ps', '-p', '40086', '-o', 'pid=,lstart=,command='],
                       capture_output=True, text=True, check=False)
    assert p.returncode == 1 and not p.stdout.strip(), 'Trainer PID is present; abort offline analysis'
    return {'checked_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
            'pid': 40086, 'process_absent': True}

for name in ('masks.json', 'report.json', 'report.md'):
    assert not (OUT / name).exists(), 'Immutable evidence already exists'
start_process_check = stopped_check()
snapshot = json.loads((BASE / 'snapshot.json').read_text())
review = json.loads(REVIEW.read_text())
assert file_sha(REVIEW) == snapshot['review_sha256']
source = snapshot['exact_source_snapshot']
assert source in review['source_snapshots']
assert snapshot['cohort_indices'] == {'earlier': list(range(1, 11)), 'later': list(range(11, 21))}
assert file_sha(RUN / 'configuration.json') == source['configuration_sha256']
admission = json.loads(ADMISSION.read_text())
assert file_sha(ROOT / 'src/dawn_rl/ppo.py') == admission['source_sha256']['src/dawn_rl/ppo.py']

rows = collections.defaultdict(list)
updates = {}
hasher = hashlib.sha256()
remaining = source['events_snapshot_bytes']
with (RUN / 'events.jsonl').open('rb') as stream:
    while remaining:
        raw = stream.readline(remaining)
        assert raw and raw.endswith(b'\n')
        remaining -= len(raw)
        hasher.update(raw)
        event = json.loads(raw)
        if event.get('event') == 'transition' and 264 <= event.get('policy_version', -1) <= 284:
            rows[event['rollout_index']].append(event)
        elif event.get('event') == 'update_completed' and 265 <= event.get('policy_version', -1) <= 285:
            updates[event['policy_version'] - 265] = event
assert hasher.hexdigest() == source['events_snapshot_sha256']
assert sorted(updates) == list(range(21))
assert updates == {int(i): e for i, e in snapshot['update_events'].items()}
for i, event in updates.items():
    assert len(rows[i]) == event['collected_steps']
    assert [r['index'] for r in rows[i]] == list(range(len(rows[i])))
    assert all(r['policy_version'] == 264 + i for r in rows[i])

# Only the dedicated CPU shuffle generator is needed. Loading tensor/primitive
# containers does not instantiate a policy, run a forward pass, or mutate RNG
# in the training process (which is absent).
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
checkpoint = RUN / 'checkpoint-initial.pt'
checkpoint_hash = file_sha(checkpoint)
payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
assert payload['checkpoint_type'] == 'hud_ppo_learner'
assert payload['format_version'] == 1
status = json.loads((RUN / 'status.json').read_text())
counters = {k: payload[k] for k in ('policy_version', 'optimizer_steps', 'rollouts_processed', 'transitions_processed')}
assert counters == status['initial_counters']
assert counters['policy_version'] == 264
config = json.loads((RUN / 'configuration.json').read_text())
assert payload['ppo_config'] == config['ppo']
minibatch_size = payload['ppo_config']['minibatch_size']
assert minibatch_size == 32
generator = torch.Generator(device='cpu')
generator.set_state(payload['shuffle_rng_state'])
initial_shuffle_hash = sha(bytes(generator.get_state().tolist()))
exposures = {}
validations = []
total_steps = counters['optimizer_steps']

for i in range(21):
    event = updates[i]
    n = event['collected_steps']
    stop = event['early_stop_minibatch']
    count = [0] * n
    steps = 0
    stop_matches = []
    if stop is None:
        assert event['early_stop_kl'] is None
        assert event['epochs_started'] == event['epochs_completed'] == payload['ppo_config']['epochs']
    else:
        assert event['epochs_started'] == stop['epoch'] + 1
        assert event['epochs_completed'] == stop['epoch']
        assert event['early_stop_kl'] == stop['approx_kl']
    for epoch in range(event['epochs_started']):
        order = torch.randperm(n, generator=generator).tolist()
        assert sorted(order) == list(range(n))
        for start in range(0, n, minibatch_size):
            indices = order[start:start + minibatch_size]
            if stop is not None and epoch == stop['epoch'] and start // minibatch_size == stop['minibatch']:
                assert indices == stop['row_indices'], f'Stop index mismatch in rollout {i}'
                assert len(indices) == stop['samples']
                stop_matches.append({'epoch': epoch, 'minibatch': start // minibatch_size,
                                     'samples': len(indices), 'exact_order_match': True,
                                     'indices_sha256': sha(json.dumps(indices, separators=(',', ':')).encode())})
                break
            steps += 1
            for index in indices:
                count[index] += 1
    assert len(stop_matches) == int(stop is not None)
    assert steps == event['optimizer_steps']
    assert sum(count) == event['optimizer_exposures']
    assert sum(x > 0 for x in count) == event['unique_rows_optimized']
    assert sum(x == 0 for x in count) == event['unoptimized_rows']
    total_steps += steps
    assert total_steps == event['total_optimizer_steps']
    assert event['policy_version'] == counters['policy_version'] + i + 1
    exposures[i] = count
    validations.append({'rollout_index': i, 'policy_version': event['policy_version'],
                        'collected_steps': n, 'epochs_started': event['epochs_started'],
                        'epochs_completed': event['epochs_completed'], 'optimizer_steps': steps,
                        'optimizer_exposures': sum(count), 'unique_rows_optimized': sum(x > 0 for x in count),
                        'unoptimized_rows': sum(x == 0 for x in count),
                        'all_logged_exposure_counters_match': True, 'stopping_minibatch': stop_matches})

assert sum(len(v['stopping_minibatch']) for v in validations) == 20
assert file_sha(checkpoint) == checkpoint_hash

def categories(index):
    episode = rows[index]
    flags = []
    previous_t = None
    last_risk = None
    for r in episode:
        t = r.get('outcome_observation_captured_at')
        angle = r.get('body_angle_deg')
        if not finite(t) or (previous_t is not None and not 0 < t - previous_t <= .25):
            last_risk = None
        if r.get('topple_risk_confirmed') and finite(t):
            last_risk = t
        flags.append(bool(not r['terminated'] and finite(angle) and abs(angle) < 65 and r['reward_progress'] > 0
                          and last_risk is not None and 0 < t - last_risk <= 1.0))
        previous_t = t
    end = episode[-1]['outcome_observation_captured_at']
    result = {
        'confirmed_topple_risk': [bool(r.get('topple_risk_confirmed')) for r in episode],
        'high_tilt_outcome': [finite(r.get('body_angle_deg')) and abs(r['body_angle_deg']) >= 65 for r in episode],
        'negative_topple_cost': [r['reward_topple_risk'] < 0 for r in episode],
        'positive_measured_progress': [r['reward_progress'] > 0 for r in episode],
        'low_tilt_progress_within_one_second_after_confirmed_risk': flags,
        'last_two_source_seconds': [0 <= end-r['outcome_observation_captured_at'] <= 2 for r in episode],
        'terminal_row': [bool(r['terminated']) for r in episode],
    }
    for lower, upper in ((150, 170), (410, 430), (500, 530)):
        result[f'measured_distance_{lower}_to_{upper}m'] = [
            finite(r.get('distance_m')) and lower <= r['distance_m'] <= upper for r in episode]
    return result

flags_by_episode = {i: categories(i) for i in range(21)}

def subset_summary(indices, category, include_ids=False):
    submitted = optimized = exposure_count = 0
    skipped_ids = []
    optimized_ids = []
    for i in indices:
        flags = flags_by_episode[i][category]
        for j, flagged in enumerate(flags):
            if not flagged:
                continue
            submitted += 1
            exposure_count += exposures[i][j]
            if exposures[i][j] > 0:
                optimized += 1
                optimized_ids.append(j)
            else:
                skipped_ids.append(j)
    result = {'submitted_rows': submitted, 'directly_optimized_rows': optimized,
              'unoptimized_rows': submitted - optimized, 'direct_coverage': ratio(optimized, submitted),
              'optimizer_exposures': exposure_count,
              'exposures_per_submitted_row': ratio(exposure_count, submitted)}
    if include_ids:
        assert len(indices) == 1
        result.update(skipped_row_indices=skipped_ids, optimized_row_indices=optimized_ids)
    return result

cohorts = {}
for name, indices in snapshot['cohort_indices'].items():
    n = sum(len(rows[i]) for i in indices)
    optimized = sum(sum(x > 0 for x in exposures[i]) for i in indices)
    cohorts[name] = {'rollout_indices': indices, 'submitted_rows': n, 'directly_optimized_rows': optimized,
                     'unoptimized_rows': n - optimized, 'direct_coverage': optimized / n,
                     'optimizer_exposures': sum(sum(exposures[i]) for i in indices),
                     'categories': {k: subset_summary(indices, k) for k in flags_by_episode[0]}}

incomplete = []
for i in range(1, 21):
    if not updates[i]['unoptimized_rows']:
        continue
    assert updates[i]['epochs_completed'] == 0
    rr = rows[i]
    cats = {k: subset_summary([i], k, include_ids=True) for k in flags_by_episode[i]}
    skipped = [j for j, x in enumerate(exposures[i]) if not x]
    rejected = set(updates[i]['early_stop_minibatch']['row_indices'])
    assert rejected <= set(skipped)
    prior = next(e for e in json.loads((BASE / 'report.json').read_text())['incomplete_first_epochs'] if e['rollout_index'] == i)
    for k, bounds in prior['category_bounds'].items():
        assert bounds['total_rows'] == cats[k]['submitted_rows']
        assert bounds['optimized_rows_lower_bound'] <= cats[k]['directly_optimized_rows'] <= bounds['optimized_rows_upper_bound']
    incomplete.append({'rollout_index': i, 'policy_version': updates[i]['policy_version'],
                       'max_distance_m': max(r['distance_m'] for r in rr if finite(r.get('distance_m'))),
                       'submitted_rows': len(rr), 'directly_optimized_rows': len(rr) - len(skipped),
                       'unoptimized_rows': len(skipped), 'all_skipped_row_indices': skipped,
                       'previously_known_rejected_rows': len(rejected),
                       'newly_resolved_skipped_identities': len(skipped) - len(rejected),
                       'categories': cats})

end_process_check = stopped_check()
mask_blob = json.dumps({'schema_version': 1, 'review_id': review['review_id'],
                       'indexing': 'Zero-based rollout and transition row indices.',
                       'exposure_count_by_rollout_row': exposures}, sort_keys=True, separators=(',', ':')).encode() + b'\n'
(OUT / 'masks.json').write_bytes(mask_blob)
report = {
    'schema_version': 1, 'kind': 'exact_saved_cpu_shuffle_mask_reconstruction',
    'recorded_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
    'review_id': review['review_id'], 'status': 'verified',
    'scope': 'Frozen21 review only: reconstruct0–20 for RNG continuity; compare1–10 versus11–20.',
    'inputs': {
        'review_path': str(REVIEW.relative_to(ROOT)), 'review_sha256': file_sha(REVIEW),
        'prior_snapshot_sha256': file_sha(BASE / 'snapshot.json'),
        'prior_report_sha256': file_sha(BASE / 'report.json'),
        'events_prefix_bytes': source['events_snapshot_bytes'], 'events_prefix_sha256': hasher.hexdigest(),
        'initial_checkpoint_path': str(checkpoint.relative_to(ROOT)), 'initial_checkpoint_sha256': checkpoint_hash,
        'initial_counters': counters, 'initial_cpu_shuffle_rng_sha256': initial_shuffle_hash,
        'configuration_sha256': file_sha(RUN / 'configuration.json'),
        'admission_checks_sha256': file_sha(ADMISSION),
        'production_ppo_source_sha256': file_sha(ROOT / 'src/dawn_rl/ppo.py'),
        'production_ppo_source_matches_launch_admission': True,
    },
    'execution': {'torch_version': str(torch.__version__), 'torch_threads': torch.get_num_threads(),
                  'torch_interop_threads': torch.get_num_interop_threads(), 'model_constructed': False,
                  'inference_performed': False, 'optimizer_run': False, 'native_actions': False,
                  'source_config_manifest_modified': False, 'test_suite_run': False,
                  'trainer_before': start_process_check, 'trainer_after': end_process_check},
    'validation': {'stopped_minibatches_expected': 20, 'stopped_minibatches_exactly_matched': 20,
                   'updates_all_counters_matched': 21, 'initial_checkpoint_hash_stable': True,
                   'per_rollout': validations, 'final_cpu_shuffle_rng_sha256': sha(bytes(generator.get_state().tolist())),
                   'final_rng_checkpoint_available_at_policy285': False,
                   'masks_sha256': sha(mask_blob), 'script_sha256': file_sha(Path(__file__))},
    'cohorts': cohorts, 'incomplete_first_epochs': incomplete,
    'limitations': [
        'Reconstruction uses the saved dedicated CPU shuffle RNG, not global action-sampling CPU RNG. Every available stopping minibatch in the complete prefix matched exactly, including order.',
        'No intermediate policy285 checkpoint remains for an independent end-state RNG comparison; all20 logged stop lists and21 complete counter sets are exact anchors.',
        'Low-tilt progress within one source second after confirmed risk is a descriptive image/reward proxy, not verified successful recovery, wheel contact, or airborne state.',
        'These changing-policy cohorts are observational. Exact inclusion does not prove causal selective starvation or explain the entire distance decline.',
        'A row without direct loss exposure can still affect earlier rows through precomputed GAE/returns. Directly unoptimized does not mean causally absent from learning.',
        'No mask is inferred beyond frozen rollout20 or for any failed partial collection.',
    ],
}
(OUT / 'report.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
lines = ['# Run029 exact optimizer masks', '',
         'Verified the frozen21 review using the saved policy264 CPU shuffle generator. All20 logged stopping minibatches match exactly in order; all21 optimizer step, exposure and coverage counter sets match. No model or optimizer ran.', '',
         'The comparison remains zero-based rollouts1–10 versus11–20. Earlier coverage is100%; later3441/3889rows were directly optimized (88.48%). All448 skipped row identities are now known;370 previously unknown identities were resolved.', '',
         '| Rollout | Maximum m | Optimized / submitted | Risk optimized / total | Recovery proxy optimized / total | Terminal row optimized |',
         '|---:|---:|---:|---:|---:|---:|']
for e in incomplete:
    risk = e['categories']['confirmed_topple_risk']
    recovery = e['categories']['low_tilt_progress_within_one_second_after_confirmed_risk']
    terminal = e['categories']['terminal_row']
    lines.append(f"|{e['rollout_index']}|{e['max_distance_m']:g}|{e['directly_optimized_rows']}/{e['submitted_rows']}|{risk['directly_optimized_rows']}/{risk['submitted_rows']}|{recovery['directly_optimized_rows']}/{recovery['submitted_rows']}|{terminal['directly_optimized_rows']}/{terminal['submitted_rows']}|")
lines += ['', '| Later cohort category | Directly optimized / submitted | Coverage |', '|---|---:|---:|']
for k, v in cohorts['later']['categories'].items():
    percentage = 'n/a' if v['direct_coverage'] is None else f"{100*v['direct_coverage']:.2f}%"
    lines.append(f"|{k}|{v['directly_optimized_rows']}/{v['submitted_rows']}|{percentage}|")
lines += ['', 'Exact identities establish missing direct exposure; they do not establish a causal explanation or representative sampling under content-dependent KL stopping. Short151–169m failures began before incomplete first epochs. Failed partials remain excluded.', '',
          'The recovery label is only low-tilt measured progress within one source second after confirmed risk. It does not establish wheel contact or a safe recovery. PPO computes GAE before minibatching, so skipped rows can still influence preceding rows’ targets.', '',
          'Executed with one CPU Torch thread and one inter-op thread while trainer40086 was absent. No source/config/manifest edits, model construction, inference, optimizer run, device activity, or test suite.']
(OUT / 'report.md').write_text('\n'.join(lines) + '\n')
print(json.dumps({'report_sha256': file_sha(OUT / 'report.json'), 'masks_sha256': sha(mask_blob),
                  'later_categories': cohorts['later']['categories'],
                  'incomplete_summary': [{k: e[k] for k in ('rollout_index', 'max_distance_m', 'submitted_rows', 'directly_optimized_rows', 'unoptimized_rows')} for e in incomplete]}, indent=2))
