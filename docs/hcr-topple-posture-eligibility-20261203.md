# Opt-in posture eligibility for topple evidence — 3 December 2026

Run 030 showed one hill failure at 518 m. A single transition lost the HUD
distance. That loss also erased an accepted pose sample and stopped the topple
timer. This change adds an opt-in rule. The rule keeps accepted posture evidence
when only the distance reading is deferred. The active configuration does not
change. No new training window was started.

## Observed problem

The [hill review](hcr-hill-stall-review-20261202.md) records these facts:

- Transition **615** had accepted pose at **−164.00°** and no trusted distance.
- The row was marked `reward_deferred=True`.
- Visual reward was suppressed as `distance_deferred`.
- The topple timer restarted after the gap.
- The next topple charge arrived at transition **646**, 10.8 s after 518 m.
- The stall charge was 0.035. The topple charge was 0.100.

The documented cause is the shared eligibility gate. A missing distance removed
pose evidence that was valid on the same frame.

## The opt-in rule

`topple_eligibility_version` has two values:

- **1** is the default and keeps the historical behavior.
- **2** is the opt-in posture mode and requires `topple_detector_version` 3.

Version 2 marks a row as posture-only only when all these gates are true:

- The game state is `gameplay` and the state is confident.
- The pose is accepted on the same frame.
- Progress is explicitly deferred.
- The distance is absent.
- The visual reward is suppressed as `distance_deferred`.

On a posture-only row:

- Progress, refuel and stall stay at zero.
- Only the topple component can be nonzero.
- The incident cap of 0.5 and the episode cap of 1.0 still apply.

The collector re-checks every gate against source provenance. A late terminal
cannot change the eligibility mode.

The independent monitor derives the same gate from retained fields. A forged
marker, a forged source epoch or a missing pose fails the replay.

## Offline replay

The replay script reads one recorded episode. It sends the same pose, fuel,
distance and source values to a fresh shaper in both modes. The two modes
therefore see identical evidence.

| Episode | Deferred rows | Posture rows | Legacy cost | Posture cost | Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| Run 030, 518 m terminal | 1 | 1 | 0.2750 | 0.6751 | **+0.4000** |
| Run 029, 767 m recovery | 35 | 33 | 0.0500 | 0.0500 | 0 |
| Run 027, 538 m recovery | 2 | 2 | 0.5250 | 0.5250 | 0 |
| 519 m canary pause | 0 | 0 | 0.0498 | 0.0498 | 0 |

In the run-030 case, the posture mode charges on row 615. The incident total
reaches the 0.5 cap and stops. No other reward component changes on that row.
The gap interval is not charged. Each charged interval is at most 0.117 s.

The three controls show no new cost. The 767 m control has 33 deferred pose
rows and still adds zero cost. The 519 m canary has a 34.4 s pause without
inversion and adds zero cost.

The replay uses detector 3 in both modes. Its legacy costs are counterfactuals
and do not reproduce the historical detector-2 charges.

## Checkpoint admission repairs

The launcher had two related admission problems:

- A completed attempt can stop before the first optimizer step when the
  minibatch KL is above target. The old check required `updated=True` on every
  attempt. That rejected a valid completed window.
- A resume with a different learning rate had no admission path.

The repaired checks are:

- A zero-step attempt must record zero optimizer steps and a positive stopping
  KL. It cannot change the policy version.
- An explicit learning-rate override must keep exact Adam moments, weights,
  counters and RNG. Only the documented group learning rate may differ.
- Discount migrations keep their existing separate flag and rules.

## Validation

- The full test suite passes: **2228 passed**.
- `tests/test_topple_pose_eligibility.py` adds 13 cases.
- `tests/test_launcher_learning_rate_migration.py` adds 8 cases.
- The four replay files and both new test files are hashed in the
  [evidence JSON](evidence/hcr-topple-posture-eligibility-20261203.json).
- The pre-change source copies are in `artifacts/hill-repair-20261203/`.

## How to enable

Add this field to a candidate configuration that already uses detector 3:

```json
"topple_eligibility_version": 2
```

A new training window needs separate authorization. This change does not grant
it and does not modify `configs/hcr-live-10hz-visual-v6-batch-only.json`.

## Limits

- The replays are counterfactuals, not matched frozen-policy evaluations.
- A cost is a learning signal. It is not proof of farther travel.
- Recorded pose values come from the production estimator. The replay does not
  re-run pixels.
- No post-repair hill encounter exists yet.
- The stall-family caps remain separate. This change does not add a general
  stagnation cost.

## Files

- `src/dawn_rl/visual_reward.py`
- `src/dawn_rl/live_training.py`
- `scripts/hcr_monitor/record_monitor_verification.py`
- `scripts/hcr_monitor/launch_recovered_training.py`
- `scripts/replay_topple_eligibility.py`
- `tests/test_topple_pose_eligibility.py`
- `tests/test_launcher_learning_rate_migration.py`
