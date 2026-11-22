# Declining central distance now receives diagnostic priority

The automatic learning review previously chose a general review whenever any distance metric improved. This allowed more occasional long drives to mask simultaneous deterioration in mean and median distance when selecting the diagnostic route. Metrics and a general review were still retained; the defect was weaker review priority, not lost evidence.

The watcher now gives **joint mean and median decline** precedence over threshold-crossing gains. It selects the existing `descriptive_decline_in_disjoint_cohorts` status, which makes the existing runner select `red_team_stagnation`. The reason preserves the mixed evidence from improved crossing rates. Other gain, mixed and stagnation classifications are unchanged, and mechanism checks still run.

This changes diagnostic selection only. It does not create a reward candidate, choose a parameter, signal a trainer or admit a launch. Minimum comparable terminal evidence, configuration and operating-condition separation, queued review dispositions, user stop, mechanical-failure handling, cutoff and final 15-minute restrictions remain enforced.

## Retained example

The [original frozen review](../artifacts/pipeline-repair-20261122/learning-watch/reviews/c5ecf189fda5384666368820.json) recorded these disjoint cohorts at 15:28 UTC on 22 November 2026. Rollout indices are zero-based.

| Measure | Run029 rollouts 1–10 | Run029 rollouts 11–20 |
|---|---:|---:|
| Median maximum trusted distance | 364 m | 197 m |
| Mean maximum trusted distance | 359.2 m | 302.2 m |
| Episodes past 410 m | 2/10 | 3/10 |
| Episodes past 500 m | 1/10 | 2/10 |

The earlier distances were 472, 347, 390, 392, 226, 260, 341, 381, 508, 275 m. The later distances were 155, 225, 767, 162, 254, 151, 165, 522, 452, 169 m. All aggregates and cohort IDs match the frozen evidence in the new replay. The [comparison graph](evidence/learning-review-routing-20261122.html) illustrates why tail gains must not suppress diagnosis of central decline.

The original review remains unchanged. A manual trajectory and optimizer review was performed during the window; this correction ensures the automatic route asks for that stronger review itself. Ten episodes per group support a descriptive diagnostic trigger, not proof of lasting regression or its cause. Later recovery in distance is another reason not to turn the trigger into automatic penalty scaling.

## Validation

- [22 focused offline tests](../tests/test_learning_watch_review.py) passed, with [JUnit receipt](../artifacts/pipeline-repair-20261122/decline-review-routing-001/tests.xml). Coverage includes the observed mixed-tail decline, either threshold improving independently, unchanged gain/mixed/flat controls, no invented reward mechanism, queue retention, repeated invocation, input immutability, terminal/measurement eligibility, condition/configuration isolation and stop/failure/cutoff precedence.
- [Pure replay](../artifacts/pipeline-repair-20261122/decline-review-routing-001/replay.py) of three frozen reviews passed. The observed decline now selects deeper diagnosis; the later 32- and 42-terminal gain reviews retain their previous classifications. Every replay at the current closed-window time selects `finalize_window` and creates no candidate. [Replay results](../artifacts/pipeline-repair-20261122/decline-review-routing-001/replay.json).
- Replays use each frozen review's active-cohort episodes and an empty pending-review queue. They preserve both compared groups and all aggregate measurements. Counts across other operating conditions are absent in this replay input; queued-review behavior is checked separately in the focused tests. Historical action replay does not claim that an older pending review was absent in the real run.
- Independent read-only code review found no blocking issue. [Hash-bound check receipt](../artifacts/pipeline-repair-20261122/decline-review-routing-001/checks.json) verifies 25 retained files unchanged, including the active manifest, completed checkpoint, runtime configuration, closed-window report and export, immutable reviews, reward-loop state, disabled-schedule receipt and deadline guardian evidence.

The checks import pure functions and replay retained data. They do not run the watcher or runner main against the authoritative state, collect native frames, construct a model or operate the device. The training configuration and rewards are unchanged. These are focused checks, not a full-suite success claim.

## Goal status

The [closed-window result](self-improvement-window-20261122T141249.md) remains unchanged: 63 completed PPO updates across runs028 and029, 25,750 submitted rows, 767 m best measured completed distance, and 648 failed partial rows excluded. This is not a successful uninterrupted two-hour run. The last run's 76.952 ms raw native source-timestamp gap exceeded the 75 ms history guard; the upstream cause remains unresolved. This review-routing correction does not repair that gap or demonstrate new driving improvement.

Window `20261122T141249783082Z` expired at 16:12:49.783082 UTC (21:42:49 IST). The known monitor schedule remains disabled and its receipt is unchanged. Trainer40086, guardian33584 and caffeinate33586 were verified absent at 16:24 UTC. Policy307 retains SHA256 `333fd2aa6e8b1e25c36c3605f195edc35263d329a6568087f229008904b110d8`. The restart request remains consumed. No native canary, new training window or device-preview operation occurred for this correction.
