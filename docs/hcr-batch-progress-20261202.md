# Four-hour PPO experiment: launch and hill review

Snapshot: **2 December 2026, 15:22:53 UTC / 20:52:53 IST**. This is an interim report. The authorized window began at 15:05:20 UTC and retains its fixed cutoff of **19:05:20 UTC / 00:35:20 IST on 3 December**. The trainer remains active. Its consumed initial launch request cannot authorize another window during recovery.

Run `artifacts/hcr-10hz-030` has completed **four PPO updates**, from policy 307 through durable policy **311**, with **8,192 submitted transitions**, **3,488 unique rows directly optimized**, and **109 new optimizer steps**. Each batch collected 2,048 decisions under one frozen behavior policy. Immutable checkpoints 308–311 were independently hashed against their completed-update receipts. Submitted transitions also participate in GAE and advantage normalization; direct optimizer coverage is a separate measurement.

The 13 completed terminal races reached maximum trusted distances of **518, 320, 439, 538, 519, 394, 312, 327, 245, 507, 344, 518, and 520 m**. The median is **439 m**, interpolated p10 **313.6 m**, and maximum **538 m**. Strict crossings are **7/13 beyond 410 m**, **6/13 beyond 500 m**, **1/13 beyond 520 m**, and **0/13 beyond 550 m**. Four rollout-limit censored segments are reported separately. There is only one full disjoint ten-terminal group, so no persistent improvement claim is supported. These are changing stochastic training policies, not matched frozen-policy evaluations. The 538 m race belongs to **behavior policy 308**, not the resulting policy 311.

| Behavior → result policy | Collected rows | Directly optimized rows | Direct coverage | Optimizer steps |
| --- | ---: | ---: | ---: | ---: |
| 307 → 308 | 2,048 | 352 | 17.19% | 11 |
| 308 → 309 | 2,048 | 448 | 21.88% | 14 |
| 309 → 310 | 2,048 | 672 | 32.81% | 21 |
| 310 → 311 | 2,048 | 2,016 | 98.44% | 63 |

All four updates stopped at the existing sampled-minibatch KL safeguard. Coverage improved in the fourth batch, but neither a change in coverage nor one farther race proves improved driving. The safeguard remains unchanged. Per-batch final categorical KL, rejected-minibatch KL, exact checkpoint hashes, counters, race outcomes and audit evidence are retained in the [compact snapshot](evidence/hcr-batch-progress-20261202.json).

## Hill findings and monitoring

The [hill review](hcr-hill-stall-review-20261202.md) and [recorded timeline](evidence/hcr-hill-timeline-20261202.html) examine a reproducible 518 m failure in the first batch. No greater trusted HUD distance was recorded for 11.6167 seconds before terminal. Fuel remained above 50%. The current stall rule only accumulates time while trusted distance is unchanged **and absolute image pitch is at least 80°**. A one-row OCR gap reset the stall and topple evidence even though pose remained accepted. No immediate escape controller overrides the learned action distribution.

The four-frame scene history spans about 100 ms; it does not explicitly provide the actor with seconds without progress or previous pedal history. These observation and reward-eligibility limitations are now separate queued hypotheses. No reward, observation, PPO, OCR or timing configuration was changed during collection. Historical successful recoveries after long pauses remain mandatory controls against a blanket stronger stagnation penalty. Prepared relative-topple v3 and OCR-padding candidates remain inactive in this batch-only cohort.

The existing five-minute monitor was updated, by its manifest-known ID, to review hill encounters, action sequences, fuel, accepted pose, OCR gaps, penalty timing, successful recoveries, and direct optimizer coverage alongside the normal safety audits. The manifest and current monitor instructions record the watch. No additional schedule was created, and schedules were not listed. The Device preview remains open; fan control stays deferred as the user requested.

## Mechanical integrity and readiness

At this snapshot the trainer's PID, start time and full command match the manifest. The independent deadline guardian and its caffeinate process also match. All recorded terminal/truncation halts are confirmed. The completed rows contain **zero invalid decision histories, zero invalid nonterminal outcomes, zero crossed stream epochs and zero lease expirations**. There are **zero collection retries, failed collection attempts or discarded rollouts**. Configuration identity matches admission. Independent component replay passes with zero evidence errors, and progress-delta replay is fully verified. These checks validate accounting and recorded mechanics, not the usefulness of the reward or independent pixel-level ground truth.

Readiness repairs restored Java/SDK lookup, the explicit host renderer and the required native landscape orientation. Native canary 001 remains failed on source rate, and 002 remains failed on geometry. Native canary 003 passed three terminal collections with **1,188 diagnostic decisions and zero learning updates**, about 60 Hz source / 10 Hz actions, independent reward verification and clean release/worker exit. Startup validation for run030 passed another **256 diagnostic decisions**, also not learning.

The active configuration is `configs/hcr-live-10hz-visual-v6-batch-only.json`, SHA-256 `ff3d0957e33dd63799f22cd65f5424fb2975d95ba17d42e0b1bde0bc9b7886db`. It retains v5 model/rewards/OCR, 10 Hz control and existing guards, while collecting multi-race batches. The earlier **2,170-test full regression and package build** precede the launcher-duration patch; the patch has a separate **75-test focused receipt**, with overlap between suites. The checked implementation and readiness hashes match those retained results. No tests were run during healthy collection.

At final completion or cutoff, the remaining work is to verify exact process shutdown and environment release, inspect the independent guardian report, disable only the current manifest schedule, and publish chronological final analysis. This interim report does not mark the training goal complete.
