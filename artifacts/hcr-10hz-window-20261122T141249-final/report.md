# FINAL RECORD EXPORT — descriptive training records

The distance chart uses maximum accepted trusted measured metres per submitted rollout. It does not plot shaped reward or invent the distance at death.

| Measure | Baseline017–019 | Selected runs |
|---|---:|---:|
| Submitted rollouts | 41 | 63 |
| Mean maximum trusted distance (m) | 279.7 | 332.2 |
| Best maximum trusted distance (m) | 513.0 | 767.0 |
| First ≤10 mean (m) | 304.6 | 265.5 |
| Last ≤10 mean (m) | 202.8 | 409.6 |
| Rows submitted to PPO | 15,539 | 25,750 |
| Optimizer sample exposures | 31,196 | 55,404 |
| Unique directly optimized rows | 13,056 | 23,641 |
| Startup validation failures | 0 | 0 |
| Failed collection attempts | 3 | 2 |
| Known discarded completed rows | 1,084 | 648 |
| Failed attempts with unknown row count | 1 | 0 |

These are evolving sequential training policies, not matched fixed-policy evaluations. Differences cannot establish causal policy improvement or isolate reward, action-rate, pipeline, or training-age effects.

First/last groups use at most10 submitted rollouts with a trusted measurement; when fewer than20 are available they can overlap. Terminal and time/clock-limited truncations remain separate in the data.

Known selected-run elapsed totals 3,560.750 seconds, covering 2/2 runs. Missing durations are unavailable, not zero; this sum is not the authorized or actual monitored window duration.

An evidenced startup failure has no invented status, run_finished event, learner counters, elapsed time, completed rollout, or reward audit. Startup validation failures are separate from main collection failures.

Reward components, wall throughput, timing percentiles, source/action rates, exact run status, limitations and evidence identities are in comparison.json and index.html.

