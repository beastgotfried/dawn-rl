# HCR1 20 Hz window: final stopped-run report

The user stopped the experiment. Training, recovery and the scheduled monitor are parked; no new window or relaunch is authorized. The trainer, deadline guardian and keep-awake processes are absent. The scheduling API confirmed the monitor disabled with no next run. The latest completed checkpoint remains policy **167**.

Window `20261122T054242979817Z` was authorized for **7,200 seconds**, from 05:42:42.979817 to 07:42:42.979817 UTC on 22 November 2026 (11:12:42 to 13:12:42 IST). It did not deliver two hours of continuous training. The final export covers every run in the manifest, chronologically: 020, 021 and 022.

| Run | Outcome | Completed PPO updates | Submitted rows | Known discarded main rows |
|---|---|---:|---:|---:|
| 020 | Startup validation failed before trainer status/events/checkpoints existed | 0 | 0 | Not a main collection |
| 021 | Two completed terminal rollouts, then reset discovered a failed transport | 2 | 1,543 | 0 |
| 022 | Startup passed; first main collection timed out | 0 | 0 | 1,130 |

There was **one startup validation failure and two main collection failures**, with zero retries in the two published main-collection counters. Run 020 did not publish a retry counter. Run 020’s absent trainer status, events, learner counters and run elapsed time remain absent in the export. Its original completed resume checkpoint was retained. Run 022’s `training_started=false` describes zero PPO updates; it does not mean its startup validation failed.

## Measured driving and learning

The two completed submitted rollouts reached maximum trusted measured distances of **348 m and 297 m**: mean **322.5 m**, best **348 m**. Their accepted signed progress totals **645 m**. These are measured rollout observations, not inferred distances at death. The 452 m seen in run 022’s failed partial is excluded from learned performance.

Policy advanced **165 → 167** through two checkpointed updates. Of **1,543 rows submitted to PPO**, **1,392 distinct rows** entered a direct optimizer minibatch; **151** did not because of KL early stopping. There were **72 optimizer steps** and **2,272 sample exposures**, counting repeated epoch visits. Submitted rows can still affect advantage computation even when they do not enter a direct optimizer minibatch.

| Reward component | Completed-row total |
|---|---:|
| Measured progress | +64.500000 |
| Verified terminal | −10.000000 |
| Confirmed fuel pickups | +6.000000 |
| Sustained stall | −0.127481 |
| Total return | **60.372519** |

Metres are kept separate from fuel and stall rewards. The retained-data audit reconstructs six fuel payments and every stall charge, including zero charges, from retained fractions, posture, distances and timestamps. All measurable progress deltas and component sums pass with complete baseline coverage. This is not an independent audit of the original source pixels. Run 022 has no committed transition rows, so its reward audit is unavailable, not passed.

The completed rows have zero invalid decision histories, invalid nonterminal outcome histories, crossed stream epochs or lease expirations. Both completed rollouts ended at verified terminals and confirmed halts. Run 021’s subsequent reset failed; successful terminal halts do not establish an error-free reset lifecycle.

## Failure and recovery evidence

Run 020 exposed a cold NumPy masked-array import in visual measurement. Preloading that dependency before native transport removed the demonstrated import cost while preserving exact retained-frame outputs; it did not explain the entire observed delay. Startup recovery was corrected to bind the original completed checkpoint without inventing a completed update.

Run 021 exposed active capture during stopped-state GC/PPO maintenance, followed by a shared-frame lock timeout. The repair retires the cleanly halted transport before explicit GC and creates a fresh transport on reset. Focused native evidence covered 240 no-learning transitions across two rollout-limit boundaries, with unchanged counters and clean closure. These boundaries were not actual terminal cycles, and the exact historical lock holder remains unproven.

Run 022 passed 256 no-learning startup decisions. Its first main rollout then failed after 1,130 validated partial rows because no gameplay outcome younger than the unchanged 20 ms limit was available before the next 20 Hz control deadline. The last two publication ages were **28.213 ms and 45.242 ms**. The latter frame was already **35.092 ms old on receipt**; final inference took **3.827 ms**, no GC overlapped, and **87.321 ms of action lease remained**. State/history/clock continuity was valid.

The trace localizes a source-to-receipt/perception latency burst, but does not prove a producer, transport, host scheduler or specific code cause. No validated scoped repair justified another launch. Failed partials were discarded; the timing safeguards were retained. The two earlier repairs are documented in [pipeline-20hz-repair.md](pipeline-20hz-repair.md).

## Timing, comparison and limits

Run 020’s total elapsed time is unknown. The known summed elapsed for runs 021 and 022 is **171.012793 seconds**, covering **2 of 3** runs. The observed status span is **515.269614 seconds**. Neither represents the **7,200-second authorized window**. A 1.266659-second run 020 profile interval covers only its failed validation collection and is not substituted for total run time.

Old runs 017–019 contain 41 submitted rollouts with mean maximum trusted distance **279.7 m** and best **513 m**. The new window contains only two such rollouts, with mean **322.5 m** and best **348 m**. These are sequentially evolving policies collected at different action rates and training ages, not matched fixed-policy evaluations. The figures do not establish improvement, regression, or a causal effect of 20 Hz control.

Completed-rollout source rate averaged **59.989 Hz** and scheduled action rate **19.998 Hz**, compared with **60.000 Hz / 9.999 Hz** in the old cohort. Across 1,543 retained new rows, inference p95 was **3.900 ms**, inference-end-to-ACK p95 **1.057 ms**, and source-age-at-ACK p95 **18.959 ms**. Old source-age-at-ACK p95 was **25.665 ms** across 15,539 rows; old per-transition inference/dispatch timestamps are unavailable, so those pooled comparisons cannot be made. These successful-row statistics exclude failed partials and do not establish tail-latency reliability.

Known-run-wall throughput was **9.023 submitted rows/s** for the new cohort and **7.436 rows/s** for the old, but the new denominator covers only 2/3 runs and neither denominator includes its complete authorized window. The full authorized new-window rate was **1,543 / 7,200 = 0.214 submitted rows/s**, including time spent in startup, repairs and blocked monitoring. This distinction prevents presenting control rate as productive learning throughput.

Source/action rates, pooled retained timing percentiles and coverage are included in the [interactive final graph and tables](evidence/20hz-window-final-20261122.html). A native scheduling ACK does not measure when input affects the game. Old timing fields that were not recorded remain missing.

The independent deadline guardian report is **missing**. Its process exited, but no final guardian success or deadline action is claimed. Independent checks found all three recorded processes absent, so no SIGTERM was necessary. The retained cleanup certificate records three zero-pressure release acknowledgements, 30 paused frames and transport worker exit at approximately 06:00:46 UTC; final reporting checks its integrity and does not claim a new device observation.

## Retained artifacts and verification

- [Compact final evidence](evidence/20hz-window-final-20261122.json) includes counters, separate reward/integrity audits, run identities and exact evidence hashes.
- Preserved local checkpoint: `artifacts/hcr-20hz-022/checkpoint-preserved-policy-167.pt`, SHA256 `98965fa797a22de5c5f65151c273efeb7d02ca9168476fff8c61f5694f496f7c`. It matches run 022’s initial checkpoint; reserialization is not another update.
- Durable cumulative counters: policy 167, optimizer steps 5,922, rollouts processed 167, transitions processed 63,486.
- Final export: `artifacts/hcr-20hz-window-20261122-final/`; final stop evidence: `artifacts/hcr-20hz-022/cutoff-monitor-report.json`.

The exporter’s reporting-only correction accepts a narrowly evidenced startup-validation failure as a terminal record, retaining null status/events hashes and unknown timing. Final verification uses the actual retained runs, reward reconstruction, process absence and source/checkpoint hashes. No test suite, native device activity or training launch was performed during final reporting. Checkpoints and recordings remain local.
