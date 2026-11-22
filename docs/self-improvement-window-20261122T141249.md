# HCR1 autonomous training window — 22 November 2026

The window produced a 767 m completed episode and descriptive late improvement, but **did not deliver an uninterrupted, fault-free two-hour training run**. Two mechanical failures interrupted collection. The final completed checkpoint is policy307; all 648 failed partial steps remain excluded. No reward revision was admitted during recovered run029 because the reviewed candidates could penalize observed successful recoveries.

The fixed window was `20261122T141249783082Z`, 14:12:49.783082–16:12:49.783082 UTC (19:42:49–21:42:49 IST). The initial request was consumed by run028. Recovery029 retained that cutoff and did not use `--new-window`. The user's preview remained open.

[Distance graph](evidence/self-improvement-window-20261122T141249.html) · [Chronological record export](../artifacts/hcr-10hz-window-20261122T141249-final/report.md) · [Structured export](../artifacts/hcr-10hz-window-20261122T141249-final/comparison.json)

## What was actually learned

| Recorded result | Run028 | Run029 | Window total |
|---|---:|---:|---:|
| Completed PPO updates | 20 | 43 | 63 |
| Rows submitted to PPO | 7,706 | 18,044 | 25,750 |
| Directly optimized unique rows | 6,917 | 16,724 | 23,641 |
| Failed partial rows excluded | 126 | 522 | 648 |
| Terminal episodes | 19 | 43 | 62 |
| Clock-renewal truncations | 1 | 0 | 1 |
| Best completed measured maximum | 517 m | 767 m | 767 m |

Final cumulative learner counters are policy307, 9,626 optimizer steps, 307 rollouts and 119,640 submitted transitions. The window began at policy244 with 93,890 submitted transitions. There were 55,404 optimizer row exposures during this window; direct unique-row coverage was 91.81%. Submitted-transition counters do not imply every row received a direct optimizer loss. Skipped direct rows may still affect earlier advantages through GAE/returns.

Known run elapsed time totals 3,560.75 seconds (59 min 21 s), including each run's collection, optimization and recorded overhead. This is not 7,200 seconds of training. Startup, repair, native diagnostic work and the final blocked period occupy additional window time.

## Measured driving performance

Run029 provides the comparable within-run terminal cohorts. Both comparisons below use disjoint groups; all policies evolved during collection, so these are descriptive training outcomes, not matched evaluations of a fixed final policy.

| Metric | First 10, r0–9 | Previous 10, r23–32 | Final 10, r33–42 |
|---|---:|---:|---:|
| Mean trusted HUD maximum | 383.6 m | 294.4 m | 409.6 m |
| Median trusted HUD maximum | 385.5 m | 225.5 m | 488.0 m |
| Episodes past 410 m | 3/10 | 3/10 | 6/10 |
| Episodes past 500 m | 2/10 | 1/10 | 5/10 |
| Direct optimizer coverage | 100% | 79.61% | 96.39% |

The final ten maxima were 469, 260, 507, 520, 152, 255, 516, 382, 517 and 518 m. Reaching the difficult hill became more consistent late in training, but five endings still clustered at 507–520 m. The 767 m record occurred at rollout 13 and was not repeated in the final cohort. There was an intervening decline, not a monotonic upward curve. Terminal-screen distance itself is unavailable; values are the maximum trusted gameplay readings preceding terminal, not invented final metres.

Run028 is a separate, unverified operating-condition cohort: 19 terminals, mean 308 m/median 257 m, plus a 226 m clock-renewal truncation. Do not pool its first ten with run029's last ten to claim causal improvement. The historical017–019 export has best 513 m and mean 279.7 m across 41 completed collections, including 6 truncations. Different training age, reward revisions, vehicle upgrades, timing profiles and condition verification prevent a controlled comparison.

[Final learning review](../artifacts/pipeline-repair-20261122/trajectory-evidence-checks/main029-final-learning-review/report.md)

## Reward and trajectory decisions

Independent reconstruction passed every retained completed transition in 028 and 029: 25,750 rows, zero component mismatches. Progress and shaping remain separate:

| Component | Total reward units |
|---|---:|
| Measured progress | +2,092.900000 |
| Verified terminals | −310.000000 |
| Confirmed refuels | +188.000000 |
| Sustained near-vertical stall | −1.825821 |
| Topple risk | −27.971180 |
| Recorded total | 1,941.102999 |

Reward units are not metres. These replays verify retained numeric evidence, not independent source-pixel ground truth for fuel, contact or terrain. The current stall grace is already 3 seconds under its specific near-vertical/unchanged-distance evidence rule. The 767 m trajectory held its HUD maximum at 520 m for 9 seconds while visibly moving through a successful recovery. A generic 3-second no-new-maximum cost would penalize that recovery. The same episode recovered from large image tilt elsewhere; an earlier angle threshold also needs stronger state evidence.

Four run029 reviews were acknowledged with hash-bound diagnoses and `no_change_after_diagnosis`. The inversion-wrap representation concern is real, but its frozen counterfactual changes incident-cap accounting and can reduce penalties on failures. Other retained trajectories recover upright and gain distance after missing-pose intervals. No candidate passed enough successful-recovery controls to justify interruption and admission.

The first disjoint decline was red-teamed despite the new record. Entropy collapse, growing throttle bias, worsening pose coverage, reward-cost dominance and rising fuel exploitation were not supported. After the stop, exact CPU shuffle reconstruction matched 20/20 logged stopping-minibatch sequences and all 21 counter sets in the frozen comparison. Later confirmed-risk row coverage was 88.76%, close to 88.48% overall; this does not support broad selective loss of topple examples. Some long episodes did lose substantial direct exposure, but early failures began before that undercoverage.

[Trajectory audit](../artifacts/pipeline-repair-20261122/trajectory-evidence-checks/main029-disjoint21-trajectories/report.md) · [767m recovery control](../artifacts/pipeline-repair-20261122/trajectory-evidence-checks/main029-767m-control-001/report.md) · [Exact optimizer audit](../artifacts/pipeline-repair-20261122/trajectory-evidence-checks/main029-exact-optimizer-mask-001/report.md)

## Reliability outcome

Run028 missed an action slot after sequential visual work and model forward exhausted its remaining budget. Commit `98c526d` introduced owned, immutable same-frame measurement work overlapping model forward, with main-thread reward/RNG commitment and unchanged safeguards. The corrected native canary passed 2,764 no-learning transitions and independent audits before 029 admission. The earlier candidate canary remains failed. Focused checks passed 506 + 49 cases; 14 older assertions failed identically on the original baseline and remain separately recorded, so no full-suite pass is claimed.

Run029 completed 43 updates before stopping at 15:49:35 UTC. Its decisive failure was a 76.952 ms native source-timestamp interval between consecutive source IDs 3264 and 3265, exceeding the unchanged 75 ms history guard by 1.952 ms. Both were recognized gameplay at 472 m. History correctly invalidated, and the selected fresh 3266 outcome belonged to a new context; the action could not continue across it.

This was not the previous measured application compute bottleneck. The reader waited 78.183 ms for the next deserializer callback. Source-to-deserializer latency was 6.987 ms before / 8.950 ms after; receipt-to-publication was 2.868 / 3.265 ms. Model forward was 3.929 ms while visual measurement took 2.638 ms in parallel. No recorded GC overlapped. COAST was acknowledged, with no held-pedal lease, and 99.685 ms remained before the next slot. The raw timestamp gap is established; its emulator/render/service/backpressure/host cause remains unresolved. No causal preview claim, history-limit widening or unchanged retry was admitted.

The 18.264 ms maximum in the failure's ordinary metrics excludes the invalid outcome because those metrics end at the last accepted outcome. The full native/perception traces retain the authoritative 76.952 ms gap. Completed-row timing percentiles similarly describe accepted data, not worst-case failure latency.

[Timing diagnosis](../artifacts/hcr-10hz-029/independent-failure-timing-audit.json) · [Screen/history diagnosis](../artifacts/hcr-10hz-029/independent-screen-history-audit.json) · [Overlap repair](latency-overlap-recovery-20261122.md)

## Preserved state

The preserved checkpoint is `artifacts/hcr-10hz-029/checkpoint-preserved-policy-307.pt`, SHA256 `333fd2aa6e8b1e25c36c3605f195edc35263d329a6568087f229008904b110d8`. It matches the completed durable checkpoint. Original failure reports remain failed; failed partial rows remain untrained.

Fresh cleanup at 15:54 UTC observed three zero-pressure acknowledgements and 30 fresh recognized paused frames. The old trainer was absent, and its transport bridge/guardian workers reported closed and exited. The Device preview separately showed the paused game and remained open. This cleanup is independent stopped-state evidence, not a claim that the failed collection succeeded.

## Cutoff and monitoring closure

The independent window-bound guardian checked at 16:12:49.788191 UTC, 5.109 ms after the fixed cutoff. Trainer 40086 did not match because it had exited; no signal was sent, and no matching trainer remained. Independent post-cutoff verification found the trainer, guardian 33584 and caffeinate 33586 absent. Retained cleanup/checkpoint/failure hashes still match. This final check verifies the retained 15:54 UTC release evidence; it is not a new device observation at cutoff.

Only manifest schedule `scheduled-task:38161eff-9002-4423-b7ea-567800ad4b83` was disabled through the scheduling tool; it returned `enabled=false` and `nextRunAt=null`. Schedules were never listed. The fixed window is expired, the checkpoint remains preserved, the preview remains open, and no unchanged recovery or new window is admitted.

[Cutoff verification](../artifacts/hcr-10hz-029/cutoff-monitor-report.json) · [Independent guardian report](../artifacts/native-session-002/deadline-20261122T141249783082Z.json) · [Schedule receipt](../artifacts/hcr-10hz-029/monitor-schedule-disabled.json)
