# 20 Hz pipeline repair — 22 November 2026

The proposed run resumes preserved policy 165 with 20 actions/s, 60 source frames/s and 30 Hz image history. Archived replays support the implementation changes below; **native 20 Hz readiness and the new two-hour run are still pending in this evidence snapshot**. The compact, credential-free measurements are in [pipeline-repair-20261122.json](evidence/pipeline-repair-20261122.json). Historical artifacts and checkpoints remain unchanged.

The pre-repair 10 Hz visual-v2 window (runs 017–019) completed 41 updates and 15,539 collected training transitions. Its mean last accepted distance was 279.7 m, best 513 m, and last 10 mean 202.8 m. These are descriptive measurements of evolving policies, not evaluation of one fixed policy or evidence that shaping caused an improvement. All 35 true-terminal rows lacked a trusted final distance; the 513 m best ended at the 60-second cap. At least 1,084 failed partial steps were excluded, with one additional failed partial whose exact count was not retained.

## What changed and what remains unresolved

| Area | Implemented repair | Evidence and remaining limit |
|---|---|---|
| Perception work | Exact packed-row connected components, cached glyph/state work and fewer full-image copies; expensive HUD building outside the publication lock with a generation check before publication. | 1,410 archived frames preserve every state, distance, confidence and detail; 2,820 HUD comparisons preserve arrays. Twelve ownership checks cover contiguous, strided and Pillow inputs. Archived equivalence does not establish live scheduling reliability. |
| Frame transport | Decode directly to owned RGB storage, notify consumers on shared-frame publication, and record decode/publication/consumer timing. | 208 pixel comparisons over 26 real frames and 8 orientations agree. A host 60 Hz replay delivers 240/240 publications without sequence gaps. This is not native device cadence. |
| Cleanup and clock boundaries | A surviving worker is reported as unconfirmed cleanup rather than closed. Drift telemetry allows a successful gameplay truncation and stream renewal before the existing clock guard when a transport factory is available. | The original 2 ms clock mapping guard is unchanged. A shutdown-survivor probe correctly reports incomplete close and confirms close only after actual exit. Sudden clock corrections and scheduling stalls may still abort collection. |
| Reward measurements | Separate sustained-full-top-up confirmation, explicit detector evidence, independent replay of every stall charge and fuel confirmation, and reset-distance provenance. | Exactly 78 additional retained-measurement candidates are recovered. Only one small pickup has independently inspected world-object evidence; population precision/recall is unknown. |
| Failure and checkpoint accounting | Every escaping collection failure records exact completed validated rows, phase and halt status. Durable checkpoint identity/counters are separate from the current learner. | Six isolated failure-boundary probes retain counts 0/1/1/1/2/2 with no optimizer step; a checkpoint-write probe distinguishes current 165 from durable 164. Historical missing counts cannot be recovered. |
| Learning diagnostics | Report optimizer exposures, unique row coverage, completed epochs and rejected minibatches. Measure final whole-batch sampled-action approximate KL and clip fraction while stopped. | Historical GAE means reproduce over 107 updates/40,327 rows within 6 e-8. Full historical image batches/intermediate optimizer states were not retained, so exact historical full-batch KL and optimizer replay remain unavailable. |

The prior run 019 failure was continuous incoming frames with no eligible outcome younger than 20 ms before the 200 ms action lease deadline. It lacked the stage timestamps needed to identify the producer/host cause. These measured reductions and new stage telemetry address avoidable work and diagnosis; they do not prove that a particular stage caused that failure. Run 017's observed host clock correction and run 018's modal/achievement recognition failure are distinct failures. The existing recognition repair and all freshness/history/lease safeguards remain in force.

## Archived performance

Values below are paired host measurements on retained real images, in milliseconds. Perception uses 26 representative frames with 100 samples per version per frame. Independent percentile rows must not be added into an end-to-end latency claim.

| Stage | Before p50 / p95 | After p50 / p95 |
|---|---:|---:|
| Race recognition |1.242 /3.848|0.810 /1.500|
| HUD/history preparation |1.979 /2.958|1.516 /2.217|
| Combined perception |3.638 /6.207|2.470 /3.560|
| RGB decode |2.081 /3.268|0.913 /1.301|
| Host publication-start to consumer completion |1.787 /2.761|0.316 /0.427|

Policy 165 inference on one retained actual observation took median 2.69–2.73 ms with 4 CPU threads. The measured 1/2/4-thread outputs were bitwise identical;4 threads were retained. This benchmark omits live emulator contention and is not a control-loop guarantee. Native admission must still verify selected-frame ages, input/ACK intervals, source cadence, leases, resets, terminals, stopped controls and worker cleanup. Game-effective input latency is not measured by a host ACK.

## Pickup and progress evidence

Numeric rewards remain +0.1 per measured metre, -5 per verified terminal, +1 per confirmed fuel pickup and -.05/sec only after 3 continuous seconds at absolute image-body angle≥80° with exactly unchanged trusted distance, capped at 2 per episode. No angle-to-zero, landing or balance reward was added.

The existing≥.25 sustained-rise path remains. The additional path needs at least 8/136 gauge rise above the highest stable pre-rise baseline, a gauge at least 134/136 full, at least 3 confirmation samples **and≥.15 seconds** of persistence. The baseline itself has≥3 continuous samples spanning≥.1 seconds and spread≤2/136. Missing fuel, timestamp/sequence/context breaks or leaving gameplay cancel unconfirmed evidence; depletion hysteresis prevents repeated payment. At 20 Hz,3 samples alone are insufficient. The 8-column margin exceeds the largest retained non-full upward jitter (approximately half a column) by over 16 times; this is a resolution margin, not calibrated statistical confidence.

| Retained run | Original confirmed / paid | Revised replay confirmed / paid | Added candidates |
|---|---:|---:|---:|
|017|14|64|50|
|018|9|31|22|
|019|0|6|6|

All 23 original confirmations remain, and every one of 15,539 stall charges is unchanged. The 78 added events are sustained-rise candidates in retained measurements; they are not 78 independently labelled true pickups. A visually inspected archived sequence at 179 m shows the world can being collected while the gauge rises from roughly.8 to full. The revised detector confirms that example on 10 Hz and 20 Hz selection schedules; legacy misses it. Actual selected rates are 9.998/19.502 Hz because video frames have source gaps. Three negative video intervals containing 2,103 real frames emit zero events; missing-sample, duplicate-time and episode-boundary mutations prevent confirmation. This retrospective archive shares earlier development lineage and is not a held-out accuracy study.

The verifier reconstructs fuel evidence and every stall cost, including expected zeros. It rejects an invented constant-fuel event, omitted stall costs and fabricated terminal progress. Future first-row progress uses the actual reset baseline. The 41 legacy rollouts lack that evidence and therefore have `fully_verified=false` even when their checked arithmetic passes; no zero reset value is invented. Missing terminal distance is separately reported. Existing terminal OCR already attempts the calibrated travelled HUD: all 323 archived terminal frames lack an accepted reading. Results-summary, best/course values and obscured digit fragments are not substituted. A confirmed pickup still waits for trusted gameplay distance; the unobserved pending-pickup-at-terminal edge remains unchanged.

## Learning interpretation and resume settings

Runs 017–019 submitted 15,539 rows, of which 13,056 entered at least one optimizer minibatch (84.0%), producing 31,196 sample exposures. The 2,483 rows without direct minibatch inclusion still affected whole-rollout GAE/normalization; they are different from discarded failed partial rollouts. Thirty of 41 updates hit the KL stop. New reporting makes those distinctions visible while preserving the existing KL safeguard. The final whole-batch diagnostic is a sampled-action approximation, not exact categorical KL or a driving-quality score.

The 20 Hz configuration is [hcr-live-20hz-visual-v3.json](../configs/hcr-live-20hz-visual-v3.json). Resume retains policy 165, model/optimizer state and reward magnitudes. Per-decision `gamma=.99` and `gae_lambda=.95` preserve physical-time discounting: `.99²=.9801` and `.95²=.9025`, the former 10 Hz values. Per-second gamma remains approximately .817907 and combined gamma/lambda decay approximately .293208. Increasing action opportunities changes the experiment; the next sequential training window cannot by itself isolate the cause of any performance change.

## Reproduction and evidence scope

The detailed local reports live under `artifacts/pipeline-repair-20261122/{perception,transport,rewards,learning}`. They preserve source/archive hashes and before snapshots. The tracked JSON includes only compact selected measurements and safe relative report paths. Replays require the original local artifacts; raw screenshots, device credentials and operational state are not embedded in the tracked summary. A hash-identical completed policy165 checkpoint is separately retained under models/ for reproducibility.

From the repository root, the following offline scripts regenerate the principal evidence without using `tests/`:

```sh
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python artifacts/pipeline-repair-20261122/perception/verify_perception.py
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python artifacts/pipeline-repair-20261122/transport/verify_transport.py
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python artifacts/pipeline-repair-20261122/rewards/replay_rewards.py
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python artifacts/pipeline-repair-20261122/learning/audit_retained_learning.py
```

`scripts/native_pipeline_probe.py` is a separate bounded no-learning native validation entry point. Its results and any eventual two-hour launch evidence must be added after they exist; archived replays, injected boundary probes and admission checks are not substitutes for native readiness or a cleanup certificate.


## Native setup and short control canary

The fresh hardware-rendered emulator publishes native landscape RGB (`rotation=1`), unlike the old snapshot's portrait stream. The 20 Hz profile therefore uses explicit native landscape capture with no pixel rotation, still at exactly 1200×540 with the unchanged calibration SHA. Native touch coordinates remain in the device's natural portrait space and retain the independently calibrated one-quarter-turn input mapping. Stream orientation and touch orientation are separate contracts.

The first no-learning attempt failed the geometry guard before any action. A second run demonstrated why rate checks alone are insufficient: the unrotated touch mapping acknowledged20Hz commands while the vehicle coasted to26m without effective acceleration. That probe was stopped for correction, with zero optimizer updates and confirmed cleanup. Restoring the calibrated touch transform produced43m in6seconds over120valid decisions:19.992Hz actions,60.001Hz source,18.771ms source-age-at-ACK p95 and11.870ms publication-age p95. This is a short control check, not the longer native admission or evidence of policy improvement.

The new experiment uses a small training canary before its longer continuation. Both phases retain one fixed two-hour cutoff and resume only completed checkpoints; completed canary continuation does not create another window. Failed partial collections remain excluded. Only demonstrated mechanical faults justify interruption or recovery.


## Scheduling diagnosis from the canaries

Native004 reached274m/571valid decisions before a short cross-stage latency burst. Source receipt age rose to26.23ms and31.89ms; a following frame arrived12.10ms old but downstream work added9.67ms. All histories remained genuine/continuous; clock drift was below.3ms, and cleanup succeeded. This was not a source-clock rejection or a normal terminal. Those partial rows were never trained.

Native005 added per-stage thread CPU evidence. During its burst, history work took7.85ms wall but2.85ms threadCPU; another recognition stage took7.94ms wall but2.74ms threadCPU. The capture worker actually requested macOS DEFAULT QoS(decimal21), below the actor's USER_INTERACTIVE(decimal33). Native006 consequently validates an explicit thread-local interactive scheduling request in capture, bridge receiver/command and independent release guardian, with numeric before/after readback. The operating system still controls actual scheduling; this is not a real-time guarantee or proof of every historical burst's cause.

A separate120-inference20Hz replay compared default OpenMP waiting against PASSIVE/KMP_BLOCKTIME0. Outputs were bitwise identical; processCPU decreased from.7633s to.7062s over approximately6s. CPU outside inference was only2.44/3.47ms, which does not support persistent idle spinning as the historical cause. Passive waiting is recorded explicitly in new run readiness; a single ordered replay cannot establish a tail-latency guarantee.

## Pose hot path

Batched wheel searches, cached grids and fewer allocations preserve all 1,414 complete retained-frame outputs and component coordinates exactly. Accepted pose p50/p95/p99 changed from 2.987/3.632/4.130 ms to 1.969/2.443/2.739 ms. The four native failure frames save 0.968–1.095 ms median paired time. These are offline results; native admission is still required, and scheduling outliers remain. No thresholds, angle rules or reward values changed.

## Native007 result

The optimized pose canary completed one394-transition terminal episode at19.999909Hz, with p95inference3.483ms. Independent audit found154measured metres, +15.4progress−5terminal+1full-top-up=11.4return, and zero history/epoch/lease violations. The second episode failed after142validated partial rows when every candidate before the next control deadline exceeded the unchanged20ms selection age. Those partial rows were not trained. The final rejected frame age was21.856ms; recognition and image preparation remained serial. All workers exited and controls halted. No optimizer updates occurred; native admission remains pending. Closing only this thread preview did not stop the separate encoder, so no preview-isolation conclusion is supported.

## Bounded concurrent preparation and latest native limits

Recognition and image preparation now overlap using one dedicated worker with at most one outstanding owned-frame job. The capture thread still owns chronological history commits and validates recognition/generation before publication. Across 1,412 retained frames and both history builders, all 2,824 pixel and metadata comparisons agree. Both workers closed successfully. Paired 65/67 m images improved from 2.118/2.142 ms median serial processing to 1.500/1.487 ms concurrent processing. No freshness, state, history or lease guard changed.

Native008 completed one 372-row, 157 m episode, then discarded 172 partial rows after a 57.142 ms inference missed its 50 ms action slot. Calling-thread CPU was 6.602 ms; the remaining wall time does not identify whether Torch workers, synchronization or host scheduling caused the delay. Native009 changed only Torch intra-operation threads from four to one, with otherwise identical source/configuration. It completed one 364-row episode but then discarded 73 partial rows. Several consecutive frames exceeded the 20 ms selection limit; the first eligible frame arrived about 12 ms before the next action deadline, and visual measurement plus 8.890 ms inference exceeded that deadline. Single-thread execution did not establish admission. Both attempts halted and closed cleanly, and neither performed an optimizer update.

The explicit two-hour restart request remains unconsumed. Native failures are mechanical timing failures, and are not evidence of policy regression or permission to loosen guards. Full-window learning and quality comparisons are unavailable until native admission succeeds.

The final source-only diagnostic used the paused emulator for 20.0006 seconds: 1,199 frames, zero gaps/overwrites, receipt age p95 9.420 ms and maximum 18.778 ms, with no Torch or perception loaded. Its source-only cleanliness does not explain or clear the gameplay/combined-load failures. Both release acknowledgements and worker shutdown succeeded.

Monitoring verification also handles historical guardian records without an expected command by reporting no verified match, rather than crashing or matching empty strings. Future recovery admission requires identities for every source module and all four compatibility entry points.

## Explicit two-hour run and startup recovery

The user subsequently instructed proceeding with the current pipeline, deferring enhancements and monitoring/repairing mechanical faults. Window `20261122T054242979817Z` runs from2026-11-22T05:42:42.979817UTC to07:42:42.979817UTC. Original multi-episode canary failures remain recorded as failures.

Run020 startup stopped with zero validated partial rows and zero optimizer updates after its first visual measurement took71.326ms. Exact-frame fresh-process profiling reproduced a5.559ms lazy NumPy masked-array import in the pose percentile path. Default estimator construction now preloads that dependency before native transport creation; first profiled measurement fell8.399→2.473ms, with allfive fuel, pose, reward and provenance outputs exactly preserved except timing. This explains a specific cold cost, not the entire71ms delay or historical loaded-host stalls.

Startup-failure recovery now binds the unchanged original completed checkpoint to the failed startup error/readiness/configuration and original learner status, with zero invented updates. It forbids a new window and requires normal diagnosed-repair/source evidence. Monitoring reports unavailable training audits during startup and shares the launcher manifest lock. Run021 resumed165 within the original cutoff and passed256native startup decisions:20.003937Hz actions,59.999758Hz source,12.213ms publication-agep95. Training collection then began; this is an interim launch result, not a completed two-hour experiment.

## Retire stopped transports before maintenance

Run 021 completed two PPO updates and 1,543 trained transitions, preserving policy 167. Its next reset discovered a publisher `shared_frame_lock_timeout`. The last terminal publication preceded a generation-2 garbage collection by 0.111 ms; that collection lasted 91.904 ms against the unchanged 50 ms shared-frame lock timeout. Capture was still active during GC and PPO because stream retirement ran after GC and required a clock warning. The completed stream had no such warning.

This establishes an unsafe lifecycle exposure: the capture reader can copy NumPy pixels while holding the shared-frame lock, then need Python execution to release it while GC pauses that execution. The trace did not instrument the exact lock owner, so it does not prove which copy held the lock. Original failure and cleanup records remain unchanged; a separate release/stopped-frame verification established cleanup before recovery.

The collector now captures completed epoch metrics once, retires the cleanly halted factory-backed stream, and only then runs explicit GC, constructs the batch and enters PPO. Retirement retains the existing release acknowledgement, fresh stopped-state, capture join and transport diagnostics checks. Reset creates and verifies a new stream afterward. A retirement failure prevents the batch from reaching PPO; failed collections defer explicit GC until cleanup. The caller's GC setting is restored on every path. Model, rewards, PPO, 20 Hz control and all timing/history/clock/lease guards remain unchanged.

An isolated ordering check using a retained actual observation verified `halt → metrics → retire → GC`. Injected retirement failure stopped before GC, returned no batch and retained the exact two-row discard and phase. No optimizer update occurred. The subsequent native probe completed two 120-decision collections across separate stream epochs, with action rates 20.00988 and 19.99183 Hz and source rates 60.00307 and 60.00054 Hz. Retirement took 175.22 and 175.90 ms while stopped. All 240 progress deltas and reward components passed the independent recorded-evidence audit, with zero history, freshness, epoch or lease audit errors. Both workers exited, controls were released, and policy/optimizer/transition counters stayed 167/5,922/63,486.

Those native boundaries were rollout limits, not true terminal episodes. They validate the repaired maintenance/reset path without establishing long-run reliability or policy improvement. Run 022 subsequently passed its 256-decision startup validation, then its first training rollout stopped with a separate `frame_stream_timeout`: 1,130 partial transitions were discarded, no PPO update occurred, halt was confirmed and the environment closed. Policy 167 remained durable. That timeout was under diagnosis at this evidence snapshot and must not be represented as a successful training result or automatically attributed to the earlier lock fault.

Compact measurements and exact local evidence/source hashes are retained in [stopped-transport-retirement-20261122.json](evidence/stopped-transport-retirement-20261122.json). The original window cutoff remains 2026-11-22T07:42:42.979817UTC; neither recovery grants another two hours.

Run 022's diagnosis subsequently established a control-slot outcome-selection timeout. The final two frames were 28.213 and 45.242 ms old at publication; the latter was already 35.092 ms old at receipt, before perception. The 20 ms selection guard correctly rejected them. The final inference took 3.827 ms, no GC overlapped, and 87.321 ms remained on the held-action lease. State recognition, four-frame histories and clock drift remained valid. The trace does not establish the underlying producer, transport or host scheduling cause, so no unchanged relaunch is admitted. Fresh independent cleanup confirmed three release acknowledgements and 30 paused frames after the workers exited.

The interim window totals are two completed updates, 1,543 rows submitted to completed learning batches, and 1,392 distinct rows actually optimized over 2,272 sample exposures. KL early stopping left 151 submitted rows unoptimized. The completed episodes measured 348 and 297 metres; the discarded 452-metre partial is excluded. Measured progress reward is +64.5, separate from terminal −10, fuel +6 and stall −0.1274813. These two episodes do not establish policy improvement. At that interim snapshot, minute monitoring and the original cutoff remained active. Compact interim accounting is in [20hz-window-interim-20261122.json](evidence/20hz-window-interim-20261122.json).

## Final disposition: stopped at the user’s request

The fixed window expired at 2026-11-22T07:42:42.979817+00:00 (13:12:42 IST). The user subsequently instructed stopping the run. The trainer, deadline guardian and keep-awake processes were already absent; no signal was needed. The known monitor schedule was disabled through the scheduling API, with no next run. The manifest is parked and forbids recovery or relaunch without a new explicit instruction.

Policy 167 and the original failure and cleanup evidence remain preserved. The independent deadline guardian report is missing, so its final deadline check is not verified. Retained cleanup evidence records successful release acknowledgements and worker exit; checking its integrity is not a fresh device observation. Final descriptive results and limitations are in [20hz-window-final-20261122.md](20hz-window-final-20261122.md).
