# Run029 final completed-learning review

**The last ten completed episodes show a better distance distribution than the first ten, but the run did not complete fault-free and the767 m record did not become repeatable.** Run029 stopped mechanically with43completed terminal episodes and43durable updates, policy264→307,18,044submitted transitions and16,724unique rows directly optimized. The failed collection after those updates contributed522discarded partial steps and no learning. This report summarizes completed run029 records; it is not a successful two-hour-window claim.

Accepted maximum HUD metres are the distance metric below. Terminal-state distance readings are unavailable; accepted maxima are not fabricated terminal measurements. Refuel, stall and topple rewards are separate components, and shaped return is never substituted for metres. All43episodeIDs, source hashes and exact raw event-group hashes are in `evidence.json`.

| Metric | First10: r0–9 | Previous10: r23–32 | Last10: r33–42 |
|---|---:|---:|---:|
| Mean maximum accepted distance | 383.6 m | 294.4 m | 409.6 m |
| Median maximum accepted distance | 385.5 m | 225.5 m | 488.0 m |
| Past410m | 3/10 | 3/10 | 6/10 |
| Past500m | 2/10 | 1/10 | 5/10 |
| Direct optimizer row coverage | 100.00% | 79.61% | 96.39% |
| Sampling entropy | 0.6462 nats | 0.7259 nats | 0.7565 nats |
| Near-vertical same-distance source-time fraction | 13.10% | 9.73% | 6.92% |
| Trusted-distance row fraction | 99.69% | 99.20% | 99.12% |

The first-versus-last comparison explicitly uses disjoint r0–9 andr33–42: median increases102.5 m, mean26.0 m, past410 rises3→6 andpast500 rises2→5. The latest disjoint comparison usesr23–32 versusr33–42: median225.5→488 m andmean294.4→409.6 m, with past500 rising1→5. Neither comparison overlaps its own earlier/later groups. The intervening episodes remain in the full43-episode accounting rather than being discarded.

These are descriptive training cohorts with changing policies and stochastic action sampling. There was no matched frozen-policy evaluation, randomized reward intervention or confidence claim. Earlier reviews recorded a decline and mixed signals before the later improvement. The evidence therefore supports better final-cohort consistency, not monotonically improving learning or proof that a reward change caused it.

Across all43terminal episodes, mean maximum distance is345.37 m, median347 m,15/43pass410 m and10/43pass500 m. The best accepted reading is767 m inr13, behavior policy277, completed policy278. The last ten have a maximum of520 m. Their chronological maxima are **469,260,507,520,152,255,516,382,517,518 m**. Five finish their accepted-distance record between507and520 m. The agent is reaching that hill more consistently, but repeatable passage beyond it is still unresolved.

The earlier767 m control establishes that this vehicle/pipeline can traverse beyond the hill in at least one observed episode; it does not establish a universal torque limit or a reliable learned strategy. Its exact517 m passage has no retained accepted reading because35distance observations between496and520 m were deferred. The recorded520 m recovery after nine seconds without a new maximum remains a negative control against indiscriminate plateau penalties.

| Reward component, cumulative | First10 | Previous10 | Last10 | All43 |
|---|---:|---:|---:|---:|
| Measured progress ×0.1 | 383.600000 | 294.400000 | 409.600000 | 1485.100000 |
| Terminal | -50.000000 | -50.000000 | -50.000000 | -215.000000 |
| Confirmed refuel | 37.000000 | 26.000000 | 39.000000 | 136.000000 |
| Near-vertical stall | -0.700039 | -0.049980 | -0.205850 | -1.480014 |
| Topple risk | -8.983500 | -3.470996 | -5.129015 | -22.512879 |

All43episodes contain some confirmed image-angle topple-risk evidence; that is not an assertion that all43ended because of toppling. The final-cohort stall cost is lower than the first cohort, while the proportion of time measured near vertical at unchanged distance declines13.10%→6.92%. The stall grace remains3seconds. Refuel and topple totals remain separately auditable and are not grounds to label higher shaped return as progress.

Optimizer coverage is also not constant: first10have4,529/4,529rows directly included, previous10have2,671/3,355(79.61%), andlast10have5,023/5,211(96.39%). The final improvement co-occurs with better direct inclusion than the immediately previous cohort, but full per-update row masks and a controlled comparison are unavailable for a causal attribution. These counts distinguish submitted rows, unique directly optimized rows and repeated optimizer exposures.

**Reward-loop disposition.** Four immutable run029reviews were acknowledged at10,21,32and42terminal episodes. All four dispositions were `no_change_after_diagnosis`; no reward revision was admitted in run029. The first established a baseline; the21episode review found a mean/median decline despite threshold gains; the32episode review remained mixed; the42episode review showed descriptive gains across mean, median and both distance thresholds. The final43episode analysis strengthens the last-cohort descriptive improvement without erasing the earlier decline. Source-bound paths, hashes, disposition reasons and acknowledgement times are retained in the evidence file.

The trajectory reviews found no reward-arithmetic mismatch. They did reproduce a narrow signed-angle wrap weakness, but its frozen candidate remained unadmitted because of incident-cap merging and recovery-harm controls. A767 m successful recovery and an early failed episode that visibly returned upright argue against blind earlier-angle or stronger stall penalties. The final-distance clustering justifies future focused517–520 m trajectory analysis, not an immediate numerical reward tweak.

**Run028 remains a separate cohort.** It has20completed updates/policies244→264 and7,706submitted transitions, but only19terminal episodes. Its final completedr19was a clock-renewal truncation at226 m, which is censored and not counted as a terminal failure. The separate19terminal summary is mean308.0 m, median257 m,6/19past410 and2/19past500, with a517 m record. There are not20terminal episodes for a disjoint10+10terminal comparison. Operating-condition evidence is unbound for both runs, so each has its own `unverified-run:`cohort; the shared configuration does not authorize pooling or a causal028→029learning claim. Run028also has126discarded partial steps excluded from learning.

**Exactness and scope.** Independent scalar reward replay passed all18,044run029transitions and all7,706run028transitions withzero mismatches and complete baseline coverage. Both durable checkpoint hashes matched the actual checkpoint files. Run029events:59,891,657bytes, SHA-256 `1560e60747ea7fbcb331537edc55779a963e01f195c857dc913f70d3d692c704`. Run028events:25,495,081bytes, SHA-256 `86fe0f0938cee18a4f0e04caa6ffacbc72d404032caafbff1b54cd2643a4bc15`. Both saved configurations have SHA-256 `be7a6b720984450235cc9ec48bc9ae83f53e34f23d89bea4982371b859fe532f`.

Every episode hash covers its exact raw transition lines and completion/update events, including original newline bytes. Partial discarded rows are not in those completed groups; their separate status counts are preserved explicitly. This scalar audit verifies retained measurement/reward consistency, not independent pixel-level OCR or physical contact ground truth. No live source/configuration, manifest, reward-loop state, device, training or recovery operation was changed.

Completed run029episode namespace: `artifacts/hcr-10hz-029:<rollout>`. The following table includes all43IDs through their rollout suffix; the JSON stores every fully qualified ID and its exact event-group SHA-256.

| Rollout | Behavior→completed policy | Accepted maximum m | Direct optimizer coverage |
|---:|---|---:|---:|
| 0 | 264→265 | 519 | 100.00% |
| 1 | 265→266 | 472 | 100.00% |
| 2 | 266→267 | 347 | 100.00% |
| 3 | 267→268 | 390 | 100.00% |
| 4 | 268→269 | 392 | 100.00% |
| 5 | 269→270 | 226 | 100.00% |
| 6 | 270→271 | 260 | 100.00% |
| 7 | 271→272 | 341 | 100.00% |
| 8 | 272→273 | 381 | 100.00% |
| 9 | 273→274 | 508 | 100.00% |
| 10 | 274→275 | 275 | 100.00% |
| 11 | 275→276 | 155 | 100.00% |
| 12 | 276→277 | 225 | 100.00% |
| 13 | 277→278 | 767 | 100.00% |
| 14 | 278→279 | 162 | 100.00% |
| 15 | 279→280 | 254 | 94.81% |
| 16 | 280→281 | 151 | 100.00% |
| 17 | 281→282 | 165 | 100.00% |
| 18 | 282→283 | 522 | 49.54% |
| 19 | 283→284 | 452 | 79.39% |
| 20 | 284→285 | 169 | 100.00% |
| 21 | 285→286 | 272 | 100.00% |
| 22 | 286→287 | 406 | 100.00% |
| 23 | 287→288 | 222 | 100.00% |
| 24 | 288→289 | 436 | 100.00% |
| 25 | 289→290 | 204 | 100.00% |
| 26 | 290→291 | 389 | 44.76% |
| 27 | 291→292 | 155 | 100.00% |
| 28 | 292→293 | 555 | 38.04% |
| 29 | 293→294 | 439 | 94.12% |
| 30 | 294→295 | 152 | 100.00% |
| 31 | 295→296 | 229 | 100.00% |
| 32 | 296→297 | 163 | 100.00% |
| 33 | 297→298 | 469 | 78.87% |
| 34 | 298→299 | 260 | 100.00% |
| 35 | 299→300 | 507 | 100.00% |
| 36 | 300→301 | 520 | 100.00% |
| 37 | 301→302 | 152 | 100.00% |
| 38 | 302→303 | 255 | 100.00% |
| 39 | 303→304 | 516 | 100.00% |
| 40 | 304→305 | 382 | 100.00% |
| 41 | 305→306 | 517 | 92.17% |
| 42 | 306→307 | 518 | 100.00% |
