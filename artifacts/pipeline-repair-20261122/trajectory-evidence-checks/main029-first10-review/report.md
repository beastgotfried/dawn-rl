# Run029: first ten terminal episodes

**Recommendation: keep the healthy run unchanged and collect the next ten terminal episodes. No reward revision is admission-ready.** This is the first isolated run029baseline, with ten completed checkpointed terminal episodes and no censored episodes in the selected prefix. Its exact source snapshot matches pending learning-watch review0645ae71c3e8bd21b5406713. The review/loop state was not changed.

Measured distances in order are **519,472,347,390,392,226,260,341,381 and508m**. Mean is **383.6m**, median **385.5m**; **3/10passed410m** and **2/10passed500m**. Policies264–273generated these trajectories, resulting in completed policy274. There is no second disjoint cohort yet, so this is not evidence of a trend or a causal benefit from the mechanical repair.

All **4529 submitted rows** received direct optimizer inclusion; there were **386 optimizer steps** and **11918 row exposures**. Reward totals are separately recorded: progress+383.6, terminal−50, refuel+37, stall−0.700039 and topple−8.983500. Reward units are not metres.

## Terminal precursors and coverage

| Rollout / behavior policy | Max distance | Last readable fuel | Last measured pitch | Pose gaps, excluding terminal | End-image coverage |
|---|---:|---:|---:|---:|---|
| 0 / 264 | 519m | 66.18% | -144.53° | 29 | Retained and visually inspected |
| 1 / 265 | 472m | 76.84% | -154.85° | 34 | Ending outside crop regions; scalar only |
| 2 / 266 | 347m | 56.99% | -153.37° | 16 | Ending outside crop regions; scalar only |
| 3 / 267 | 390m | 75.37% | -175.65° | 33 | Ending outside crop regions; scalar only |
| 4 / 268 | 392m | 73.16% | -170.65° | 26 | Ending outside crop regions; scalar only |
| 5 / 269 | 226m | 80.88% | -175.93° | 10 | Ending outside crop regions; scalar only |
| 6 / 270 | 260m | 62.87% | -162.98° | 22 | Ending outside crop regions; scalar only |
| 7 / 271 | 341m | 70.96% | -163.73° | 24 | Ending outside crop regions; scalar only |
| 8 / 272 | 381m | 67.65% | -171.13° | 22 | Ending outside crop regions; scalar only |
| 9 / 273 | 508m | 75.37% | +109.25° | 38 | Retained and visually inspected |

Across4519nonterminal rows, **254pose measurements are missing (5.62%)**,4distance measurements are missing and68fuel measurements are missing. Gaps remain unknown; they are not filled or treated as continuous posture evidence. All last fuel readings remain57–81%, so these endings differ from the earlier519m fuel-exhaustion example. The specific terminal heading/contact cause is not established by these values.

The519m ending is a real observed topple: at517m the car is nose-down on the rising slope, then passes vertical and ends inverted at519m with66%fuel remaining. It has **no eligible inversion wrap** under the frozen candidate, so that candidate would not alter this failure. It does not establish an engine-power ceiling; wheel contact, torque and causal action effects remain unmeasured.

The508m ending does cross inversion, then remains near vertical. A missing pose clears the hypothetical latch, and the existing episode topple cap is already reached; the full-episode candidate cost is unchanged.

## Exact frozen wrap-candidate screen

The previously frozen scalar hypothesis was replayed only on the retained completed rows. It was not implemented, fitted or admitted. Baseline v2 tracker replay has **zero mismatches**. Nine eligible wrap incidents recur; six episodes have changed timing/cost. Total cost changes from **8.983500to8.241804**, a **net reduction of0.741697**, because preserving one incident can prevent the old code from restarting its cap.

| Rollout | Original topple cost | Counterfactual cost | Net extra cost |
|---|---:|---:|---:|
| 0 | 0.745788 | 0.745788 | +0.000000 |
| 1 | 1.000000 | 0.870771 | -0.129229 |
| 2 | 0.858334 | 0.858334 | +0.000000 |
| 3 | 1.000000 | 1.000000 | +0.000000 |
| 4 | 1.000000 | 0.866669 | -0.133331 |
| 5 | 0.500000 | 0.500000 | +0.000000 |
| 6 | 0.925191 | 0.650175 | -0.275015 |
| 7 | 1.000000 | 0.750066 | -0.249934 |
| 8 | 0.954187 | 1.000000 | +0.045813 |
| 9 | 1.000000 | 1.000000 | +0.000000 |

This reinforces the coordinate-representation concern, but it is not a simple missing-penalty fix. It changes incident accounting and can reduce punishment on failures. Existing evidence supports isolated implementation/validation later; it does not show improved learned distance, a safe false-positive rate, or a reason to interrupt this healthy baseline. The local recovery controls and harm risks from the earlier frozen screen remain relevant.

## Actual retained images

| Rollout | Image | Row / distance / pitch | Observation |
|---|---|---|---|
| 0 | [collection-0001/frame-000047.png](../../../hcr-10hz-029/trajectory-evidence/collection-0001/frame-000047.png) | 542 / 517m / -59.57° | At517m the car is markedly nose-down relative to the rising grass slope; wheel/body geometry is visible but force/contact is unmeasured. |
| 0 | [collection-0001/frame-000050.png](../../../hcr-10hz-029/trajectory-evidence/collection-0001/frame-000050.png) | 549 / 519m / -102.78° | At519m the car is beyond nose-down vertical over the rising slope. |
| 0 | [collection-0001/frame-000065.png](../../../hcr-10hz-029/trajectory-evidence/collection-0001/frame-000065.png) | 589 / 519m / -144.55° | At519m the car is inverted, wheels above its body and roof/driver visually adjacent to the hill surface. This does not measure contact forces. |
| 9 | [collection-0010/frame-000043.png](../../../hcr-10hz-029/trajectory-evidence/collection-0010/frame-000043.png) | 542 / 501m / -172.15° | At501m the car is upside down above the descending hill contour. |
| 9 | [collection-0010/frame-000044.png](../../../hcr-10hz-029/trajectory-evidence/collection-0010/frame-000044.png) | 545 / 502m / +131.92° | At502m the car has continued through inversion toward a steep nose-up orientation. |
| 9 | [collection-0010/frame-000056.png](../../../hcr-10hz-029/trajectory-evidence/collection-0010/frame-000056.png) | 579 / 508m / +108.06° | At508m the car remains near vertical, nose up, over the grass contour immediately before the terminal outcome. |

All six PNG hashes match their manifests. Every included archive is joined through exact outcome timestamp, source sequence, epoch, generation and history invalidations, then index/action/pitch/distance are checked. Collection0000startup validation and later collections outside the completed prefix are excluded. Eight terminal endings fall outside the configured0–30m,120–180m and500–550m crops; their final posture/fuel interpretation is explicitly scalar-only. The519m first-tilt pin is interrupted by unconfident evidence, so it is not a complete visual sequence.

The fixed window/cutoff remains20261122T141249783082Z /16:12:49.783082UTC. No tests, device actions, source/config/manifest edits, training interruption or loop acknowledgement were performed. `evidence.json` contains source bindings and per-episode measurements; `wrap-counterfactual.json` retains exact row deltas.
