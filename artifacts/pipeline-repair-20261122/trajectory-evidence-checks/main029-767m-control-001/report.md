# Run029: measured767m success control

**The completed episode has internally consistent accepted measurements up to767m and provides a useful successful hill-recovery control. It does not establish a full-run learning trend.** Rollout13 used behavior policy277, collected1,226rows and completed policy278. Every row received direct optimizer inclusion; the update made50optimizer steps with1,578row exposures. The outcome is a genuine terminal, not a clock/time truncation, and halt was confirmed.

## Distance and terminal verification

All1,226 recorded progress terms match the accepted distance sequence from its explicit0m reset baseline. There are1,190trusted distance samples, no backward trusted steps, and every trusted value matches the recorded raw reading. Minimum accepted confidence is0.9233. Source timestamps/sequences increase strictly, nonterminal context remains epoch14/generation124/invalidations103, and every nonterminal outcome retains four valid history frames. The independent reward replay passes with full recorded coverage and zero mismatches.

The one distance jump larger than2m is **496→520m**, explained by **35 deferred observations** at rows492–526. No distance was available there, and every reward component remained zero. At row527, the newly trusted520m reading correctly contributes+2.4progress reward across a3.616755s endpoint gap. The terminal adds one more unavailable-distance observation, making36missing distance samples overall.

**The exact517m passage is not observed in this successful episode.** It lies between those trusted496m/520m endpoints. There is no defensible exact517m action, timestamp or retained PNG assignment. The first retained regional image is at520m; the review compares its observed recovery with the failed519m episode rather than inventing missing evidence.

The first767m reading is row993 with47.79%fuel. No new trusted distance appears for another **23.216645s** before terminal. Fuel first reads zero at row1181 and stays zero for44readable observations, with terminal4.416783s later. Last measured pitch is **+19.128°**. Fuel exhaustion is consistent with these records; the exact terminal heading is not available, and no767mHUD/terminal PNG falls inside the configured scene-crop regions. This is an accepted measurement-consistency audit, not an independent pixel-level verification of the767digit reading.

Reward components remain separate: **progress+76.7, refuel+6, terminal−5, stall0, topple−0.049995**. Those shaped rewards are not substituted for metres.

## The hill recovery that must be protected

The car holds the same trusted520m reading for **9.000010s**, while real retained images show changing terrain-relative positions down and up the trough. It then reaches521m,530m,550m and ultimately767m. Constant HUD distance is not proof of physical immobility.

Within the observed520–550m section, pitch ranges from−36.73° to+68.62°. The car reaches **+68.617° at row607**, coasts at608, receives brake/reverse at609 and falls below45° at610, **0.300079s after the peak**. The source-aligned action sequence is descriptive; it does not prove which action caused the recovery. The existing stall and topple components correctly remain zero throughout this observed successful section.

| Success row | Trusted distance | Outcome pitch | Executed action |
|---:|---:|---:|---|
| 604 | 520m | -4.795° | accelerate |
| 605 | 520m | +12.318° | accelerate |
| 606 | 520m | +45.192° | accelerate |
| 607 | 520m | +68.617° | accelerate |
| 608 | 520m | +66.548° | coast |
| 609 | 520m | +54.684° | brake/reverse |
| 610 | 520m | +41.905° | accelerate |
| 611 | 520m | +34.965° | brake/reverse |
| 612 | 520m | +27.338° | coast |
| 613 | 520m | +18.143° | brake/reverse |
| 614 | 520m | +11.985° | brake/reverse |

For comparison, failed rollout0 used behavior policy264. Its first517m reading already had−65.943°pitch. It continued nose-down through−89.238° at519m and finished inverted at approximately−144.53°, with66.18%fuel remaining. Its actual retained images show the inverted ending. The successful and failed episodes are different stochastic policies/trajectories; this is not a controlled experiment showing that a particular pedal choice, reward or upgrade caused the difference.

| Failure row | Trusted distance | Outcome pitch | Executed action |
|---:|---:|---:|---|
| 537 | 513m | -42.117° | brake/reverse |
| 539 | 515m | -50.545° | brake/reverse |
| 541 | 517m | -65.943° | coast |
| 545 | 518m | -76.097° | accelerate |
| 547 | 519m | -89.238° | accelerate |
| 549 | 519m | -102.778° | brake/reverse |
| 552 | 519m | -128.232° | brake/reverse |

This successful control argues against admitting a blanket three-second no-new-distance cost or a lower absolute-angle penalty. Either could penalize the prolonged but successful520m recovery. Keep the prior wrap-only hypothesis separate: neither this local68.6°excursion nor the failed519m nose-down excursion proves a reward change is ready. Retain both as required future replay controls.

## Actual scene crops

| Image | Row / trusted distance / pitch | Observed geometry |
|---|---|---|
| [frame-000042.png](../../../hcr-10hz-029/trajectory-evidence/collection-0014/frame-000042.png) | 527 / 520m / +21.67° | Car is approximately aligned nose-up with the rising slope, wheels below body, at retained520m. |
| [frame-000058.png](../../../hcr-10hz-029/trajectory-evidence/collection-0014/frame-000058.png) | 569 / 520m / +47.63° | Car is moderately nose-up from the trough; position differs from the earlier520m frame despite unchanged HUD distance. |
| [frame-000073.png](../../../hcr-10hz-029/trajectory-evidence/collection-0014/frame-000073.png) | 608 / 520m / +66.55° | Car is steeply nose-up near the rising slope at+66.55deg; body not inverted. Gray particles are visible, without causal attribution. |
| [frame-000077.png](../../../hcr-10hz-029/trajectory-evidence/collection-0014/frame-000077.png) | 619 / 521m / +8.90° | Car has returned to a shallow+8.90degbody angle near the slope at521m. |
| [frame-000095.png](../../../hcr-10hz-029/trajectory-evidence/collection-0014/frame-000095.png) | 666 / 536m / +61.06° | Another nose-up climbing excursion at536m; fuel pickup is visible ahead but contact/collection is not inferred from this crop alone. |
| [frame-000107.png](../../../hcr-10hz-029/trajectory-evidence/collection-0014/frame-000107.png) | 698 / 549m / -4.95° | Car is nearly level over the crest at549m, visibly beyond the prior hill section. |

All six inspected PNG hashes match the archive. The archive is joined by exact source timestamp, sequence, epoch, generation and invalidations; every retained metadata row matches transition index/action/distance/pitch. Its500–550m region retains66frames, including17pinned and49tail frames, with no regional evictions. The pin finishes its requested window. Coverage is still distance-filtered and sampled, excludes the earlier missing-distance stretch, and omits terminal767m imagery. Wheel contact, traction, torque and action causality remain unmeasured.

**Disposition:** preserve this as a successful hill-passage/recovery control, continue the frozen healthy run, and wait for complete disjoint cohorts before a learning-trend claim. No tests, device actions, source/configuration/manifest/loop edits or training interruption occurred.
