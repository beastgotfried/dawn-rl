# Run029 disjoint21 early trajectory review

**Decision: no new reward revision is ready for live admission.** The five selected early failures are real terminal episodes, all directly included in PPO. Existing reward arithmetic matches its configured rules. Four failures reproduce the already known signed-angle wrap weakness; the fifth does not. The frozen wrap candidate remains suitable for separate validation with recovery controls, not an automatic live change. The current healthy run, preview, source, configuration, manifest and loop state were not changed.

Frozen review: `c5ecf189fda5384666368820`. Only the first **28,940,000 bytes** of run029 events were read, SHA-256 `54b02cc08c419a7d20ac3dee20372f82924f0857df6c12540f474f18f7d509d7`. This snapshot contains 21 completed terminal collections and 21 updates. The operating condition is `unverified-run:artifacts/hcr-10hz-029`; it is not pooled with run028. All source and artifact hashes are in `evidence.json`.

The comparison is rollouts1–10 against11–20, excluding rollout0. Mean accepted maximum distance fell **359.2→302.2 m**, median **364→197 m**, while the rate past410 m rose **2/10→3/10** and past500 m **1/10→2/10**. This is a mixed descriptive signal from changing policies, not proof of overall improvement or a causal stagnation diagnosis. Later direct optimizer coverage fell100%→88.48%, but that loss is in other episodes; each of the five early failures reviewed here had100% direct coverage.

| Rollout | Maximum accepted m | Behavior→completed policy | First confirmation (m / signed angle) | First charge (m / signed angle) | Total topple / stall reward | Last readable fuel |
|---|---:|---|---|---|---|---:|
| 11 | 155 | 275→276 | 140 / -107.43° | 141 / -128.21° | -0.124837 / 0.000000 | 78.7% |
| 13 | 767 | 277→278 | none in120–180 m | none in120–180 m | -0.049995 / 0.000000 | 0.0% |
| 14 | 162 | 278→279 | 142 / -88.79° | 143 / -98.00° | -0.249991 / 0.000000 | 77.9% |
| 16 | 151 | 280→281 | 127 / +88.56° | 128 / +91.60° | -0.500000 / 0.000000 | 79.0% |
| 17 | 165 | 281→282 | 126 / +89.42° | 127 / +95.99° | -0.529184 / -0.459164 | 47.1% |
| 20 | 169 | 284→285 | 142 / -97.09° | 144 / -104.61° | -0.124991 / 0.000000 | 78.3% |

For rollout13 the totals and last fuel cover the full767 m episode; its120–180 m passage has zero topple/stall cost. Its last fuel is0%, consistent with the separately reviewed final fuel exhaustion, without verification of the exact terminal heading. The other five terminal episodes retain47–79% fuel, so fuel depletion is not supported as their ending explanation.

**Two motions, not one throttle mistake.** Rollouts11/14/20 rotate nose-down near138–147 m. Their retained crops show a nose-down vehicle beyond vertical immediately above or visibly separated from terrain. Rollouts16/17 rotate nose-up near124–128 m; crops show near-vertical posture over the bridge, and later inverted roof/driver-side posture at the terrain. These images validate gross orientation, not contact forces, airborne flags, torque or causal action effects. The successful rollout13 early passage has54rows with pitch−50.60° to+35.40°, actions13coast/40accelerate/1brake. The different behavior policies, incoming speeds and trajectories prevent concluding that more throttle or less braking alone is the fix.

**The first-charge timing follows the explicit design.** Each selected failure requires three eligible observations, at least0.15 s above65°, and at least14° outward excursion. Confirmation happens0.183–0.200 s after the first65° observation. That row is evidence only: cost starts on the next interval because its previous observation must already have confirmed risk. First charge is therefore0.283–0.317 s after crossing65°. In fast nose-down rollout11, that means confirmation at−107.43° and first charge at−128.21°. This is a bounded detector response delay, not a calculation bug. Lowering its onset or charging unconfirmed intervals would need a new falsifiable hypothesis and successful-recovery controls; this review does not establish that change.

**The existing3 s stall rule is already active.** Rollout17 records12.183 s continuously near vertical at the same accepted distance and pays−0.459164 stall reward. The other selected early failures do not remain in the required contiguous same-distance near-vertical condition for3 s. Rollout16 reaches the existing0.5 topple incident cap despite having no signed-angle wrap. Increasing all costs or shortening all stall waits does not follow from these observations.

**The known signed-angle fold is reproducible.** Four selected failures cross±180° with valid small wrapped increments: r11−179.05→+171.34; r14−173.30→+171.46; r17+170.03→−175.91; r20−160.22→+178.11. The existing detector uses absolute tilt for peak drawdown. After crossing inversion, absolute tilt can fall while continuous rotation has not established recovery, eventually clearing the confirmed incident. Baseline replay exactly reproduces those resets. The already frozen candidate retains an already confirmed incident through a valid wrap, with unchanged motion gates/caps and clears on recovery or missing evidence. It does not create a new early-warning charge.

| Rollout | Original topple cost magnitude | Frozen candidate magnitude | Difference |
|---|---:|---:|---:|
| 11 | 0.124837 | 0.499854 | +0.375017 |
| 13 | 0.049995 | 0.049995 | +0.000000 |
| 14 | 0.249991 | 0.500000 | +0.250009 |
| 16 | 0.500000 | 0.500000 | +0.000000 |
| 17 | 0.529184 | 0.750034 | +0.220849 |
| 20 | 0.124991 | 0.225004 | +0.100013 |

This is scalar counterfactual accounting, not a trained-policy result. There are zero baseline mismatches in these six episodes. The entire767 m control and nonwrapping rollout16 are unchanged. Across the earlier broader frozen screen, incident-cap merging also made some episodes less penalized; those tradeoffs remain unresolved and must not be hidden by this favorable subset.

**Recovery harm remains a concrete limitation.** Rollout20 returns to visibly upright posture at169 m before its genuine terminal event. It gains18 m after the candidate clears on missing pose at151 m. The candidate would add0.100013 cost before that break. We cannot assign an exact death cause or prove that the later posture avoided an earlier injury; equally, it must not be treated as proof that all inverted motion is irrecoverable. The767 m control also recovers after a separate+108.30° excursion near448–449 m and−0.049995 existing topple cost. At520 m it succeeds after9.000 s without a new trusted maximum, briefly reaching+68.62° before righting itself. These are explicit negative controls against blanket earlier tilt or generic no-progress penalties. Its exact517 m passage remains unobserved because35distance readings between496 m and520 m were deferred; do not invent an exact517 m image/action.

**Verification and limits.** Independent `audit_rewards` replay of all8,709snapshot transitions passed with zero reward/component mismatches and complete available-baseline coverage. Progress, refuel, stall and topple were audited separately; shaped return is not metres. Across the six selected archives,366retained crops matched their source transition timestamp, sequence, stream epoch, observation generation, history invalidation, index, action, accepted distance and signed pitch; all366PNG hashes matched. Twelve named scene crops were visually inspected, with per-image observations in the evidence file. Crop coverage is bounded and distance-filtered, not complete; exact terminal headings are not verified. Full PNG hash verification is separate from validating OCR ground truth or contact inference.

Continue collecting the frozen run and review the next disjoint cohort. Preserve the frozen inversion-wrap hypothesis for a separate stopped-boundary validation, requiring the767 m recovery controls, rollout20salvage sequence, nonwrapping failures and cap-merging regressions. No automatic reward boundary, cost scaling, model/PPO change, tests, native/device operation or live-source edit was performed.
