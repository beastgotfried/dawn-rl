# Upgraded car and 517 m reward review

The upgrade allows a 538 m passage but does not establish a reliable hill fix. The earlier-pitch warning candidate failed a required local-recovery control and is not admitted to production.

## Measured distance

Terminal episodes only; clock/time truncations are excluded. Maximum trusted HUD metres per terminal episode are used because terminal overlays can hide the final HUD.

| Cohort | Terminals | Mean | Median | Best | ≥517 m | ≥520 m | ≥530 m |
|---|---:|---:|---:|---:|---:|---:|---:|
| Before upgrade, run 026 | 11 | 388.91 | 361.0 | 518 | 2 | 0 | 0 |
| After upgrade, run 027 | 20 | 260.85 | 167.5 | 538 | 3 | 1 | 1 |

All four Hill Climber categories are level 5, previously level 1; 216,000 earned coins were spent. These are changing-policy training cohorts; vehicle effect, continued learning and sampled actions are confounded. The post-upgrade first/second 10 means are 239.8/281.9 m and medians 163/186.5 m. This local increase does not establish sustained or causal improvement.

## Fixed warning hypothesis and replay

Latest accepted absolute pitch ≥45°, two consecutive outward rates ≥120°/s, and a 100 ms projection using the smaller of those two rates reaching 75°. Existing evidence continuity, missing/deferred abstention, 45° wrapped-step and 360°/s ambiguity limits are retained. This is onset screening only: candidate costs and returns were not computed or applied.

The screen includes 30404 checkpointed rows from 77 completed updates across 023/025/026/027, with 70 terminal episodes and 7 truncations. Run 024 has no completed update. All four original component audits fully verify; 15 synthetic contract controls pass. Failed partial collections are excluded.

| Diagnostic case | Hypothetical first warning | Existing first cost | What follows |
|---|---|---|---|
| Pre-upgrade 517 m failure, behavior policy 222 | +57.71° | +116.45°, 0.384 s later | Continues outward past 90° |
| Upgraded 518 m failure, behavior policy 228 | −98.06° | −108.55°, 0.100 s later | Already past 90° and already confirmed by current detector |
| Upgraded 538 m local crossing, behavior policy 234 | +61.71° at 517 m | No cost in 480–530 m | Peaks at73.42°, returns to32.98° in 0.417 s, later passes 530 m |
| Upgraded 435 m early recovery, behavior policy 231 | +81.16° at 9 m | +90.87°, 0.200 s later | Recovers below 45° within 1.184 s and continues |

Nine post-upgrade terminal episodes crossing the 120–180 m corridor have zero hypothetical warnings in that corridor. The original 537 m crossing also has zero warnings in 480–530 m. Those useful negatives do not cancel the failed 538 m recovery control. A warning is not proof that a crash is inevitable, and no candidate cost was evaluated; this failure blocks admission rather than proving every possible bounded shaping variant harmful.

## Disposition

Warning also triggers during the only post-upgrade 538 m passage at 517 m; car recovers below 45 degrees in 0.417 s without reaching 90 degrees in the following contiguous evidence. The upgraded 518 m nose-down warning starts only at 98 degrees after the existing detector already confirms risk.

Keep the production reward unchanged. Body angle and its linear projection omit the terrain, contact and recovery context needed to tell a useful pitch excursion from a toppling trajectory. Validate those measurements on saved real frames before another reward design; retain the cost/cap and evidence guards. Do not infer accelerator causality, lack of torque or airborne state from scalar logs.

The fixed window is closed at 12:58:05 UTC (18:28:05 IST), policy 244 remains preserved, and the monitoring schedule is disabled. This review performs no native admission or launch. The preview stream remains under the user's control.
