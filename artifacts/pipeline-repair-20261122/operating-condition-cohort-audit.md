# Post-run reward and operating-condition review

The vehicle upgrade has been tested, but it has not reliably solved the 517 m bottleneck. All four Hill Climber categories were raised from 1 to 5 using 216,000 earned coins. Run 027 completed 21 durable updates, 20 terminal episodes and one deadline truncation. Its best was 538 m, but its terminal mean/median were 260.85 m / 167.5 m, below the immediate pre-upgrade reference 388.91 m / 361 m. Changing policies and vehicle dynamics prevent a causal upgrade claim. The later ten upgraded terminals gained 42.1 m mean and 23.5 m median over the earlier ten; that is descriptive improvement, not a reliable hill fix.

The current reward arithmetic passed independent replay. The old 517 m case had 11.2 s of no progress before overturning, but upgraded policy 228 reached 518 m already at −120.5°. A generic stagnation penalty does not directly address that preceding rotation. The existing near-vertical stall grace is already 3 s; unavailable evidence correctly breaks it.

## Candidate disposition

The fixed offline hypothesis was accepted absolute tilt ≥45°, outward rate ≥120°/s over two consecutive source-time intervals, and 100 ms projection ≥75°. It retained proposed existing 0.25/s cost and shared 0.5 incident / 1.0 episode caps; no candidate cost was implemented.

**Do not admit this candidate.** It warns on the old 517 m failure at 57.71°, about 384 ms before existing first charge, but also warns on policy 234’s successful 517 m recovery at 61.71°. That trajectory peaks at 73.42°, recovers below 45°, continues to 538 m, and has no existing confirmation or topple charge in the 480–530 m region. At the upgraded 518 m failure, warning begins only at −98.06°, when the current detector is already confirmed. The required successful-trajectory negative control therefore fails. This does not prove that every small charge harms learning; it means the current hypothesis lacks the separation required for deployment. Do not tune thresholds against that same success and call the result independently validated.

A later candidate needs matched real-frame/action evidence for failed and recovered rotations. Ground contact, terrain-relative posture and airborne state are not measured by the existing body-angle estimate. Preserve the successful 538 m and 435 m trajectories as negative controls, all continuity/missing-evidence guards, and measured metres separate from shaped returns.

## Monitoring repair

`learning_watch.py` previously grouped solely by configuration, and `reward_loop.py` reused that key for review cadence. The 41 same-v5 terminal episodes span different vehicle conditions. The latest final 20 happen to be all 027, preserving that comparison, but earlier online cohorts and rolling medians could mix pre/post-upgrade physics.

The monitor now groups by configuration **and** explicit operating-condition identity, bound to evidence hashes in `operating-conditions.json`. It uses that key for cohorts, rolling statistics, diagnostics, review IDs and cadence. Runs lacking bound condition evidence are isolated individually; missing or changed evidence rejects pooling. Historical review snapshots and pending review work remain intact. No historical failure, reward or admission result is rewritten.

Twenty-eight focused offline checks pass. All 77 checkpointed updates remain visible, the 41 same-configuration terminals remain reported separately, and the active upgraded cohort correctly contains 20 terminals. Its disjoint comparisons contain only run 027, and its rolling median starts after ten post-upgrade terminals. The checks also cover unknown-condition isolation, evidence tampering, legitimate bound continuation, historical pending-review preservation, immutable historical inputs, and rejection of reward candidates bound to a different operating condition.

This work changed monitoring analysis only. It did not change production rewards or training configuration, launch a trial, operate the device, close the preview, or extend the expired window. The JSON companion binds exact source, run, screen and check hashes.
