# HCR1 pipeline red-team: stagnant driving performance

The retained experiment does **not demonstrate sustained improvement**. There were real PPO updates, but the full sequence shows a decline, a plateau and a late rebound. Earlier emphasis on the final two ten-episode groups overstated the evidence for overall progress. No single implementation defect has been established as the cause.

This audit uses completed run029 data, the exact admitted source, and checkpoint metadata. It performs no model inference, optimizer execution, native validation, device operation or training restart. The fixed window remains expired; the preview is untouched. All recommendations below are unadmitted candidates, not validated fixes.

[Full-sequence graph](evidence/learning-stagnation-review-20261122.html) · [Recomputed episode evidence](evidence/learning-stagnation-review-20261122.json) · [Critic-return replay](evidence/learning-stagnation-critic-replay-20261122.json)

## What the distance chart establishes

Run029 has 43 completed terminal episodes. Sequential, nonoverlapping ten-episode blocks have mean distances **383.6, 312.8, 324.7 and 322.3 m**; their medians are **385.5, 239.5, 330.5 and 257.5 m**. The remaining three distances are 382, 517 and 518 m, insufficient for another ten-terminal batch.

First ten versus final ten mean distance is 383.6 → 409.6 m, a 26 m / 6.8% descriptive increase. The final ten have no passage beyond 520 m. Across all 43 episodes, only ten pass 500 m, three pass 520 m and two pass 550 m. The 767 m record is episode 14 and was not repeated late. A rebound is observed; durable learning and reliable hill passage are unproven.

The attached comparison chart's green series combines run028's 20 collections and run029's 43. Its trailing mean crosses the run boundary and includes run028's censored 226 m clock-renewal truncation. The blue historical series uses different policies, rewards, vehicle history and training age. Those are descriptive displays, not matched evaluations. The new graph isolates run029 terminals and retains the entire sequence.

## Finding 1: one episode is treated as the optimization batch

The configured 2,048 rollout steps are a **maximum**, not an accumulation target. Collection ends at a terminal in [live_training.py](../src/dawn_rl/live_training.py#L910), then the run loop immediately calls the optimizer at line1265. Actual run029 batches have median429, mean419.6, minimum171 and maximum1,226 rows.

[ppo.py](../src/dawn_rl/ppo.py#L272) normalizes advantages separately within each such episode. Consequently, every optimizer update is driven by one highly correlated trajectory, and the normalization does not preserve between-episode advantage offsets/scales. This is not a mathematical sign bug: 629 negative raw advantages becoming positive after centering is expected. It is a concrete design mechanism for high-variance learning that should be evaluated against multi-episode, frozen-policy batches.

Candidate validation: collect several complete episodes under one unchanged policy before an update, concatenate with correct terminal/truncation masks, then normalize across the batch. Preserve source/lease/state safeguards and exclude failed partials. This needs explicit implementation and admission; it is not active now.

## Finding 2: PPO frequently stops before using available data

There were 1,251 optimizer steps, 38,420 row exposures and 16,724 directly optimized unique rows from 18,044 submitted rows. Thus the optimizer is connected and running. However, 36/43 updates hit the 32-row minibatch KL stop, and eight stop before a complete first pass. Those eight leave 1,320 rows without direct optimizer inclusion.

The 555 m episode provides a concrete example: 256/673 rows were directly used, or 38.04%. Its stopping minibatch KL was 0.08745, while the final full-batch diagnostic was 0.02489. Four updates finished with full-batch KL above0.03, maximum0.03617. The implementation enforces a sampled minibatch decision at [ppo.py:301](../src/dawn_rl/ppo.py#L301), not a hard full-batch bound; the full-batch statistic is calculated afterward.

This is evidence for auditing update size and minibatch variability, not removing the KL stop. The exact earlier exposure audit did not find broad selective exclusion of topple rows. Skipped direct rows can also influence earlier GAE targets. Start with a conservative step-size experiment on an identical recorded batch/checkpoint, retaining the KL threshold, and compare terrain-conditioned inclusion and full-batch action-distribution change.

## Finding 3: distance OCR dropout also disables posture feedback

[visual_reward.py:351](../src/dawn_rl/visual_reward.py#L351) requires trusted distance; line390 includes that requirement in topple eligibility. Ineligibility resets the incident. This implements the zero-on-deferred-progress contract, but couples distance and pose evidence.

Run029 has 95 deferred rows in22 bouts across14 episodes. Of these, **86 retain accepted pose estimates and43 have absolute tilt at least65°**, yet every reward component is zero. In zero-based rollout26 at389 m, row392 has a confirmed173.23° excursion; rows393–406 retain14 high-tilt poses during distance dropout but lose the risk streak and charge nothing. OCR resumes at−161.04° on row407 as a new, unconfirmed excursion.

This is an observed feedback blind interval, not aggregate reward corruption or proof of the plateau's sole cause. A narrow candidate would evaluate separate component eligibility: distance remains unknown while independently valid pose can be considered under its own confidence, continuity, state and cap checks. Such a change alters reward semantics and requires successful-recovery controls before admission.

## Finding 4: the rare successful hill passage gets delayed credit

In the 767 m episode, distance reads496 m at row491, is deferred for35 transitions, then reads520 m at row527, 3.616755 seconds later. The accumulated +2.4 progress reward is assigned to the later BRAKE_REVERSE transition. The deferred interval contained23 ACCELERATE, seven COAST and five BRAKE_REVERSE actions.

This does not establish which action caused the passage or that braking was wrong. It establishes delayed measurement attribution at a particularly valuable successful trajectory. Under the correct implemented GAE recurrence, the isolated reward contribution at the first deferred row is multiplied by `(.9801 × .9025)^35 = .0136495`: approximately0.03276 before normalization, versus2.4 at the measurement-recovery row. Critic bootstrapping can propagate additional value; this is not a hard credit horizon.

Only3.0 of1,485.1 total progress-reward units occur on resumed-distance rows; the successful passage accounts for2.4 of that3.0. Thus the problem is localized. Diagnose the measurement dropout and its value/advantage timing before changing discount factors. Do not invent intermediate distance readings or blindly redistribute reward to assumed causal actions.

## Finding 5: observation and value information at the hill are limited

Checkpoint metadata binds the actual HUD actor to four160×72 RGB scene frames, current fuel/RPM crops and a feedforward CNN/MLP. The nominal history spans100 ms, about one10 Hz action interval. There is no recurrence, preceding-action feature or explicit terrain-relative angle, angular velocity, contact or speed input. The actor can infer information from pixels, but must do so from this short, reduced history. Reward-estimator pose is not an actor input.

All18,044 completed rows have four genuine chronological frames. Decision-history span median is99.996 ms; head identity and ordering mismatches are zero. Input age at forward has maximum32.955 ms in completed rows. These facts argue against routine stale or shuffled inputs as the explanation for flat completed performance. They do not resolve the later76.952 ms failed source gap.

Only 748 rows, across ten episodes, have accepted outcome distance 500≤distance<550 m: 4.15% of the data. A separate scalar critic replay gives pooled explained variance 0.947 against bootstrapped lambda-return targets but 0.642 against realized discounted returns. Within those 748 hill rows, realized-return explained variance is −0.027, with mean prediction −2.875 versus realized return −0.880, in reward units. V belongs to the decision observation just before the selected outcome distance, so this is not an exact state-conditioned calibration.

Independent replay reproduced these numbers. They are a descriptive, in-sample warning from stochastic, changing-policy trajectories, **not** a controlled critic-accuracy test or proof that representation causes failure. Each value estimates an expectation, whereas each return is one stochastic outcome; the correlated rows come from only ten episodes. The hill statistic is sensitive to the rare successful trajectory: excluding the 767 m episode gives realized-return explained variance 0.317, and excluding it plus rollout41 gives 0.511. Those sensitivities do not replace the full result. High lambda-return explained variance alone is insufficient reassurance about longer-term prediction.

Candidate diagnosis: retain actual complete policy tensors at a stopped optimizer boundary, then compare successful and unsuccessful approaches using action, critic and advantage evidence. Existing5 Hz native scene crops are not the complete screen/fuel/RPM tensors and cannot be substituted for them. Longer temporal context or a vehicle/terrain branch should be separate experiments, not bundled with reward and optimizer changes.

## Finding 6: the pipeline has no demonstrated policy-selection success gate

The training loop saves an initial checkpoint and atomically overwrites the latest checkpoint after each update. Run029 retains initial264 and final307; no intermediate277/278 checkpoint is present in the run directory. The 767 m trajectory was collected by behavior policy277, then produced policy278. A record trajectory is not proof either policy would repeat it. The final completed trajectory was collected by306, not307.

No matched, frozen-policy evaluation establishes that307 beats264. The review loop diagnoses trajectories but did not admit a reward revision in029. Calling that loop a successful self-improvement mechanism would go beyond the evidence.

For a future authorized experiment, use immutable periodic candidates and fixed-policy comparisons under verified identical vehicle/settings and evaluation mode. Report terminal distance distributions and rates beyond410/500/520/550 m, censored truncations and mechanical failures separately. Predeclare comparison batches and uncertainty treatment; do not promote a model on a lucky maximum or shaped return alone.

## Checks that passed and hypotheses rejected

- All18,001 adjacent completed-row pairs have matching next-value/current-value and outcome/next-decision source identities. All43 terminal bootstraps are zero. Pure-Python GAE reconstruction matches all43 logged raw-advantage means within1e-4.
- Source action/receipt matching, RGB order, one-time pixel normalization, HUD schema and source-history ordering are consistent. The optimizer restore path retains Adam state, learner counters and RNG; accidental optimizer reset is unsupported.
- Scalar reward accounting passes. This verifies recorded arithmetic, not reward informativeness or physical contact truth.
- Entropy did not collapse; first-to-final sampling entropy increased. Accelerate share decreased. Increasing blanket throttle preference is unsupported.
- The topple episode cap is exhausted in only five episodes, only one of which passes500 m. Broad penalty-cap exhaustion before the hill is unsupported.
- The signed-angle inversion-wrap weakness is real, but the existing candidate changes incident caps and can reduce penalties on failures. Earlier-angle and generic no-progress penalties also harm recorded recoveries. A successful520 m recovery takes nine seconds without a new HUD maximum.

## Repair order

1. Establish comparable frozen-policy evaluation and immutable checkpoint retention; record complete bounded policy batches and per-row optimizer inclusion at stopped boundaries.
2. Test multi-episode batches and a conservative update size as separate controlled changes, preserving the KL decision and all physical safeguards.
3. Validate independent pose/progress reward eligibility and investigate the successful passage's OCR gap with positive and negative recovery controls.
4. Test temporal/state representation only after the preceding measurements can distinguish improvement from noise. Change one mechanism at a time.

An unchanged two-hour run is not an adequate validation of these hypotheses. The current window is expired and remains stopped. This red-team audit does not authorize a new window or claim that latency, learning stability or hill control has been fixed.
