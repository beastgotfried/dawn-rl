# What to change next in HCR1 training

Research audit, 23 November 2026. Inspected source commit `88fb0be2aa33e8beb69f28fb980d748360da9385`, the admitted visual-v5-evidence configuration, and retained run records028/029. This is research and experimental design, not a new training admission. The closed window, checkpoint, rewards, runtime, and Device preview were not changed.

## Recommendation

**Do not replace PPO as the first intervention. Establish a measurable baseline, test multi-episode PPO batches and update size, then test temporal information. The strongest alternative algorithm for this particular setup is a discrete replay learner—DrQ-regularized DQN or QR-DQN. DreamerV3 is a credible later option, but a much larger experiment.**

The distinction matters: this pipeline has demonstrated limitations in its data collection, credit assignment, observations, and evaluation. Changing the optimizer family would not remove them. Conversely, one real-time actor supplies expensive data, so replay deserves a real comparison if a disciplined PPO baseline remains inefficient. Indefinite reward tweaking is not an adequate strategy either.

These priorities are engineering judgments supported by the evidence below. No paper establishes an HCR-specific score increase, and no proposed change has been validated here. Three independent research audits examined algorithms, observations/rewards, and evaluation. The web search service returned `404 Unknown gateway endpoint`; primary papers and official implementations were retrieved directly over HTTPS instead. This is a targeted literature review, not an exhaustive claim about the newest state of the art.

[Diagnostic chart](evidence/hcr-training-research-audit-20261123.html) · [Reproducible calculations and source identities](evidence/hcr-training-research-audit-20261123.json) · [Prior full pipeline red-team](hcr-learning-pipeline-redteam-20261122.md)

## What is actually limiting the current experiment

### 1. PPO is being updated from one episode at a time

The collector stops at the first terminal or truncation, then the outer loop immediately updates. Thus `rollout_steps=2048` is a cap, not a target batch size. Run029's median batch is 429 transitions, with a 171–1,226 range; advantages are normalized separately within each episode. This is valid PPO arithmetic, but a plausible source of noisy updates driven by one highly correlated trajectory. See [collector](../src/dawn_rl/live_training.py#L910), [update invocation](../src/dawn_rl/live_training.py#L1265), and [normalization](../src/dawn_rl/ppo.py#L270).

There is already a useful foundation: `RolloutBatch` explicitly supports multiple episodes from a single frozen policy, and GAE distinguishes true terminals from truncations. Therefore, accumulation across properly halted/reset episodes is a smaller change than replacing the learner. Never mix policy versions, propagate GAE across resets, or include failed partial collections. See [batch contract](../src/dawn_rl/ppo.py#L77) and [GAE masks](../src/dawn_rl/ppo.py#L140).

**First candidate:** collect roughly 2,048 accepted transitions across several episodes before an update, with an explicit memory/collection bound and unchanged behavior policy. Keep rewards and observations fixed for this comparison. Larger batches also produce fewer updates: the previous window's 25,750 submitted transitions would provide only about 12 full 2,048-row batches, plus a remainder. This is a tradeoff to measure, not a free improvement.

PPO's original design alternates policy sampling with multiple minibatch passes. Large controlled studies also show that implementation choices materially affect results; neither establishes an optimal HCR batch size. [PPO](https://arxiv.org/abs/1707.06347), [Implementation Matters](https://arxiv.org/abs/2005.12729), [What Matters in On-Policy RL?](https://arxiv.org/abs/2006.05990).

### 2. Update size and KL variability deserve a controlled audit

PPO genuinely ran: run029 performed 1,251 optimizer steps and 38,420 row exposures. However, 36/43 updates hit the KL stop, and 8 stopped before completing one pass. Consequently 1,320/18,044 submitted rows—7.3%—received no direct optimizer update. The skipped rows can still affect normalization and earlier GAE targets, so they are not wholly without influence.

The stop checks 32-row minibatches. It stops both actor and critic optimization. The later `final_full_batch_approx_kl` averages a sampled-action estimator across all stored actions; it is **not exact categorical-distribution KL**. See [PPO update](../src/dawn_rl/ppo.py#L284) and [final diagnostic](../src/dawn_rl/ppo.py#L335).

**Candidate:** on a newly retained exact pre-update checkpoint and corresponding complete observation batch, compare learning rates such as 2.5e-4 and 1.25e-4 while preserving the 0.03 KL stop. Test minibatch size separately. Retain the old three-action logits to calculate exact categorical KL, direct row coverage, actor/critic losses, and action changes. A larger minibatch or lower step size is not automatically better; larger total batches can still travel farther from the old policy. Never force coverage by removing the KL safeguard.

The existing logs and 5Hz diagnostic crops do not contain the full policy observations needed for that replay. A new bounded recorder is a prerequisite, not an analysis that can already be performed on all historical rows.

### 3. The actor sees only about 100 ms of history

The actor receives four 160×72 RGB scene frames plus current fuel/RPM image crops. The four frames span about 100 ms, approximately one 10 Hz action interval. Its visual/HUD features feed a nonrecurrent network; there is no explicit prior action, angular velocity, speed or contact input. Pose estimates used by the reward are not actor inputs. See [observation timestamps](../src/dawn_rl/hud_observations.py#L230) and [network](../src/dawn_rl/hud_policy.py#L68).

This is a confirmed information constraint, not proof the representation is inadequate. The completed histories were fresh and correctly ordered. It is nevertheless plausible that similar images during a climb, backward slide, airborne rotation or recovery require different controls.

**Candidate:** preserve the valid four-frame branch and separately test a small recurrent state with previous acknowledged action and elapsed time. Alternatively, test a confidence-masked scalar branch containing sine/cosine of image angle, wrapped angular velocity and trusted displacement/time. These are different experiments. Unknown values need validity masks; image angle is not terrain-relative tilt, and wheel contact is not currently measured. Do not stretch the existing four-frame freshness/history contract to pretend it supplies longer memory.

Recurrent PPO needs sequence-aware training, appropriate initial/burn-in hidden states, and explicit episode/context resets. Inference must still meet the real native timing budget. Research supports memory for partial observability, but does not promise that recurrence helps every visually observed game. [Deep Recurrent Q-Learning](https://arxiv.org/abs/1507.06527).

### 4. Credit timing and reward evidence have specific weaknesses

At 10 Hz, gamma=.9801 gives a discounted-reward half-life of 3.448 s. Gamma×lambda=.88454025 gives a **direct GAE trace** half-life of 0.565 s. A TD residual 35 steps later receives a direct coefficient 0.01365; the reward discount itself after 10 s is 0.134. These are exponential weights, not hard planning horizons: a good critic can propagate longer-term value. The current settings preserved the earlier physical-time horizons; preservation does not establish that those horizons suit this task. [Current configuration](../configs/hcr-live-10hz-visual-v5-evidence.json), [GAE paper](https://arxiv.org/abs/1506.02438).

In the 767 m trajectory, 35 missing distance readings delayed 24 m of measured progress by 3.616755 s. The later reading assigns +2.4 reward to a BRAKE_REVERSE row after a preceding mixture of 23 accelerate, 7 coast and 5 brake actions. This does not establish causal credit for any of those actions. It establishes delayed evidence at a rare successful passage. Diagnose the OCR gap first; never fabricate intermediate metres. Then test lambda and gamma separately: lambda changes bias/variance, whereas gamma also changes the optimized objective.

There is another narrow candidate: 95 deferred rows include 86 accepted poses, 43 at high absolute tilt, yet current distance gating makes every reward component zero. Missing distance also resets the topple incident. Independent pose eligibility might preserve valid posture feedback during OCR dropout, but it changes reward semantics. It needs failure **and successful-recovery** controls, unchanged caps, and its own confidence/continuity gates. Missing distance must never count as evidence of a stall. [Reward gate](../src/dawn_rl/visual_reward.py#L351), [topple eligibility](../src/dawn_rl/visual_reward.py#L390).

**Do not simply increase penalties.** Aggregate progress reward 1485.1 is much larger than the 22.51 topple cost; this does not prove local shaping is harmless, but it does not show global penalty dominance either. Earlier candidate penalties harmed successful recoveries. The stall grace is already 3 s.

The reward objective also differs from final travelled distance. With gamma<1, discounted signed progress rewards earlier movement as well as eventual distance. A fuel bonus of 1 has the same numerical reward as 10 measured progress metres, and a terminal penalty of 5 as 50; these are reward-unit comparisons, not extra measured metres. Any additional potential-based shaping must preserve an explicitly defined base task reward and handle boundaries correctly. Replacing the whole task with an arbitrary angle bonus—or blindly replacing progress by gamma×next_distance−distance—has no policy-invariance guarantee. [Ng, Harada and Russell](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf).

### 5. We have not measured which checkpoint is better

Run029's four disjoint ten-terminal means are 383.6, 312.8, 324.7 and 322.3 m. The last three episodes do not form another trend batch. Its 767 m record was collected by behavior policy 277; that intermediate checkpoint was not retained. The last completed episode was collected by 306, before the update to 307. Neither the lucky record nor the final checkpoint number selects a better policy.

There is no matched frozen-policy evaluation showing 307 beats 264. Training traces change policy every episode and cannot supply that comparison. Ten episodes is a minimum review block here, **not a statistical guarantee**; many episodes from one trained checkpoint still do not measure variability across independently trained agents. [Prior audit](hcr-learning-pipeline-redteam-20261122.md), [Statistical Precipice](https://arxiv.org/abs/2108.13264).

## Would another algorithm be better?

| Option | Why it fits this task | Main cost or limitation | Priority |
|---|---|---|---|
| Multi-episode PPO with audited update size | Directly tests observed batching and exposure mechanisms; existing single-policy batch schema supports it | On-policy data reuse remains limited; fewer updates per fixed data budget | First controlled baseline |
| Recurrent PPO | Integrates information beyond 100 ms while retaining PPO | Correct sequence/hidden-state handling and native latency need validation | Separate memory experiment |
| DrQ-regularized discrete DQN; QR-DQN as another candidate | Three discrete actions and expensive real-time interaction suit replay; older valid transitions can be reused | Needs complete observations, Q/target networks, exploration, replay-ratio and reward-version policies | Main alternative algorithm |
| R2D2-style recurrent replay | Combines memory with replay | Burn-in, stale hidden states, sequence sampling and off-policy learning add complexity | After memory and replay are justified |
| DreamerV3 | Learns a recurrent world model, then improves a policy with imagined latent trajectories | Much larger model/compute/integration change; bad observations/rewards also contaminate imagined learning | Longer-term research branch |
| EfficientZero V2 | Strong primary evidence for low-data discrete and continuous control | Model learning and search add deployment/latency obligations; no HCR timing benchmark exists | Consider only after compute and runtime feasibility |

**The best challenger is discrete replay, not a blind continuous-SAC substitution.** DrQ is visual regularization rather than a standalone action-learning algorithm. Its paper includes DrQ+EfficientDQN on Atari100k, using Double-Q, multistep targets and a dueling critic. That is relevant evidence for this direction. Its prominent released SAC/DeepMind-Control code is not a drop-in three-action HCR agent. Small scene shifts must be consistent across temporal frames; flips or aggressive crops could invalidate action/terrain/HUD semantics. [DrQ paper](https://arxiv.org/abs/2004.13649), [author implementation](https://github.com/denisyarats/drq).

QR-DQN learns a distribution of action returns, and Rainbow combines several complementary DQN extensions. Both have primary Atari evidence; their benchmark results do not determine HCR sample requirements. Start with one controlled replay baseline rather than bundle every Rainbow component. Recurrent replay adds further state-management obligations, illustrated by DeepMind's R2D2 implementation. [QR-DQN](https://arxiv.org/abs/1710.10044), [Rainbow](https://arxiv.org/abs/1710.02298), [official R2D2 implementation](https://github.com/google-deepmind/acme/tree/master/acme/agents/jax/r2d2).

DreamerV3 is a serious candidate, with broad results across 150+ tasks and a 2025 Nature publication. Imagined rollouts can improve sample reuse, but are predictions, not newly observed gameplay. The author implementation uses JAX and defaults to GPU while supporting CPU; hardware suitability and actual inference/training contention must be measured rather than assumed. EfficientZero V2 reports strong limited-data results across discrete/continuous and pixel/state benchmarks, but brings search and world-model machinery. Neither paper promises success in this particular two-hour emulator budget. [DreamerV3](https://www.nature.com/articles/s41586-025-08744-2), [author implementation](https://github.com/danijar/dreamerv3), [EfficientZero V2](https://arxiv.org/abs/2403.00564).

Phasic Policy Gradient is another conditional option if shared actor/critic interference is demonstrated: it separates policy/value phases and increases value-data reuse. The current in-sample critic diagnostics do not establish that cause. Decision Transformer also requires a suitable trajectory dataset; a return-conditioned transformer cannot reconstruct missing successful control data from diagnostic crops. Neither is the immediate recommendation. [PPG](https://arxiv.org/abs/2009.04416), [Decision Transformer](https://arxiv.org/abs/2106.01345).

## The data and compute budget changes the choice

At 10 decisions/s, two hours contain at most 72,000 decisions before any reset, validation, optimizer or downtime costs. The closed window submitted 25,750 valid rows and directly optimized 23,641; 648 failed partial rows were excluded. This is 35.8% of the theoretical continuous-action ceiling, **not a measurement assigning the remaining 64.2% to one cause**. Known run wall time was 59 m 21 s; gaps, startup, diagnosis and the stopped tail also occupied the window. Source screenshots at 60 Hz do not constitute 60 new RL decisions/s. Atari frame/interaction counts must not be casually equated with HCR decisions.

The existing uint8 observation occupies 152,064 bytes. A 2,048-row batch is 297 MiB before cloning, tensors and gradients; `RolloutBatch` ownership and update validation make additional copies. A naive 100k-observation replay is 15.2 GB before next-observation duplication or metadata. Frame deduplication, bounded storage and explicit memory profiling are prerequisites for large batches/replay. Increasing batch size to 16k or adding a huge replay buffer is not a safe default.

Replay must retain actual policy inputs, actions, measured rewards, terminal/truncation flags and source/config/vehicle provenance. The bounded 5 Hz scene crops are neither complete observations nor a reusable RL dataset. Do not import failed partials. Partition incompatible operating/reward cohorts; changing rewards needs complete sufficient evidence to recompute labels or a fresh buffer, not silent mixing.

A practical data intervention may beat an algorithm rewrite: record representative successful human/controller demonstrations at the same observation/action interface, then test supervised initialization plus RL. Include varied approaches and recoveries, not a single 767 m episode. Plain behavior cloning suffers from distribution shift; corrective examples from learner-visited states can help. DQfD is a primary discrete-replay example, not a guarantee that a handful of demos solves HCR. [DQfD](https://arxiv.org/abs/1704.03732), [DAgger](https://arxiv.org/abs/1011.0686).

## Proposed experiment sequence

1. **Before new native learning:** first obtain newly authorized native diagnostic evidence for the unresolved source gap. Instrumentation alone is not a repair; recovery admission requires a concrete supported mitigation/repair, exact source/config evidence, and bounded native validation under the applicable authorization, with the preview open and existing guards. The 76.952 ms screenshot-source gap is established; the producer cause remains unresolved. No learning algorithm repairs that contract. The protocol does not guarantee fixed 60 Hz screenshot delivery. Keep reliability metrics separate from gameplay quality. [Source-contract audit](source-contract-and-next-diagnostic-20261122.md).
2. **Create the decision baseline:** retain immutable complete checkpoints, evaluation RNG/mode, verified course/vehicle/settings, and bounded complete policy batches at stopped boundaries. Evaluate 264 versus 307 without learning. Predeclare trusted maximum distance per uncensored terminal episode, crossings of 410/500/520/550 m, censoring, mechanical-failure rate and wall time. Report terminal-screen distance only when independently measurable; the frozen final analysis contains no measured terminal-screen distances. Randomize/alternate balanced policy blocks; use identical seeds/reset state only where that is actually controllable. Current collector actions are stochastic; deterministic evaluation needs an explicit separate path. Report deterministic and stochastic modes separately.
3. **Screen PPO changes:** compare single-episode versus approximately 2,048-row multi-episode collection at equal valid training decisions and matching initialization. Audit update size on exact batches; lower learning rate separately, then minibatch size if warranted. A small factorial design is preferable to silently combining these changes if budget allows. Keep KL safeguards and record sampled and exact categorical diagnostics distinctly.
4. **Test information and reward hypotheses independently:** one memory/state candidate; one OCR/pose-eligibility candidate; gamma/lambda changes only after the preceding diagnostics justify them. Preserve old cohorts. Require archived successful-recovery controls before admitting new penalties.
5. **Run one algorithm comparison:** the best supported PPO baseline versus a discrete replay candidate, with complete observations, matched valid-data budgets, separately reported compute/wall cost, and equal evaluation effort. Initialization must be fair: a new Q head does not inherit PPO's optimizer/value semantics. Label warm starts and actor pretraining explicitly.
6. **Promote on evaluation evidence:** use independently collected frozen-policy episodes and uncertainty intervals. An initial 20–30 terminal episodes per policy is a screening proposal, not enough to guarantee a conclusion. At run029's mean 41.96 s active episode length, 20 episodes for each of two policies already consume about 28 min of active gameplay before resets; at the 180 s cap they could consume 120 min. Evaluation must have its own fixed budget. If intervals remain wide, call the result inconclusive. Multiple independent training runs are needed before claiming algorithm superiority; do not treat thousands of correlated rows as independent trials.

For one course, report episode-level distributions and threshold-rate intervals; the cross-task aggregate estimators in `rliable` are not a substitute for this design. Keep censored clock/time truncations out of trusted-distance averages for uncensored terminal episodes, but report every attempt and mechanical failure so exclusion cannot make an unreliable agent look better. Predeclare a practically meaningful distance gain and acceptable availability before testing; never choose the threshold after seeing a lucky record.

## Decision

The current evidence warrants **a better controlled learning pipeline before a new algorithm label**. The narrowest meaningful first change is multi-episode PPO with exact update evidence and frozen-policy evaluation. Memory and OCR/reward eligibility are plausible next causes to test. If interaction efficiency remains limiting, discrete replay is the strongest justified challenger; DreamerV3 is a separate, larger research investment.

No score uplift is promised. This audit admits no new training window, reward revision, algorithm, or relaxed safeguard.
