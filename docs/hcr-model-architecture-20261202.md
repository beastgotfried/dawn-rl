**HCR1 model and system architecture — 2 December 2026**

The preserved model is a **1,626,356-parameter, HUD-aware convolutional actor–critic trained with PPO**. It turns a short history of game images, plus two current HUD image crops, into three possible driving actions and a value estimate. Its encoder follows the IMPALA-style residual CNN design; the training algorithm here is PPO, not distributed IMPALA.

Open the [interactive model and system node graph](evidence/hcr-model-architecture-20261202.html) to inspect the branches and parameter distribution. The [machine-readable checkpoint inventory](evidence/hcr-model-inventory-20261202.json) contains every tensor's name, shape, dtype, count, statistics and comparison with policy 264. This explanation combines that measured inventory with the checked-in [model](../src/dawn_rl/hud_policy.py), [base encoder](../src/dawn_rl/policy.py), [observation preparation](../src/dawn_rl/hud_observations.py) and [training code](../src/dawn_rl/live_training.py).

**Which model exists now**

The experiment is closed at the user's request; this inspection did not restart it. The inspected artifact is [checkpoint-preserved-policy-307.pt](../artifacts/hcr-10hz-029/checkpoint-preserved-policy-307.pt), from run `hcr-10hz-029`. Its SHA-256 is `333fd2aa6e8b1e25c36c3605f195edc35263d329a6568087f229008904b110d8`. The checkpoint records `hud_impala_actor_critic`, CPU as its source device, and these completed learner counters:

| Counter | At run 029 start, policy 264 | Preserved policy 307 | Added during run 029 |
|---|---:|---:|---:|
| Policy versions / completed PPO updates | 264 | 307 | 43 |
| Processed rollouts | 264 | 307 | 43 |
| Adam minibatch optimizer steps | 8,375 | 9,626 | 1,251 |
| Transitions submitted to completed PPO updates | 101,596 | 119,640 | 18,044 |

A PPO update may contain several minibatches and epochs, which is why 307 completed policy updates and 9,626 optimizer steps are different counters. These are accumulated counters in this checkpoint lineage; run 029 alone did not perform 307 updates. Submission is also distinct from optimization coverage: run 029 submitted 18,044 rows, while 16,724 rows were directly included in optimization at least once. The retained [training audit](hcr-training-research-audit-20261123.md) found no demonstrated sustained improvement in driving; numerical updates are not evidence of better driving.

The retained [run status](../artifacts/hcr-10hz-029/status.json) records a failed collection with **522 completed partial steps discarded without learning**, zero collection retries, and `environment_closed: true`. The [final cutoff report](../artifacts/hcr-10hz-029/cutoff-monitor-report.json) records the later window as expired, with no matching trainer remaining. Its reported failure was a 76.952 ms native source gap exceeding the 75 ms history guard; the upstream cause remained unresolved. The [checkpoint preservation record](../artifacts/hcr-10hz-029/preserved-checkpoint-307.json) explicitly excludes the failed partial. This document describes the saved model and retained shutdown evidence; it does not claim a new device or process observation on 2 December.

**What the network sees**

The captured game image is native landscape RGB at 1200×540. A batch dimension `B` means the number of observations processed together; one live decision normally has `B = 1`. Network shapes below use `[batch, channels, height, width]`.

| Branch | Input tensor | How it is constructed |
|---|---|---|
| Screen history | `[B, 12, 72, 160]` | Four whole-screen RGB frames, resized to 160×72 and stacked oldest to newest; 4 × 3 channels = 12 |
| Fuel | `[B, 3, 16, 96]` | The newest frame's native fuel crop, resized to 96×16 |
| RPM | `[B, 3, 48, 64]` | The newest frame's native RPM crop, resized to 64×48 |

The screen branch receives the **whole captured image**, including the HUD, downsampled by the observation builder. Bounded diagnostic scene crops are separate telemetry and are not this branch's input. The resize preserves aspect ratio, with letterboxing available; 1200×540 and 160×72 already have matching aspect ratios.

HUD crops are taken before screen downsampling. The fuel region is `(170, 6, 314, 39)`, a native 144×33 image. RPM is `(460, 400, 615, 538)`, a native 155×138 image. These two branches see pixels, not a decoded fuel percentage or numeric engine RPM. All image inputs arrive as unsigned 8-bit values and are divided by 255 inside the network.

The source target is 60 Hz and history target is 30 Hz. Four history slots target approximately 100, 66.7, 33.3 and 0 ms before the current head. Admission requires real source frames with valid timestamps and continuity; reset padding is not treated as valid four-frame history. This gives the feedforward network a short visual motion context, not persistent memory across a race. See [hud_observations.py](../src/dawn_rl/hud_observations.py).

**How the image branches become an action**

The scene encoder has three stages. Each stage applies a 3×3 convolution with padding 1, then 3×3 max pooling with stride 2 and padding 1, then two residual blocks. A residual block adds its input back to the output of two same-channel convolutions: `x + Conv(ReLU(Conv(ReLU(x))))`.

| Scene operation | Output per observation |
|---|---|
| Four-frame input | `12 × 72 × 160` |
| Stage 1: 12→16 channels, pooling, two residual blocks | `16 × 36 × 80` |
| Stage 2: 16→32 channels, pooling, two residual blocks | `32 × 18 × 40` |
| Stage 3: 32→32 channels, pooling, two residual blocks | `32 × 9 × 20` |
| Flatten | `5,760` values |
| Dense projection, then ReLU | `256` learned features |

Each HUD branch uses its own weights: a 3→8-channel 3×3 convolution with stride 2 and ReLU, then an 8→16-channel equivalent, adaptive average pooling to 2×4, flattening to 128 values, and a 128→32 dense projection with ReLU. Fuel's intermediate spatial shapes are 8×48 and 4×24; RPM's are 24×32 and 12×16. Both finish with 32 learned features.

The network concatenates the 256 scene features, 32 fuel features and 32 RPM features into a 320-element vector. A dense 320→128 layer with ReLU creates shared features for both output heads:

| Head | Transformation | Meaning |
|---|---|---|
| Actor | 128→3 logits | Unnormalized preferences for `coast`, `accelerate`, `brake_reverse`, in that order |
| Critic | 128→1 value | Estimated discounted future return under the learned policy, in reward units |

The categorical action distribution turns logits into probabilities. During live collection the action is sampled from that distribution. Explicit deterministic evaluation uses argmax; calling `model.eval()` alone does not make action selection deterministic. The critic value is neither metres nor a confidence score. Actor and critic share the feature extractor, so their training signals both affect the same earlier layers. See [hud_policy.py](../src/dawn_rl/hud_policy.py), [policy.py](../src/dawn_rl/policy.py) and [action definitions](../src/dawn_rl/hcr.py).

There is no recurrent hidden state, attention layer, transformer or world model in this architecture. The actor has no explicit previous-action input and no scalar angle, velocity, contact or OCR-distance input. Such information may be inferred from image patterns, but the parameter file alone does not establish that it has been learned.

**Where the parameters are**

The checkpoint contains 50 FP32 parameter tensors across 25 parameterized modules: 19 convolutions and six dense layers. Each module has a weight tensor and a bias tensor. The exact tensor count agrees with the independent architecture calculation: a convolution has `out_channels × in_channels × kernel_height × kernel_width` weights plus `out_channels` biases; a dense layer has `out_features × in_features` weights plus `out_features` biases.

| Learned block | Weights | Biases | Total parameters | Share of model |
|---|---:|---:|---:|---:|
| Scene stage 1 | 10,944 | 80 | 11,024 | 0.678% |
| Scene stage 2 | 41,472 | 160 | 41,632 | 2.560% |
| Scene stage 3 | 46,080 | 160 | 46,240 | 2.843% |
| Scene dense projection, 5,760→256 | 1,474,560 | 256 | 1,474,816 | 90.682% |
| Fuel encoder | 5,464 | 56 | 5,520 | 0.339% |
| RPM encoder | 5,464 | 56 | 5,520 | 0.339% |
| Shared fusion, 320→128 | 40,960 | 128 | 41,088 | 2.526% |
| Actor head, 128→3 | 384 | 3 | 387 | 0.0238% |
| Critic head, 128→1 | 128 | 1 | 129 | 0.0079% |
| **Total** | **1,625,456** | **900** | **1,626,356** | **100%** |

The scene projection accounts for about 90.7% of the parameters because every one of its 256 outputs connects to all 5,760 flattened scene values. The tiny actor head does not mean only 387 parameters influence driving: its inputs depend on the entire shared network. The distribution identifies where capacity lives; it does not by itself identify a learning defect or justify replacing that layer.

The raw model tensor payload is **6,505,424 bytes, approximately 6.20 MiB**. The preserved checkpoint file is 19,588,683 bytes, approximately 18.68 MiB, because it also stores Adam's two moment estimates, counters, configuration, RNG state and serialization metadata. Adam's moments are auxiliary training state, not extra model parameters. Its saved first- and second-moment tensors each contain 1,626,356 values; all 50 saved per-tensor optimizer step counters equal 9,626.

**What a weight, bias and feature mean**

A weight is a learned multiplier. A dense output computes a weighted sum of its inputs plus a bias; a convolution does the same calculation with a small sliding image kernel. A bias is a learned offset. ReLU keeps positive activations and sets negative ones to zero. Pooling, concatenation, flattening and dividing pixels by 255 do not add trainable parameters.

A feature is an activation produced for a particular input image. Its value changes as the scene changes, even when the saved weights stay fixed. It is not necessarily a human-readable variable such as “car angle” or “hill ahead.” Establishing what a feature responds to requires observed activations and controlled input analysis. Individual parameter signs and magnitudes cannot be read as a direct amount of acceleration, braking skill or feature importance.

For example, the actor has three bias values, in action order: `[-0.00622306, 0.00643125, 0.00308614]`. These are additive logit offsets. They are not action probabilities: the image-dependent term `W × features` must also be included, and the complete logits converted to a categorical distribution.

**Measured weight distribution and endpoint changes**

The following statistics cover the **1,625,456 weights only**, excluding the 900 biases. They were decoded from the preserved checkpoint; they are not inferred from initialization defaults.

| Statistic | Measured value |
|---|---:|
| Mean | −0.00144404 |
| Population standard deviation | 0.01792402 |
| Median | −0.00119777 |
| Mean absolute value | 0.01152760 |
| Minimum / maximum | −0.25618529 / 0.24721579 |
| 5th / 95th percentiles | −0.02809208 / 0.02332219 |
| 1st / 99th percentiles | −0.06144818 / 0.05441126 |
| Positive / negative values | 750,900 / 874,556 |
| Exact zeros | 0 |
| All values finite | Yes |

The overall distribution is dominated by the large scene dense projection, so it is not representative of every branch. The inventory includes per-tensor and per-block statistics. A nonzero weight can feed an inactive feature; zero exact weights does not establish that every feature is used.

Comparing the saved policy-264 start of run 029 with preserved policy 307 finds **571,415 of 1,626,356 parameters changed at the endpoints, or 35.135%**. Across all parameters, the root-mean-square endpoint difference is 0.00416547 and the L2 difference is 5.31216531.

| Block | Parameters differing at endpoints | Share differing within block | L2 change / initial block L2 |
|---|---:|---:|---:|
| Scene stage 1 | 11,024 | 100.000% | 12.603% |
| Scene stage 2 | 41,574 | 99.861% | 15.696% |
| Scene stage 3 | 45,923 | 99.314% | 18.509% |
| Scene dense projection | 451,296 | 30.600% | 32.330% |
| Fuel encoder | 3,891 | 70.489% | 7.110% |
| RPM encoder | 3,325 | 60.236% | 1.866% |
| Shared fusion | 13,902 | 33.835% | 9.866% |
| Actor head | 360 | 93.023% | 20.148% |
| Critic head | 120 | 93.023% | 7.881% |

This establishes numerical parameter movement during the completed training interval. It does not show that driving improved, and an endpoint-equal parameter is not proof that it was frozen throughout the interval. Feature inactivity, gradient behavior and action sensitivity were not measured in this audit. Actual learning quality still requires trusted distance, terminal outcomes and matched evaluations; reward totals and changing weight norms cannot substitute for measured metres.

**The complete control and training loop**

The learned network is one component of the system. Capture, clock checks, preprocessing, OCR, pose/fuel measurement, reward rules, action leases and checkpoint management are fixed surrounding code.

1. The emulator supplies timestamped native RGB frames. Source identity, history continuity and freshness guards determine whether an observation is admissible.
2. The observation builder constructs full-screen history and newest-frame HUD image crops. The actor–critic computes action logits and a value estimate.
3. The collector samples a discrete action. The native transport dispatches the pedal or release command, verifies acknowledgement and enforces a held-action lease.
4. A genuinely post-action frame supplies the next observation. Fixed game-state and distance recognition produce trusted progress/terminal measurements. Separate fixed fuel and pose estimators feed the visual reward trackers and component audit.
5. The collector records observation, action, reward, old log-probability, value, next value and terminal/truncation metadata. Normal episode boundaries trigger the required release/reset flow. Mechanical failures discard partial collections.
6. Generalized advantage estimation combines rewards and values. PPO normalizes advantages, runs minibatches of its clipped policy objective, critic loss and entropy bonus, and updates the shared network with Adam.
7. Completed training state is written atomically to a durable checkpoint. That completed state is the recovery origin; a failed partial rollout is not incorporated as learning.

The current collector updates after an episode ends; `rollout_steps = 2048` is a maximum, not a requirement to accumulate 2,048 samples across several episodes before each update. A terminal state uses zero bootstrap. A truncation retains the estimated next value while stopping advantage recurrence across the episode boundary. Pure same-frame visual measurement can overlap model computation, but results are joined before tracker/RNG commitment; this does not create another policy or an asynchronous optimizer. See [live_training.py](../src/dawn_rl/live_training.py), [live_env.py](../src/dawn_rl/live_env.py), [visual_reward.py](../src/dawn_rl/visual_reward.py) and [ppo.py](../src/dawn_rl/ppo.py).

**Fixed settings and rewards around this model**

The retained [v5 evidence config](../configs/hcr-live-10hz-visual-v5-evidence.json) targets 60 Hz source capture, 30 Hz history and 10 Hz actions. Its input freshness limit is 80 ms, visual outcome-selection limit 40 ms, maximum history gap 75 ms, held-action lease 250 ms, source uncertainty guard 2 ms and episode cap 180 seconds. The 250 ms lease is the later retained configuration; the earlier 200 ms monitor instruction is not the configuration described here. These are targets and safeguards, not new runtime rate measurements.

| Reward component | Fixed rule in the retained configuration |
|---|---|
| Progress | `0.1 × signed trusted distance delta` |
| Terminal | −5 for verified game terminal |
| Refuel | +1 for confirmed fuel pickup |
| Stall | −0.05/s after 3 continuous seconds near vertical, at least 80°, with no trusted distance progress; cap 2 per episode |
| Topple risk, detector v2 | −0.25/s for qualified sustained high tilt and outward rotation; tilt threshold 65°, sustain 0.15 s, minimum rotation 14°; cap 0.5 per incident and 1 per episode |

Confidence, continuity and trusted-distance gates qualify these rules. Missing trusted distance can defer reward and break stall/topple eligibility. The scalar measurements feed rewards and audits, not an extra vector into the actor. Reward components remain separate from actual measured metres.

The checkpoint's PPO settings are learning rate 0.00025, gamma 0.9801, GAE lambda 0.9025, clipping coefficient 0.2, entropy coefficient 0.01, value coefficient 0.5, max gradient norm 0.5, up to four epochs, minibatch size 32, normalized advantages and KL stop target 0.03. Adam's saved settings include betas 0.9/0.999, epsilon 1e−5 and no weight decay. These hyperparameters control how weights are updated; they are not themselves optimized model weights.

The checkpoint saves the model and optimizer states, architecture and PPO config, action names, source-device information, completed learner counters, and CPU/MPS/shuffle RNG state. It does not save the emulator's full running state, a failed partial rollout, external calibration files or external RNG. Recovery therefore also depends on the surrounding configuration and source code, whose hashes are recorded in the inventory.

**Evidence limits**

The architecture was verified by reading source and decoding saved tensor shapes and values with a restricted standard-library archive reader. The original `.venv/bin/python` is absent and system Python has no `torch` or `numpy`; no dependency was installed. No model forward pass, activation analysis, gradient measurement, live action test or new latency measurement was performed. Shapes in this document are derived from source and tensor dimensions. Numerical checkpoint changes show optimizer activity, while driving improvement remains a separate empirical question.
