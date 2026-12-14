# Subway offline route-risk baseline

`dawn_rl.subway.route_risk` trains a temporal survival model from
[native episode archives](subway-experience.md). The baseline is offline only.
It does not train a gameplay actor. It does not connect to a device.
It does not use promotion benchmark cases.

## Train

Keep complete episodes in separate training and held-out directories. Then run:

```bash
PYTHONPATH=src python -m dawn_rl.subway.route_risk \
  --train-dir artifacts/subway-route-risk/train \
  --held-out-dir artifacts/subway-route-risk/held-out \
  --output artifacts/subway-route-risk/risk.pt \
  --epochs 50 \
  --seed 0
```

Choose a new output file for each experiment. The command never replaces an existing checkpoint.

The command reads one archive at a time. It retains compact features and targets.
It does not retain image archives. The loader rejects these conditions:

- A missing or empty split.
- An unsupported archive schema or source.
- Different observation settings.
- A duplicate screen clip within either split or across both splits, including renamed copies.
- No observed training targets after censoring and start-context checks.

Episodes with `start_context == "unverified"` are excluded from fitting and held-out metrics.
The JSON report and checkpoint count these starts for each split.
They are not treated as natural episodes.

## Model and targets

The input at step `t` contains current telemetry and observed detector features.
These features are `on_roof`, `ramp_visible`, and `roof_gap_depth`.
The input also contains the delta from the previous observation.
The four gap states explicitly encode `None`, `0`, `1`, and `2`.
The first delta is zero. A small GRU resets for each episode.

One forward pass returns a `(batch, time, 5, 6)` tensor.
It contains one estimate for each action and each horizon in `SURVIVAL_HORIZONS_SECONDS`.
Six conditional survival probabilities form a cumulative product.
Survival therefore cannot increase across horizons.

The loss gathers only `requested_actions[t]`.
It uses only `0` and `1` targets returned by `survival_targets`.
A `-1` target has no loss or gradient.
Future observations and future action labels are not model inputs.
Final outcomes and total run length are also excluded.

`RouteRiskModel.step` accepts one observation and an optional GRU hidden state.
Omit `hidden` at each episode start. Its output matches batched causal inference.

## Held-out report

The command prints JSON and stores the same metrics in checkpoint metadata.
`held_out_metrics` covers all requests. `held_out_by_action` reports each action separately, so frequent `NOOP` requests cannot hide weak swipe results.
Each horizon reports:

- Held-out `samples`, `positives`, and `negatives`.
- Model `brier` for observed held-out targets.
- `training_samples` and `training_constant`, the observed training survival rate.
- `constant_brier`, which compares that training-only constant with held-out targets.

- `untested`: No observed validation targets, or at least one evaluated action has no training targets at that horizon. Both scores are `null`.
- `single_outcome`: The training or validation set has only successes or only failures. A low Brier score cannot establish the ability to distinguish risks.
- `measured`: Both sets include both outcomes. A smaller Brier score means less probability error. This does not establish a gameplay gain.

`unsupported_samples` counts validation requests without training observations for that action and horizon. Counts refer to overlapping time steps, not independent trials.

The action heads describe archived, behavior-policy trajectories.
Only the chosen request has a target at each step.
Estimates for unobserved actions are not causal comparisons.
They do not prove that another action improves survival.

## Load

```python
from dawn_rl.subway.route_risk import load_route_risk_checkpoint

model, checkpoint = load_route_risk_checkpoint("artifacts/subway-route-risk/risk.pt")
print(checkpoint["metadata"]["held_out_metrics"])
```

The checkpoint contains no actor or optimizer state. Its metadata includes:

- Risk model configuration and survival horizons.
- Observation settings and training parameters.
- Library versions and episode content hashes.
- Split counts and held-out metrics.

Tests use short synthetic episodes created with `save_episode`.
They establish software behavior and a synthetic learning smoke test.
They do not establish live gameplay performance.
