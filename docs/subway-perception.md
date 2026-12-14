# Subway pixel-only perception

`dawn_rl.subway.perception` trains a compact multitask CNN on native Android observations. The model predicts scene labels. It does not predict actions. It does not change PPO or the actor.

The detector arrays supply weak training labels. They are not verified truth. Validation scores measure agreement with those detectors on held-out episodes. They do not measure agreement with human annotations.

## Dataset

Use a separate directory for each experiment. Verify the device layout before capture. The 9:16 preset assumes no camera cutout. The HUD on a Pixel 6 emulator can sit 64 capture rows lower. Match the pause region and HUD offset to that device first.

```bash
RUN=artifacts/perception-pilot
mkdir -p "$RUN"
dawn-rl-subway-live record --config configs/subway/subway-surfers-android-916-v1.json \
  --source bot --bot-approach --bot-hold-on-roof --bot-lookahead 3 \
  --perception-labels --no-overlay --min-survival 1.5 --episodes 20 \
  --output "$RUN/demo.npz" --vision-path "$RUN/vision.jpg" > "$RUN/record.log" 2>&1
```

The recorder stores the rules' outputs alongside the pre-action observation. It uses the detector's raw frame for the last image in the stack. The regular recorder path stays unchanged without `--perception-labels`.

The recorder adds these arrays to the `.npz`:

| Array | Required type and shape | Use |
|---|---|---|
| `on_roof` | `bool[N]` | Roof target |
| `ramp_visible` | `bool[N,3]` | Ramp targets |
| `roof_gap_depth` | `int16[N]`, values `-1..2` | Validated but not predicted |
| `visual_confident` | `bool[N]` | Lane loss and metric mask only |

The other required arrays follow the recorder contract:

- `screens` has type `uint8` and shape `(N,12,120,84)`. The channels contain four RGB frames.
- `telemetry` has shape `(N,83)` and contains finite values.
- `actions` follows the recorder contract but never enters the model or a target.
- `observation_meta` is a JSON scalar with the native observation settings.
- The JSON sidecar contains one positive `steps` value for each complete episode.

The loader requires at least five episodes. It reserves episodes 5, 10, 15, and later. It never splits an episode. It rejects duplicate screen content. Validation rows never affect weights, the majority baseline, shuffling, or optimization.

The targets have these sources:

- Lane class comes from one-hot `telemetry[:,0:3]`. Unconfident rows do not affect lane loss or lane accuracy.
- Grid targets come from `telemetry[:,6:78].reshape(N,3,6,4)`.
- Grid channels are blocked, jump-panel, roll-bar, and coin. Their thresholds are `0.42`, `0.5`, `0.5`, and `0.25`.
- Roof and ramp targets use their boolean arrays.

Binary positive weights come from training rows only. Their range is `1..8`. A class without training positives has weight `1`. The current version has no roof-gap head and no augmentation.

## Train

```bash
PYTHONPATH=src python -m dawn_rl.subway.perception \
  --dataset "$RUN/demo.npz" \
  --output "$RUN/perception.pt" \
  --progress "$RUN/progress.jsonl" \
  --epochs 12 \
  --device mps \
  --seed 0
```

Use `--device mps` on a supported Apple device. Training uses Adam at `1e-3` and gradient norm clipping at `1.0`. Epoch count is fixed. Validation does not select a checkpoint or tune a threshold.

The command prints one JSON report. The report includes:

- The episode IDs and content hashes in each split.
- Untrained `pre_fit` metrics and `final` metrics.
- A lane-majority baseline fitted on confident training rows only.
- Training-only positive weights and checkpoint path.

The progress file appends one flushed JSON object for epoch 0 and each training epoch. Each object contains `epoch`, `epochs`, `train_loss`, `val_loss`, `lane_accuracy`, `metrics`, and `wall_seconds`. The metric keys are `blocked`, `jump`, `roll`, `coin`, `roof`, and `ramp`. Each value contains `precision`, `recall`, `f1`, `positives`, and `predictions`.

Precision is null without predicted positives. Recall is null without target positives. F1 is null only when both positive counts are zero. Lane accuracy is null without confident validation labels.

The command refuses to overwrite an existing checkpoint or progress file. The report records the model device and cumulative optimizer steps. MPS means Apple GPU execution, not a utilization percentage.

## Refine barrier predictions

For the 9:16 Android layout, use the original dataset and a new output file. The model freezes the first network. A shared CNN sees a local patch for each of the 18 lane and depth cells. The predicted lane selects the perspective projection. Only the jump and roll grid outputs change. The input must use the 540 × 960 capture geometry. Old metadata records crop fractions but cannot verify the original display ratio.

```bash
PYTHONPATH=src python -m dawn_rl.subway.perception \
  --dataset "$RUN/demo.npz" --refine-barriers-from "$RUN/perception.pt" \
  --output "$RUN/local.pt" --progress "$RUN/local.jsonl" --epochs 12 --device mps
```

Record a new set of at least five complete episodes with the same settings. Reserve the entire set for comparison. The following command evaluates both checkpoints on the same images. It rejects exact copies of training or validation episodes.

```bash
PYTHONPATH=src python scripts/subway_perception_eval.py --dataset "$RUN/test.npz" \
  --checkpoints "$RUN/perception.pt" "$RUN/local.pt" --device cpu
```

The report lists detector agreement per cell and separately by lane. It cannot verify that a different action would prevent a crash. It is not a gameplay promotion test.

## Monitor

```bash
PYTHONPATH=src python -m dawn_rl.subway.dashboard --run-dir "$RUN" \
  --perception-progress "$RUN/progress.jsonl" --vision-path "$RUN/vision.jpg" \
  --pipeline-log "$RUN/phase.log" --port 8777
```

The dashboard reads the last phase from `phase.log`. The process owner must log capture, training, completion or a stop. The image shows the rules, not the CNN. Model updates occur only during the separate fit. Neither the rule bot nor the CNN training command performs PPO updates.

## Replay and prediction

```python
import numpy as np
from dawn_rl.subway.perception import load_perception_checkpoint, predict_perception

model, metadata = load_perception_checkpoint("artifacts/perception-pilot/perception.pt", device="cpu")
stack = np.load("artifacts/perception-pilot/demo.npz", allow_pickle=False)["screens"][0]
prediction = predict_perception(model, stack)
```

`load_perception_checkpoint` uses `torch.load(..., weights_only=True)`. It returns the evaluation-mode model and checkpoint metadata. The checkpoint contains observation settings, split IDs, label sources, and CNN state. It contains no actor, optimizer, or PPO state.

`predict_perception` accepts one `uint8` array with shape `(12,120,84)`. It returns:

| Key | Type | Meaning |
|---|---|---|
| `lane` | `int` in `0..2` | Most probable lane |
| `lane_probabilities` | `float32[3]` | Lane softmax probabilities |
| `grid` | `float32[3,6,4]` | Sigmoid probabilities in blocked, jump, roll, coin order |
| `on_roof` | `float` | Roof sigmoid probability |
| `ramp_visible` | `float32[3]` | Ramp sigmoid probabilities |

Use `0.5` to convert sigmoid probabilities to binary predictions. This fixed value also produces the reported binary metrics. The helper accepts no telemetry, action, visibility flag, or future frame.
