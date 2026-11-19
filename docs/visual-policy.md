# IMPALA-style visual policy setup

The policy is now implemented and trainable. It is randomly initialized: no
HCR gameplay training, accuracy result, or trained driving checkpoint is
included. The existing game installation, capture recorder, and Astra client
remain separate components.

## Architecture

```text
4 chronological RGB frames, each 160 wide × 72 high
    ↓ stack as 12 channels; uint8 tensor [batch, 12, 72, 160]
float32 normalization to [0, 1] inside the network
    ↓
3 IMPALA-style stages, channels 16 → 32 → 32
    each: 3×3 convolution → stride-2 max pooling → 2 residual blocks
    each residual block: ReLU → 3×3 convolution → ReLU → 3×3 convolution + skip
    ↓
flatten → ReLU → Linear(5760, 256) → ReLU
    ↓
MLP: Linear(256, 128) → ReLU
    ├── policy head: Linear(128, 3), unnormalized action logits
    └── value head: Linear(128, 1), expected discounted return estimate
```

The default network has **1,607,124 trainable parameters**. Policy actions use
the existing environment order: `0 = coast`, `1 = accelerate`,
`2 = brake_reverse`. During learning, sample the categorical action distribution;
for a deterministic evaluation, use its highest-scoring action. Neither the
logits nor their softmax probabilities establish calibrated confidence.

IMPALA-CNN describes the encoder. It does not require the distributed IMPALA
algorithm or its V-trace learner. The intended first trainer is PPO; a PPO
rollout collector and optimizer are **not implemented by this setup**.
[OpenAI's Procgen training code](https://github.com/openai/train-procgen/blob/master/train_procgen/train.py)
uses an IMPALA-style CNN with PPO. The architecture follows the small residual
encoder in the [Baselines reference](https://github.com/openai/baselines/blob/master/baselines/common/models.py).
The original distributed design is described in the
[IMPALA paper](https://proceedings.mlr.press/v80/espeholt18a.html).

## Why retain an MLP

An MLP is a family of fully connected neural networks, not a deprecated API.
Here the CNN learns visual features; the small MLP combines them into information
used by the action and value heads. It is not attempting to learn the entire
image as a large flattened-input network. The reference CNN already ends in a
fully connected projection; our additional 128-unit layer adds a compact
nonlinear decision stage.

There is no guaranteed accuracy gain from swapping this head for attention or
recurrence. If short-term frame history proves insufficient, compare a recurrent
variant under the same observations, reward rules, interaction budget, and game
configuration. Architecture changes require gameplay evidence.

## Local installation

Use the project virtual environment; PyTorch remains an optional dependency so
existing capture/preflight users do not need it:

```bash
python -m venv .venv
.venv/bin/python -m pip install -e '.[test,rl]'
.venv/bin/python -m pytest -q
```

The setup on this Mac installed PyTorch 2.15.0 and detected MPS support. CPU and
MPS forward passes, action sampling, backpropagation, and one optimizer update
are checked by the offline diagnostic. This is not a hardware throughput promise
for live capture or full-size PPO batches. The default CLI `auto` chooses MPS
when available; use `--device all` to measure both backends on your own setup.

## Feeding frames

```python
import torch
from PIL import Image
from dawn_rl.observations import FrameStack
from dawn_rl.policy import ImpalaActorCritic

stack = FrameStack(stack_size=4, width=160, height=72)
with Image.open("artifacts/hcr1/gas-1000.png") as frame:
    stack.reset(frame, timestamp_seconds=0.0, sequence_id=0)

# A live collector calls append for subsequent captures, with increasing IDs
# and timestamps from one consistent clock. This example uses reset padding.
observation = torch.from_numpy(stack.observation()).unsqueeze(0)
policy = ImpalaActorCritic().eval()
with torch.inference_mode():
    actions, log_probs, entropy, values = policy.get_action_and_value(
        observation, deterministic=True,
    )
print(actions.item())  # Randomly initialized decision; do not use as a driver.
```

`FrameStack` accepts RGB uint8 NumPy arrays or Pillow images, resizes without
stretching geometry, and letterboxes other aspect ratios. At 2400×1080, resizing
to 160×72 requires no bars. Output is contiguous uint8 CHW, oldest frame first.
The network normalizes pixels internally; passing floats or a wrong shape is an
error. There is no speed/pitch/fuel telemetry branch using the mock's privileged
state.

Reset repeats the initial frame to fill the tensor and sets `valid_frames=1`.
This padding is not evidence of no motion. Appends reject repeated or decreasing
timestamps and sequence IDs; gaps are allowed. The collector must still enforce
freshness and consistent time spacing. Metadata is exposed but is **not supplied
to the current network**. FrameStack is a single-consumer utility, not a
thread-safe stream or scheduler. Clear its history at every episode reset.

## Offline diagnostic and checkpoint

```bash
.venv/bin/python -m dawn_rl.policy_check \
  --output-dir artifacts/policy-check-001 \
  --device all --cpu-threads 4 \
  --frame artifacts/hcr1/gas-1000.png \
  --warmup 20 --iterations 100
```

The output directory must be new. Omitting `--frame` uses synthetic random RGB
inputs. The command never opens or controls the emulator and never calls Astra.
It creates:

- `untrained-policy.pt`: the original random weights, architecture, and action
  ordering. This is an inference checkpoint, not a training resume checkpoint;
  optimizer, scheduler, RNG, and rollout state are absent.
- `report.json`: input/configuration, versions, parameter count, checkpoint
  round-trip verification, synthetic gradient checks, and all timing samples.

The optimizer diagnostic uses a disposable network copy and synthetic actor/value
targets. Its successful gradient step only establishes that training machinery
can update the network. The original checkpoint remains untrained.

The latency test uses batch size one, warmup, explicit MPS synchronization, and
a host-readable action. It includes input transfer, CNN/MLP forward, argmax, and
action readback. It excludes capture, preprocessing, device input, game response,
and training. Repeating one saved frame does not test motion understanding.

Load checkpoints with the dedicated API:

```python
from dawn_rl.policy import ImpalaActorCritic
policy = ImpalaActorCritic.load_checkpoint(
    "artifacts/policy-check-001/untrained-policy.pt", map_location="cpu"
)
```

The loader uses PyTorch's weights-only mode, verifies the action ordering,
configuration, and weight shapes, and returns evaluation mode. Checkpoints do not
include credentials or executable model objects.

## What performance means here

There is no supervised "accuracy percentage" until a labelled prediction task
is defined. Driving evaluation should record distance reached, episode return,
crash/fuel-out outcomes, and success at a fixed distance threshold. Report results
over repeated runs, with separate development and held-out evaluation conditions;
one high score is not enough. Freeze stage, vehicle/upgrades, APK version,
action timing, and reset conditions. If using demonstrations, action imitation
accuracy is only an auxiliary metric and does not establish driving quality.

Before training, finish the continuous observation/control backend, validated
progress and terminal extraction, and repeatable resets. The current mock
returns blank images and must not be used as evidence of visual driving skill.
With PPO, collect under a known policy snapshot and preserve action log
probabilities and value estimates. Handle true terminals and time-limit
truncations correctly; do not feed arbitrarily stale asynchronous rollouts into
an on-policy trainer. Reset and timing tests are prerequisites for interpreting
learning curves.

Astra can later help create or review demonstrations. It is not required for
policy inference, and this work does not train Astra's weights.
