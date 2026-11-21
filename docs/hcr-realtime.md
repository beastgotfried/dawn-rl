# HUD-aware policy and realtime training

The model, continuous emulator backend, race perception/reward logic, race
lifecycle environment, live PPO collector, and bounded training supervisor are
implemented. **A sustained live 30 FPS / 20 Hz Android run and actual HCR1
training updates remain unverified.** Automated fake-service tests and offline
replay diagnostics are evidence about implementation, not gameplay performance.

The bound device interface currently lacks the realtime operation needed to
own the continuous backend. An owning integration must supply its explicit
streaming/control endpoint. The older serial screenshot/long-press recorder is
retained for calibration and is not substituted into training. See
[the transport contract](hcr-streaming-transport.md) and
[the live training guide](live-training.md).

## Observation and network

At each prepared capture, `HudObservationBuilder` produces three uint8 inputs:

| Input | Shape without batch | Source |
| --- | --- | --- |
| `screen` | 12 × 72 × 160 | Latest four chronological RGB scene frames |
| `fuel` | 3 × 16 × 96 | Fuel crop from the newest source frame |
| `rpm` | 3 × 48 × 64 | RPM crop from that same source frame |

Fuel and RPM are images, not extracted numerical telemetry. Both are cropped
before scene resizing. The fuel HUD includes distance to the next fuel can,
which is neither fuel percentage nor distance travelled. The policy does not
receive speed or boost. All branches divide pixels by 255 internally; stored
observations remain uint8.

`HudImpalaActorCritic` has **1,626,356 parameters**:

```text
4 RGB scene frames → IMPALA residual CNN → 256 visual features
current fuel crop → compact CNN → 32 features
current RPM crop  → compact CNN → 32 features
                       ↓ concatenate
                    320 features
                       ↓ Linear + ReLU
                    128 features
                    ↙          ↘
            3 action scores     1 value estimate
```

Each HUD encoder has two strided convolutions, a small spatial pooling grid,
and a projection. The original image-only model remains a separate option.

Training uses a categorical sample from the three current action logits every
50 ms, retaining that action's log probability and value. The evaluation-only
controller in `realtime.py` instead normalizes with softmax and takes argmax.
Neither method votes across twenty different moments or waits one second to
act. Softmax scores are not calibrated driving-confidence probabilities.

## Timing and image provenance

The live configuration is [`hcr-live.json`](../configs/hcr-live.json). The older
[`hcr-realtime.json`](../configs/hcr-realtime.json) remains the offline replay
configuration. Both request:

- 30 fresh observations per second and 20 control decisions per second;
- four actual chronological frames, spanning about 100 ms at steady 30 Hz;
- newest-source-frame age at most 50 ms before inference;
- source-bound action deadlines no later than 100 ms after capture;
- history reset after a gap over 75 ms.

These are targets and enforced age bounds, not hard real-time OS guarantees.
The live source streams RGB continuously. It does not spawn one screenshot
command per frame. A coherent latest-frame slot replaces old pending images;
a separate 30 Hz worker prepares scene/HUD observations. Source timestamps and
sequence IDs must increase. Receipt time is logged separately and is not
substituted for an old image's creation time. Same-host wall-to-monotonic clock
mapping rejects incompatible clocks or clock steps.

Live input requests use 1200×540 stream pixels from the original 2400×1080
display. HUD ROIs are explicit in the live configuration; controls stay in
original display coordinates. These values require verification against real
streamed output, including row order and rotation. Matching dimensions alone
do not prove a game's layout has stayed unchanged.

`RaceCapture` maintains four frames and one prepared observation. Menus,
terminal overlays, resets, or large history gaps invalidate prior history.
Warmup requires four real captures rather than duplicated reset padding.
The actor checks freshness before inference and the environment checks again
at dispatch. Repeated source frames cannot extend a held action. Missed action
slots, broken leases, stale outcomes, and ambiguous screen changes abort a live
rollout instead of generating catch-up input or invented transitions.

## Held controls and collection

`emulator_stream.py` implements persistent touch state over a persistent gRPC
channel. Repeated accelerator/brake choices retain their contact and refresh a
short source-bound lease. Switching releases the previous contact, and coast
releases both pedals. The lease worker runs outside the learner process; an
independent guardian attempts release after bridge failure. Successful RPC
acknowledgement establishes scheduling, not the instant HCR1 applies input.
Host watchdog tests do not establish device-side guarantees during a complete
host/emulator failure.

`race_vision.py` recognizes calibrated screen patches and labelled distance
glyphs. `live_env.py` starts/restarts actual races, waits for readable near-zero
distance and fresh history, computes configured signed-distance rewards, and
recognizes calibrated terminal screens. The implemented reset lifecycle also
handles the bonus popup by its close control and chooses `START REGULAR` on the
promotion screen. Unknown states never trigger guessed taps. Calibration
requires real race frames and verified terminal/reset UI; the title screen
provides no reward readings.

The live reward uses 0.1 times signed travelled metres and a -5 terminal penalty.
A recorded level/goal overlay can hide distance temporarily; the live config
allows four seconds of explicit sparse/deferred reward while screen-state
confidence and source cadence remain valid. It retains the last measured
distance, emits no invented measurement, and awards accumulated signed progress
once the distance returns. Default `ProgressReward` remains strict with zero
grace. Unknown state or a longer occlusion aborts collection. See the
[reward definition and credit-assignment limits](live-training.md#model-inputs-and-learning).

`live_training.py` records chronological transitions from one frozen sampled
policy: images, actions, old log probabilities, rewards, current/next values,
terminal flags, and source/action provenance. True terminals bootstrap zero;
cutoffs use the final observation before reset. Any invalid transition discards
the pending rollout. The collector releases controls and confirms paused or
terminal gameplay before returning data to PPO. Each committed update can
publish a checkpoint and a network-dashboard snapshot while the game is halted.

## Local check, live validation, and training

```bash
.venv/bin/python -m dawn_rl.live_cli check --config configs/hcr-live.json
```

This checks local prerequisites and never opens a device endpoint. For the
commands that drive a race, use the supported owning integration and follow
[the live training guide](live-training.md). `validate` collects a bounded live
rollout without optimizer updates. `train` repeats that gate before learning.
Both fail on incomplete calibration or failed timing instead of using a mock.
Run directories preserve measured validation, status/events, and resumable
learner checkpoints. The saved untrained inference checkpoint is an input and
is not overwritten.

The initial live gate measures observed source frequency, scheduled action
frequency, source age at scheduling, and action-interval p95 across at least 100
valid transitions. Its acceptance bands are 27–33 observations/s and 18–22
actions/s around the 30/20 targets, with p95 bounds below 100 ms for source age at
scheduling and 60 ms for action intervals. Source-to-effective-input latency
requires separate game/guest evidence and is not inferred from an RPC receipt.

## Offline diagnostic retained for regression

```bash
.venv/bin/python -m dawn_rl.realtime_check \
  --config configs/hcr-realtime.json \
  --output-dir artifacts/hud-check-001 \
  --device all --duration 10 \
  --frame artifacts/hcr1/gas-1000.png
```

Use a new output directory. Omit `--frame` for synthetic pixels. Install the
optional model packages with `pip install -e '.[test,rl]'`. `--device auto`
selects MPS when available; `all` checks CPU and MPS sequentially.

This command saves an explicitly untrained HUD checkpoint, `setup.json`, and
`report.json`. It checks CPU reload predictions and finite nonzero gradients on
disposable copies, but executes no optimizer steps and drives no game. Its source
repeats one image and synthesizes replay timestamps. The measured rate validates
memory preprocessing, scheduling, and inference only. It does not establish
live device capture, motion perception, input delay, or driving quality.
`offline_timing_check_passed` requires rates within 10% below target with no
unexpected skips; `live_ready` remains false. Failure returns exit 2.

The optional `episode_review.py` Parsewave adapter remains separate from the
live CLI. Its completed-episode feedback is advisory text; it does not alter
controls, rewards, configuration, or weights. Gameplay must be halted before
review. No local LLM is required by the acting or learning path.
