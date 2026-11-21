# Live HCR1 training pipeline

The repository now contains a continuous emulator transport, calibrated race
perception and rewards, a race lifecycle environment, an on-policy rollout
collector, and a bounded PPO supervisor. These are connected in
`dawn_rl.live_cli`; the training path never substitutes the old individual
screenshot/long-press recorder.

**Implementation and live validation are separate.** The transport and pipeline
have automated tests against a local fake emulator gRPC service. Those tests can
exercise real subprocesses, streamed protobuf frames, held input, learner
updates, checkpoints, and dashboard telemetry without contacting Android. They
do not establish real HCR1 frame rates, input latency, reward accuracy, reset
reliability, or driving improvement. No real HCR1 optimizer update or sustained
live 30 FPS / 20 Hz run has been established by those tests.

The currently installed bound `agent-device` interface still lacks the realtime
operation needed to own this backend. Its single screenshots and bounded
gestures remain useful for setup/calibration, but cannot supply the training
transport. An owning device integration must provide the explicitly configured
streaming/control endpoint. These instructions do not direct an agent to bypass
its required device interface.

## Connected components

```text
Session-owned Android Emulator endpoint
  streamScreenshot(RGB888), one continuously drained stream
       ↓
  emulator_stream.py: bridge process + coherent shared-memory latest-frame slot
       ↓                         separate release guardian process
  live_env.py: 30 Hz race perception and four-frame history
       ↓
  live_training.py: 20 Hz categorical policy decisions
       ↓
  emulator_stream.py: acknowledged held-pedal state with source-bound leases
       ↓
  race_vision.py: observed next distance / terminal state → reward
       ↓
  chronological PPO rollout from one frozen policy
       ↓
  release controls + verify paused/terminal screen
       ↓
  PPO update → atomic checkpoint → optional network telemetry
       ↓
  verified reset into a new race
```

The bridge continuously drains complete RGB messages. Superseded frames are
replaced, rather than accumulated into an old-frame queue. The independent
perception worker samples the newest frame at 30 Hz and the collector requests
one sampled action every 50 ms. Repeating an action retains the same pedal
contact. Switching releases the old contact before pressing the new one; coast
releases contacts. Menu taps are used only in the observed start/pause/reset
flow, not to simulate driving holds.

A touch RPC receipt means the emulator **scheduled** input. It does not prove
when the game applied that input. The command expiry worker is independent of
the learner process, and a separate guardian attempts release after bridge
heartbeat loss. These are host-level protections with bounded RPC deadlines;
they do not prove a 100 ms release guarantee during host, network, or emulator
failure. See [the transport contract](hcr-streaming-transport.md).

## Model inputs and learning

The streamed image is configured at 1200×540, while touch coordinates remain in
the original 2400×1080 display space. All geometry is explicit in
[`configs/hcr-live.json`](../configs/hcr-live.json). Rotation, row order, HUD
crops, and image layout must be checked on actual streamed frames before use.

| Input | Unbatched shape | Contents |
| --- | --- | --- |
| `screen` | 12 × 72 × 160 | Four chronological RGB scene frames |
| `fuel` | 3 × 16 × 96 | Fuel crop from the newest scene frame |
| `rpm` | 3 × 48 × 64 | RPM crop from that same newest frame |

Pixels remain uint8 in collection/storage and are divided by 255 once inside the
model. Four actual frames are required before the first policy decision; reset
padding alone does not satisfy warmup. Invalid screens, reset, and history gaps
discard the previous history. Fuel and RPM remain image inputs; no fuel
percentage, speed, or numerical RPM is fabricated.

Training samples a categorical action from the three current policy logits and
records its log probability, value estimate, and acknowledged executed action.
It does not take argmax or vote across twenty decisions. Policy parameters must
stay unchanged throughout a rollout; mutation invalidates collection. True
terminal states have zero bootstrap. Time and rollout cutoffs bootstrap from
the final pre-reset observation. Rejected/expired inputs, stale images, missing
rewards, and ambiguous state transitions discard the pending rollout.

A verified terminal arriving between action calls extends the preceding held
action's transition with its final reward and zero bootstrap. The newly sampled
action is not recorded as executed. An invalid screen or source gap between
the last gameplay observation and that terminal still discards collection;
terminal detection cannot hide an intervening loss of observation continuity.

The default reward is:

```text
0.1 × (new travelled metres − previous travelled metres)
− 5.0 on a verified terminal transition
```

Reverse movement yields negative progress. Rewards use the travelled-distance
HUD, not distance to the next fuel can. The default extractor rejects a change
greater than `100 m/s × elapsed source time + 1 m` and gaps over 250 ms. These
bounds and reward coefficients are experiment configuration, not measured game
physics.

Recorded real races exposed a level/goal overlay that temporarily covers the
distance while gameplay continues. The live configuration therefore permits a
four-second missing-distance grace period. The low-level reward class defaults
to strict mode with zero grace. During the configured grace, a confidently
recognized gameplay screen may emit an explicitly **deferred zero reward**;
this does not claim zero displacement or create a fake distance reading. The
last trusted distance remains unchanged, and the next trusted reading awards
the accumulated signed progress once. The jump bound uses time since that last
actual measurement. Unknown/low-confidence screen state, broken source cadence,
or expiry of the grace still abort collection. Separate state and glyph scores
prevent a clear gameplay screen from being confused with a readable distance.

This is a deliberate sparse-reward choice: delayed progress affects temporal
credit assignment and must be kept fixed when comparing runs. Transition logs
identify deferred reward intervals. If a verified terminal overlay hides the
final distance, only the terminal penalty is applied; unmeasurable final
progress is omitted. The last trusted distance remains available for reporting.
Rejected numeric candidates are logged as `raw_distance_m`, with their
`distance_confidence`; `distance_m` remains null until a reading is trusted.
Terminal screen confidence does not promote uncertain distance digits.

## Local configuration and calibration

Install optional dependencies:

```bash
.venv/bin/python -m pip install -e '.[test,rl,streaming]'
```

The installed entry point is `dawn-rl-live`; module invocation works without
reinstalling an existing editable checkout:

```bash
.venv/bin/python -m dawn_rl.live_cli check --config configs/hcr-live.json
```

`check` does not open a device connection or update weights. It validates the
local configuration, required packages, labelled calibration coverage, and
terminal/bonus/revive lifecycle calibration. Exit code 0 means local configuration is
complete; it does **not** mean the live integration has passed. Exit code 2
reports outstanding configuration/calibration requirements.

Race calibration is a local, ignored artifact, normally
`artifacts/live-setup/race-calibration.json`. Seed it from explicitly labelled
archived frames when those files are present:

```bash
.venv/bin/python -m dawn_rl.race_vision \
  --archive artifacts/hcr1 \
  --menu-frame artifacts/training-preflight/capture-0.png \
  --output artifacts/live-setup/race-calibration.json
```

That seed is deliberately incomplete when the archive lacks evidence. Inspect
`missing_digits`, `missing_states`, and `ready`. Add missing examples from actual
races with reviewed labels. Calibration cannot use OCR predictions as its own
ground truth. `RaceCalibration.add_distance_sample` accepts the exact displayed
text, such as `"34m"`; `add_state_sample` accepts tight, stable UI regions for
screen states. Both expect RGB images at the calibration's exact resolution.
The generated 1200×540 calibration uses explicitly resized 2400×1080 references.

The glyph reader uses connected white character interiors and labelled shape
templates. It avoids launching OCR for every frame and rejects ambiguous matches.
Template scores are similarity measures, not probabilities of correctness.
Known menu/paused/terminal/promotion/bonus templates override background gameplay
anchors; unrecognised layouts require calibration rather than guessed UI actions.
All ten digit labels and all required screen-state classes must be present for
`ready`, which establishes coverage rather than accuracy or live readiness.

The race environment starts a race from an observed menu, handles a calibrated
promotion screen, or pauses/restarts an existing race. It waits for readable
near-zero travelled distance and four fresh frames before returning a reset
observation. A title/menu screen never supplies progress rewards. Terminal
continuation and bonus-dismiss coordinates must be observed and configured;
missing lifecycle calibration blocks validation/training. In the recorded fuel
termination flow, `TOUCH TO CONTINUE` opens a bonus popup; its close control
returns to the menu. The reset logic dismisses that popup rather than selecting
the optional video-reward button. Promotion handling selects the observed
`START REGULAR` control. A `SECOND CHANCE` revive prompt uses its separately
calibrated close button before the normal terminal continuation; it does not
select a revive advertisement. Hold stage, vehicle, upgrades, game version, and display
layout fixed for the experiment.

The current local calibration was built from recorded HCR1 races, including a
scripted run reaching 255 m and observed fuel termination, revive, bonus, and
menu screens. This was setup/calibration driving, not policy training. Across
52 manually reviewed development-validation frames outside the 13 template
source frames, the extractor returned 46 correct readings, six abstentions,
and no wrong accepted readings. These development images were inspected while
tuning templates; they are not an untouched accuracy test set. The local
calibration and game imagery remain ignored artifacts, so a fresh clone needs
its own reviewed calibration. Repeated automatic zero-distance resets and
calibration on the actual RGB stream remain live validation work.

## Validate through the owning integration

The following commands are intended for an environment where the owning device
integration has explicitly supplied and authorized the configured endpoint.
`127.0.0.1:8554` in the example configuration is a port setting, not endpoint
discovery or evidence that a service is present. The backend does not launch an
emulator, inspect another session, or extract credentials. Authentication and
TLS material, when needed, belong to the owning integration and must not be
committed in JSON configuration.

Use a new run directory and the saved untrained HUD checkpoint:

```bash
.venv/bin/python -m dawn_rl.live_cli validate \
  --config configs/hcr-live.json \
  --checkpoint artifacts/hud-realtime-verified/untrained-hud-policy.pt \
  --run-dir artifacts/hcr-live-validation-001 \
  --device cpu --validation-steps 200
```

`validate` drives a bounded sampled-policy rollout and halts gameplay, but does
not update the optimizer. It records configuration and calibration provenance,
timing, valid transitions, and a `validation.json` result. Its initial gate
requires at least 100 consecutive valid transitions, processed observation rate of
27–33 Hz, scheduled action rate of 18–22 Hz, source age at scheduling
p95 below 100 ms, and action interval p95 below 60 ms. Every individual action
also remains subject to the freshness/lease checks; these aggregate thresholds
do not permit stale commands. They are acceptance tolerances around the
requested 30/20 targets, not a declaration of hard real-time scheduling.

Inspect actual race state, distance readings, resets, timing across hills and
landings, and failure-release behavior. Effective input latency is explicitly
unmeasured unless separately established; scheduling latency must not be
presented as that measurement.

## Start a bounded run

An owning integration can supply `--authorization-file /path/to/session-metadata`
and `--tls-ca-file /path/to/ca.pem` when the endpoint requires them. These inputs
are explicit; the launcher does not discover managed session credentials. Their
contents are passed in memory and excluded from saved configuration and output.

With the supported endpoint and calibration ready:

```bash
.venv/bin/python -m dawn_rl.live_cli train \
  --config configs/hcr-live.json \
  --checkpoint artifacts/hud-realtime-verified/untrained-hud-policy.pt \
  --run-dir artifacts/hcr-live-train-001 \
  --device cpu --seed 7 \
  --validation-steps 200 --rollout-steps 512 \
  --max-updates 10 --max-transitions 5120 --max-seconds 600 \
  --dashboard-dir artifacts/network-dashboard
```

`train` repeats the live validation gate before the first PPO update. There is no
flag to silently replace failed live collection with mock images or rewards.
The bounds apply to the training invocation after its initial validation;
startup, validation, bounded environment calls, and cleanup add wall time.
Each collected episode/cutoff is followed by confirmed pause/release, a PPO
update, and checkpoint publication. A new race is reset for the next rollout.

The default PPO settings are learning rate `2.5e-4`, gamma `0.99`, GAE lambda
`0.95`, clip coefficient `0.2`, entropy coefficient `0.01`, value coefficient
`0.5`, gradient-norm limit `0.5`, four epochs, minibatch size 32, normalized
advantages, and target KL `0.03`. These are initial experiment settings, not a
claim of tuned HCR1 performance.

SIGINT/SIGTERM request an orderly stop. A partially collected rollout is
discarded, controls are released, and the environment is closed. A failure to
confirm pause prevents optimizer work. A failure to confirm cleanup is recorded
as a failed run; logs do not turn it into a successful stop.

## Monitor and resume

Run artifacts include:

- `configuration.json`, `readiness.json`, and `validation.json` for launch data
  and measured acceptance results;
- `status.json` for current phase, limits, learner counters, last checkpoint,
  completion/stop reason, and cleanup outcome;
- `events.jsonl` for transition action/log-probability/reward/bootstrap metadata,
  rollout summaries, and optimizer results;
- `checkpoint-initial.pt` and `checkpoint-latest.pt`, published atomically at
  the start of training and after completed updates.

Keep the existing [network dashboard](network-dashboard.md) pointed at the
configured dashboard directory. The PPO observer publishes actual weights,
activations, available gradients, and combined training/collection metrics at
stopped-game update boundaries, throttled to at least five seconds between
snapshots. It does not export the entire network on every action. Missing
metrics remain missing.

Resume with a new run directory:

```bash
.venv/bin/python -m dawn_rl.live_cli train \
  --config configs/hcr-live.json \
  --resume artifacts/hcr-live-train-001/checkpoint-latest.pt \
  --run-dir artifacts/hcr-live-train-002 \
  --device cpu --max-updates 10 --max-transitions 5120 --max-seconds 600
```

Learner checkpoints restore model, optimizer, counters, shuffle RNG, and Torch
RNG state. They do not restore Android physics, vehicle position, menus, or
external emulator state. Resume performs fresh live validation and new race
resets, so it is not a bit-for-bit continuation of a previous trajectory.
`--seed` makes fresh stochastic setup explicit; it cannot make Android timing
or the game's random state deterministic. Keep configuration and calibration
provenance with every run.

The between-episode Parsewave reviewer remains an optional separate adapter.
It is not called automatically by this CLI and cannot change rewards, actions,
hyperparameters, or model weights. It must run only with gameplay halted.
