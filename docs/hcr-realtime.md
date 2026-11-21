# HUD-aware policy and timed controller

The model, offline control runtime, stream-frame receiver, and PPO learner are
implemented. **Live 30 FPS / 20 Hz
Android operation is not established, and gameplay training has not started.**
The current device recorder is still a serial screenshot/longpress utility;
it cannot be substituted for the streaming and persistent-control interfaces.
See [the continuous transport design](hcr-streaming-transport.md) for the
emulator APIs, proposed device integration, and current integration gap.

## Observation and network

At each capture, `HudObservationBuilder` produces three uint8 image inputs:

| Input | Shape without batch | Source |
| --- | --- | --- |
| `screen` | 12 × 72 × 160 | Latest four chronological RGB scene frames |
| `fuel` | 3 × 16 × 96 | Fuel crop from the newest source frame |
| `rpm` | 3 × 48 × 64 | RPM crop from that same source frame |

Fuel and RPM are **images**, not extracted numeric telemetry. Both are cropped
at source resolution before resizing. The fuel region includes a distance to
the next fuel can, which must not be interpreted as a fuel percentage. The
model does not receive speed or boost. Cropping uses the verified 2400×1080
layout; dimensions and ROI bounds are checked. Same-size layout changes still
need manual recalibration. Visibility/gameplay classification is a separate
input-source responsibility.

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
and a projection. All image branches normalize pixels to [0,1] internally.
The baseline image-only model remains available separately.

Every 50 ms control tick normalizes the **three current action scores** using
softmax and chooses argmax. There is no vote or maximum over twenty different
moments, no one-second wait, and no claim that a softmax score is calibrated
driving confidence. Repeated decisions may retain the same held pedal. For
PPO learning, the network also supports categorical action sampling,
log probabilities, entropy, and values; always taking argmax during collection
would remove that intended exploration.

## Timing and input contracts

The committed configuration is [hcr-realtime.json](../configs/hcr-realtime.json):

- Capture target: 30 fresh source frames per second.
- Control target: 20 ticks per second (50 ms).
- History: four frames, spanning approximately 100 ms at steady 30 Hz.
- Newest-frame age limit before inference: 50 ms.
- Maximum source-image age at dispatch/command expiry: 100 ms.
- History gaps over 75 ms clear the stack and restart its warmup.

These are requested rates and guard limits, not a real-time OS guarantee.

`realtime.py` provides an independent capture worker and control scheduler.
The mailbox retains a single prepared observation and four scene-history
frames; it does not queue an unlimited backlog. Warmup waits for four real
captures. Invalid gameplay, a new episode, or a large timing gap discards old
history. Timestamps and sequence IDs must increase within an episode; source
timestamps must be mapped into the host monotonic clock. Receipt time must not
be passed off as the creation time of an old image.

The controller checks age before inference and again before dispatch, releases
on stale/invalid data, and never extends an action based on a repeated source
frame. Missed deadlines are skipped, rather than sending catch-up bursts.
The setup is an acting diagnostic: it has no optimizer or gameplay trainer.
The separate `ppo.py` learner performs clipped updates on supplied rollouts;
it does not turn this deterministic controller into a training collector.

`ExpiringControlSink` preserves held state across repeated actions and has an
independent expiry thread. It attempts release on errors and shutdown, including
when an input command may have succeeded before its acknowledgement failed.
Its dispatch callback must be a fast, acknowledged held-state operation.
Blocking longpresses are incompatible. A hung device connection can prevent
host-side release, so a real backend still needs a device-side failsafe and
measured switching/release behavior. Successful host dispatch is not proof of
when the game actually applied the input.

## Run the offline setup check

```bash
.venv/bin/python -m dawn_rl.realtime_check \
  --config configs/hcr-realtime.json \
  --output-dir artifacts/hud-check-001 \
  --device all --duration 10 \
  --frame artifacts/hcr1/gas-1000.png
```

Use a new output directory. Omit `--frame` to use synthetic pixels, which allows
the check to run on a fresh clone without local game screenshots. The optional
dependency is installed with `pip install -e '.[test,rl]'`. `--device auto`
selects MPS when available; `all` checks CPU and MPS sequentially.

The command creates:

- `untrained-hud-policy.pt`: randomly initialized network weights with a
  distinct model type and observation schema. The loader rejects image-only
  checkpoints.
- `setup.json`: exact timing and HUD geometry. Keep this sidecar with the
  checkpoint; crop coordinates are not encoded in the neural network.
- `report.json`: timestamps, action probabilities, simulated input changes,
  measured offline rates, gradient checks, and live-readiness exclusions.

It checks identical CPU predictions after checkpoint reload and finite nonzero
gradients through every branch on disposable model copies. **It executes zero
optimizer steps and does not learn gameplay.** All controls go to an in-memory
recording callback; no game is opened or driven.

The source repeats one image and synthesizes capture timestamps. Thus measured
rates validate memory preprocessing, scheduling, and inference only. They do
not validate distinct game frames, game-motion perception, emulator capture
latency, physical pedal timings, or gameplay quality. `offline_timing_check_passed`
requires rates within 10% below target and no unexpected skips. The report
always leaves `live_ready` false. A failed offline timing check returns exit 2.

## Verified setup and remaining live work

On 2026-11-20, CPU and MPS each passed a ten-second offline run using the saved
HCR screenshot. The model remained untrained. Live verification was attempted,
but the device tool first reported emulator exit code 1, and after its suggested
manual diagnostic it could not find the emulator under its legacy name. Further
device interaction was stopped. The diagnostic emulator process was stopped
afterwards. The AVD has since been renamed `hcr1` to match the HCR1 package.
On the later recovery attempt, rediscovering its running ID `emulator-5554`
allowed the device tools to attach. HCR1 was restored from verified archived
splits after an invalidated quick-boot snapshot, and its launch was verified.
Device access is now restored; live 30 FPS capture and persistent 20 Hz input
remain unverified.

Before any unattended gameplay training:

1. Implement/verify a continuous source with real capture timestamps through
   the device integration. Do not relabel replay FPS as device FPS.
2. Implement/verify persistent device input, clean switching, and independent
   release on stale input, inference stalls, errors, and process loss.
3. Measure sustained source FPS, tick jitter, image age, and capture-to-effective
   input delay during gameplay, including hills and landings.
4. Validate screen-state/terminal detection, rewards, HUD layout, and repeatable
   resets. A `gameplay=True` flag is an interface contract, not a classifier.
5. Connect the implemented PPO learner to a live sampling collector with a
   defined timing protocol. Learning updates must not leave a real-time game
   running unobserved with held controls.

Gameplay training is authorized once these live gates pass. The optional
`episode_review.py` adapter accepts measured episode summaries and up to four
saved images through the existing Parsewave/Pi route. Its output is advisory
text; it cannot change actions, rewards, hyperparameters, or weights. Halt the
game and release pedals before updates or LLM review.

This setup starts no gameplay training and exposes no CLI that silently
substitutes the slow recorder for the required live backend.
