# Continuous HCR1 capture and control

`emulator_stream.py` now implements a concrete Android Emulator gRPC backend:
one persistent raw RGB stream, persistent held touch, a process-isolated bridge,
and an independent release guardian. `live_env.py` connects that transport to
race perception, rewards, lifecycle control, and the PPO collector.

**Live integration is still a separate requirement.** The currently bound
`agent-device` 0.21.36 runtime has no realtime operation through which to host
this backend. No managed runtime has been modified, no session credentials are
discovered, and no direct connection is silently opened by the local `check`
command. The owning device integration must explicitly provide the endpoint and
its authorization. Fake-service tests establish wire/implementation behavior;
they do not establish actual HCR1 30 FPS capture or 20 Hz input.

See [live-training.md](live-training.md) for configuration, calibration,
validation, bounded training, checkpointing, and monitoring commands.

## Implemented data path

```text
session-owned Android Emulator gRPC endpoint
  streamScreenshot(ImageFormat RGB888)
             ↓
spawned bridge: drain complete messages continuously
             ↓
one coherent latest-frame shared-memory slot
             ↓
30 Hz RaceCapture worker: state + travelled distance + image history
             ↓
4 scene frames, newest-frame fuel and RPM crops
             ↓
20 Hz categorical policy sample, frozen during the rollout
             ↓
bridge held-pedal state with source-bound expiry
             ↓
sendTouch over persistent gRPC channel; scheduling acknowledgement
             ↓
observed next frame / reward → chronological PPO transition
```

The source may render faster than 30 FPS. Its reader drains continuously and
replaces superseded complete frames; the 30 Hz observation worker never consumes
an unbounded old-frame FIFO. Conversely, repeated consumption of one frame is
not counted as new capture. Source sequence gaps are recorded rather than
invented away. A static menu is not a sustained gameplay-rate test.

The bridge writes a complete decoded image and its metadata under a bounded
shared-memory lock. The consumer copies one coherent frame; it cannot combine
scene pixels from one message with HUD pixels from another. This shared-memory
slot is owned by our bridge/consumer and differs from the emulator's optional
`MMAP` capture mode, which is not used.

The initial stream configuration requests 1200×540 RGB888 from the original
2400×1080 display. That is 1,944,000 bytes per frame, or 58.32 MB/s at 30 FPS,
excluding protocol overhead and copies. This is a calculated payload budget,
not measured throughput. Touch coordinates remain in the original display
space. Explicit candidate 1200×540 HUD geometry is:

```json
{
  "screen_width": 1200,
  "screen_height": 540,
  "fuel_roi": [170, 6, 314, 39],
  "rpm_roi": [460, 400, 615, 538]
}
```

Orientation, row order, display selection, and every crop require comparison
against actual streamed output. `FrameDecoder` checks RGB888, complete byte
length, fixed geometry/display, stable rotation, increasing sequence IDs, and
increasing source timestamps. It performs the explicitly configured row flip;
it does not guess from image contents. The checked-in bottom-up setting follows
the installed protocol and still needs runtime verification.

## Protocol and provenance

The backend uses the wire-compatible subset in `dawn_rl.emulator_proto`:

- `streamScreenshot(ImageFormat)` supplies raw image bytes, source `timestampUs`,
  sequence `seq`, geometry, display, and rotation.
- `sendTouch(TouchEvent)` runs over a persistent channel with bounded RPC
  deadlines. No per-decision CLI process or bounded driving long-press is used.
- Touch identifiers persist across repeated held states until released with
  zero pressure. Accelerator and brake have different identifiers; menu taps
  use a separate identifier and are confined to lifecycle operations.

`timestampUs` is the emulator's estimate of image-generation time before
copy/transformation. `SameHostClockMapper` converts the local source's Unix
clock to host monotonic time using bracketed measurements and an explicit
uncertainty allowance. Receipt time is separate. Clock steps, reversed source
timestamps, or unsupported source geometry fail the stream. The default 2 ms
source uncertainty is a configured assumption requiring validation, not a
measurement of emulator timestamp accuracy. Remote clocks are not supported by
this same-host mapper.

Each action carries its source sequence and deadline. The bridge verifies the
sequence against observed source provenance, rejects old/out-of-order or expired
commands, and never trusts a caller-supplied arbitrary freshness timestamp.
The source-bound lease expires at most 100 ms after the relevant capture.
The environment additionally verifies that the previous held lease remains
valid until replacement acknowledgement and that the outcome frame was captured
after command scheduling. It aborts a rollout on an expired lease or missed
control boundary rather than attributing a coast interval to the sampled pedal.

The emulator's RPC acknowledgement establishes **input scheduling**, not the
instant Android or HCR1 applies input. Logs therefore distinguish
`scheduled_at` from `effective_input_at`; the latter remains unavailable without
separate evidence. Source-to-scheduling latency must not be reported as measured
capture-to-effective-input latency.

## Release and failure behavior

The bridge has a dedicated command/lease loop independent of model inference.
The frame reader can continue draining while the learner works, and stale held
commands expire even when the learner stalls. Learner disappearance/pipe closure
also requests unconditional release. A separate guardian process observes bridge
heartbeats, owns its own bounded control RPC connection, and attempts release if
the bridge dies or stalls. Loss of the guardian causes the bridge to fail closed.
Input uncertainty after a lost acknowledgement also triggers unconditional
release rather than assuming the failed command had no effect.

Local fake-service tests cover continuous wire decoding, coherent latest-frame
publication, held-state continuity, switching, coast/release, invalid provenance,
lease expiry, and process-loss cleanup. The fake is an explicitly synthetic gRPC
service; passing it is not a guarantee about game/guest behavior.

The Android Emulator's own touch timeout is 120 seconds by default; it does not
supply this project's arbitrary 100 ms expiry. Host watchdogs and bounded RPCs
reduce failure exposure while the device remains reachable, but cannot prove
release within 100 ms if the entire host, connection, or emulator fails. A
verified device-side expiry or independent device supervisor would be required
for that stronger guarantee. The implementation does not claim it.

## Race semantics and PPO integration

`race_vision.py` reads labelled travelled-distance glyphs and calibrated screen
patches directly from streamed pixels. Source state is no longer a caller's
unverified `gameplay=True` constant. Unknown screens and unreadable distances
remain explicit. A complete calibration requires all digit labels and required
screen-state evidence, including promotion and bonus popups; terminal
continuation and bonus-dismiss coordinates must be supplied separately.

`live_env.py` runs the start/promotion/pause/restart/bonus-dismiss flow against
observed screen states. It waits for a real race at near-zero distance and four fresh history
frames. Its 30 Hz worker crops scene, fuel, and RPM from synchronized frames;
its 20 Hz step protocol ties held input and measured reward to those frames.
Known terminal overlays may hide the distance; in that case only the configured
terminal penalty is applied and no unobserved progress is added. The live reward
configuration also supports up to four seconds of explicitly deferred progress
while a known gameplay overlay hides distance. Screen confidence and continuous
source cadence must remain valid; the next trusted distance awards accumulated
progress once. This sparse-reward policy is documented in the training guide
and does not reinterpret missing pixels as a zero-distance measurement.

`live_training.py` collects sampled actions, old log probabilities, values,
next-state bootstrap values, rewards, termination/truncation flags, and
source/action metadata from one frozen policy version. A rejected transition
invalidates the pending rollout. Before PPO updates, checkpoint I/O, or full
network telemetry, `halt()` must confirm both pedal release and stopped
(paused/terminal/menu) gameplay. An unconfirmed pause prevents optimization.
The following rollout starts through a new verified reset.

## Supported integration boundary

The installed T3 device instructions require capture and input through the
command returned by `device_open`. That command currently exposes single
screenshots, bounded gestures, and Android recording/export, but no public
continuous frame subscription or held-touch lifecycle. Provider plugins add
device owners; they do not decorate an already-bound Android session with this
missing operation.

The required owning integration must:

1. Host the backend for the already-bound device and supply its explicit
   loopback endpoint and any TLS/authorization material.
2. Own its child-process lifecycle, cancellation, and device-panel session.
3. Expose the continuous source and source-bound held-input operations without
   replacing them with screenshot polling or bounded driving gestures.
4. Retain the difference between scheduling acknowledgement and effective-input
   evidence, and validate release behavior on the actual device.

The Python backend is implemented and testable now. A session-owned runtime
extension is **not** present merely because this repository contains it. Neither
`pip install grpcio` nor launching the CLI can create that integration. The
`check` subcommand is offline; `validate` and `train` are intended only where
that integration has explicitly supplied the endpoint.

## Live acceptance evidence still required

Before claiming the complete path works on HCR1, measure it during actual racing
and repeat resets under the fixed vehicle/stage/game-version configuration:

- Distinct source frame rate, prepared observation rate, and scheduled action
  rate, including gaps and stalls. Target 30 observations/s and 20 decisions/s.
- Source/frame age and action-interval distributions, inference time, and
  source-to-scheduling latency. Keep effective-input timing separate.
- Hold continuity, gas-to-brake transitions, coast, stale data, cancellation,
  policy-process loss, bridge loss, guardian loss, and connection failure.
- Source orientation, same-frame HUD crops, labelled travelled-distance accuracy,
  terminal classification, and repeated return to a new race near 0 m.
- Confirmed pause/release before optimization and observable checkpoint/dashboard
  publication after committed updates.

The CLI's initial gate requires at least 100 valid race transitions, observed
processed observation rate 27–33 Hz, scheduled actions 18–22 Hz, source age at
scheduling p95 below 100 ms, and action-interval p95 below 60 ms. Individual
freshness checks still apply. These aggregate tolerances are not a substitute
for the remaining qualitative/failure verification or a hard real-time guarantee.

## References

- Installed Android Emulator protocol:
  `/opt/homebrew/share/android-commandlinetools/emulator/lib/emulator_controller.proto`.
  Relevant messages/methods: `ImageFormat`, `Image`, `Touch`, `TouchEvent`,
  `streamScreenshot`, and `sendTouch`.
- Installed `agent-device` 0.21.36 public contracts:
  `dist/src/client-port.d.ts`, `provider-device-runtime.d.ts`,
  `gesture-plan-types.d.ts`, and `contract.d.ts`.
- Vendored protocol-subset provenance:
  [`src/dawn_rl/emulator_proto/NOTICE.md`](../src/dawn_rl/emulator_proto/NOTICE.md).
