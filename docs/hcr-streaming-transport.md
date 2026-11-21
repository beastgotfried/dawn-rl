# Continuous HCR1 capture and control

The intended implementation uses **one persistent frame stream and one persistent
control connection**, with independent 30 Hz observation and 20 Hz action clocks.
There is no new screenshot process per frame or blocking tap per decision.

**Status, 2026-11-21:** the project has the timed controller and stream-frame
ingestion code. A live device connector and a persistent input implementation
are still missing. The installed bound `agent-device` 0.21.36 interface cannot
expose these operations. No live 30/20 benchmark or gameplay training has run.

## Proposed data path

```text
Android emulator: HCR1 renders frames
             |
session-owned continuous RGB stream with source timestamps
             |
complete-frame receiver: replace old pending frame with newest
             |
30 Hz observation worker
  four chronological scene frames + fuel/RPM from the newest frame
             |
one prepared observation mailbox
             |
20 Hz policy worker: one decision every 50 ms
             |
session-owned control connection: retain / switch / release pedal
             |
HCR1 receives input; physics continues between decisions
```

The game may produce frames more quickly than the observation worker needs.
The receiver must drain continuously and discard superseded complete frames.
It must not accumulate a FIFO of increasingly old images. Conversely, it must
not duplicate a stale frame and call that 30 fresh FPS. The emulator stream is
driven by new display content/sensor events; a static menu is not a useful
gameplay-rate benchmark.

Four frames at 30 Hz span about 100 ms from oldest to newest. Every 50 ms, the
policy reads the latest available observation. The two clocks need not align.
Fuel and RPM are cropped from the same image as the newest scene frame, so
there is no second screenshot request for HUD inputs.

## Preferred emulator backend

The locally shipped `emulator_controller.proto` documents:

- `streamScreenshot(ImageFormat)`: a server stream of images, with source
  `timestampUs` and monotonically increasing, potentially noncontiguous `seq`.
- `RGB888`: complete uncompressed RGB frames; PNG encoding is unnecessary.
- Requested image width and height, preserving display aspect ratio.
- `streamInputEvent(stream InputEvent)`: a persistent client stream of input.
- `sendTouch(TouchEvent)`: an alternative unary operation over a persistent
  gRPC channel, with a scheduling response rather than a new CLI process.
- Touch identifiers that remain active until a zero-pressure event releases
  them. Repeated accelerator choices retain the same contact.

For the first integration, request **1200 × 540 RGB** from the existing
2400 × 1080 display. This is 1,944,000 bytes per frame, or **58.32 MB/s at
30 frames/s**, excluding protocol overhead and copies. That is a calculated
payload budget, not a measured throughput result. The upstream stream may
produce more than 30 frames/s, so transport capacity must account for its
actual source rate. The policy inputs remain 160 × 72 scene images and the
existing fixed-size HUD inputs.

This is image downsampling, not changing Android display geometry. Pedal
coordinates remain in the original display coordinate space. An explicitly
derived, then visually verified, 1200 × 540 crop calibration would be:

```json
{
  "screen_width": 1200,
  "screen_height": 540,
  "fuel_roi": [170, 6, 314, 39],
  "rpm_roi": [460, 400, 615, 538]
}
```

These candidate ROIs have not been verified on a live stream; the active
2400 × 1080 calibration has not been changed. Verify row orientation and
landscape rotation against a bound-device screenshot before using any crop.
The installed proto describes the raw buffer as bottom-up; the receiver makes
row order explicit instead of guessing.

Do not start with shared-memory `MMAP`: the protocol itself warns about tearing.
Complete message-owned RGB bytes give us a coherent source image for scene and
HUD. Shared memory can be considered later with a verified coherent-buffer
protocol. A faster copy of an inconsistent frame is not a useful observation.

## Timestamp and input semantics

`timestampUs` is the emulator's estimate of frame generation time, before image
copying/transformation. Receipt time is separately recorded. For a local
emulator, map the source Unix timestamp into the host monotonic clock with
measured mapping uncertainty; reject incompatible clocks and clock steps.
Do not replace a missing source timestamp with `time.monotonic()` at receipt.
Remote devices need a separately established clock mapping.

Input messages need an increasing command ID, source-frame sequence, episode
generation, pedal state, and a deadline in an explicitly agreed clock domain.
The receiving bridge must reject expired or out-of-order commands. State changes
release the previous pedal before pressing the other, coast releases both, and
repeated actions refresh a lease without releasing and repressing the pedal.

Two limitations of the emulator input API matter:

1. `streamInputEvent` has no per-event acknowledgement. A successful write does
   not prove that Android or the game applied the input. `sendTouch` acknowledges
   scheduling, which also does not establish effective input time. Record these
   as distinct events; measure guest input or a validated game response when
   assessing input latency.
2. Touch expiration is **120 seconds by default**, or `NEVER_EXPIRE`. It is not
   an arbitrary short deadline field. It cannot implement the project's 100 ms
   freshness bound by itself.

The supported device bridge therefore needs an independent short-lease watchdog
which releases controls if the policy stops refreshing them. A watchdog only in
the Python policy process cannot protect against that process dying. A watchdog
in a separate host bridge protects against policy loss, but bridge loss still
needs a device-side release mechanism or independently verified supervisor.
Neither scrcpy nor emulator streaming alone proves that failure behavior. Do
not mark the live sink ready until controller loss and bridge loss are tested.

## The integration gap in this session

T3's active device instructions require capture and input through the command
returned by `device_open`. The installed command provides single screenshots,
bounded gestures, and Android MP4 recording/export. It has no public frame
subscription, held-touch lifecycle, or custom-command plugin hook. Provider
plugins add device owners; they cannot decorate the existing bound Android
session with an additional operation.

The required upstream capability is a **session-owned realtime operation** in
the bound device interface. This is a proposed interface, not an existing
command to run. It must:

1. Own continuous frame and control connections for the already-bound device.
2. Expose complete RGB frames, source timestamps, sequence IDs, geometry, and
   explicit orientation, with bounded buffering on both sides.
3. Accept persistent pedal states and short leases, publish command acceptance
   separately from effective-input evidence, and implement release on failure.
4. Preserve the device panel's session ownership and cancellation lifecycle.

Adding Python `grpcio` or installing scrcpy does not add this missing capability
to the bound command. This project does not modify the managed runtime, read
its credentials, or use a direct device connection to bypass that boundary.

scrcpy is a possible backend for a future supported integration, especially for
a physical Android device: its documented architecture separates video and
control sockets. Its encoding/decoding, timestamp semantics, version-specific
protocol, and release behavior would need their own validation. The emulator's
raw stream is the preferred first candidate on this local machine.

## Implemented project-side pieces

- `realtime.py`: independent clocks, four-frame history, per-tick inference,
  freshness checks, bounded observation storage, and host-side release attempts.
- `stream_frames.py`: complete RGB frame ingestion, explicit row order,
  conservative same-host clock conversion, sequence checks, and a latest-only
  `FrameSource`. It accepts frames from a future integration; it opens no device
  connection and does not implement touch input.
- `ppo.py`: clipped PPO/GAE learner and resumable optimizer checkpoints. This
  consumes correctly collected rollouts; it does not collect game data.
- `episode_review.py`: advisory Parsewave review of completed episodes. The
  caller must halt gameplay/release controls before requesting a review.

No gameplay-state classifier or verified live reward/reset implementation is
provided by these pieces. In particular, the caller's `gameplay=True` flag is
not evidence that a frame shows gameplay. Every reset or intervening invalid
screen must advance/invalidate the observation generation even if the receiver
discards that screen before the 30 Hz consumer reads it.

## Acceptance run before PPO collection

First run a bounded live diagnostic with a verified gameplay state and controls.
Then run sustained measurement across flat driving, hills, landings, and reset:

- Report distinct fresh source FPS, delivered observation rate, action rate,
  and source-sequence gaps. Never count repeated pixels with invented timestamps.
- Report p50/p95/p99 frame age, inference time, tick intervals, scheduling delay,
  and separately measured effective-input delay. Mean FPS alone is insufficient.
- Target 30 observations/s and 20 decisions/s. Require newest-frame age <=50 ms
  before inference, source-frame age <100 ms at dispatch, and log missed slots.
  These are engineering targets, not hard real-time guarantees on macOS.
- Verify hold continuity, gas-to-brake switching, coast, expiry, cancellation,
  inference stalls, disconnected controls, policy death, and bridge death.
- Recheck orientation, same-frame HUD crops, gameplay/terminal recognition,
  distance-based rewards, and restart to the same stage/car state.
- Stop gameplay and release pedals during PPO updates and LLM reviews. Sample
  actions during training from a frozen rollout policy; use argmax for evaluation.

Only evidence from this live diagnostic can establish that the 30/20 path works.
The offline tests establish protocol handling and learner correctness only.

## Primary references inspected

- Installed Android Emulator protocol:
  `/opt/homebrew/share/android-commandlinetools/emulator/lib/emulator_controller.proto`.
  Relevant definitions: `streamScreenshot`, `Image`, `Touch`, `streamInputEvent`.
- Installed `agent-device` 0.21.36 public contracts:
  `dist/src/client-port.d.ts`, `provider-device-runtime.d.ts`,
  `gesture-plan-types.d.ts`, and `contract.d.ts`; Android recording implementation
  `platform-runtime-screen-recording-android-host.js`.
- [scrcpy architecture and protocol](https://github.com/Genymobile/scrcpy/blob/master/doc/develop.md).
