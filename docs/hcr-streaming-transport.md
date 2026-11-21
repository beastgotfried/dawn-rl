# Continuous HCR1 capture and control

`emulator_stream.py` now implements a concrete Android Emulator gRPC backend:
one persistent raw RGB stream, persistent held touch, a process-isolated bridge,
and an independent release guardian. `live_env.py` connects that transport to
race perception, rewards, lifecycle control, and the PPO collector.

The backend now connects to the actual emulator through an explicitly supplied
native gRPC endpoint. External tools provide continuous streaming and held controls
that the bound interface lacks, without a T3 runtime extension. App launches, inspection screenshots, and menu
clicks remain on the bound device interface. `menu_controls.py` delegates only
those lifecycle clicks through `--menu-command`; driving stays on native gRPC.
The local `check` command still opens no device connection.

Real menu-stream probes reached 48.16 and 44.47 FPS, with 27.93 ms p95 source age
in the latter probe. The initial environment reset reached `0 m` with four
genuine frames, then halted on a stale outcome. A subsequent host-GPU probe
completed 100 scripted accelerator transitions at 29.9992 observations/s and
19.9930 actions/s, reaching `21 m` before confirmed pause/release. Source age at
scheduling p95 was 43.008 ms and action interval p95 was 53.0036 ms. There were
no expired leases or deferred rewards. This is about five seconds of real
transport/environment evidence; it did not include policy inference or PPO
updates and does not establish long-run reliability.

The actual categorical collector subsequently passed a 200-transition live
gate at 30.0009 observations/s and 20.0082 actions/s. A bounded training run
then completed three PPO updates from 384 real transitions, saved policy
version 3, and published updated dashboard weights. Its final 128-step rollout
measured 30.0016 observations/s and 19.9904 actions/s. All training rollouts
used step cutoffs and verified pause/restart; no full terminal episode was
completed in that run. These are bounded live results, not a claim of learned
improvement or unattended reliability. See [the run record](live-training.md#verified-bounded-training-run).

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
native 60 Hz RaceCapture worker: state + distance + history spaced at 30 Hz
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

The current native source targets 60 FPS. Its reader drains continuously and
replaces superseded complete frames. The fresh-head worker processes each
native arrival and selects four genuine scenes spaced about 33 ms apart,
ending at that newest frame. The legacy 30 Hz profile selects source-time slots
with at most 1 ms cadence tolerance. Neither mode consumes an unbounded
old-frame FIFO or emits a catch-up burst. Repeated consumption of one frame is
not counted as new capture. Source sequence gaps are recorded rather than
invented away. A static menu is not a sustained gameplay-rate test.

The bridge writes a complete decoded image and its metadata under a bounded
shared-memory lock. The consumer copies one coherent frame; it cannot combine
scene pixels from one message with HUD pixels from another. This shared-memory
slot is owned by our bridge/consumer and differs from the emulator's optional
`MMAP` capture mode, which is not used.

The host-GPU profile requests a native 1200×540 RGB888 landscape buffer and
preserves that orientation. That is 1,944,000 bytes per frame, or 58.32 MB/s at 30 FPS,
excluding protocol overhead and copies. This is a calculated payload budget,
not measured throughput. Configured touch points remain in 2400×1080 game
coordinates and are transformed into the natural 1080×2400 framebuffer before
native dispatch. The 1200×540 HUD geometry is:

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
increasing source timestamps. Although the installed proto describes bottom-up
pixels, both observed runtime profiles needed top-down rows. Their geometry
and reported orientation differed:

| Observed profile | Native request/buffer | Reported rotation | Decoder quarter-turns |
| --- | --- | --- | --- |
| Host GPU, current live config | 1200×540 | `1` (landscape) | `0` |
| Earlier software-rendered session | 540×1200 | `0` (portrait) | `1` counterclockwise |

The host profile therefore uses `row_order="top_down"`,
`rotate_quarter_turns=0`, and `expected_rotation=1`. The decoder performs
explicit transforms instead of guessing from content. A geometry mismatch
after switching profiles must fail until its configuration is checked. The
sensor-derived rotation field can remain portrait while a landscape-only game
renders sideways; request rotation is output-only and cannot force a different
orientation. These are observations of specific runtime sessions, not a claim
that GPU selection alone determines rotation.

Native touch uses a separate landscape-to-natural coordinate transform,
independent of the decoder's image rotation. With
`touch_rotation_quarter_turns=1`, landscape point `(x, y)` becomes
`(1080 - 1 - y, x)` in the natural framebuffer. Thus accelerator `(2140, 880)`
maps to `(199, 2140)`, and brake `(388, 880)` maps to `(199, 388)`. Bound menu
clicks retain their landscape coordinates because that interface already
handles display orientation.

## Protocol and provenance

The backend uses the wire-compatible subset in `dawn_rl.emulator_proto`:

- `streamScreenshot(ImageFormat)` supplies raw image bytes, source `timestampUs`,
  sequence `seq`, geometry, display, and rotation.
- `sendTouch(TouchEvent)` runs over a persistent channel with bounded RPC
  deadlines. No per-decision CLI process or bounded driving long-press is used.
- Touch identifiers persist across repeated held states until released with
  zero pressure. Accelerator and brake have different identifiers. With
  `--menu-command`, lifecycle clicks use the bound executable instead of the
  native touch RPC; they are outside the 20 Hz driving path.

`timestampUs` is the emulator's estimate of image-generation time before
copy/transformation. `SameHostClockMapper` converts the local source's Unix
clock to host monotonic time using bracketed measurements and an explicit
uncertainty allowance. Receipt time is separate. Clock steps, reversed source
timestamps, or unsupported source geometry fail the stream. The default 2 ms
source uncertainty is a configured assumption requiring validation, not a
measurement of emulator timestamp accuracy. Remote clocks are not supported by
this same-host mapper.

The live CLI starts a new transport and capture history between episodes, after
the previous rollout's halt and metrics have completed. Before replacement,
`reset()` requires a fresh stopped-game observation, a healthy old stream, and
confirmed shutdown of the old bridge and release guard. The new stream gets a
new clock anchor and sequence origin; four new genuine frames are required
before another action. Source timestamps are never rebased during driving.
This avoids accumulating normal host wall-clock slew against one anchor for
the whole training run. The mapper's separate 2 ms offset-change limit remains
unchanged within every stream. Renewal does not retry a failed collection or
extend the original reset deadline.

For stream failures, transport diagnostics now preserve an allowlisted stage
(`receive`, `decode`, or `publish`) and reason, such as `clock_offset_changed`
or `shared_frame_lock_timeout`. RPC failures expose only the gRPC status enum.
Arbitrary exception text and authentication metadata are excluded.
Clock failures additionally retain five finite numeric measurements: anchor
and receipt sample spans, lower and upper offset changes, and anchor age. These
distinguish a narrow sample showing clock movement from a wide sampling interval;
the same rejection can arise from either. Diagnostics do not change the clock
anchor, source timestamps, or rejection thresholds.

Episode renewal cannot prevent an operating-system clock correction during an
episode. Such a correction still fails the stream closed. Recovery requires
discarding the incomplete rollout, preserving the last completed checkpoint,
confirming input release and a fresh stopped state, and validating a fresh stream
before a new run. Worker exit alone does not establish release acknowledgement.

Each action carries its source sequence and deadline. The bridge verifies the
sequence against observed source provenance, rejects old/out-of-order or expired
commands, and never trusts a caller-supplied arbitrary freshness timestamp.
The original 20 Hz profile's source-bound lease expires at most 100 ms after
the relevant capture. The explicit 10 Hz experiment uses a 200 ms ceiling so
its 100 ms held decisions fit without silently renewing from unseen pixels.
Both profiles keep the 40 ms pre-inference input-age limit and the same
independent guardian timeout.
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

The upstream touch implementation records a default 120-second expiry, but
checks expired slots when processing subsequent touch requests. That code does
not establish an independent device timer that releases during complete input
silence, and does not supply this project's short source-bound expiry. Host watchdogs and bounded RPCs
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
frames. Its worker crops scene, fuel, and RPM from synchronized native heads;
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

## Native endpoint and bound lifecycle controls

The emulator and learner run as local processes independently of T3's UI.
The installed `agent-device` interface remains responsible for supported UI
operations; the native endpoint supplies unsupported continuous-frame and
persistent-held-control operations. The bound command returned by `device_open`
is passed explicitly through `--menu-command`, with no command discovery or
per-action CLI process on the driving path.

Launch an owned emulator with an explicit `-grpc` port and `-grpc-use-token`.
The launcher/session owner supplies the resulting endpoint and bearer metadata
to the backend. Only use the discovery record belonging to that launched PID;
never search unrelated device sessions for credentials. Authorization stays in
a local ignored file or memory and is excluded from saved run configuration.
See [the native launch procedure](live-training.md#launch-the-native-emulator)
for flags and CLI examples.

No T3 source patch is required for this arrangement. The `check` subcommand
remains offline; `validate` and `train` open the explicitly configured native
endpoint and preserve the distinction between scheduled and effective input.

## Live acceptance and remaining verification

The sampled-policy gate and bounded PPO run establish actual racing, cadence,
checkpoint publication, and pause/restart under the current profile. Broader
acceptance still needs longer runs and failure verification under the fixed
vehicle/stage/game-version configuration:

- Distinct source frame rate, prepared observation rate, and scheduled action
  rate, including gaps and stalls. The fresh-head profile targets 60 prepared
  observations/s, roughly 30 Hz temporal spacing within history, and 20 decisions/s.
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
- Upstream natural-framebuffer touch mapping and expiry bookkeeping:
  [TouchEventSender.cpp](https://android.googlesource.com/platform/external/qemu/+/refs/heads/emu-main-dev/android/android-grpc/services/emulator-controller/server/src/android/emulation/control/keyboard/TouchEventSender.cpp).
- Upstream sensor-derived screenshot orientation:
  [EmulatorService.cpp](https://android.googlesource.com/platform/external/qemu/+/refs/heads/emu-main-dev/android/android-grpc/services/emulator-controller/server/src/android/emulation/control/EmulatorService.cpp).
