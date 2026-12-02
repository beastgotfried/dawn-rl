# Live HCR1 training pipeline

The repository now contains a continuous emulator transport, calibrated race
perception and rewards, a race lifecycle environment, an on-policy rollout
collector, and a bounded PPO supervisor. These are connected in
`dawn_rl.live_cli`; the training path never substitutes the old individual
screenshot/long-press recorder.

The opt-in December 2026 workflow adds bounded multi-race PPO batches,
immutable checkpoints, relative topple v3, guarded source-ROI padding and
frozen-policy selection. See [the implementation and validation notes](ppo-evaluation-hardening-20261202.md)
and [evaluation protocol](evaluation-protocol.md). Historical live results
below describe their original configurations, not the new candidate profiles.

**Implementation and live validation are separate.** The transport and pipeline
have automated tests against a local fake emulator gRPC service. Those tests can
exercise real subprocesses, streamed protobuf frames, held input, learner
updates, checkpoints, and dashboard telemetry without contacting Android. They
do not establish real HCR1 frame rates, input latency, reward accuracy, reset
reliability, or driving improvement. Separate live evidence now includes a
200-transition categorical-policy validation and a bounded run completing
three PPO updates from 384 actual game transitions. The
[run record below](#verified-bounded-training-run) distinguishes those results
from synthetic tests and from the still-unproven question of driving improvement.

The native backend now connects to the actual emulator through an explicit
local gRPC endpoint. Continuous streaming and held pedals use this external
interface because the bound `agent-device` command lacks those capabilities.
App launches, inspection screenshots, and lifecycle menu clicks still use the
bound command. The CLI's `--menu-command` adapter delegates only those menu
clicks; no command process is launched for each driving decision. No T3 runtime
patch is required.

## Connected components

```text
Session-owned Android Emulator endpoint
  streamScreenshot(RGB888), one continuously drained stream
       ↓
  emulator_stream.py: bridge process + coherent shared-memory latest-frame slot
       ↓                         separate release guardian process
  live_env.py: native 60 Hz fresh heads, four-frame history spaced at 30 Hz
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
replaced, rather than accumulated into an old-frame queue. The current live
profile processes every native arrival, targeting 60 Hz prepared observations.
Each observation uses the newest real head with historical scenes nearest
33, 67, and 100 ms behind it; both HUD crops come from that head. The temporal
history therefore retains approximately 30 Hz spacing while using intervening
native frames for freshness. This avoids discarding a useful native arrival
when a selected 30 Hz frame is missing. The legacy profile still supports
source-timestamp selection at 30 Hz. The collector requests
one sampled action every 50 ms. Repeating an action retains the same pedal
contact. Switching releases the old contact before pressing the new one; coast
releases contacts. Menu taps are used only in the observed start/pause/reset
flow, not to simulate driving holds.

The live profile requires an inference input younger than 40 ms, while the
source-bound action lease remains 100 ms. This reserves more time for inference
and renewal at the next 50 ms control boundary than the generic 50 ms input
limit. It is additional scheduling headroom, not a hard real-time guarantee;
the individual lease and slot checks still stop unsafe collection.

The actor uses a coarse wait followed by sleeps of at most 1 ms during the
last 12 ms before each boundary. A local macOS timer probe found that a single
sleep woke 8.58 ms late at p95, whereas this bounded short-sleep approach woke
0.47 ms late at p95 without busy spinning. Those are isolated host measurements,
not game latency. Per-rollout telemetry records actual wakeup lateness and
action interval tails; freshness and lease checks remain authoritative.

The glyph reader batches exact mask comparisons against its cached template
bank. On 234 archived frames its complete readings matched the prior scalar
implementation exactly; an interleaved offline benchmark reduced vision p95
from 2.06 to 1.41 ms. This preserves labels and acceptance thresholds and does
not independently establish live stability.

A touch RPC receipt means the emulator **scheduled** input. It does not prove
when the game applied that input. The command expiry worker is independent of
the learner process, and a separate guardian attempts release after bridge
heartbeat loss. These are host-level protections with bounded RPC deadlines;
they do not prove a 100 ms release guarantee during host, network, or emulator
failure. See [the transport contract](hcr-streaming-transport.md).

## Model inputs and learning

The current host-GPU profile returns 1200×540 landscape RGB images with
top-down rows and reported rotation `1`. No additional image rotation is
applied. The earlier software-rendered session needed a 540×1200 portrait
request and one counterclockwise quarter-turn instead. Every session must use
its observed profile; the decoder rejects unexpected geometry or rotation.
Configured control coordinates remain in 2400×1080 game space. Native pedal
input applies the inverse landscape transform into the natural 1080×2400
framebuffer, while bound menu clicks retain their game-space coordinates.
All choices are explicit in [`configs/hcr-live.json`](../configs/hcr-live.json)
and explained in [the transport geometry](hcr-streaming-transport.md#implemented-data-path).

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

HCR1 fuel depletion is time-based: coasting does not conserve fuel. The gauge
is a deadline to reach the next refill while maintaining progress and avoiding
a crash. There is no throttle-based fuel-consumption penalty in the live
reward, nor an invented numerical fuel reading. Compare action-frequency
experiments over equal real gameplay time so different step counts do not
confound this deadline. The separate synthetic fixture also depletes fuel on
every integration tick, but its numerical depletion rate is not calibrated to
the Android game.

Fresh-head history requires 100 ms of real elapsed source history. Each older
slot must be within 18 ms of its target and use a distinct, chronological source
frame; missing coverage makes the observation unready. A bounded buffer retains
only downsampled scenes. Transition audits record all four real timestamps and
sequence IDs, including the exact head used for action inference. Model shapes
and weight compatibility are unchanged, but the observation-selection policy
is recorded in each run's configuration and should be fixed for comparisons.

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

Inspect native-stream examples as well: rasterization variants can exceed the
glyph error limit even when a digit is clearly readable. Add only directly
reviewed labels and compare archived readings before installing a new bank.
Keep the confidence thresholds unchanged unless separate evidence justifies
changing them. Gameplay anchors must exclude moving scenery: large coins can
pass behind the pause icon. A verified local alternative uses opaque pause-bar
regions `(1101,26,1114,55)` and `(1118,26,1131,55)` together with the fuel-icon
region `(118,5,153,40)`, at 1200×540. It retains bar-edge contrast and requires
all three patches; the existing overlay precedence still applies.
The results screen also needs stable anchors: its `TOUCH TO CONTINUE` text
blinks, and the postcard's `SHARE` letters show variable image content. The
previous Facebook-plus-SHARE footer template did not generalize to a later
280 m crash result. Explicitly reviewed alternatives pair the fixed gem icon
`(645,164,675,195)` with either the `DRIVER DOWN` heading
`(696,45,918,85)` or `OUT OF FUEL` heading `(709,45,908,85)`, at 1200×540.
Both patches must match the existing 0.055 error limit; neither template uses
the distance, reward counts, changing photograph, or blinking continue label.
These coordinates remain session calibration, not a universal game layout.

For the observed 280 m result, a 12-second native stream contained 262 unknown
classifications among 720 frames with the previous bank. A separate 12-second
stream with the added heading/icon templates classified all 721 frames as
terminal, with no source gaps or overwritten frames. The candidate preserved
existing accepted readings across 546 archived native frames. Removing either
required anchor rejected the added templates. This is scoped evidence for the
reviewed result variants; unseen layouts still require verified calibration.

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
select a revive advertisement. At episode end, `halt()` releases the pedals and
clicks this close button once, then waits for a fresh recognized stopped screen
before allowing the optimizer to run. Repeated revive frames do not confirm
dismissal, and an unknown screen is never tapped. Reset retains the same close
handling for a prompt already present when the environment starts.
Results can be recognized while their counting animation still ignores input.
Reset may retry only the calibrated ordinary-results continuation control,
with at least one second between confirmed post-command observations and at
most five attempts across the reset. The original reset deadline still applies;
unknown frames do not refresh this budget or receive a tap. Revive dismissal
does not use this timed retry.
Hold stage, vehicle, upgrades, game version, and display
layout fixed for the experiment.

A level-bonus celebration can occur while the race continues; it is not itself
a terminal. In the local 400 m investigation, the HUD later announced the next
600 m objective, while the post-result menu had Seasons selected and Countryside
showed 2/2 objectives completed. The exact selection transition was not captured.
Menu recognition checks generic artwork, not the selected course: a valid menu
and a near-zero reset do not establish that the intended course is selected.
After an unlock or course change, inspect and restore Countryside, the original
Hill Climber, and unchanged upgrades, then verify the terminal-to-menu-to-race
route as well as pause/restart. Do not treat changed scenery as training progress.

A separate retained 22 m race frame exposed a gray pause-icon variant missing
from the local template bank. Its fuel anchor and distance OCR still matched;
the bright pause references did not. Additive calibration must use explicitly
reviewed source pixels at the existing threshold, preserve overlay precedence,
and pass archived negative-state checks and native lifecycle checks. A gray
pause icon or an overturned car alone does not establish a terminal or prove
that controls remain effective. Unseen transitions still fail closed.

On a live action, halt, or stream-renewal failure, the environment now retains
up to four immutable source RGB references, limited to 4 MiB per frame. After
successful pedal release and environment cleanup, the CLI exports available
frames and sanitized metadata to `failure-frames/manifest.json` and references
them from `launch-error.json`. Native capture adds no image copy or encoding;
PNG export occurs after cleanup. Evidence-export errors never replace the
original fault, and a failed cleanup does not authorize export.

Use the game's offline play mode for unattended training. In this device
session, the bound interface enabled airplane mode and disabled Wi-Fi and
mobile data before relaunching HCR1. An online interstitial was observed to
change the display layout during a terminal restart and invalidate the native
stream. Unknown layouts still stop collection; the trainer does not click
advertisements or silently accept changed geometry. Verify offline resets in
the stability pilot before relying on a long run.

The current local calibration was built from recorded HCR1 races, including a
scripted run reaching 255 m and observed fuel termination, revive, bonus, and
menu screens. This was setup/calibration driving, not policy training. Across
52 manually reviewed development-validation frames outside the 13 template
source frames, the extractor returned 46 correct readings, six abstentions,
and no wrong accepted readings. These development images were inspected while
tuning templates; they are not an untouched accuracy test set. The local
calibration and game imagery remain ignored artifacts, so a fresh clone needs
its own reviewed calibration. Repeated automatic resets and recognition across
longer native-stream races remain live validation work.

## Launch the native emulator

Use an owned emulator process with an explicit console port and native gRPC
port. For the installed `hcr1` AVD, the host-GPU launch profile is:

```bash
emulator -avd hcr1 -port 5554 -grpc 8554 -grpc-use-token \
  -gpu host -no-snapshot-load -no-audio -no-window -no-metrics -no-boot-anim
```

Use the installed emulator executable's absolute path if it is not on `PATH`.
Do not start a second writable process for an already-running AVD. The training
CLI does not start or discover emulators. `127.0.0.1:8554` in its configuration
must match the explicitly launched local service. Cold boot avoids restoring a
snapshot with a different renderer or orientation profile. The initial AVD had
`hw.gpu.enabled=no` and used software rendering; the explicit host-GPU flag
changes that launch configuration. Inspect the actual startup log and streamed
geometry instead of assuming the renderer or orientation from the AVD name.

The emulator generates a bearer token for `-grpc-use-token`. The session owner
tracks the PID it launched and reads `grpc.token` only from that process's
discovery record, whose path the emulator reports at startup. The discovery
directory on this Mac is `~/Library/Caches/TemporaryItems/avd/running/`; filenames
vary by emulator release. Do not scan unrelated T3 or Android Studio sessions
for credentials. Put the full authorization metadata (`Bearer ` followed by
the token) in a session-local file with mode `0600`, for example
`artifacts/native-session/authorization.txt`. Do not print or commit its contents.
Pass that explicit file to `--authorization-file`; the CLI keeps its contents
out of saved configuration and run output. `--tls-ca-file` is available if the
owned endpoint also uses TLS.

For UI operations in a T3 session, attach the running emulator with
`device_open`, use its returned bound command to open HCR1, and retain that
command's absolute executable path as `DAWN_MENU_COMMAND`. The validation and
training examples below pass that path through `--menu-command`. The adapter
releases pedals before each menu click, uses a bounded subprocess timeout, and
reports a failed click instead of silently continuing the reset flow.

## Validate the native race path

Use a new run directory and the saved untrained HUD checkpoint:

```bash
.venv/bin/python -m dawn_rl.live_cli validate \
  --config configs/hcr-live.json \
  --checkpoint artifacts/hud-realtime-verified/untrained-hud-policy.pt \
  --run-dir artifacts/hcr-live-validation-001 \
  --authorization-file artifacts/native-session/authorization.txt \
  --menu-command "$DAWN_MENU_COMMAND" \
  --device cpu --validation-steps 200
```

`validate` drives a bounded sampled-policy rollout and halts gameplay, but does
not update the optimizer. It records configuration and calibration provenance,
timing, valid transitions, and a `validation.json` result. Its initial gate
requires at least 100 consecutive valid transitions, processed observation rate
within 10% of the configured target (54–66 Hz for fresh heads; 27–33 Hz for the
legacy profile), scheduled action rate of 18–22 Hz, source age at scheduling
p95 below 100 ms, and action interval p95 below 60 ms. Every individual action
also remains subject to the freshness/lease checks; these aggregate thresholds
do not permit stale commands. They are acceptance tolerances around the
configured observation/20 Hz action targets, not a declaration of hard real-time scheduling.

Inspect actual race state, distance readings, resets, timing across hills and
landings, and failure-release behavior. Effective input latency is explicitly
unmeasured unless separately established; scheduling latency must not be
presented as that measurement.

A bounded host-GPU probe completed **100 consecutive scripted accelerator
transitions** over about five seconds. It reset to `0 m`, reached `21 m`,
returned `2.1` progress reward, and confirmed pause/release afterward. It logged
no deferred rewards or expired leases. Measured rates were 29.9992 prepared
observations/s and 19.9930 scheduled actions/s, with 53.0036 ms p95 action
interval, 43.008 ms p95 source age at scheduling, and 24.358 ms p95 observation
publication age. The native source ran around 58–60 FPS. These measurements
verify a short real-game transport/environment run; this scripted probe did
not run policy inference or PPO updates and does not establish long-run reset
or failure reliability. The categorical-policy collector subsequently passed
its own 200-transition gate, detailed below.

## Verified bounded training run

The actual IMPALA categorical-policy collector completed 200 consecutive
validation transitions without optimizer updates. A subsequent bounded live
training run in `artifacts/hcr-native-training-001` completed:

- Three PPO updates from **384 actual training transitions**; validation
  transitions were separate and did not update weights.
- **48 optimizer steps**, reaching **policy version 3**.
- Three 128-step rollout cutoffs, each followed by confirmed pedal release
  and pause. Subsequent rollouts began through verified restarts. These were
  truncated rollouts, not completed terminal episodes.
- **37.36 seconds** in the training phase, excluding the initial validation.
- A resumable `checkpoint-latest.pt` and dashboard `latest.json` reporting
  training mode, updated weights, and policy version 3.

| Measurement | Categorical validation, 200 transitions | Final training rollout, 128 transitions |
| --- | --- | --- |
| Prepared observation rate | 30.0009 Hz | 30.0016 Hz |
| Scheduled action rate | 20.0082 Hz | 19.9904 Hz |
| Source age at scheduling, p95 | 46.9899 ms | 45.5115 ms |
| Action interval, p95 | 53.6374 ms | 52.7671 ms |
| Policy inference, p95 | Not quoted in this record | 4.8803 ms |

The local run directory contains its `status.json`, validation record,
transition/update events, and checkpoints; dashboard output remains in
`artifacts/network-dashboard`. The original untrained checkpoint was used as
input and is preserved. These measurements demonstrate connected real-game
collection, learning, checkpointing, and telemetry within this bounded run.
They do not establish effective game-input latency, long-run reset/failure
reliability, or an improvement in driving ability. Short rollout distances
are noisy and are not an evaluation against the unchanged starting policy.

A longer resumed run in `artifacts/hcr-native-training-002` completed four
additional updates from 2,048 transitions before a fresh-outcome deadline
expired during its next collection. The incomplete rollout was discarded;
policy version 7, 304 cumulative optimizer steps, and 2,432 cumulative training
transitions remain in its latest checkpoint. Inspection confirmed the game was
paused. This exposed the extra frame age caused by an independent host polling
phase, motivating the source-timestamp sampling schedule described above. The
50 ms inference-input and 100 ms action-source limits were unchanged for that
run.

The next resumed run completed two additional 512-transition updates, reaching
policy version 9, 432 cumulative optimizer steps, and 3,456 cumulative training
transitions. It then exhausted its three timing-retry attempts. Four incomplete
rollouts were discarded, with no learner update from their partial transitions.
Lease expiry and missed control slots exposed insufficient renewal headroom
when inference began near the 50 ms input-age limit.

The current live configuration tightens that input limit to 40 ms. A separate
400-transition validation at policy version 9 passed with 30.0001 Hz prepared
observations, 19.9977 Hz scheduled actions, 41.6924 ms p95 source age at
scheduling, and 54.4830 ms p95 action interval. It performed no optimizer
updates. Scheduling includes inference after the input-age check, so scheduled
source age can exceed 40 ms while remaining subject to the 100 ms action limit.
This short gate establishes that the stricter profile can collect valid live
transitions; sustained training must still be monitored.

## Start a bounded run

### Lower action-frequency experiment

The original 20 Hz setup remains in `configs/hcr-live.json`. A separate
`configs/hcr-live-10hz.json` profile keeps native 60 Hz fresh heads and 30 Hz
history spacing while choosing one categorical action every 100 ms. The held
pedal persists between choices; repeated identical choices do not release it.
The initial policy's measured switch rate was roughly 13.5 changes/s, with
74 ms mean completed holds. The 10 Hz experiment targets reduced switching;
improved driving still requires evaluation.

Softmax already normalizes the categorical probabilities. This experiment
changes the decision interval, not the action after sampling: the executed
action and its probability remain aligned for PPO. It does not average votes
and then train against a different sampled action. Fuel still drains with
gameplay time during each held action.

The inference input-age cap remains 40 ms. A 100 ms held decision requires
a longer source-bound lease than the original 50 ms decisions, so this explicit
profile caps its lease at 200 ms (two decision periods). The independent bridge
guardian retains its 50 ms heartbeat timeout. These are separate bounds;
neither claims device-side release during a whole-host failure.

To preserve the original discount horizons in gameplay time when the step
duration doubles, the experiment uses `gamma = 0.99² = 0.9801` and
`gae_lambda = 0.95² = 0.9025`. Resuming a 20 Hz checkpoint requires the explicit
discount-override flag documented by `dawn_rl.live_cli --help`; weights,
optimizer state, and counters are retained, and previous/effective discount
parameters are recorded. Subsequent checkpoints contain the new values.

For a long run that must stop on the first timing failure, set
`--max-collection-retries 0`. Check the live gate at 9–11 decisions/s and
action-interval p95 below 120 ms for this profile. Source age at scheduling
p95 must still remain below 100 ms.

With the native endpoint, owned-session authentication, bound menu command,
and calibration ready:

```bash
.venv/bin/python -m dawn_rl.live_cli train \
  --config configs/hcr-live.json \
  --checkpoint artifacts/hud-realtime-verified/untrained-hud-policy.pt \
  --run-dir artifacts/hcr-live-train-001 \
  --authorization-file artifacts/native-session/authorization.txt \
  --menu-command "$DAWN_MENU_COMMAND" \
  --device cpu --seed 7 \
  --validation-steps 200 --rollout-steps 512 \
  --max-updates 10 --max-transitions 5120 --max-seconds 600 \
  --dashboard-dir artifacts/network-dashboard
```

`train` repeats the live validation gate before the first PPO update. There is no
flag to silently replace failed live collection with mock images or rewards.
The bounds apply to the training invocation after its initial validation;
startup, validation, bounded environment calls, and cleanup add wall time.
In legacy collection, each episode/cutoff is followed by confirmed pause/release,
a PPO update and checkpoint publication. With an explicit `training_batch`,
several stopped/reset segments use unchanged weights before that update; each
segment retains its own terminal/truncation and distance evidence.

During training, an isolated `LiveTimingError` discards the entire pending
rollout (the entire pending batch in batch mode). Only with an explicit positive
retry budget, successful halt/release and an unchanged policy check may the
supervisor reset and retry. `--max-collection-retries` now defaults to zero
additional attempts across the whole invocation, and the wall-time budget
still applies. Rejected input, unknown screen state, invalid reward/provenance,
broken transport, policy mutation, and failed halt do not use this recovery.
Initial validation still fails immediately rather than hiding a missed gate.
`collection_discarded` events and `discarded_rollouts` preserve this evidence;
failed partial transitions never enter learner counters or checkpoints.
Report discard rates when comparing experiments, since timing-dependent
discarding can affect which trajectories reach the learner.

Completed and timing-discarded collections report action counts, switch
fraction, observed run length, and inference p95/p99/max. Switches per second
and completed run durations use acknowledged scheduling timestamps; missing
timestamps remain missing, and the final open action run is excluded from
duration means. These measurements allow evidence-based action-frequency
experiments, but a high switch rate by an exploratory policy alone does not
prove that 20 Hz harms learning. Keep the rate fixed until a controlled
comparison shows a practical benefit. Sleep prevention (for example,
`caffeinate -is -t 14400` on macOS) keeps the host awake; it does not replace
the loop's timing checks.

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
  rollout summaries, discarded timing-failed collections, and optimizer results;
- `checkpoint-initial.pt` and `checkpoint-latest.pt`, published atomically at
  the start of training and after completed updates.

A stationary game is expected while `status.json` says `updating`: controls
have been released and the optimizer is using the completed rollout. The
next collection resets the game. Check the training process and status before
treating an update pause or a finished diagnostic collection as a frozen run.

Each subsequent episode now creates a fresh native stream and perception
history at reset, using the same transport settings and bound menu command.
The previous episode must have a clean confirmed halt, a newly observed
stopped screen, and confirmed worker cleanup. This is planned lifecycle;
a transport or perception failure still aborts rather than reconnecting within
a rollout. Reset retains its original deadline, and image freshness, clock
offset, history-gap, and pedal-lease limits are unchanged. `stream_epoch` in
rollout metrics and decision/outcome audits identifies each stream; sequence
numbers may restart only across episodes. A transition crossing streams is
rejected.

An immediate halt/reset probe exposed a pause-dialog animation that briefly
returned to `unknown` after one recognized paused frame. At a clean released
boundary, renewal now waits through fresh unknown frames within the original
reset deadline. It does not close the old transport, create a new clock
mapping, or send input until a fresh stopped frame is positively recognized.
Active gameplay, revive prompts, stale frames and capture errors still fail.
Three subsequent native pause/reset cycles passed with fresh four-frame
histories, distinct stream epochs and clean worker shutdown.

A stopped-game native probe on 2026-11-21 reproduced a clock-mapping failure
after 300.035 seconds and 18,001 accepted frames: normal host offset drift
crossed the mapper's 2 ms limit. This establishes a long-stream failure mode
without policy inference or driving. The preceding training run's original
exception was discarded by its generic handler, so that historical exception
cannot be conclusively reconstructed. Current reports retain sanitized
stream failure stages and reasons to distinguish clock checks, frame decoding,
shared-slot publication, and gRPC status failures.
The corresponding stopped-game check passed six successive 60-second native
streams (21,606 delivered frames across 361.562 seconds including replacement),
with no source-sequence gaps or consumer overwrites and clean worker shutdowns.
That checks transport renewal; continued driving and PPO updates still require
live monitoring. The scoped transport, environment, collector, CLI, clock, and
menu-adapter regression suite passed 331 tests.

`launch-error.json` also preserves bounded `environment_diagnostics`: the
decision snapshot, the failing snapshot, and the latest 32 frame metadata
records latched before cleanup. These include source timestamps, screen
states, generation, invalidation count, and genuine history-frame count.
They contain no pixels or credentials. Use this trace for a failed action:
aggregate collection timing deliberately stops at the last successful
outcome and can therefore omit the gap that caused the failure.
Episode-stream renewal failures additionally latch a fixed `renewal_stage`
before cleanup so a later release attempt on a closed transport cannot erase
the evidence of the original failing stage.

Halt failures preserve their initial frame, last frame, attempted pause/revive
action and its source frame, plus a fixed `halt_stage` and the bounded trace.
Earlier latched driving failures remain authoritative. If halt also fails
after a collector exception, `launch-error.json` includes a separately
sanitized `collection_failure`: the prior error category, fixed reason code,
collector phase and completed partial-step count. It never exports arbitrary
exception messages or class names. Halt remains fatal, so neither diagnostic
record authorizes training on partial data or retrying an unconfirmed stop.

A short source gap below the discontinuity threshold may temporarily leave
the fresh-head history without four genuine frames. The outcome loop waits
for another head only while gameplay, generation, and invalidation count
remain unchanged. It uses the original control/lease deadline and does not
renew controls, pad the input, or advance reward for an unready snapshot.
Unknown screens, changed generations, and invalidated history still stop
collection. Persistent unreadiness reaches the original timing deadline.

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
  --authorization-file artifacts/native-session/authorization.txt \
  --menu-command "$DAWN_MENU_COMMAND" \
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
