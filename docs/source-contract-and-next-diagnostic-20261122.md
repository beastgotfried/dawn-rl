# Screenshot timing contract and remaining stability blocker

The final failure contains a real screenshot-source timestamp gap, but the emulator's screenshot protocol does not promise fixed 60 Hz delivery. This narrows what the retained evidence can establish and where the next diagnostic must measure. No application repair, guard change or further native run is admitted by this audit.

## Evidence that changes the next action

The installed Android Emulator package is version **37.2.13, build 16740729**, matching the version recorded in the retained boot log for emulator PID 78260. Its `emulator_controller.proto` describes `streamScreenshot` as driven by new device frames and sensor updates. `ImageFormat` has no requested frame-rate field. The configured `capture_hz=60` and observed average near 60 Hz therefore describe intended/observed operation, not a protocol guarantee that every next frame arrives within 16.7 ms.

The protocol describes `timestampUs` as the emulator's estimated generation time, before copying/transformation. It is not an independently measured GPU presentation timestamp. Its screenshot sequence may skip; contiguous received sequence IDs alone do not establish uninterrupted underlying rendering. The application's clock-mapping checks validate compatible clocks and bounds; they do not independently validate the emulator's pixel-generation estimate.

[Installed package protocol evidence, excerpts and hashes](../artifacts/pipeline-repair-20261122/source-contract-029/installed-protocol.json). The installed protocol was hashed after the run. Although package version matches the retained boot version, no launch-time protocol hash was retained.

The [official service source at revision 5e51202879523d4df1bca8ca6944129ff05df02b](https://android.googlesource.com/platform/external/qemu/+/5e51202879523d4df1bca8ca6944129ff05df02b/android/android-grpc/services/emulator-controller/server/src/android/emulation/control/EmulatorService.cpp#796) corroborates the architecture: it waits for framebuffer/sensor events, calls screenshot capture, then writes the response. The illustrated capture path assigns its Unix timestamp before copying/transformation. Its 125 ms event wait is a cancellation-check bound, not a periodic screenshot schedule.

That source revision belongs to build 16946499, **newer than the installed runtime**. It is an architectural reference, not proof of the binary's exact implementation. A bounded search of two pinned official histories and the named 37-2 release history did not locate build 16740729; no nearby version was substituted.

The retained `owned-stability-boot.log` snapshot contains the matching version line, but zero screenshot-copy timing lines and zero ISO timestamps. It supplies no exact producer correlation for the failed interval. Older diagnostic-boot copy timings cannot be transferred to this workload. Raw logs and authorization contents are not exported.

## What is established and what remains unknown

Run029 stopped after 43 completed updates. Screenshot source IDs 3264→3265 had raw timestamps 76.952 ms apart, exceeding the unchanged 75 ms history limit. Both were recognized gameplay. History invalidation and rejection of the subsequent outcome remain correct under the configured contract. Failed partial samples remain excluded.

The prior independent audit already establishes normal model/visual work near the failure, an outstanding client read, and no recorded GC overlap. The new protocol evidence does **not** identify whether the missing interval originated in the game/renderer, framebuffer notifications, screenshot-service scheduling, prior response backpressure or another producer delay. In particular, client `next()` wait and elapsed-minus-thread-CPU are not sufficient to choose one of those causes.

The stronger statement that the game renderer itself stalled for 76.952 ms is unsupported. The precise statement is that the delivered screenshot-source estimates had that gap. The existing failure reports remain unchanged and valid as reports of a history-guard breach.

## Next measurement required before choosing a repair

The following records must be correlated by source/framebuffer identity and host-monotonic time in the exact runtime build:

| Measurement | Question it resolves |
|---|---|
| Framebuffer notification and event-wait entry/return | Was a frame notification late, or was a waiting service late to resume after an early notification? |
| Screenshot-service entry, timestamp assignment and readback/copy start/end | Did the delay precede screenshot work or occur during copying/transformation? |
| Previous/current reply write start/end or equivalent asynchronous completion | Did an earlier response block later screenshot work? |
| Scheduler events for the same native threads | Was a thread running, blocked or descheduled during the relevant interval? |

These are diagnostic requirements, not claims that corresponding exact-build instrumentation is already implemented. Keep scalar buffers bounded, export after halt and preserve the user's preview. Generic copy logs without frame identity, unrelated host samples, or another unchanged launch would not resolve the ambiguity. A transport substitution or threshold increase is not justified by this audit.

## Completion and blocked audit

| Requirement | Current authoritative evidence | Result |
|---|---|---|
| Successful fault-free two-hour training | [Final window report](self-improvement-window-20261122T141249.md): two failures; known run elapsed 59 min 21 s | Not achieved |
| Improved measured driving | Late within-run distance statistics improved descriptively, with intervening decline; no matched final-policy evaluation | Partial evidence; no causal or monotonic claim |
| Autonomous trajectory/reward review | Retained trajectory diagnoses, completed updates with approved rewards, and [review-routing correction](learning-review-routing-20261122.md) with 22 focused checks and 3 frozen replays | Implemented; does not establish the missing runtime outcome |
| Preserve valid learning and reject failed partials | Policy 307 hash and 25 retained artifact hashes match; 648 failed partial rows excluded | Verified from retained evidence |
| Respect fixed cutoff and stop monitoring | Manifest expired/consumed; trainer, deadline guardian and caffeinate absent; disabled-schedule receipt retained | Verified; no automatic new-window authorization |
| Select a concrete mechanical repair | Raw source gap known; exact producer path/timing unavailable | Blocked on new runtime evidence |

The same expired-window/unresolved-source-gap blocker has persisted through the window-closure turn, the offline review-fix turn and this source-contract audit. Those turns completed useful offline work. With that work complete, the remaining training and stability requirements need external evidence: a newly authorized native diagnostic session and correlated producer timing sufficient to choose a repair. No successful two-hour outcome can be inferred from the offline checks.

[Structured source audit](../artifacts/pipeline-repair-20261122/source-contract-029/audit.json) · [Fresh process and retained-file integrity receipt](../artifacts/pipeline-repair-20261122/source-contract-029/integrity.json)

This audit ran no tests, model inference, device actions, native collection, process signals or launches. It changed no model, reward, PPO, transport, timing configuration, authoritative manifest or closed-window result. The user's preview was untouched.
