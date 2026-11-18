# HCR1 setup record — 2026-11-18

## Installation

| Field | Verified value |
| --- | --- |
| Game | Hill Climb Racing 1, Fingersoft |
| Package | `com.fingersoft.hillclimb` |
| Installed version | `1.73.3` |
| Version code | `1022` |
| Installer | `com.aurora.store` (Google Play delivery) |
| Android | 14, ARM64 |
| Device | `emulator-5554`, AVD name `hcr2` |
| Landscape frame | `2400x1080` |
| min / target SDK | 32 / 36 |
| Selected setup | Countryside, original Hill Climber, no upgrades purchased |

The AVD retains its older name `hcr2`; the installed package is HCR1.
[Google Play listing](https://play.google.com/store/apps/details?id=com.fingersoft.hillclimb).

The installed base APK and three splits were copied into
`artifacts/hcr1/apks/1.73.3/`. All four are needed for a reinstall; this is not a
standalone universal APK. [The SHA-256 manifest](hcr1-apk-manifest.json) is tracked;
the proprietary APK files remain local and ignored. Do not update the game or
upgrade the vehicle during a baseline/training comparison. Installed-version
verification must be repeated before runs; no automatic update lock is implied.

After checking the archived hashes, restore to the same Android/ABI if necessary:

```bash
adb -s emulator-5554 install-multiple -r artifacts/hcr1/apks/1.73.3/*.apk
```

Use `device_open` and its returned command for app launches, touch input,
screenshots, and settings. ADB is used only for package inspection/install here.

## Start and reset flow

At the observed vehicle menu, Start is around `(1798, 730)`. If the Heavy Rain
promotion appears, select **Start Regular directly** around `(1260, 930)`.
Closing the popup first changes the screen, so a subsequent tap at its former
button location can open the banner ad. Re-inspect after every screen change.

Verified gameplay coordinates at `2400x1080`:

| Control | Centre |
| --- | --- |
| Brake / reverse pedal | `(388, 880)` |
| Gas pedal | `(2140, 880)` |
| Pause | `(2234, 80)` |
| Resume (pause menu) | `(1260, 306)` |
| Restart (pause menu) | `(1260, 470)` |

The local pedal calibration is `artifacts/hcr1/calibration.json`:

```json
{
  "screen_width": 2400,
  "screen_height": 1080,
  "brake_reverse": [388, 880],
  "accelerate": [2140, 880]
}
```

These are observed values for this emulator, not universal coordinates. Recheck
if resolution, orientation, game version, navigation bars, or display scale
changes. The single-action recorder validates dimensions, but does not perform
screen classification or automatic restart.

## Evidence collected

Local screenshots and logs live in ignored `artifacts/hcr1/`:

- `gas-1000.png`: actual gameplay after a one-second gas hold, HUD at 28 m and
  elevated RPM. A 160 ms hold was also dispatched successfully.
- `restart-immediate.png`: restart returned travelled distance to 0 m; captured
  during the transition. A subsequent device screenshot confirmed the pause
  menu at 0 m.
- `paused-calibration.png`: pause menu and visible driving HUD.
- `accelerate-smoke/`, `brake-smoke/`, and `coast-smoke/`: successful CLI
  before/after captures and timing records. Accelerator capture went from 0 m
  to 6 m. Requested intervals were 1000, 1000, and 300 ms, respectively;
  complete capture cycles took about 2.45, 2.44, and 1.39 seconds. These are
  individual observations, not a throughput benchmark.
- `parsewave-smoke.json`: Astra returned accelerate for 400 ms, confidence 0.82,
  gameplay, and travelled distance 28 m. Wall time was 19.465 seconds for one
  request; this is one health check, not a latency benchmark or score baseline.

A low-level control sample is not training data with validated rewards yet.
Frame paths and requested/measured durations are recorded separately to expose
input and screenshot overhead.

## Gates before unattended training

1. Implement a live Gym wrapper with reliable gameplay/paused/menu/terminal
   classification and retryable episode reset. Fail on unexpected ads rather
   than training on their screens. A manual restart was verified, but repeated
   unattended reset determinism has not been established.
2. Validate distance, fuel, and crash extraction against labelled frames and
   return missing values explicitly. The mock's privileged speed, pitch, wheel
   contact, and fuel values must not be treated as real observations.
3. Choose the timing protocol before comparing agents. HCR continues running
   during subprocess, capture, and network latency. A paused planning protocol
   would need identical pause/resume rules for both agents; the pause overlay
   also obscures terrain. A fast local controller can instead use the frontier
   model intermittently as a teacher/planner.
4. Freeze the vehicle, upgrades, stage, version, action durations, and reward
   rules. Measure repeated zero-shot runs, then train a separate lightweight
   policy under the same conditions. Parsewave inference does not give access
   to fine-tune frontier-model weights.

The Gymnasium mock and device recorder validate interfaces. Synthetic completion
rates do not show that a policy can drive the APK, and no HCR training result is
claimed by this setup.
