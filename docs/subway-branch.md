# Replay one Android encounter

Use `python -m scripts.subway_branch` for one supervised experiment. It starts a new emulator process from a named snapshot. It records a control unless you specify `--execute`. It stops only the process it starts. It does not update the policy.

**Warning:** A snapshot contains private device state. Android can overwrite disks or delete a snapshot after a failed restore. Never point this tool at your usual emulator. Never commit or distribute an AVD, snapshot, log, or game image.

## Prepare a disposable lab

Use a trusted private copy of an **inactive**, offline Android 14 AVD on the same Mac. The tool does not copy an AVD. Use separate files, not links. Check that all disk paths and backing files stay inside the copy. Do not copy a running AVD.

- Use a private directory outside the normal Android registry. Set `LAB` to that directory.
- Put `dawn_branch.avd` and `dawn_branch.ini` under `$LAB/avd/`. Use one absolute `path=` line in the INI file. It must point to the private AVD directory.
- Preserve the disk base files, overlays, and version markers. Set `fastboot.forceColdBoot=no` **before** the first save. Do not change the hardware configuration after the save.
- Reserve console port 5562 and local gRPC port 8562. Stop other controllers. Keep airplane mode on and Wi-Fi off. Use the same game version, display, and cutout calibration for each trial.

For the first save, launch only the prepared private AVD. Use the same host renderer for every restore.

```bash
ANDROID_AVD_HOME="$LAB/avd" /opt/homebrew/share/android-commandlinetools/emulator/emulator \
  -avd dawn_branch -skin 1080x1920 -gpu host -no-audio -no-window -no-metrics \
  -no-boot-anim -no-snapshot-load -no-snapshot-save -port 5562 -grpc 8562 \
  -grpc-use-token -no-sim -wifi-user-mode-options restrict=on -network-user-mode-options restrict=on
```

Verify the AVD name, airplane mode, and absence of routes. Stop if the results differ from `dawn_branch`, `1`, and no routes.

```bash
adb -s emulator-5562 emu avd name
adb -s emulator-5562 shell settings get global airplane_mode_on
adb -s emulator-5562 shell ip route
```

Start a normal run in the lab. Save **before** the decision, with no finger down. Use a new snapshot name. Record the original continuation without swipes. Keep the 540 × 960 RGB reference frames. Shut down the disposable emulator before a replay.

```bash
adb -s emulator-5562 emu avd snapshot save racing2
adb -s emulator-5562 emu avd snapshot list
```

A previous recording cannot supply a missing snapshot. Do not use in-process `snapshot load` on this setup. Android Emulator 37.2.13 crashed in the graphics context cleanup during that test. A fresh process with `-snapshot`, `-force-snapshot-load`, and `-no-snapshot-save` worked.

## Define the case

Each row contains a reference image, earliest and latest host seconds from stream start, maximum mean absolute RGB error, and action. The first two images verify motion. Use one or two decisions. The allowed actions are `left`, `right`, `jump`, `roll`, and `noop`.

Use reference images from this case only. The first two images and the first decision image come from the original approach. A second decision requires an image from the matching first-action continuation. This example uses a left-only trial for that image. Times and tolerances are specific to this case.

```json
{
  "snapshot": "racing2",
  "gates": [
    ["source2/000.jpg", -0.05, 0.50, 12, "observe"],
    ["source2/050.jpg", 1.40, 2.40, 10, "observe"],
    ["source2/123.jpg", 3.70, 4.65, 12, "left"],
    ["left2/178.jpg", 5.64, 6.50, 6, "right"]
  ]
}
```

The tool compares rows 180–629 and columns 50–489 after reduction to 110 × 112. It ignores the score. It rejects stale frames and waits for the gameplay indicator. A missed window stops the trial. A later miss cannot undo an earlier swipe.

## Run and inspect

Use the project Python environment with gRPC and OpenCV. Run from the repository root. Set `CONFIG` to a calibrated 9:16 config. The script uses fixed lab ports and gestures, not the normal controller endpoint.

```bash
PYTHONPATH=src python -m scripts.subway_branch --lab "$LAB" --plan "$LAB/plan.json" \
  --config "$CONFIG" --output "$LAB/control-01"
```

Repeat with new output directories. Check at least three controls for the same approach, obstacle order, motion, and collision. If any diverge, stop. The control checks the first decision but sends no input. It does not expect the scene after an alternative swipe.

```bash
PYTHONPATH=src python -m scripts.subway_branch --lab "$LAB" --plan "$LAB/plan.json" \
  --config "$CONFIG" --output "$LAB/branch-01" --execute
```

`result.json` means the script completed the capture, not that the runner survived. Inspect `frames.jsonl` and the numbered JPEGs. A request and an RPC response do not prove movement. Confirm the lane change and collision from the images. Treat incomplete traces as invalid. Keep all retries of one state in the same case and data split.

## Pilot result

One real 9:16 train encounter supported three control restores and 21 subsequent matched trials. Each of seven plans had three repetitions. All results refer to the tested moments, not every possible action time.

- No input, right, jump, and roll each failed at the first train in all three trials.
- Left passed the train but hit the next wagon in all three trials.
- Left followed by right cleared both obstacles in all six trials. The earlier return showed one visible stumble. The later return showed none in three trials.

The later return came from visual inspection of the earlier trials. This is exploratory evidence, not an independent test of a policy. The lab does not yet select failures, save states, or train from branches automatically.
