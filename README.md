<img src="assets/icon.svg" width="64" height="64" alt="">

# dawn-rl

`dawn-rl` is the first integration layer for a shot-level Angry Birds 2
reinforcement-learning experiment. Astra reads a screenshot and proposes a
shot. A small residual policy learns target selection, angle correction, and
power correction around that proposal.

The policy does not train a local language model. It trains a lightweight
tabular Q-learning agent, so the frontier model stays behind the Parsewave
inference seam and local training stays cheap.

## Install and verify

```bash
python -m pip install -e '.[test]'
pytest
python -m build --wheel --outdir /tmp/dawn-rl-dist
python -m dawn_rl.preflight --output-dir artifacts/preflight
```

The preflight command checks the Gymnasium contract, runs one mock shot, maps a
shot to calibrated Android coordinates, and checks settled-frame detection.

## Run the local RL experiment

The mock environment adds a known Astra bias. This creates a measurable gap
between zero-shot Astra and a learned residual policy before a real APK exists.

```bash
python -m dawn_rl.training \
  --episodes 3000 \
  --eval-episodes 100 \
  --output artifacts/residual_q_policy.json
```

The command prints baseline and trained mean reward, hit rate, and completion
rate. The setup run produced zero-shot mean reward `-2.75` and trained mean
reward about `7.23`, with a `1.0` completion rate on the deterministic mock
levels.

The action grid contains 50 actions: two target indices and five residual
values for angle and power. The residual values are `-1`, `-0.5`, `0`, `0.5`,
and `1`. The environment scales these to twelve degrees and 0.20 power.

## Exercise Parsewave/Astra

The repository client calls the configured local `pi` installation. Credentials
stay outside this repository. The client uses `--no-tools`, `--no-mcp`,
`--no-skills`, `--no-prompt-templates`, and `--no-context-files` for safe JSON
inference. It keeps Pi extensions enabled because the installed extension owns
the Parsewave route.

Create a synthetic frame, then run the live health check:

```bash
python scripts/create_demo_frame.py artifacts/preflight/frame.png
python -m dawn_rl.preflight \
  --output-dir artifacts/preflight \
  --live-parsewave \
  --frame artifacts/preflight/frame.png
```

The verified setup returned a valid Astra proposal through the proxy:

```json
{
  "target_id": "green_target",
  "angle_degrees": 22.0,
  "power": 0.78,
  "ability_time_seconds": 0.9,
  "confidence": 0.96
}
```

The live call is an external health check, not a unit test. If the proxy or
network is unavailable, all local tests and the mock training run still work.

## Android gate

The Android seam lives in `dawn_rl.android`. `SlingCalibration` converts a
validated shot to fixed-screen coordinates. `AgentDeviceTransport` sends the
gesture through the approved `agent-device` session. `DryRunTransport` makes
the seam testable without touching a device. `FrameDifferenceDetector` checks
whether two frames have settled.

The current Android 14 `hcr2` emulator is booted and visible in the Device
panel, but it has no Play Store and no Angry Birds package. The real-game gate
therefore requires a fixed, legally obtained installation or a deterministic
clone:

1. Install one fixed game version on the selected emulator or device.
2. Open one reproducible level and capture its initial screenshot.
3. Send that screenshot to Astra and validate the JSON proposal.
4. Execute one calibrated drag and capture the settled result.
5. Reset the level and repeat the same sequence.
6. Record the zero-shot baseline before enabling RL updates.

Set `DAWN_RL_AGENT_DEVICE` to the exact command path returned by `device_open`
when you connect the real transport. Do not put device coordinates or secrets
in the repository.
