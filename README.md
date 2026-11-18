<img src="assets/icon.svg" width="64" height="64" alt="">

# dawn-rl

`dawn-rl` is an integration layer for visual-game reinforcement learning. The
active game target is **Hill Climb Racing 1 (HCR1)**: a compact driving policy
holds the accelerator, brake/reverse, or neither for a short action repeat and
learns to maximise forward progress without flipping the vehicle. The earlier
Angry Birds 2 shot environment remains in the package as a regression fixture
for the Parsewave and Android seams.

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

The preflight command checks both Gymnasium contracts, runs one mock Angry
Birds shot and one HCR drive step, maps a shot to calibrated Android
coordinates, and checks settled-frame detection.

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

## Hill Climb Racing 1 environment

The official Play package is `com.fingersoft.hillclimb`, published by
Fingersoft. The emulator setup is pinned to version `1.73.3` (version code
`1022`, target SDK `36`) delivered through the official Google Play channel.
The Android 14 `hcr2` emulator is `emulator-5554` and runs at `2400x1080`
landscape resolution. Keep this version fixed for comparable baselines; the
game's terrain, ads, and control layout can change between releases.

The first environment is deliberately small and deterministic so we can test
the learning loop before collecting expensive screenshots from the device:

```python
from dawn_rl import HCRAction, MockHillClimbEnv

env = MockHillClimbEnv(action_repeat=4)
observation, info = env.reset(seed=7, options={"level_id": "countryside"})
observation, reward, terminated, truncated, info = env.step(HCRAction.ACCELERATE)
```

Each observation has two branches. `telemetry` contains normalized progress,
speed, absolute and signed pitch, pitch velocity, fuel, coins, wheel contact,
and the crash flag. `frame` is an `84x84x3` placeholder in the mock and becomes
the downsampled emulator screenshot in the device backend. The first policy
uses three discrete actions: `COAST`, `ACCELERATE`, and `BRAKE_REVERSE`.
`action_repeat` is the number of short physics ticks represented by one policy
step, and is also the hold interval used by the Android adapter.

The reward is dense forward progress with a small speed bonus. Coasting,
empty fuel, flipping, and timing out are penalized; reaching the configured
distance has a terminal bonus. The real backend will estimate these signals
from consecutive frames and any visible HUD telemetry rather than treating a
UI score as the sole reward.

The Android control seam is `DriveButtonCalibration` plus
`execute_drive_action`. It keeps the fixed emulator coordinates outside the
policy and sends a bounded `agent-device gesture tap --hold-ms` for button
actions. The initial HCR menu has been verified on the emulator. A third-party
ad webview currently intercepts the regular-start button, so the exact
in-game button coordinates remain a calibration gate before live rollouts:

1. Open `com.fingersoft.hillclimb` on the pinned emulator and select the
   Countryside stage.
2. Dismiss the Heavy Rain prompt and reach the driving HUD without entering an
   ad webview.
3. Capture one frame, record the left brake/reverse and right accelerator
   centers, and add them to a local calibration script (never commit device
   coordinates or credentials).
4. Run a coast/accelerate/brake smoke sequence, wait for a settled frame after
   every hold, and save the observations and zero-shot baseline.

The same `HillClimbEnv` contract can then be backed by that transport without
changing the policy or the training code.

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
panel. HCR1 is installed through the official Play delivery path; the emulator
does not expose a normal Play Store UI, and the first live-game run is still
blocked by an ad webview intercepting the regular-start tap. The real-game
gate is therefore a controlled calibration step:

1. Open the pinned HCR1 version and reach one reproducible level without the
   ad webview taking focus.
2. Capture the initial screenshot and validate the HCR observation parser.
3. Execute one calibrated hold for each of coast, accelerate, and brake/reverse;
   capture the settled result after each hold.
4. Reset the level and repeat the same sequence to check determinism.
5. Record the zero-shot baseline before enabling RL updates.
6. Use the same seam for the retained Angry Birds fixture if that experiment
   is resumed later.

Set `DAWN_RL_AGENT_DEVICE` to the exact command path returned by `device_open`
when you connect the real transport. Do not put device coordinates or secrets
in the repository.
