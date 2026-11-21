<img src="assets/icon.svg" width="64" height="64" alt="">

# dawn-rl

Visual-game reinforcement-learning infrastructure. The active target is **Hill
Climb Racing 1 (HCR1)** on an Android 14 emulator. A small driving policy will
choose coast, accelerator, or brake/reverse. Frontier-model guidance runs through
the existing Parsewave/Pi connection; it does not require running a local LLM.
Inference access does not train or update Astra's weights.

## Current state

- Official HCR1 `com.fingersoft.hillclimb` version `1.73.3` / code `1022` installed
  on the Android 14 AVD named **`hcr1`**. Originally delivered through Aurora's
  Google Play route; restored from verified local splits on 2026-11-20 and
  launched successfully to the original Hill Climber vehicle menu.
- Countryside gameplay, accelerator/brake/coast capture, pause, and restart to `0 m`
  were verified on the actual game at `2400x1080` landscape before the restore.
  Recheck the baseline stage and controls before the next live run.
- Local APK split archive, SHA-256 manifest, screenshots, and pedal calibration
  saved under ignored `artifacts/hcr1/`.
- Separate deterministic Gymnasium **mock**, calibrated Android controls, a live
  frame/action recorder, and an HCR-specific Parsewave proposal client.
- Astra successfully read a real gameplay frame and returned a validated
  accelerator proposal and `distance_m: 28`.
- A trainable IMPALA-style CNN and small MLP actor–critic are implemented:
  four RGB frames in, three action logits and one value estimate out. The
  untrained starting checkpoint is preserved; a separate live checkpoint now
  contains PPO updates from actual HCR1 transitions.
- The HUD-aware variant adds synchronized fuel and RPM crop encoders. Its
  live path prepares fresh heads from the native 60 Hz stream, preserves
  four scene frames spaced about 1/30 second apart, and samples actions at
  20 Hz with freshness checks.
- A continuous RGB gRPC backend now drains one emulator stream into a coherent
  shared-memory latest-frame slot. A separate bridge owns held pedals and
  action leases; an independent guardian attempts release after bridge loss.
- Calibrated race-state/distance extraction, signed-progress rewards, observed
  start/pause/reset/bonus-dismiss flow, and the live PPO collector/supervisor are implemented
  and connected. The collector freezes its policy during each rollout and
  confirms stopped gameplay before updates, checkpoints, or dashboard export.
- The native backend now connects to the actual emulator through an explicit
  local gRPC endpoint. Continuous streaming and held pedals use that external
  interface; app launches, inspection screenshots, and lifecycle menu clicks
  retain the bound device command. No T3 runtime modification is required.
- Actual categorical-policy validation passed for 200 consecutive transitions:
  30.0009 observations/s, 20.0082 actions/s, 46.9899 ms p95 source age at
  scheduling, and 53.6374 ms p95 action interval. Validation made no updates.
- A bounded real-game run then completed **3 PPO updates from 384 training
  transitions**, with 48 optimizer steps and policy version 3. It saved
  `artifacts/hcr-native-training-001/checkpoint-latest.pt` and published updated
  weights to the live network dashboard. Each 128-step rollout ended in a
  cutoff and verified pause; subsequent rollouts used verified restarts. **This establishes the connected
  training path, not driving improvement or long-run reliability.**

Start with the local configuration check, which opens no device connection:

```bash
.venv/bin/python -m pip install -e '.[test,rl,streaming]'
.venv/bin/python -m dawn_rl.live_cli check --config configs/hcr-live.json
```

The [live training guide](docs/live-training.md) covers calibration, standalone
emulator launch, explicit endpoint authentication, validation, bounded training,
monitoring, and resume.
The [transport contract](docs/hcr-streaming-transport.md) describes source
provenance, persistent input, and release limits. The earlier screenshot/action
recorder remains a calibration utility and is not used for the training loop.
The Gymnasium mock uses synthetic physics and zero image frames; its rewards
cannot demonstrate actual HCR1 performance.

## IMPALA-CNN + MLP policy

The [network dashboard](docs/network-dashboard.md) maps the model's computation
graph and exposes individual activations, weights, and available gradients.
It can follow opt-in PPO telemetry, or inspect the saved untrained model without
starting training. Run the local viewer with:

```bash
.venv/bin/python -m dawn_rl.dashboard --run-dir artifacts/network-dashboard --port 8765
```

The setup guide includes the archived-frame snapshot command for its initial
data. Missing gradients and training metrics stay explicitly unavailable.

For the newer fuel/RPM model and timed runtime, use:

```bash
.venv/bin/python -m dawn_rl.realtime_check \
  --config configs/hcr-realtime.json --device all --duration 10 \
  --output-dir artifacts/hud-check-001
```

This runs an **offline replay diagnostic**, saves untrained weights and timing
configuration, and performs no gameplay training. It does not establish live
30 FPS capture. Install the optional dependencies below before running it.
Details and remaining live gates are in [hcr-realtime.md](docs/hcr-realtime.md).

Install the optional PyTorch dependencies in the project virtual environment:

```bash
python -m venv .venv
.venv/bin/python -m pip install -e '.[test,rl]'
.venv/bin/python -m dawn_rl.policy_check \
  --output-dir artifacts/policy-check-001 --device all \
  --frame artifacts/hcr1/gas-1000.png
```

This offline check validates the 1,607,124-parameter visual policy, action
sampling, finite gradients and an optimizer update on a disposable copy,
checkpoint loading, and inference timing. It saves an explicitly untrained
checkpoint. It neither drives the emulator nor runs HCR training.

The policy uses a 16/32/32-channel residual CNN, a 256-feature projection, a
128-unit decision MLP, and policy/value heads. Frame history is RGB uint8 at
160×72, stacked chronologically as 12 channels. The HUD-aware model now has a
clipped PPO/GAE learner in `dawn_rl.ppo`, including policy-version checks and
resumable optimizer checkpoints. The connected `live_training.py` collector
and supervisor sample actions from one frozen rollout policy and retain their
log probabilities, rewards, bootstrap values, and action/source receipts.
The separate timed acting diagnostic uses argmax for evaluation only.
See [visual policy setup](docs/visual-policy.md) for the API, input timing rules,
benchmark scope, and how gameplay performance will be evaluated.

## Install and verify

```bash
python -m pip install -e '.[test]'
pytest -q
python -m dawn_rl.preflight --output-dir artifacts/preflight
python -m build --wheel --outdir /tmp/dawn-rl-dist
```

Preflight checks both Gymnasium mocks, HCR coast/accelerate/brake routing, and the
retained shot transport fixture. It never touches a device unless you explicitly
run the separate device recorder. `--live-parsewave` makes an inference request
only; it does not execute the returned proposal.

## HCR mock contract

```python
from dawn_rl import HCRAction, MockHillClimbEnv

env = MockHillClimbEnv(action_repeat=4)
observation, info = env.reset(seed=7, options={"level_id": "countryside"})
observation, reward, terminated, truncated, info = env.step(HCRAction.ACCELERATE)
```

The three actions are `COAST=0`, `ACCELERATE=1`, and `BRAKE_REVERSE=2`.
`action_repeat` counts **synthetic integration ticks**, not Android frames or
milliseconds. A separate `duration_ms` controls real pedal holds.

`telemetry` contains normalized progress, speed, absolute pitch, signed pitch,
pitch velocity, fuel, coins, wheel contact, and crash status. `frame` is an
`84x84x3` zero-filled placeholder. This telemetry is generated by the toy model;
no game-memory reader or validated image extractor currently supplies it.

Mock reward is signed forward displacement, a goal bonus, and crash, fuel-empty,
or timeout penalties. Reverse movement reduces progress. Goal/crash/fuel empty
terminate; a time limit truncates. Every completed episode requires `reset()`.
Mock fuel decreases by `0.0018` units per executed synthetic integration tick,
equally during coasting, acceleration, and braking. This represents depletion
over elapsed ticks; the coefficient is not a calibrated real-game fuel rate.
The short default targets are synthetic units, not metres in the actual game.

## Real device control

Open the Android emulator with the Device tools, and use the exact bound
`agent-device` path returned by `device_open`:

```bash
export DAWN_RL_AGENT_DEVICE='/absolute/path/returned/by/device_open/agent-device'
"$DAWN_RL_AGENT_DEVICE" open com.fingersoft.hillclimb
```

Use the game's UI to reach **unpaused gameplay** first. With the local
calibration from this setup, capture one action:

```bash
python -m dawn_rl.hcr_device \
  --live \
  --calibration artifacts/hcr1/calibration.json \
  --output-dir artifacts/hcr1/sample-001 \
  --action accelerate \
  --duration-ms 300
```

The output directory must be new. The recorder checks screenshot dimensions
against calibration before input, then saves before/after frames and action
timing. `--live` selects device operation; this is a calibration tool, not an
unattended policy. The caller must verify gameplay is visible and handle menus,
pause, ads, and terminal screens. Dimensions alone cannot identify the screen.

`AgentDeviceTransport` holds a single pedal with `longpress x y durationMs`.
Coast waits for the requested interval without touching the screen. Command and
screenshot overhead add live game time; holds are not frame-exact steps. Never
wait for physics to settle between driving actions: the vehicle keeps moving.

## Parsewave HCR inference

Use an actual saved HCR screenshot:

```bash
python -m dawn_rl.preflight \
  --output-dir artifacts/preflight \
  --live-parsewave --game hcr1 \
  --frame artifacts/hcr1/gas-1000.png
```

Or call the adapter directly:

```python
from dawn_rl import PiParsewaveHCRClient

proposal = PiParsewaveHCRClient().propose("artifacts/hcr1/gas-1000.png")
print(proposal.to_dict())
```

The validated output contains `action`, `duration_ms` (100–1000), `confidence`,
`game_state`, and nullable `distance_m`. The prompt distinguishes travelled
metres from the fuel HUD's distance-to-can value. Unknown values remain null.
Paused, menu, terminal, and unknown frames cannot yield executable commands.
Even a gameplay classification is not a freshness check: the game can move
while inference is running, so do not blindly execute a delayed proposal.

The local `pi` installation owns credentials. Calls disable tools, MCP, skills,
prompt templates, and context files while retaining the existing Parsewave
extension. Credentials, APKs, screenshots, and device-session paths stay local.

## Retained Angry Birds fixture

The earlier `MockAngryBirdsEnv`, shot proposals, and tabular residual Q-learning
code remain regression fixtures. The command below **only trains that mock**;
it is not an HCR trainer and does not update Astra weights:

```bash
python -m dawn_rl.training \
  --episodes 3000 --eval-episodes 100 \
  --output artifacts/residual_q_policy.json
```

For its external model check, use `--game angry-birds` with an appropriate image.
