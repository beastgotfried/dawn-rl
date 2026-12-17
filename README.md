<img src="assets/icon.svg" width="64" height="64" alt="">

# dawn-rl · real-time racing

This `main` branch owns Hill Climb Racing 1 real-time capture, inference, control, rewards, evaluation, and training infrastructure.

## Scope

- Android 14 HCR1 runtime and calibrated controls.
- Continuous RGB capture with source timestamps.
- Fresh-frame history and bounded action leases.
- HUD, pose, fuel, distance, and trajectory evidence.
- PPO policy training and frozen-checkpoint evaluation.
- Offline mock and pipeline diagnostics.

The `subway-surfers` branch owns the Subway Surfers simulator, Android runtime, perception stack, lane policy, and Subway experiments.

## Offline checks

```bash
.venv/bin/python -m pytest tests/test_hcr.py tests/test_emulator_stream.py tests/test_fast_inference.py -q
.venv/bin/python -m dawn_rl.preflight --output-dir /tmp/dawn-preflight
```

Live HCR work needs an explicitly prepared emulator endpoint. This branch does not boot an emulator automatically.

Generated traces, screenshots, checkpoints, and emulator logs stay under ignored `artifacts/` paths.
