<img src="assets/icon.svg" width="64" height="64" alt="">

# dawn-rl · Subway Surfers branch

This branch owns the Subway Surfers Android runtime, simulator, perception stack, lane policy, demonstrations, and PPO experiments.

## Run the simulator

```bash
.venv/bin/python -m pytest tests/test_subway_env.py tests/test_subway_dawn_engine.py -q
.venv/bin/python scripts/subway_ppo_diag.py \
  --init scratch --updates 3 --rollout-steps 256 --report-every 1
```

The simulator is offline. It does not start an Android emulator.

## Live runtime

Use `dawn_rl.subway.runner` only with an explicitly configured Android endpoint.
Keep emulator work isolated from the real-time racing branch.

## Branch boundary

- `main` owns Hill Climb Racing real-time racing.
- `subway-surfers` owns this Subway Surfers branch.

Generated traces, screenshots, checkpoints, and emulator logs stay under ignored `artifacts/` paths.
