# Subway episode library

The native `train` command accepts `--experience-dir PATH`. Without the option, the trainer does not create an episode library. Use a separate directory for each experiment. Keep these files out of the [promotion benchmark](subway-promotion.md).

The trainer saves a compressed `episode-<id>.npz` at the end of each episode, before it moves the crash penalty or trims the tail. It publishes only a completed file. A repeat with identical evidence leaves the original intact. Conflicting evidence for the same frames and actions stops the write.

## Read one episode

```python
from pathlib import Path
from dawn_rl.subway.experience import load_episode, survival_targets, SURVIVAL_HORIZONS_SECONDS

episode = load_episode(next(Path("artifacts/subway-experience").glob("episode-*.npz")))
labels = survival_targets(
    episode["observation_times_seconds"],
    episode["final_elapsed_seconds"],
    confirmed_failure=episode["failure_confirmed"],
)
print(SURVIVAL_HORIZONS_SECONDS, labels.shape, episode["start_context"])
```

Each row contains the observation before one requested action. `screens[t + 1]` gives the next stack except at the last step. Use `final_next_screen` for that step. `observation_times_seconds` uses host frame receipt times relative to the first observation, not device render times.

- `requested_actions` records the request, not proof that the game executed the swipe.
- `rewards_before_crash_attribution` does not include the backdated crash penalty. Use `--save-rollouts` separately for the exact PPO batch.
- `on_roof`, `ramp_visible` and `roof_gap_depth` come from the detector. They are not human annotations.
- `start_context` distinguishes navigation via results from an unverified start. It does not certify a fresh seed.
- `failure_confirmed` indicates a revive or results screen at the observation boundary. This does not identify the precise time of impact.

## Targets

The columns represent 0.5, 1, 3, 5, 10 and 20 seconds. The helper uses elapsed time, not an assumed frame rate.

- `1`: Observation continues beyond the horizon.
- `0`: A confirmed failure occurs at or before the horizon.
- `-1`: The episode stops at or before the horizon without a confirmed failure. Exclude this label from the loss.

These labels describe the observed trajectory. They do not predict outcomes for alternative actions. Keep a complete episode in one data split. Do not mix archived data into fresh on-policy PPO batches.
