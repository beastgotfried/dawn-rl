# Trophy Truck on Countryside, 18 December 2026

## Session setup

Use HCR1 1.71.1 on `hcr1` with a 2400 × 1080 display and normal fuel consumption. Verify the vehicle and stage before each session.

Run the probe from the repository root on a stopped screen. Supply the authorization file for the local emulator on port 8554. Use a new output path.

```sh
PYTHONPATH=src .venv/bin/python scripts/prepare_trophy_session.py \
  --authorization-file "$AUTH_FILE" --output artifacts/trophy-session.json
PYTHONPATH=src .venv/bin/python -m dawn_rl.live_cli check --config artifacts/trophy-session.json
```

The probe reads three consecutive frames without input. It selects a decoder rotation, not a touch rotation. The source can change between streams. Repeat the probe if the emulator changes orientation. Never change rotation during an active race.

Use the session profile with `dawn_rl.live_cli` and the bound menu command. The source uses MMAP. The input stream uses 10 Hz control and a 200 ms lease. The profile disables the unverified promotion tap.

## Policy 165 diagnostics

The host uses an Apple M5 Pro, macOS 27.0.1 and Python 3.13.15. The diagnostic runner uses Apple BNNS with deterministic actions after ten warmup calls. Each race starts a new stream. The model and optimizer hashes stay constant.

The table lists maximum trusted distances in result order. It excludes interrupted attempts. Race 1 reaches the initial 60 s limit upside down. Later races use a 180 s limit. Race 13 runs out of fuel. The other 13 races end with `DRIVER DOWN`.

| Batch | Distances (m) | Additional attempts |
| --- | --- | --- |
| 1 | 580*, 359, 310, 382, 243 | Source timeout at 59 m. Bonus screen blocks one reset. |
| 2 | 370, 356, 370, 406, 359 | None |
| 3 | 297, 304, 283, 423, 239 | Source timeout at 713 m. |

`*` Time limit, not a game result. The 359 m result precedes a failed stop check. The new calibration recognizes the result and bonus screens. The two timeouts each expire one input lease. The trainer must not use interrupted attempts.

Race 15 has 172 accepted actions. The last visible pedal labels before each action ends match all 172 commands. A terminal before dispatch cancels the last of 173 model decisions. No active screen is unknown. The monitor saves 50 unknown reset frames and 72 unknown halt frames. Two steps defer distance reward. A 71.4 ms source interval coincides with a 155.6 ms action interval. The longest model call takes 1.49 ms.

The final diagnostic profile and the repository calibration have identical templates. Only label descriptions differ. The trial runner rejects promotion taps. The repository profile uses `null` for that control. The monitor records one final stopped frame after the transport metrics snapshot.

Local evidence: `artifacts/hcr1-tt-20261218/` contains `races.csv`, `unknown-index.csv` and `final-pedals.csv`. The index covers 2,897 unknown frames across the 18 attempts. They all occur outside active control. This is a diagnostic sample, not a policy comparison.

## First PPO update

The first training launch discards 141 steps after a time error. The second collection sees two unknown frames at 419 m. It fails the stop check and discards 377 steps. Neither collection changes policy 165. The saved images bracket the unknown frames but do not show their cause.

The original three-second stall rule misses the 580 m bridge stall because accepted pose samples break into short groups. The Trophy Truck profile now requires a measured angle of at least 135° in either direction and unchanged trusted distance for 0.4 s. The cost is one unit per additional second with a two-unit episode cap. Replay changes the stall cost at 580 m from zero to 0.8 units. It changes the cost at 283 m from 0.09 to 2 units. Motion or missing measurements reset the timer.

The next launch passes 100 validation transitions. It collects 290 transitions at 10 Hz with a maximum action interval of 102.7 ms. Policy 165 reaches 411 m during collection. The KL limit stops optimization after 96 distinct rows and three optimizer steps. The new checkpoint is `artifacts/hcr1-trophy-166b/checkpoint-latest.pt`. This rollout has no stall penalty. It does not establish a bridge improvement for policy 166.
