# Trophy Truck on Countryside, 18 December 2026

## Session setup

Use HCR1 1.71.1 on `hcr1` with a 2400 × 1080 display and normal fuel consumption. Verify the vehicle and stage before each session.

For a cold start, add `--landscape` to `scripts/launch_host_emulator.py`. This sets the virtual gravity sensor after boot. An Android app can show a landscape game while the raw emulator stream remains portrait.

Run the probe from the repository root on a stopped screen. Supply the authorization file for the local emulator on port 8554. Use a new output path.

```sh
PYTHONPATH=src .venv/bin/python scripts/prepare_trophy_session.py \
  --authorization-file "$AUTH_FILE" --output artifacts/trophy-session.json
PYTHONPATH=src .venv/bin/python -m dawn_rl.live_cli check --config artifacts/trophy-session.json
```

The landscape profiles expect 1200 × 540 source frames with rotation `1`. The decoder uses zero quarter turns. Native touches still use one quarter turn because the device has a portrait coordinate system. Menu commands use the 2400 × 1080 game coordinates.

The probe reads three consecutive frames without input. It selects a decoder rotation, not a touch rotation. For PPO, pass `--config configs/hcr-live-10hz-trophy-truck-memory.json` to preserve the learner settings. Repeat the probe after an emulator restart or orientation change. Never change rotation during an active race.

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

## Frozen probability matching

Use `evaluate_balanced` for a deterministic evaluation that uses all three PPO action probabilities. Supply the same trainer and live environment as `collect_rollout`.

```python
from dawn_rl.live_training import CollectorConfig, evaluate_balanced

result = evaluate_balanced(trainer, env, CollectorConfig(max_steps=9000, max_episode_seconds=900))
```

The environment also enforces its own episode limit. Set that limit before the race. Keep the frame and lease limits unchanged.

At each decision, the selector adds the model probabilities to the totals for this race. It selects the action with the largest difference between its total and its previous selection count. A new race starts with zero totals and counts. No course rule changes the action.

Report `balanced` separately from argmax and stochastic races. The result contains metrics and transition records, not a PPO batch or new course memory. Each `old_log_probability` describes the model distribution, not the deterministic selector. Do not train on these records.

## Policy 166 with pitch assistance

The game confirms **1,088 m** on attempt 15. The truck overturns on a bridge and runs out of fuel. This is a hybrid result, not a model-only result. Pitch assistance changes 668 of 1,391 commands. It uses the orange body angle, its rate of change and recent measured speed. It does not update the model.

Run the session probe above before a race. Supply the local policy 166 checkpoint and the bound menu command. Use a new output directory.

```sh
PYTHONPATH=src .venv/bin/python scripts/drive_trophy_truck.py \
  --config artifacts/trophy-session.json \
  --checkpoint artifacts/hcr1-trophy-166b/checkpoint-latest.pt \
  --authorization-file "$AUTH_FILE" --menu-command "$MENU_COMMAND" \
  --output artifacts/trophy-race-01
```

The command requires the `fast` extra and Apple BNNS. The profile selects visual inputs younger than 25 ms. The clock mapper subtracts the full 8 ms drift budget from each source timestamp. The 40 ms frame limit and 200 ms action limit remain in force.

The default driver uses pitch assistance. Add `--countryside-assist` to test the experimental bridge controller on this course. It uses wheel position and bridge height to detect a trapped rear wheel. It can reverse briefly before another approach. Missing pose or distance clears its recovery state. Both modes use a frozen visual policy. Do not use the assisted actions as PPO samples.

The local audit is `artifacts/tt-best/audit.csv`. Seven of 15 attempts reach a game result. Two of those fail the stop check before calibration of the new result screens. Eight attempts stop on timing or transport errors. The last race has no expired actions or source sequence gaps. The longest action interval is 169.3 ms. No unknown frame reaches inference. The final trace retains 1,325 of the 1,391 decision frames. All 95 retained unknown frames follow the terminal. The script now logs each inference separately from the bounded capture trace.

The final screenshot is `artifacts/tt-best/15-driver/stopped.png`. The local checkpoint SHA-256 is `427ecdfd8cb47cd3b31af7f3c032fd99364f824fb2fbf3efab0c8616a39ac923`.

## Source interruptions and the hill trial

The game shows 1,191 m in `artifacts/tt-hill/result03.png`. This trial uses an experimental front-wheel contact rule. The driver loses its release acknowledgement before it saves the log. A separate release succeeds. Do not count this result as an uninterrupted run or attribute it to the model alone.

The frozen driver can start a new decision segment after one isolated capture gap. It requires a confirmed release and four new gameplay frames after release. It checks the new distance against the last trusted distance. It awards no progress across the gap. It records interrupted commands under `source_interruptions`, not `actions`. An interrupted run is not a clean benchmark. PPO still discards the entire failed rollout.

`maximum_m` is the maximum observed odometer value, not a score for controlled travel. Each gap records `uncredited_delta_m`. Exclude runs with `uninterrupted=false` from distance comparisons. Check `episode_outcome` for the game outcome before cleanup. A failed cleanup preserves the decision log but does not permit image export.
