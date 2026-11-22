# Native 519 m trajectory review

The upgraded Hill Climber reached 519 m, then produced no new trusted or raw HUD distance for **34.400 seconds** before a genuine terminal outcome. Fuel fell from **76.47% to zero**. The retained images show repeated changing positions near a trough and a recoverable nose-up climb, not a sustained vertical topple. This single no-learning episode does not establish a vehicle power limit or justify another reward revision.

The completed canary used policy **244**, collected **904 transitions**, and performed **zero optimizer updates**. Initial and final counters are identical. Native collection passed and halt was confirmed. The generic terminal report does not distinguish an out-of-fuel heading; exhaustion is consistent with fuel readings but is not independently read from a retained terminal image.

## Plateau and reward alignment

| Measure | Evidence |
|---|---|
| Transition interval | 559–903 inclusive; 345 rows |
| No-new-distance interval | 34.399858 source seconds |
| Trusted/raw distance | Every available reading is 519 m |
| Fuel | 0.764706 → 0.000000 |
| Actions | 166 coast; 93 accelerate; 86 brake/reverse |
| Pitch range | −42.222° to +65.357° |
| Plateau costs | Stall 0; topple 0; terminal −5 |
| Plateau progress/refuel | +0.1 on first arrival; refuel 0 |

Whole-episode rewards are progress +51.9, terminal −5, refuel +5, stall 0 and topple −0.049791. These are reward components, not interchangeable measures of metres. The topple cost was incurred earlier.

## Retained visual evidence

| PNG | Row | Pitch | Observed image geometry |
|---|---:|---:|---|
| [frame-000066.png](../../native-10hz-evidence-001/trajectory-evidence/collection-0001/frame-000066.png) | 595 | -16.116° | Car points nose-down along a descending grassy contour toward a trough and rising hill to the right. |
| [frame-000074.png](../../native-10hz-evidence-001/trajectory-evidence/collection-0001/frame-000074.png) | 615 | 55.204° | Car is nose-up from the trough toward the rising slope. Rear wheel is visually near the trough surface; front wheel is visibly above nearby grass. Gray particles are visible near the wheels. |
| [frame-000076.png](../../native-10hz-evidence-001/trajectory-evidence/collection-0001/frame-000076.png) | 620 | 15.798° | Body angle has recovered toward a shallower angle while the car is visually over the rising slope. Gray particles are visible near the wheels. |
| [frame-000132.png](../../native-10hz-evidence-001/trajectory-evidence/collection-0001/frame-000132.png) | 763 | 1.790° | Car is approximately horizontal near the trough, with the slope rising to the right. |
| [frame-000160.png](../../native-10hz-evidence-001/trajectory-evidence/collection-0001/frame-000160.png) | 835 | -22.947° | Car is nose-down near the trough, front wheel close to grass; it is not vertical. Gray particles are visible near the wheels. |
| [frame-000185.png](../../native-10hz-evidence-001/trajectory-evidence/collection-0001/frame-000185.png) | 901 | -20.364° | Car is nose-down near the trough immediately before the terminal outcome; aligned scalar fuel reading is zero. |

The first eligible pin triggered at row 615, +55.204°. The pitch peaked at +65.357° on row 616, fell below 45° by row 618, and was +15.798° about **0.517 seconds** after the trigger. A warning angle alone would therefore label a recoverable climb. The earlier fixed-angle candidate remains rejected because it also penalized a successful upgraded 538 m trajectory.

Gray particles appear in three inspected crops. Their identity, setting state and causal effect are not established by these images. Pixel geometry does not measure contact force, traction, airborne state or whether the accelerator caused rotation. Constant HUD distance does not prove the car was physically stationary; image positions change near the trough.

## Coverage and verification

All **70** retained region-2 PNG hashes match the archive, and every retained metadata row matches its transition timestamp, source sequence, epoch, generation, invalidations, distance, pitch and action. Region 2 spans 500–550 m; all retained region-2 frames happen to read 519 m. The archive retains **16 pinned frames plus 54 rolling-tail frames** from 144 sampled region-2 frames; **74 were evicted**. Sampling is approximately 5 Hz with an allowed first-trigger override. The pinned window elapsed without capacity truncation, but global coverage is explicitly incomplete. The exact unscaled crop is (64,90)–(600,386) from 1200×540, excluding the HUD and some scene context. Source and image hashes are in `evidence.json`; raw RGB was not decoded again during this lightweight review.

## Conditional reward hypothesis

The current stall grace is **already 3 seconds**. Its near-vertical condition never becomes true here, so it does not address this pattern. If main training repeats the same no-new-distance/fuel-exhaustion pattern, screen a small bounded cost after three seconds without new trusted distance, independent of near-vertical posture. Share the existing stall cap, avoid double charging, and reset on progress, missing/deferred measurements or source-context breaks.

This is a replay hypothesis, **not an admitted change**. First quantify charges against the successful upgraded 538 m trajectory and useful slow recoveries/backing-up sequences. Do not add action-specific penalties, speed/upright bonuses or a blanket stronger topple cost. Preserve healthy collection and apply any validated revision only at a clean completed-checkpoint boundary with separately reported cohorts.
