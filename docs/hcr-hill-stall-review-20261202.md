# Run 030: why the car can keep trying at the hill

**The first completed run-030 batch contains a real 518 m hill failure, but it does not yet support changing the active reward.** Behavior policy **307** generated three terminal races with maximum trusted distances **518, 320, and 439 m**, followed by a **388 m rollout-limit truncation**. The update after those observations produced policy **308**. These are stochastic training observations, not matched frozen-policy evaluation or evidence that 308 drove farther.

This document is frozen to the first **7,495,185 bytes / 2,055 lines** of `artifacts/hcr-10hz-030/events.jsonl`, ending with `update_completed` for policy 308. SHA-256: `d5cce47d542fa071b405f143dce7fb6de6894f0ffbeb4043d45be65160de1b2e`. Later appended events are outside this review. [Compact evidence](evidence/hcr-hill-stall-review-20261202.json) includes inspected source/configuration hashes, episode summaries, selected transition rows, crop provenance, and historical source hashes. Its source hashes identify files inspected during this review; the root monitor separately verifies launch/runtime provenance.

The batch submitted **2,048 rows**, but the KL guard stopped optimization after **11 optimizer steps**, with **352 rows directly optimized (17.1875%)** and zero complete epochs. The stopping minibatch approximate KL was **0.031864**; final full-batch exact categorical KL was **0.010109**. These are different measurements. The hill race supplied 655 rows, of which **120** received direct optimizer exposure. Only **16 of the 117 rows** from first reaching 518 m through terminal received direct exposure. All eight stall-charge rows, **646–653**, had zero direct exposure. Their rewards can still influence GAE/return targets of earlier sampled rows; zero direct exposure does not mean zero learning influence. This review does not treat the whole batch as directly trained or infer a causal learning effect from the failure.

## Current hill evidence

The first race reaches **518 m at transition 538**, then records no greater trusted HUD distance for **11.6167 source seconds** before terminal. Fuel falls from **82.72% to 53.68%**; this example does not suggest fuel exhaustion. Tail actions are **67 accelerate, 25 brake/reverse, and 25 coast**.

| Component from first 518 m reading through terminal | Recorded reward |
| --- | ---: |
| Progress, including the arrival metre | +0.1 |
| Refuel | 0 |
| Topple | −0.099995 |
| Stall | −0.035003 |
| Terminal | −5 |

Rewards are additive units, never metres. The distance is a maximum trusted HUD reading, not a fabricated terminal reading. Constant HUD maximum is also **not proof of physical immobility**: the car can move or rock around the slope while the displayed distance stays unchanged. Local wheel/terrain motion and an episode-wide running maximum are different observations.

The current [stall trigger](../src/dawn_rl/visual_reward.py#L534) requires trusted nondeferred distance, an accepted image pitch with **absolute angle at least 80°**, exactly unchanged HUD distance, and continuous source context. Its [three-second grace](../src/dawn_rl/visual_reward.py#L555) starts only while all those conditions hold. A distance change, missing/deferred OCR, lost pose, sub-80° pose, or source break resets the timer. The active [configuration](../configs/hcr-live-10hz-visual-v6-batch-only.json#L111) charges 0.05 reward/second after that grace, capped at 2 per episode. It is a near-vertical stagnation rule, not a general stuck-on-a-hill detector.

The current trace shows why the signal arrives late:

- Rows 608–614 have accepted angles **70.45 → 92.12 → 111.15 → 134.05 → 156.44 → 173.90 → −167.92°**. Topple v2 confirms at row 610; its first charge is row 611, **7.300 seconds** after first reaching 518 m.
- Row **615** has accepted pose **−164.00°**, but raw/trusted distance is absent. `reward_deferred=True` suppresses visual reward and clears both stall and topple evidence. The scene crops omit the HUD, so the exact OCR failure cannot be diagnosed from these images.
- Row 616 starts a fresh upside-down v2 candidate. Subsequent almost-static pitch around −165° cannot supply the new 14° outward excursion required for confirmation, so no further topple cost occurs.
- The restarted stall timer first charges at row **646**, **10.800 seconds** after reaching 518 m. It charges eight rows before terminal; maximum uninterrupted near-vertical stagnation is **3.7001 seconds**.

This agrees with [topple v2](../src/dawn_rl/visual_reward.py#L337), including its resets on missing evidence. The prepared relative-v3 correction preserves incident identity and caps, but still requires fresh confirmation after a gap. It therefore does not, by itself, solve this static overturned post-gap case.

## Retained image inspection

Six PNG hashes were checked against the archive and each image was joined to its exact event timestamp, sequence, epoch, generation, invalidation count, action, pose, and distance. Raw RGB hashes are retained from the manifest, not independently recomputed in this lightweight review.

| Image in collection 0001 | Transition | Observation |
| --- | ---: | --- |
| [Frame 48](../artifacts/hcr-10hz-030/trajectory-evidence/collection-0001/frame-000048.png) | 534 | Nose-up car following the rising slope at 517 m. |
| [Frame 52](../artifacts/hcr-10hz-030/trajectory-evidence/collection-0001/frame-000052.png) | 543 | Shallower orientation at 518 m. |
| [Frame 67](../artifacts/hcr-10hz-030/trajectory-evidence/collection-0001/frame-000067.png) | 583 | Steep nose-up orientation. |
| [Frame 78](../artifacts/hcr-10hz-030/trajectory-evidence/collection-0001/frame-000078.png) | 611 | Rotation beyond vertical toward inversion. |
| [Frame 80](../artifacts/hcr-10hz-030/trajectory-evidence/collection-0001/frame-000080.png) | 616 | Overturned at the trough; wheels above the body, roof/driver near grass. |
| [Frame 94](../artifacts/hcr-10hz-030/trajectory-evidence/collection-0001/frame-000094.png) | 652 | Still overturned shortly before terminal. |

The hill region contains **55 retained frames**. The initial tilt pin completed, but the OCR gap separates evidence segments and overall coverage is incomplete. Images establish visible geometry, not contact forces, wheel slip, traction, engine torque, airborne state, or whether accelerator input caused a rotation.

## Why throttle can persist and what is justified next

Rewards are learning signals, not immediate escape controls. The actor samples one of three actions at each tick through [the categorical distribution](../src/dawn_rl/policy.py#L180). Its [forward inputs](../src/dawn_rl/hud_policy.py#L93) are four scene frames plus current fuel/RPM crops; no explicit stall timer, time without progress, contact state, or recurrent memory is supplied. At 30 Hz, those four scene frames span roughly **100 ms**, not three seconds. Repeated accelerator actions alone do not indicate a stuck action lease.

Historical successful recoveries prevent an indiscriminate stronger penalty from being justified. The [538 m trajectory](517m-trajectory-evidence-20261122.md) rose to 73.42° then recovered to 32.98° within 0.417 seconds. A [frozen general three-second no-progress screen](../artifacts/pipeline-repair-20261122/trajectory-evidence-checks/no-progress-stall-screen-001/assessment.md) would also charge pauses of **3.583, 4.700, and 8.300 seconds at 517, 518, and 520 m**, respectively, despite later progress to 538 m. Those three recoveries incur 0.37916 hypothetical extra reward cost. The [767 m episode belonged to policy 277](../artifacts/pipeline-repair-20261122/trajectory-evidence-checks/main029-final-learning-review/report.md) and recovered after a long 520 m pause. Its 517 m passage has an OCR gap, so it cannot supply missing pixel evidence.

A separate [519 m no-learning canary](../artifacts/pipeline-repair-20261122/trajectory-evidence-checks/hill519-native-review-001/report.md) stayed without a new HUD maximum for 34.400 seconds while fuel fell to zero. Pitch remained −42.22° to +65.36°, with changing positions around the trough and zero stall penalty. That example establishes a limitation of the near-vertical rule; it does not prove a torque ceiling or establish that a general penalty improves driving.

**Disposition: no active revision.** Continue measuring repeated local-motion/no-new-maximum plateaus, OCR and pose continuity, fuel, action sequences, recoveries, and direct optimizer coverage. Any proposed general stagnation cost needs successful-recovery controls and a shared stall-family cap; no blind cost increase. Post-gap inverted-state requalification and explicit progress-history inputs are separate hypotheses, requiring scoped validation and a clean completed-checkpoint boundary. Never charge unknown intervals or conflate image pitch with terrain contact. No source/configuration edit, test, native action, extra capture stream, or training interruption was performed for this documentation review.
