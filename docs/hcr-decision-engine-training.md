# HCR1 decision-engine training plan

## Current diagnosis

The capture path is not the main limit in the clean final race.

- Capture rate is about 60 Hz.
- Control rate is 10 Hz.
- Source sequence gaps are zero in the clean 1,088 m race.
- Native inference takes about 1–2 ms per decision.
- Unknown frames do not reach inference.
- The truck stays at 1,088 m for about 54 seconds.
- The final action tail contains long BRAKE_REVERSE runs.

This pattern shows a decision failure after the truck becomes stuck. It does not show a slow CNN or an unknown-frame failure.

The current checkpoint is visual-only. Its actor receives four frames covering about 100 ms, fuel, and RPM. It does not receive explicit speed, slope, wheel contact, previous action, or long no-progress history.

## Recommended training path

Use a three-stage decision-engine path.

### 1. Add a causal telemetry residual

Keep the visual CNN and policy head frozen at first. Add a zero-initialized telemetry branch with 27 causal features:

- Body angle and angular velocity.
- Fuel and trusted distance validity.
- Forward speed and speed trend.
- Time without progress.
- Previous action and recent action mix.
- Airborne state and wheel clearance.
- Terrain slope below and ahead.
- Pitch error relative to terrain.
- Ground and wheel-contact validity.

The current code supports a lossless visual-only to telemetry checkpoint upgrade. Zero telemetry gives exact policy parity. The current policy-166 event data provides 290 real telemetry rows.

This branch gives the decision engine the state that the current four-frame visual input cannot represent.

### 2. Train with corrective demonstrations

Use DAgger-style data, not only behavior cloning.

Store one record per 10 Hz decision:

- Four exact model frames.
- Causal telemetry vector.
- Policy action.
- Human or expert corrective action.
- Distance, speed, slope, wheel contact, and no-progress time.
- Action receipt, frame age, and source sequence.

Ask the operator or a validated controller to label only difficult states:

- Tall-post approach.
- Low-speed uphill stall.
- Backward slide.
- Wheelie or nose-down rotation.
- Bridge exit.

The first dataset should include successful and failed recovery states. A single successful 1,191 m screenshot is not enough.

Train a small residual branch to match corrective actions. Freeze the visual branch during the first experiment. Use a held-out set of difficult states before live deployment.

### 3. Fine-tune with PPO

Resume PPO only after the residual branch passes offline action and recovery checks.

Use multiple complete episodes per update. Keep one behavior-policy checkpoint for each batch. Reject failed partial rollouts. Preserve the existing freshness, release, and unknown-screen gates.

Compare these policies under matched frozen evaluation:

- Policy 166 visual-only.
- Policy 166 plus telemetry residual.
- Policy 166 plus telemetry residual and DAgger corrections.

Do not change the visual CNN, action meanings, or input lease during this comparison.

## Alternative path

A discrete replay learner, such as QR-DQN or DrQ plus a discrete Q learner, is a valid second option. It can reuse rare recovery states more efficiently than on-policy PPO.

It needs complete observations, action receipts, terminal labels, and a replay split by vehicle, stage, reward version, and policy version. Do not start it before the decision-state dataset exists.

A recurrent PPO or recurrent replay policy is also useful if one second of no-progress context proves necessary. It requires sequence resets and burn-in handling.

## Current feasibility evidence

The policy-166 checkpoint has `telemetry_dim=0`. A lossless offline upgrade to 27 telemetry inputs produces exact zero-telemetry parity:

- Maximum logits difference: `0.0`.
- Maximum value difference: `0.0`.
- Real telemetry anchor rows: `290`.
- Checkpoint SHA-256: `427ecdfd8cb47cd3b31af7f3c032fd99364f824fb2fbf3efab0c8616a39ac923`.

This feasibility check does not train or modify the live checkpoint.

## Next bounded experiment

Create a decision dataset from 20–30 difficult live segments. Label corrective actions for tall-post states. Train only the telemetry residual. Evaluate offline first. Run five frozen live races only if the offline gate passes.

The target is a clean result above 1,191 m with zero inference unknowns. Report model-only and assisted-controller results separately.
