# Frozen-policy HCR evaluation protocol

This protocol measures policies at an immutable checkpoint. It does not update
the learner, compare shaped return with metres, or select a winner from a
single record run.

## The predeclared plan

Create an evaluation plan before opening the native environment. Bind every
candidate checkpoint to its SHA-256. Bind the shared evaluation identity to:

- the evaluation configuration and calibration file hashes;
- hashes of the observation/reward source files;
- course, vehicle and upgrade/settings identity;
- the evaluation action mode (`stochastic` or `deterministic`).

Training intervention metadata—such as the reward revision or learning rate
that produced a checkpoint—is recorded on the candidate but does not replace
the shared evaluation identity. This allows old and new training cohorts to be
tested under one common evaluation setup while keeping their lineage visible.

The default screening design plans **30 attempts per checkpoint per action
mode**, with a balanced, seeded order. Each round randomizes candidate order
and reuses the same declared action RNG seed across candidates; this does not
claim that emulator resets or physics are identical. A native integration must
attest whether an environment reset seed was actually applied.

Each attempt has a wall deadline, 180-second episode cap and 2,048-transition
bound. It gets a fresh checkpoint load and a fresh environment. No attempt is
retried, silently dropped or resumed after cancellation. A mechanical failure,
uncertain cleanup, resource mismatch or learner mutation stops the schedule and
remains in the journal as a failed attempt.

The journal is append-only. A durable `started` record is published before the
attempt; its result is atomically published with no-clobber semantics. The
analysis rejects duplicate/unplanned records, missing earlier attempts, hash
changes, nonfinite values, invalid sequence order, missing cleanup evidence and
tampered digests. Completed attempts require confirmed halt, environment close
and an unchanged model, optimizer, shuffle state and learner-counter
fingerprint. The native integration must still supply finite timeouts for its
own environment calls; a Python wrapper cannot preempt a third-party blocking
call.

Every journal also requires a versioned `execution.json`, including an explicit
`generic` or `native` execution type and a SHA digest of its nonsecret context.
Each start, result, and completion receipt binds that same execution digest.
Native context includes the setup/condition-receipt identity, configured timing
guards, and minimum accepted distance confidence. Deleting the execution record
or changing its context cannot downgrade a native attempt to a generic one.
Analysis independently checks the versioned schemas, outcome/cleanup/count
consistency, and native measurement bounds. All distance samples within a race
must retain one source epoch and strictly increasing source sequences/times.

Budget the schedule before running it. Two candidates × 30 attempts × two
modes is 120 attempts. At the 180-second cap this is **six hours of active
gameplay before reset, load and cleanup overhead**, so the default 7,200-second
wall cap may produce an incomplete, inconclusive screening. Prefer separate
single-mode plans when the budget is limited. Even a single-mode two-policy
plan can require three hours plus overhead in the worst case. The runner never
extends the predeclared wall deadline to fill a sample target.

## What counts as distance

For each completed terminal episode, the primary outcome is the **maximum
trusted measured distance** among accepted transitions. The distance must come
from the audited trusted-distance field and its source sequence/timestamp
evidence. Raw OCR strings, terminal-screen distance, reward totals or a
checkpoint's best-ever counter are never substituted. A terminal with no trusted
distance is an unknown terminal outcome, not zero metres.

A late terminal can replace the final gameplay observation with an unreadable
terminal overlay. The collector therefore preserves `pre_terminal_distance_evidence`
with that gameplay measurement's original confidence, sequence, epoch, timestamp,
and deferral state. Evaluation considers both this measurement and any trusted
terminal outcome, retaining their distinct `pre_terminal`/`outcome` phases. One
accepted action can consequently contain two trusted distance samples; action
counts are not inflated. Incomplete historical visual-reward evidence never
borrows confidence or provenance from the later overlay.

Clock-renewal, episode-time and other truncations are censored attempts. Their
trusted distances can be retained as descriptive evidence, but they do not
enter the terminal-episode median, p10, crossing rates or winner denominator.
Mechanical failures and cancellation are reported separately and never turn
into poor-distance zeros.

## Best-run parameters

The primary metric is the **median of terminal-episode maximum trusted
distance**. Report, for every candidate and action mode:

- number of planned attempts and completed terminal episodes;
- median, p10, maximum and all trusted-distance sample counts;
- rates and Wilson intervals for crossing 410, 500, 520 and 550 m;
- censored count and reason distribution;
- mechanical-failure and cancellation counts/rates;
- episode duration and cleanup/readiness evidence.

The default promotion gates are deliberately conservative:

- all 30 predeclared attempts per candidate/mode completed;
- at least 20 uncensored terminal episodes per candidate/mode;
- at least 80% of attempts terminal and at most 20% censored;
- zero mechanical failures and zero cancellations;
- zero terminal races without a trusted distance; unknown outcomes cannot be
  silently dropped to improve a candidate's median;
- candidate median exceeds the reference by at least 25 m using a
  multiplicity-adjusted bootstrap lower interval;
- candidate p10 is not more than 25 m below the reference;
- no crossing rate at 410/500/520/550 m regresses by more than 10 percentage
  points;
- censoring rate does not regress by more than 5 percentage points.

If any gate lacks evidence, the result is **inconclusive**. The 25 m and
10-point thresholds are screening criteria, not claims about statistical power
or universal superiority. The implementation uses a conservative bootstrap
interval for median and p10 differences and Wilson intervals for crossing
rates. It analyzes stochastic and deterministic modes independently.

The best checkpoint is therefore the one that clears the predeclared practical
gain and reliability gates in the specified mode, with uncertainty accounted
for. A policy with a higher one-off maximum but lower median, lower p10 or more
censoring is not the best run.

## Running and reviewing

The offline command creates and validates plans without device access:

```sh
python3 scripts/evaluate_checkpoints.py plan \
  --candidate policy264=/absolute/policy264.pt \
  --candidate policy307=/absolute/policy307.pt \
  --config /absolute/eval-config.json \
  --calibration /absolute/calibration.json \
  --source-file /absolute/source-file.py \
  --course hill-climber-course-1 --vehicle hill-climber \
  --settings /absolute/vehicle-settings.json \
  --output /absolute/evaluation-plan.json

python3 scripts/evaluate_checkpoints.py check /absolute/evaluation-plan.json
python3 scripts/evaluate_checkpoints.py report /absolute/evaluation-results/
```

The native adapter must provide the `EnvironmentBinding` expected by
`dawn_rl.evaluation.run_evaluation`: the environment, exactly matching identity
and an explicit boolean stating whether its reset seed was applied. The runner
loads a new CPU PPO trainer for each attempt, calls collection with the declared
stochastic/deterministic mode, forbids `update()`, then verifies the complete
learner fingerprint before publishing the result.

For native use, all modules returned by
`dawn_rl.native_evaluation.required_source_files()` must be included in the
plan's source identities. A generic one-file offline plan is insufficient.
`check_native_setup` also verifies that the configuration's calibration path
and hash exactly match the plan. It does not infer a course or vehicle from
pixels.

The explicit native entry point is:

```sh
python3 scripts/run_native_evaluation.py check \
  --plan /absolute/evaluation-plan.json \
  --conditions /absolute/conditions.json \
  --menu-command /absolute/owned-device/agent-device

python3 scripts/run_native_evaluation.py run \
  --plan /absolute/evaluation-plan.json \
  --conditions /absolute/conditions.json \
  --menu-command /absolute/owned-device/agent-device \
  --output /absolute/new-evaluation-results
```

`check` is entirely offline. `run` is the explicit native action; nothing in
plan preparation or report analysis invokes it. The caller must supply the
session-owned bound menu command; the adapter does not discover devices,
credentials or endpoints. Private transport metadata can be supplied through
an optional size-bounded authorization file and is never persisted or printed.
The user preview is not managed or closed by this adapter.

The condition receipt is a separate, hash-bound operator/integration
attestation created after actually observing course, vehicle and settings. It
must be at most 15 minutes old when the run begins, contain one to twenty local
PNG/JPEG/WebP screenshot identities, and match the plan exactly:

```python
from datetime import datetime, timezone
from dawn_rl.evaluation import digest, file_identity, load_plan, publish_once

plan = load_plan('/absolute/evaluation-plan.json', verify_files=True)
receipt = {
    'schema_version': 1,
    'plan_sha256': plan['plan_sha256'],
    'evaluation_identity_sha256': digest(plan['identity']),
    'observed_at_utc': datetime.now(timezone.utc).isoformat(),
    'observer': 'operator-or-owning-integration',
    # These are observed values, not guesses or automatically copied claims.
    'observed_conditions': {
        'course': 'observed-course',
        'vehicle': 'observed-vehicle',
        'settings': {'observed-settings': 'values'},
    },
    'screenshots': [file_identity('/absolute/observed-conditions.png')],
}
receipt['receipt_sha256'] = digest(receipt)
publish_once('/absolute/conditions.json', receipt)
```

This attestation is not automatic visual verification. The adapter verifies its
integrity and initial freshness, not the truth of an operator's description.
Each later attempt rechecks screenshot/receipt bytes without relabeling the
initial observation as fresh. Unexpected changes in the game still require
the owning integration to stop the evaluation.

Each candidate receives deterministic CPU warmup before its transport opens.
Collected source/action cadence and timing measurements are validated with the
same existing validator. Per-race validation uses a minimum of one transition
so that a genuine early game-over is not called a source fault merely for being
short. A completed one-action race can have no measurable action interval; it
remains a terminal race with `cadence_estimable=false` and explicit unavailable
fields. Its candidate fails the `native_measurements_complete` selection gate,
so it cannot be promoted on unvalidated cadence. Missing source/input-age
evidence, measured timing violations, or missing cadence in longer races remain
mechanical/measurement-validation failures. This does not replace a separate
long-enough native readiness canary.

Synthetic tests in `tests/test_evaluation.py` exercise tamper detection,
partial journals, censoring, duplicated records, cleanup failures, learner
mutation, action-mode separation and no-update behavior. They are contract
tests, not native performance evidence.
