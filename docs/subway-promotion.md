# Subway promotion gate

`dawn_rl.subway_evaluation` is a read-only advisory gate. It compares one baseline checkpoint with one candidate checkpoint. It does not replace a model. It does not write a checkpoint or change active training.

The gate uses two independent evidence types:

- Natural survival trials from the existing A/B harness
- Paired pass/fail outcomes on held-out encounter cases

A lucky natural run cannot offset a protected-skill regression.

## Command

Run the module from the repository root:

```sh
PYTHONPATH=src .venv/bin/python -m dawn_rl.subway_evaluation \
  PLAN.json BASELINE-summary.json CANDIDATE-summary.json ENCOUNTERS.json
```

The report goes to standard output as JSON. Errors go to standard error.

Exit codes are:

- `0`: PROMOTE
- `1`: HOLD or REJECT
- `2`: Invalid, unreadable, or mismatched input

## Predeclared plan

Freeze the plan before evidence collection. Do not tune thresholds after results are visible. An external reviewer must confirm that the plan lists every required mechanic.

```json
{
  "schema_version": 1,
  "baseline_checkpoint": "checkpoint-1000",
  "candidate_checkpoint": "checkpoint-2000",
  "confidence": 0.95,
  "minimum_survival_episodes": 20,
  "maximum_median_survival_loss_seconds": 2.0,
  "mechanics": [
    {
      "name": "platform_landing_fast",
      "role": "protected",
      "case_ids": ["platform-fast-001", "platform-fast-002"],
      "minimum_cases": 2,
      "minimum_success_rate": 0.8,
      "maximum_regression": 0.05
    },
    {
      "name": "ramp_entry_slow",
      "role": "target",
      "case_ids": ["ramp-slow-001", "ramp-slow-002"],
      "minimum_cases": 2,
      "minimum_improvement": 0.1
    }
  ]
}
```

The two cases above illustrate the format only. They cannot establish mastery at these thresholds. See the larger example below.

Use distinct checkpoint identifiers. Match each identifier in the plan, summaries and encounter evidence. Confidence must be from 0.90 through 0.999.

A protected mechanic has two criteria:

- `minimum_success_rate` is the absolute candidate competency floor.
- `maximum_regression` is the permitted candidate-minus-baseline rate loss.

A target mechanic has `minimum_improvement`. This is the required candidate-minus-baseline rate gain. It must be positive.

The plan must contain at least one protected mechanic and one target mechanic. Case IDs must be globally unique across all mechanics. `minimum_cases` sets the predeclared sample floor. Every declared case is still mandatory for promotion.

Speed-specific mechanic names and case IDs are allowed. Use separate names when a skill differs by speed.

## Natural survival summaries

Use `scripts/subway_ablate.py` to collect one `summary.json` per checkpoint. Use independent natural trials. Keep these conditions equal:

- `policy` (must be `ckpt`)
- `deterministic`
- `control_hz`
- `refractory_steps`

The required fields have this form:

```json
{
  "policy": "ckpt",
  "checkpoint": "checkpoint-1000",
  "deterministic": true,
  "refractory_steps": 2,
  "control_hz": 10.0,
  "episodes": 3,
  "survivals": [9.8, 10.1, 11.0]
}
```

`episodes` must equal the length of `survivals`. Every survival time must be finite and nonnegative. An empty list is valid but insufficient for promotion.

The gate computes medians only from individual `survivals`. It ignores `median_survival_seconds`, maxima, scores, coins, and other harness aggregates.

## Held-out encounter evidence

The separate evidence file binds outcomes to the same checkpoint identifiers:

```json
{
  "schema_version": 1,
  "baseline_checkpoint": "checkpoint-1000",
  "candidate_checkpoint": "checkpoint-2000",
  "cases": [
    {
      "mechanic": "platform_landing_fast",
      "case_id": "platform-fast-001",
      "outcomes": {
        "checkpoint-1000": true,
        "checkpoint-2000": false
      }
    },
    {
      "mechanic": "platform_landing_fast",
      "case_id": "platform-fast-002",
      "outcomes": {
        "checkpoint-1000": null,
        "checkpoint-2000": null
      }
    }
  ]
}
```

Use `true` for an observed pass. Use `false` for an observed failure. Use `null` for an unknown or untested outcome. An absent case row also means untested.

Unknown and absent outcomes never count as successes. They prevent promotion. Unplanned cases, duplicate cases, wrong mechanics, and wrong checkpoint keys fail closed.

### Collection protocol

- Freeze all mechanic names, case IDs, and thresholds before collection.
- Select held-out cases independently of candidate training and observed results.
- Present the same case to both named checkpoints under the same case conditions.
- Record the actual outcome for each checkpoint before another case is substituted.
- Keep raw collection records and reviewer attestations outside this JSON file.

Do not infer an outcome from game score. Do not auto-label an outcome from death frames. Keep encounter evidence separate from training data and training code.

The CLI checks structural pairing only. External review must verify provenance, held-out status, case independence, and collection chronology. The CLI cannot verify those claims.

## Decision rules

The report contains counts, paired discordance counts, per-skill intervals, survival intervals, checks, and reason codes.

- `PROMOTE` requires every protected check, every target improvement, and survival non-regression.
- `HOLD` means untested, insufficient, or inconclusive evidence.
- `REJECT` means a complete check shows regression or a failure to meet the competency floor.

An incomplete check cannot establish a regression. A confirmed failure on another complete check still gives `REJECT`.

For `M` mechanics, the gate constructs `2M + 2` intervals. Each mechanic has one marginal Wilson interval per checkpoint. Each survival arm has one exact order-statistic median interval. Every interval uses confidence `1 - (1 - C) / (2M + 2)`. This Bonferroni correction targets family confidence `C` for a single planned comparison. The Wilson intervals are approximate. Repeated checks on a growing sample do not preserve this confidence.

Only cases with observed outcomes for both checkpoints enter the descriptive totals. Missing cases block promotion. The candidate-minus-baseline difference uses the candidate lower bound minus the baseline upper bound. Its upper bound uses the reverse bounds.

A protected skill requires:

- Candidate lower success bound at or above `minimum_success_rate`.
- Difference lower bound at or above `-maximum_regression`.

A target requires the difference lower bound at or above `minimum_improvement`. A non-significant difference alone never promotes.

Survival requires the median-difference lower bound at or above `-maximum_median_survival_loss_seconds`. An upper bound below that limit demonstrates regression. Small samples can have no finite distribution-free median interval. They produce HOLD.

The marginal Wilson method ignores paired correlation. This is conservative and can require larger samples. Wilson intervals remain approximate binomial intervals. The median intervals use exact binomial order probabilities without a bootstrap.

## Reproducible synthetic CLI example

This example creates temporary JSON input. It does not contact an emulator.

```sh
demo="$(mktemp -d)"
DEMO_DIR="$demo" .venv/bin/python - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["DEMO_DIR"])
baseline = "baseline-checkpoint"
candidate = "candidate-checkpoint"
plan = {
    "schema_version": 1,
    "baseline_checkpoint": baseline,
    "candidate_checkpoint": candidate,
    "confidence": 0.95,
    "minimum_survival_episodes": 8,
    "maximum_median_survival_loss_seconds": 3.0,
    "mechanics": [
        {
            "name": "platform_landing",
            "role": "protected",
            "case_ids": [f"platform-{i:02d}" for i in range(40)],
            "minimum_cases": 20,
            "minimum_success_rate": 0.5,
            "maximum_regression": 0.2,
        },
        {
            "name": "ramp_entry_fast",
            "role": "target",
            "case_ids": [f"ramp-{i:02d}" for i in range(40)],
            "minimum_cases": 20,
            "minimum_improvement": 0.1,
        },
    ],
}

def summary(checkpoint, seconds):
    return {
        "policy": "ckpt",
        "checkpoint": checkpoint,
        "deterministic": True,
        "refractory_steps": 2,
        "control_hz": 10.0,
        "episodes": len(seconds),
        "survivals": seconds,
    }

cases = []
for i in range(40):
    cases.append({
        "mechanic": "platform_landing",
        "case_id": f"platform-{i:02d}",
        "outcomes": {baseline: True, candidate: True},
    })
    cases.append({
        "mechanic": "ramp_entry_fast",
        "case_id": f"ramp-{i:02d}",
        "outcomes": {baseline: i < 20, candidate: True},
    })
evidence = {
    "schema_version": 1,
    "baseline_checkpoint": baseline,
    "candidate_checkpoint": candidate,
    "cases": cases,
}
values = {
    "plan.json": plan,
    "baseline.json": summary(baseline, [10.0] * 20),
    "candidate.json": summary(candidate, [11.0] * 20),
    "evidence.json": evidence,
}
for name, value in values.items():
    (root / name).write_text(json.dumps(value, indent=2) + "\n")
PY

PYTHONPATH=src .venv/bin/python -m dawn_rl.subway_evaluation \
  "$demo/plan.json" "$demo/baseline.json" \
  "$demo/candidate.json" "$demo/evidence.json"
```

The report has `"decision": "PROMOTE"` and exit code `0`. This synthetic result is not evidence of game competency. It does not claim actual emulator snapshots or independent real-world trials.
