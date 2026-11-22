# Frozen inversion-wrap candidate screen

**The scalar evidence justifies an isolated stopped-boundary implementation for validation, but not immediate reward admission.** The current v2 detector can label continued rotation through inversion as recovery because absolute pitch folds at180°. The one frozen candidate retains an already-confirmed incident across a guarded inversion wrap, then uses the existing below60° recovery condition while preserving all missing/deferred/context/motion breaks, costs and caps. No production code, configuration, device or training was changed. Mechanical recovery remains a separate task.

The hypothesis was saved and hashed before replay in `hypothesis.json`; there was no threshold search. Artifact-only replay ran with `nice -n15` in under one second per pass. The second pass only added provenance/end-reason metadata and did not change the frozen candidate.

## Scope and baseline agreement

**74 completed collections,29,759 rows**:63 checkpointed training groups from025–028 and11 passed no-learning native collections. Training includes60 genuine terminal groups and3 censored/truncated groups; those boundaries are preserved rather than pooled as failures. Status-reported failed partials—184 rows in025 and126 in028—are excluded and are absent from the completed event groups. Startup validation and failed collection fragments are not counted as trained evidence.

Every baseline v2 charge, confirmation/persistence flag, anchor/peak, elapsed-time field and incident/episode accounting value matches the retained records: **zero mismatches**. Source event prefixes, status/configuration/native-report hashes and exact row deltas are retained in `evidence.json`. Operating conditions/policies differ across runs, so the table is reward-rule screening, not a learning-performance comparison.

| Source | Completed collections | Rows | Changed collections | Wrap incidents | Original penalty | Candidate penalty | Net extra penalty |
|---|---:|---:|---:|---:|---:|---:|---:|
| hcr-10hz-025 | 10 | 4225 | 8 | 11 | 5.204137 | 5.841718 | +0.637581 |
| hcr-10hz-026 | 12 | 6543 | 8 | 9 | 5.278895 | 6.583141 | +1.304246 |
| hcr-10hz-027 | 21 | 6930 | 10 | 14 | 9.108870 | 9.967062 | +0.858191 |
| hcr-10hz-028 | 20 | 7706 | 13 | 15 | 5.458301 | 7.558211 | +2.099910 |
| native-10hz-evidence-001 | 3 | 1723 | 1 | 2 | 1.424927 | 1.474868 | +0.049941 |
| native-10hz-lease250-001 | 3 | 1348 | 2 | 3 | 1.799946 | 1.500000 | -0.299946 |
| native-10hz-topple-v2-001 | 2 | 690 | 1 | 1 | 0.674918 | 0.799956 | +0.125038 |
| native-dirt-off-001 | 1 | 256 | 0 | 0 | 0.000000 | 0.000000 | +0.000000 |
| native-vehicle-upgrade-001 | 2 | 338 | 2 | 2 | 0.737191 | 1.066738 | +0.329547 |

There are **57 valid wrap incidents** and **45 changed collections**. Original total cost is29.687186; candidate cost is34.791694. The difference is **+5.104508 cost**, consisting of10.096000 additional earlier cost and4.991491 removed later cost. These are shaping-cost units, not metres.

## Target failures and successful controls

| Case | Original penalty | Candidate penalty | Consequence |
|---|---:|---:|---|
| hcr-10hz-027:11 | 0.525008 | 0.525008 | Full538m episode unchanged, including the successful local517m recovery. |
| hcr-10hz-028:4 | 0.500000 | 0.500000 | Unchanged: already reaches0.5incident cap. |
| hcr-10hz-028:6 | 0.175030 | 0.474997 | Adds0.299967; latch breaks on missing distance at row149. |
| hcr-10hz-028:7 | 0.150030 | 0.349985 | Adds0.199954; latch breaks on missing pose at row151. |
| hcr-10hz-028:9 | 0.154197 | 0.354160 | Adds0.199963; latch breaks on missing pose at row145. |
| native-10hz-evidence-001:1 | 0.049791 | 0.049791 | Full519m episode unchanged; no inversion latch activates. |
| native-10hz-lease250-001:1 | 1.000000 | 0.500000 | 348m episode cost falls1.0→0.5 because one persistent capped incident replaces restarted incidents. |

The538m local recovery peaks at+73.422° and reverses without an inversion wrap. The519m pin peaks at+65.357° and reverses. Both local windows retain exactly zero cost. The entire538m and519m episodes also retain their exact original costs; this is stronger than checking only a selected local window.

## False-positive and harm risks

The candidate is **not a simple penalty increase**. Keeping one incident alive preserves its0.5cap instead of restarting the cap when folded pitch briefly resembles recovery. Ten collections therefore receive less total cost,35 receive more and29 remain numerically unchanged. This makes incident accounting more coherent, but may weaken later training signals; the evidence does not prove which timing produces better driving.

Two latched trajectories recover below60° with additional cost:

| Episode | Wrap location | Recovery location | Extra cost during latch | Measured progress after recovery |
|---|---:|---:|---:|---:|
| hcr-10hz-027:10 | 129m, row120 | 131m, row129, 59.702° | 0.195848 | 3m |
| hcr-10hz-028:11 | 193m, row178 | 204m, row198, 59.306° | 0.299979 | 2m |

These trajectories later terminate at134m and206m. Their subsequent poses approach upright, but saved scalar values do not establish a safe landing or whether the recovery maneuver was beneficial. Charging before below60° could discourage a salvage maneuver. They are explicit harm-risk controls, not automatically classified as desirable penalties. No pose-derived rule measures wheel contact, forces or traction.

All57 latch endings preserve guard behavior:33 coincide with terminal/context changes,15 end on missing pose,7 on missing distance, and2 on measured below60° recovery. The observed maximum candidate costs remain **0.5perincident and1.0perepisode**. Missing observations are not bridged or charged; the hypothesis cannot eliminate unmeasured intervals.

## Disposition

The repeated guarded wrap-crossing evidence is concrete enough to justify implementing this exact small representation fix **only as a stopped-boundary candidate for focused validation**. Keep it separate from the current mechanical recovery. Validate an independent implementation against the frozen scalar results, retain exact old/new cap timing and all four failure/recovery controls, and require a fresh bound native admission before any training adoption. Do not loosen guards, raise caps, alter confirmation, fit thresholds to these trajectories, or claim learned improvement from replay.

Files: `hypothesis.json` freezes the single rule; `replay.py` is artifact-only; `summary.json` is the compact decision record; `evidence.json` contains every affected row and source hash.
