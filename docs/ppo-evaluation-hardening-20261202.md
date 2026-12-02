# PPO collection and checkpoint evaluation — 2 December 2026

This change implements the user's approved collection/evaluation work. PPO and
the 1,626,356-parameter, four-frame network remain the learner and architecture.
The historical training window remains closed. No native race or optimizer
training window was started to validate this implementation.

## What batching means

Hold one policy's weights constant while collecting several race segments.
At a confirmed stopped boundary, combine their transitions, compute GAE with
terminal/truncation boundaries preserved, normalize advantages over that batch,
and perform a bounded PPO update. Then save the completed checkpoint before
collecting under the next policy. Hyperparameters and measured metres are not
normalized based on a race's score.

The new candidate target is 2,048 valid decisions, with at most 16 segments and
600 seconds per batch. A segment can end in a real terminal, a clock/time
truncation, or the remaining batch transition bound. Reaching the segment limit
may produce a smaller batch and is explicitly reported. A collection deadline,
cancellation, mechanical fault, changed policy or invalid boundary discards the
whole pending batch. Failed partial decisions never become optimizer input.
Both the CLI and `TrainingLimits` API default to zero automatic collection
retries. Explicit legacy retry configurations remain bounded and auditable.

The per-race step bound defaults to the explicit batch target in batch mode, so
the legacy 512-step default does not silently shorten races. The 180-second
episode bound remains. Batch collection may take longer between updates; its
benefit must be assessed at matched valid-data budgets rather than simply
granting it more training time. Multiple segments of one policy are still
correlated observations; batching does not manufacture independent evidence.

The 512 MiB observation cap bounds raw uint8 payload, not process RSS. This
model uses 297 MiB for 2,048 observations. Copies, concatenation, activations and
optimizer state add memory. A future increase in frame count needs a separate
memory and native-timing evaluation.

## A smaller update is a separate candidate

The existing sampled-action KL stop is preserved. New diagnostics measure the
exact three-action categorical KL against the frozen pre-update policy, its
maximum over rows, behavior log-probability mismatch and per-row optimizer
exposure counts. These show how much of a batch directly contributed and how
far the final policy moved; they do not prove farther driving.

Configurations are versioned, leaving historical files intact:

| Configuration | Collection | Reward / OCR | Learning rate |
| --- | --- | --- | --- |
| `hcr-live-10hz-visual-v6-batch-only.json` | Bounded multiple segments | Original v5 evidence settings | 0.00025 |
| `hcr-live-10hz-visual-v6-evaluation.json` | Same batch bounds | Relative topple v3, 6 px source ROI padding | 0.00025 |
| `hcr-live-10hz-visual-v6-small-step.json` | Same batch bounds | Same as v6 evaluation | 0.000125 |

Gamma 0.9801, lambda 0.9025, action/source/history rates, confidence gates and
freshness guards are unchanged in these candidates. Stall grace remains three
seconds. Resume with a different learning rate requires the explicit
`--override-learning-rate` migration, which preserves Adam moments, weights,
RNG and counters and records the change. Discount changes have their own flag.

Use the batch-only candidate to isolate collection behavior from reward/OCR
changes. Compare the evaluation and small-step candidates to isolate step size.
Do not attribute the combined reward/OCR candidate's result to one component.
Match initialization, course, vehicle/upgrades, valid training decisions and
evaluation effort. Freeze each cohort configuration during collection.

## Preserve the policy that actually drove

Batch mode saves exclusive `checkpoint-policy-N.pt` files for the initial
policy and every completed update, including model, optimizer and counters.
SHA-256 identities link the behavior checkpoint to the resulting checkpoint
in each update event. A zero-step KL rejection keeps its unchanged policy
version and a distinct rollout-suffixed completed checkpoint. A failed disk
write cannot claim that in-memory progress is durable.

Initial/latest filenames are compatibility hard-link aliases. Evaluation plans
must name the immutable policy files, never a moving latest alias. The run
retains at most `max_updates + 1` completed payloads; a model plus two Adam
moments is approximately 18.6 MiB per checkpoint before serialization overhead.
Choose a bounded update count and provision disk accordingly. A 1,000-update
window is not a suitable default for a small offline/native canary.

The historical 767 m episode remains evidence for behavior policy 277. It is
not a race by policy 307, and policy 277's missing intermediate checkpoint
cannot be reconstructed from policy 307. The last completed historical race
used policy 306. The preserved policy264 and policy307 files are available for
a prospective matched comparison; no such driving comparison is claimed here.

## Selecting a best checkpoint

The full contract and commands are in [evaluation-protocol.md](evaluation-protocol.md).
Predeclare the plan and all checkpoint/configuration/calibration/source hashes.
Interleave candidate attempts in a balanced order. Keep stochastic sampling and
deterministic argmax results separate. Every attempt is durably started before
running, then published atomically once; no retries, deletion of bad races or
automatic resume are allowed.

For each completed race, use the maximum trusted measured distance reached
during accepted transitions. Raw OCR, shaped reward, a final screen number or
one record run cannot substitute for that metric. Report clock/time truncations
and mechanical failures alongside terminal races. A missing measurement remains
unknown, not zero metres.

The default screening gates are:

| Measure | Requirement |
| --- | --- |
| Planned attempts | All 30 per checkpoint per action mode accounted for |
| Trusted completed races | At least 20 and at least 80% of attempts; 24 of 30 at the default plan size |
| Primary improvement | Lower adjusted bootstrap interval for median gain is at least +25 m |
| Lower tail | Lower adjusted interval for p10 difference is no worse than −25 m |
| Crossing rates | Report 410 / 500 / 520 / 550 m with Wilson intervals; observed rates cannot regress by more than 10 percentage points |
| Censoring | At most 20%; candidate rate cannot exceed comparison rate by over 5 percentage points |
| Mechanical failures / cancellation | Zero; first failure stops the schedule |
| Terminal races with unknown distance | Zero for selection; report unknowns instead of silently excluding them |
| Native action cadence | Must be estimable and valid for promotion; a one-action terminal keeps its real outcome but blocks selection |

Crossing and censoring nonregression are observed-rate screens, not confidence
guarantees. Bootstrap intervals assume episode-level independence and are
approximate, especially for p10 at this sample size. Thirty attempts are a
screening floor, not a power calculation. More independent evaluation and
training seeds are needed for a general claim. When any gate lacks evidence,
the result is **inconclusive**, with no automatic promotion or overwrite of a
production/best checkpoint.

The native adapter requires an explicit bound lifecycle command, shared settings
and a fresh conditions receipt with screenshot hashes. The receipt is an
operator/integration attestation, not automatic vehicle or upgrade recognition.
The runner reloads a frozen CPU learner per attempt, warms it before opening
controls, forbids optimizer updates and verifies learner/file identity afterward.
Cleanup and source/action rate failures remain recorded mechanical failures.
Check mode is offline and cannot certify native readiness. Device/preview
ownership remains with the owning integration.

## Relative recovery and spatial OCR padding

Topple v3 accumulates signed wrapped angular increments relative to an incident
anchor. Crossing from +179° to −179° while continuing to rotate no longer looks
like recovery because the displayed absolute angle fell. A sufficient reversal
of outward rotation provides recovery evidence. A qualified upright image can
end an incident but does not prove wheel contact. This is relative to the
incident's image orientation, not a new terrain/contact estimator. Gaps and
ambiguous jumps break temporal evidence without replenishing the incident
penalty budget. Existing rates, confidence gates and caps remain.

A confirmed incident's direction and 10° recovery threshold also survive a gap.
Fresh motion starts from zero after that gap; a new unconfirmed chain cannot
use a smaller reversal to erase the retained balance. Mirrored inversion/gap,
saturated-cap/6°-dip, genuine post-gap reversal and forged-replay examples are
covered by [the regression note](evidence/relative-topple-gap-regression-20261202.md).

The collector validates v3 algebra and the canonical monitor independently
replays its temporal/cap rules. Legacy v1/v2 behavior is retained for old cohorts.

OCR padding expands the source distance ROI by six actual pixels on each side
only when the core is missing or clipped. It does not invent pixels, wait longer,
relax freshness or lower confidence. Unanchored exterior components, still-cut
glyphs and conflicting core/padded readings cause abstention. A clean core
reading is preserved. It cannot repair occlusion, a wholly displaced number,
an absent source frame, or an unrepresented font.

Archived replay is reported separately from synthetic clipping tests. Historical
policy277 had 35 missing-distance decisions between trusted 496 m and 520 m.
The original HUD pixels for that gap were not retained, so its root cause and
the benefit of padding for that gap remain unproven. Do not tune gamma/lambda
to hide missing evidence or call delayed rewards new measured metres.

## Validation scope

Final verification: **2,170 tests passed in 25.81 seconds**, package sdist and
wheel builds passed, and `git diff --check` passed. The
[validation manifest](evidence/ppo-evaluation-hardening-validation-20261202.json)
records commands, log/build hashes, implementation/configuration hashes,
checkpoint checks and review disposition. The final focused evaluation/native
suite passed 105 tests after the last cadence correction; this is a subset of
the full total, not additional tests to add to it.

Validation uses an isolated Python 3.13 environment under
`artifacts/evaluation-hardening-20261202/venv`; the broken historical environment
was left intact. The implementation report accompanies full regression results,
independent review findings and an archived OCR replay. Offline loading of the
actual preserved policies264/307 confirms unchanged hashes, valid counters and
finite repeated deterministic outputs on synthetic zero inputs. These are
compatibility checks, not native timing or driving performance evidence.

The next native action is a bounded readiness/evaluation session under a newly
declared budget and observed matching conditions. The expired historical window
is never extended or restarted by this setup. No implementation can promise
absolute failure immunity: process death leaves a pending journal entry,
blocking third-party calls rely on transport timeouts/lease expiry, and visual
measurements still require calibrated evidence. These cases prevent selection
rather than silently produce a winning score.

Training-window analysis also distinguishes individual race segments from
optimizer batches. It exports separate batch totals and allocates per-race
optimizer coverage only when exact row exposures exist. Missing allocation is
reported as unavailable; aggregate updates are never counted once per race.
Primary distance statistics and graphs use terminal races only. Censored
segments and explicitly labelled legacy mixed metrics remain separate. Trend
comparisons use nonoverlapping blocks of ten terminal races and require at
least two complete blocks; missing distances do not move a race into a
different block.
Late-terminal gameplay distances keep their own measurement phase and source
provenance instead of being erased by a terminal overlay. The dashboard remains
an optimizer-boundary scalar view; per-race evidence is in events and analysis.

## Independent review corrections

Independent review reproduced five issues in the initial implementation. The
corrections were made before any native use:

| Finding | Implemented correction |
| --- | --- |
| A terminal overlay erased the preceding trusted peak | Preserve the earlier measurement with its own sequence, epoch, timestamp and confidence; analyze both phases without adding an action |
| Unknown terminal outcomes could disappear from the lower tail | Any unknown-distance terminal blocks selection |
| A valid digest could accompany contradictory result fields | Strict start/result/completion schemas, mandatory execution identity, coherent source chronology and independent native measurement checks |
| A one-action game-over was mislabelled a mechanical failure | Preserve the real terminal; explicitly mark unestimable cadence and block promotion |
| A gap forgot the topple incident's direction/recovery threshold | Retain incident state separately from the fresh sample chain; independent replay rejects false cap replenishment |

The journal's SHA-256 identities detect changed files and bind related records;
they do not authenticate a wholly fabricated, internally consistent history.
The operator attestation and actual source/collector evidence remain necessary.

A targeted independent re-check found one additional consistency path: a
one-action record could claim estimable cadence if supplied plausible numeric
rates. The final collector and journal validators now reject that evidence;
cadence requires at least two accepted actions. The native test fixtures use
two actions when claiming measured cadence, and a rehashed one-action result
cannot switch an inconclusive report into a selected winner. This final small
correction was verified by local adversarial and full regression tests.
