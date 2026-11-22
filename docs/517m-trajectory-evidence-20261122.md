# 517 m hill: evidence recorder prepared, native admission pending

The Hill Climber is already level 5 in engine, suspension, tires and 4WD. Run 027 crossed the hill and reached 538 m, but the upgrade has not established reliable improvement. The 20 post-upgrade terminal episodes have median 167.5 m; the earlier 11-terminal run-026 reference has median 361 m. Changing policies and vehicle physics confound that comparison. The existing [window report](10hz-upgrade-window-final-20261122.md) and [trajectory review](../artifacts/pipeline-repair-20261122/self-improvement-next/candidate-review-003/report.md) retain the full results.

The rejected early-pitch warning also triggered on the successful 517 m recovery: pitch rose to 73.42°, returned to 32.98° within 0.417 s, and the car continued past 530 m. Penalizing steep pitch sooner has not been justified. Exact source pixels for that recovery and the selected 517/518 m failures were not retained in this repository. Scalar pitch and throttle records cannot establish wheel contact, terrain slope, traction, or airborne action causality. No production reward was changed by this follow-up.

## Prepared change

The optional recorder copies exact 536×296 RGB scene crops from the actual selected outcome frame. Each crop carries its source timestamp, sequence, epoch, generation, invalidation count, episode, index, accepted action, trusted distance and optional pitch. Missing or deferred distance cannot qualify as trusted evidence. Arbitrary metadata and exception contents are not serialized.

The prepared configuration is [hcr-live-10hz-visual-v5-evidence.json](../configs/hcr-live-10hz-visual-v5-evidence.json). Its only difference from production v5 is the `trajectory_evidence` section:

- Sample up to 5 Hz in 0–30 m, 120–180 m and 500–550 m, retaining the early failures as well as the main hill.
- Cap owned crop storage at 96 MiB: at most 210 crops, 70 per region, approximately 95.3 MiB. Python metadata and the existing source frame are outside that pixel cap.
- Pin sampled context around the first eligible absolute pitch of at least 45° in each region, requesting two seconds before and after. At most half the region capacity is pinned; the rest remains a rolling tail.
- Permit one extra capture per region if the first trigger falls between periodic samples. The manifest counts that exception. The trigger is a diagnostic acquisition rule, not a reward or risk classification.
- Disclose missing evidence, source gaps, interrupted windows, evictions, capacity truncation and incomplete exports. An earlier harmless tilt can consume the pin; useful coverage of 517 m must be verified from the actual archive.

No image encoding, hashing, filesystem writes, additional stream or new visual inference runs inside `record()`. The existing next-action guards still account for its execution time. Recording errors are counted and cannot replace the control or learning result.

The generic launcher and native probe export only through the environment's confirmed-halt or successful-release/close gate. A failed release acknowledgement forbids export. Accepted frames preceding a failed collection can be exported after successful cleanup, with no claim that they were trained. Collection success is explicitly separate from completed checkpointed PPO learning. Failed reports remain failed. The native probe uses a weak reference for export deduplication so a completed episode's recorder does not retain a second crop budget through reset.

Automatic export is implemented for the generic launcher and native probe. The bare training CLI can instantiate the recorder, but has no automatic exporter; use the generic launcher for this experiment. Archive consumers must parse `manifest.json` successfully and verify all referenced hashes; the existence of a partially written file is not an integrity check.

## Offline verification

All 261 combined focused checks pass, covering the recorder, live integration, release/failure paths, launcher diagnostics, CLI and environment. The [readiness JSON](../artifacts/pipeline-repair-20261122/trajectory-evidence-checks/readiness.json) records exact counts and hashes. Six initially encountered lifecycle-fixture failures were independently reproduced on committed baseline `25f99b4`; their stale test expectations were corrected without altering the existing lifecycle behavior.

All 158 older real native PNGs verified against their recorded hashes and unique source-identity transition joins. They are RGB 1200×540. Numeric historical state confidence is missing, so the strict historical pass correctly retained zero crops. A separate, explicitly labelled offline recomputation with current v5 calibration supplied new confidence measurements; it did not invent historical confidence or modify the originals.

That recomputed pass made 790 recorder calls, including 315 crop copies, and exported 63 crops. Every raw crop and decoded PNG exactly matched its source slice. Selected-copy wall time was p95 0.089304 ms, maximum 0.159083 ms. Stopped export batches took p95 139.719 ms, maximum 146.601 ms. These are isolated warm-frame measurements with a broad benchmark distance region, not live scheduling admission, target-trajectory coverage, or a measurement of full-budget memory pressure.

See [benchmark summary](../artifacts/pipeline-repair-20261122/trajectory-evidence-checks/archived-benchmark-final-summary.md) and [pixel inventory](../artifacts/pipeline-repair-20261122/trajectory-evidence-checks/target-pixel-coverage.md). The critical run-026/027 gameplay pixels remain unavailable; older images cannot substitute for them.

## Next native admission and reward decision

Before training with this optional recorder, a newly authorized session needs a no-learning native canary using the preserved policy 244 and exact source/configuration/calibration hashes, with the preview left open. Check source/action cadence, frame age, histories, epochs, leases, resets, zero recorder errors and nonempty archives. Independently join retained crops to transition identities and verify PNG/raw hashes. A generic timing pass alone does not prove useful evidence acquisition. Inspect actual 517 m coverage before drawing hill-specific conclusions.

Keep the model, PPO, rewards, source 60 Hz/history 30 Hz/action 10 Hz, 80 ms input freshness, 40 ms selection, 75 ms history gap, 250 ms held-input ceiling, 2 ms clock guard and zero collection retries unchanged. Preserve native rotation and single-thread runtime settings. Any later reward candidate needs validated terrain/contact measurements, replay on failures and successful recoveries, independent held-out controls and native admission before a clean completed-checkpoint boundary.

The previous window ended at 12:58:05 UTC / 18:28:05 IST on 22 November. Its restart request is consumed; this preparation does not create another request or launch a canary. Training remains completed, policy 244 is preserved, and the monitor schedule remains disabled. This work did not operate the device or close the user's preview. Another fixed two-hour window requires a new explicit restart instruction under the current monitor policy; ordinary recovery must never extend its deadline.
