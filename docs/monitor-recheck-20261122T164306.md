# Post-cutoff monitoring verification

Fresh verification at 16:43 UTC on 22 November 2026 confirms that training remains stopped. The request named historical window `20261122T105805447206Z`, which is archived and expired. The authoritative manifest points to run029 under the later window `20261122T141249783082Z`, with a fixed cutoff of 16:12:49.783082 UTC (21:42:49 IST). No new-window request was consumed and no recovery was launched.

The requested `python3 artifacts/native-session-002/record_monitor_verification.py` completed. Its current-run results remain 43 completed PPO updates, 18,044 submitted rows and 522 excluded failed partial rows. Preserved policy307 and `checkpoint-latest.pt` both match SHA256 `333fd2aa6e8b1e25c36c3605f195edc35263d329a6568087f229008904b110d8`. All 18,044 completed rows pass the retained history, epoch, lease, measured-progress and component audits, including topple-risk rate/caps. Those checks do not turn the failed partial collection into successful evidence.

The actual configuration remains `hcr-live-10hz-visual-v5-evidence.json`, with source/history/action rates configured at 60/30/10 Hz, 80 ms input freshness, 40 ms outcome selection, 75 ms history gap and the previously admitted 250 ms lease. The manifest's configuration and launch hashes match. No setting was changed to the older v3 values in the monitoring prompt.

Fresh process checks found trainer40086, deadline guardian33584 and caffeinate33586 absent. No SIGTERM was needed. The independent deadline report still proves a cutoff check at 16:12:49.788191 UTC with no matching trainer and no signal. Retained cleanup hashes match the original failed status/error, three zero-pressure acknowledgements, 30 paused-frame samples and closed/exited transport workers. These are fresh integrity checks of the 15:54 UTC cleanup evidence, not new device observations.

Only manifest schedule `scheduled-task:38161eff-9002-4423-b7ea-567800ad4b83` was updated through `schedule_task(enabled=false)`. The service returned `enabled=false`, `nextRunAt=null`. Schedules were not listed. No device or preview operation occurred.

The chronological analyzer was rerun with `--runs artifacts/hcr-10hz-028 artifacts/hcr-10hz-029 --final` into a separate recheck directory. Its result matches the previous final export exactly except `generated_at_utc`: 63 completed updates, 25,750 submitted rows, 23,641 directly optimized rows, 767 m best measured completed distance and 648 excluded failed partial rows. Measured metres remain separate from additive reward totals; historical017–019 comparisons remain descriptive and confounded by differing configurations and operating conditions.

The unresolved screenshot-source timestamp gap remains the recovery blocker. The verifier refreshed observed status as `failed`; the supervisory `failed_recovery_blocked` disposition was restored under the manifest lock after the audit confirmed that the same blocker, expired cutoff and no-retry decision still apply. The authoritative manifest now holds fresh verification timestamps and reward-audit evidence. Original status, events, config, checkpoint, guardian and final-report hashes are unchanged.

The successful two-hour stability objective remains unmet. This request authorizes monitoring the existing experiment; its consumed request and expired cutoff provide no remaining native recovery budget.

[Compact recheck receipt](../artifacts/native-session-002/monitor-recheck-20261122T164306Z/report.json) · [Fresh verifier summary](../artifacts/native-session-002/monitor-recheck-20261122T164306Z/verification-summary.json) · [Exact process check](../artifacts/native-session-002/monitor-recheck-20261122T164306Z/process-check.json) · [Schedule receipt](../artifacts/native-session-002/monitor-recheck-20261122T164306Z/schedule-disabled.json)

[Previously published full experiment report](self-improvement-window-20261122T141249.md) · [Distance and reward graph](evidence/self-improvement-window-20261122T141249.html) · [Source-contract diagnosis](source-contract-and-next-diagnostic-20261122.md)
