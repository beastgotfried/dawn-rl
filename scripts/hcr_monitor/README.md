# Bounded HCR training windows

These tracked scripts are the implementation used by the local session's compatibility entry points under `artifacts/native-session-002/`.

- `launch_recovered_training.py` admits an explicit initial two-hour restart only once, or a diagnosed recovery/completed-canary continuation within its original remaining time. `--check` validates identities/evidence without opening a device. It requires a new absent run directory and the last completed checkpoint. No automatic path uses `--new-window`.
- `watch_training_deadline.py` binds a window/cutoff and validates exact PID, start time and command before orderly SIGTERM.
- `record_monitor_verification.py` and `verify_current_run.py` read actual process, config, status/events and checkpoint metadata; the reward auditor independently reconstructs progress, fuel and stall terms. They do not control the device or start training.
- `verify_post_failure_cleanup.py` records three bounded zero-pressure acknowledgements and newer calibrated stopped-state evidence for the manifest's failed predecessor. It does not drive or authorize a restart.

Run from the repository root. The operational manifest and authorization file remain local, ignored by Git. Each new launch requires actual source/config hashes and concrete passed measurements; placeholder or empty reports are rejected. Follow the current manifest's window and user instructions, not historical example run names.

The no-learning canary is `scripts/native_pipeline_probe.py`. The post-run comparison exporter is `scripts/analyze_training_window.py`. Neither the runtime nor these entry points runs a `tests/` suite.
