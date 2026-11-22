# Archived target pixel coverage

Exact gameplay pixels for run026 behavior 222 and run 027 behaviors228/234 are not retained in the inspected repository; scalar transitions cannot reconstruct terrain/contact pixels.

| Target | Rollout / epoch | Completed rows | Accepted 480–530 m rows | Matched pixels |
|---|---:|---:|---:|---|
| artifacts/hcr-10hz-026 behavior 222 (517 m) | 11 / 12 | 729 | 165 | None retained |
| artifacts/hcr-10hz-027 behavior 228 (518 m) | 5 / 6 | 571 | 76 | None retained |
| artifacts/hcr-10hz-027 behavior 234 (538 m) | 11 / 12 | 914 | 264 | None retained |

The exact source sequence/time intervals and measured 60 Hz / 10 Hz cadences are retained in the JSON companion. Run 026 has scalar capture metadata for its target epoch 12; run 027 has only final epoch 21. Neither contains pixels.

Only the post-run menu/paused cleanup PNGs exist in the target run directories. The repository’s three videos are older 21 November recordings and are not bound to these target transitions.

The existing capture exporter writes current-epoch scalar traces to a latest file; mechanical-failure capture can save at most four frames, but ordinary terminal trajectories are not archived.

The older native-validation-reserved dataset has 158 hash-bound RGB 1200×540 PNGs with exact unique transition joins. It is suitable for an explicitly separate recorder-copy benchmark, not validation of these target trajectories. Its numeric state confidence was not retained; strict historical-metadata eligibility therefore fails and must not be filled from the boolean flag.

- All selected trajectories have scalar source identity and time; no matching image hash/pixel payload is retained.
- Run 026 latest scalar trace covers target epoch 12; run 027 latest covers only final epoch 21, not targetepochs6/12.
- The three repository videos report creation dates21November, predating these 22 November target runs.
- Configured geometry and measured cadence do not substitute for retained selected source pixels.
- No image interpolation, replay reconstruction or synthetic target scene is evidence for the missing frames.

Read-only repository artifact inventory; no device/preview/session operations. External preview storage was not inspected.
