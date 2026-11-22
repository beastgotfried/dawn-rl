# Final archived native-frame recorder benchmark

The final recorder module passed exact-crop/export checks on older archived native images. This is an isolated offline benchmark, not live pipeline admission and not evidence for the missing runs 026/027 hill frames.

Module SHA-256: `46aa2428f15a598b80c46b35f06244f514a79519de8815b4c577e67b7614e2ff`.

All 158 original PNG hashes and unique transition joins verified. Original images are RGB 1200×540; no resizing or synthetic native frames were used. Source timestamps, sequences, epochs, observation generation and invalidations remain bound to the archive.

The strict pass reports 158 missing numeric state-confidence values and 0 eligible frames. It measures only rejection overhead. Numeric distance confidence is supplied by exact transition joins. The boolean state flag is never converted into an invented confidence.

The explicit second pass recomputes state confidence on the exact archived pixels using the hash-bound current v5 calibration. These are newly derived offline values; original metadata is retained unchanged. All 158 inputs are eligible in that separate mode. Five passes contain 790 record calls and 315 crop copies. The first pass exports 63 crops. Raw source slices, decoded PNG pixels, PNG hashes and independent exact-crop PNG encodings all match.

| Measured operation | Samples | p95 ms | Maximum ms |
|---|---:|---:|---:|
| All record calls | 790 | 0.083129 | 0.159083 |
| Selected crop copies | 315 | 0.089304 | 0.159083 |
| Skipped calls | 475 | 0.020679 | 0.042791 |
| Disabled recorder | 790 | 0.000417 | 0.002292 |
| Stopped export batches | 3 | 139.718667 | 146.601167 |

Record timing excludes input PNG decoding, state inference, source joins, hashing and output verification. Export encoding/disk time is measured separately after the caller supplies stopped=True. The benchmark controls no device and cannot independently verify a stopped device.

Pinning coverage is explicitly incomplete:

- Episode 1, epoch 0: 16 retained crops (11 pinned), status `collecting`, source gaps 0; coverage_complete=false.
- Episode 2, epoch 1: 15 retained crops (8 pinned), status `window_elapsed`, source gaps 0; coverage_complete=false.
- Episode 3, epoch 2: 32 retained crops (16 pinned), status `interrupted`, source gaps 1; coverage_complete=false.

Episode 1 ends before the requested post-window finishes. Episode 2 reaches the requested post-window end, but its sparse source archive begins at the trigger and contains no pre-window. Episode 3 has a recorded source-time gap and interrupts its pin window. These are observable coverage gaps, not reconstructed or imputed frames.

The periodic sampler is 5 Hz with up to one additional trigger sample per region. The benchmark uses a broad 0–10,000 m region, explicitly different from candidate operating regions. The maximum retained crop memory in these small archived cases is 15,230,976 bytes; this does not stress the 96 MiB ceiling.

- No live native pipeline, lease, frame-age or scheduling admission is established by this isolated benchmark.
- PNG decode, metadata join, optional state inference, hashing and correctness checks occur outside record() timing.
- Repeated offline calls use decoded warm frames without simultaneous live pipeline contention; long-run scheduling tails remain unmeasured.
- Export encoding/disk timing is measured separately with caller-asserted stopped=True; no device operation occurs.
- Wall minus calling-thread CPU is not evidence of a specific host/producer/transport cause.
- These older frames do not cover runs 026/027 target trajectories and do not validate a reward or contact estimator.
- Numeric state confidence missing from the archive is never filled by treating state_confident=true as1.0.
- Two diagnostic pinning windows are unfinished/interrupted, and the elapsed window has no pre-trigger frames in the sparse archive. No complete pre/post target trajectory coverage is established.
- Broad benchmark regions0..10000m differ from candidate regions; sampling geometry and memory limits are exercised, not target-region coverage or a full96MiB pressure scenario.
