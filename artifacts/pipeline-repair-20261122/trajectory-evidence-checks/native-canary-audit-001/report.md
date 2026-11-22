# Independent native trajectory archive audit

Canary: `artifacts/pipeline-repair-20261122/native-10hz-evidence-001`

Acquisition integrity passed: **True**. Native timing/reward checks passed: **True**.

Verified crops: 194; exact transition joins: 194; transitions: 1723.

Hill-region crops: 70; maximum measured distance: 519.0 m. Reaching 517 m is not required to admit logging latency. Hill mechanism remains unestablished.

| Collection | Crops | Record p95 ms | Record max ms |
|---|---:|---:|---:|
| 0 | 42 | 0.060999998822808266 | 0.07875001756474376 |
| 1 | 111 | 0.07420183974318206 | 0.1575829810462892 |
| 2 | 41 | 0.057114251831080765 | 0.08891700417734683 |

Pin status, region counts, omissions, evictions and exact joins are retained in report.json.

- Root must independently confirm exact process exit before running this offline audit.
- PNG hashes and raw decoded hashes establish archive integrity; full native frames were not retained for independent crop-origin reconstruction.
- State and distance confidence are cross-checked where the bounded perception trace retains that exact source identity; missing rows remain explicit coverage gaps, never reconstructed confidence.
- The first-tilt pin is only a sampling trigger, not proof of airborne motion or unsafe posture.
- Bounded, subsampled, region-filtered crops cannot establish complete episode coverage.
- Native canary success does not guarantee two-hour stability or policy improvement.
