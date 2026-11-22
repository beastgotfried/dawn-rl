# Exact run029 disjoint-cohort audit

The exact review uses zero-based rollouts1–10 versus11–20. These are distinct from the previously frozen first ten0–9.

Median measured distance fell **364→197m** and mean **359.2→302.2m**. Threshold rates rose, but the767moutlier does not establish better typical driving.

Direct optimizer coverage fell **100.00%→88.48%**. Later missing direct exposure is448rows across rollouts15,18and19. The shorter failures already appeared at11and12, before undercoverage began.

| Zero-based rollout | Maximum m | Submitted rows | Directly optimized | Known rejected IDs | Additional skipped IDs unknown |
|---:|---:|---:|---:|---:|---:|
|15|254|270|256|14|0|
|18|522|646|320|32|294|
|19|452|524|416|32|76|

Mean episode sampling entropy increased **0.637→0.681nats**; an entropy collapse does not explain this comparison. Acceleration shares are **67.2%→63.7%** overall and **46.0%→41.6%** on confirmed-risk outcomes.

Topple cost share of positive reward decreased **2.22%→1.16%**. Fuel rewards fell35→24. No aggregate penalty dominance or increasing fuel-reward exploitation is evident.

Nonterminal missing pose: **240/4218→204/3879**; missing distance: **2→37**. Exact subset bounds for rejected risk, high-tilt, progress and recovery-proxy rows are in report.json.

The random-permutation sampler does not guarantee that a KL-triggered stopping point yields a representative subset. Complete masks are not available in retained event telemetry. Reconstruct them only at a stopped boundary, from immutable initial shuffle RNG and epoch counts, validating every logged rejected minibatch. Review repeated151–169mfailures against successful approaches before proposing a reward or PPO revision. No boundary or live change was requested.
