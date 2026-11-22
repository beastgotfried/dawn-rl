# Implemented topple v1/v2: retained trajectory replay

Hypothetical candidate reward on already recorded accepted scalar poses/actions. No pixel inference, no retraining, no native operations; original returns are unchanged.

| Case | Max measured m | Region max tilt | v1 region cost | v2 region cost | v2 confirmed / charged rows |
|---|---:|---:|---:|---:|---:|
| main_behavior_175 | 419.0 | 179.41° | -0.200069 | -0.500000 | 28 / 20 |
| main_behavior_179 | 410.0 | 179.36° | -0.274901 | -0.720839 | 34 / 29 |
| main_behavior_180 | 390.0 | 178.97° | -0.104181 | -0.703987 | 45 / 29 |
| main_behavior_176 | 496.0 | 51.59° | 0.000000 | 0.000000 | 0 / 0 |
| main_behavior_181 | 537.0 | 47.91° | 0.000000 | 0.000000 | 0 / 0 |
| canary003_episode0 | 496.0 | 73.75° | 0.000000 | 0.000000 | 0 / 0 |

Region:390–430m. JSON separately records first confirmation and first actual charge over the360–430m approach.

Original v1 audit fully verified: True.
Production versus independent replay comparisons passed: True.

- These are selected diagnostic examples and crossing controls, not a held-out performance evaluation.
- A confirmed row is not necessarily charged: v2 charges only intervals after prior confirmation and applies caps.
- No contact, terrain, airborne, landing, action causality or guaranteed policy improvement is established.
- A successful crossing is local390–430m behavior, not a claim that the full episode succeeded.
- The earlier bounded-window predicate replay is superseded; these outputs use the implemented constant-memory v2 semantics.
