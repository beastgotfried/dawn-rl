# Run029 first-ten completed optimizer baseline

Frozen policies265–274: **4,529 submitted rows, all directly optimized**, 386 optimizer steps and 11,918 optimizer exposures (2.63/row). Every update stopped on its minibatch KL guard after at least one complete epoch. No broad optimizer starvation is evident.

Measured maximum distances per terminal episode: 519, 472, 347, 390, 392, 226, 260, 341, 381, 508m. Median **385.5m**, mean **383.6m**; 3/10 past410m and 2/10 past500m. These ten form a baseline only; they do not establish a trend.

Reward accounting: progress383.600, refuel+37.000, terminal-50.000, stall-0.700, topple-8.984. Topple costs are2.14% and stall0.17% of positive reward. Neither dominates globally. Component sums match all accepted rows and update events.

Topple cap reached in **5/10** episodes; **76** later confirmed-risk rows had no additional topple cost at the episode cap. This is a bounded-reward diagnostic lead, not proof that increasing the cap would improve driving.

Sampled actions: accelerate67.4%, coast25.7%, brake/reverse6.9%. Among887 high-tilt outcome rows, accelerate50.7%; among511 confirmed-risk rows, accelerate45.4%. These are associations with outcome image angle, not wheel-contact or airborne causality.

Sampling entropy ranges0.515–0.721nats (maximum for three actions1.099). Nonterminal missing observations: distance4/4519, pose254/4519, fuel68/4519. Missing/deferred evidence can interrupt temporal shaping even though PPO sees every accepted row.

| Completed policy | Maximum m | Rows | Exposures/row | Full-batch KL | Sampling entropy | Topple cost | Cap reached |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 265 | 519 | 592 | 2.70 | 0.0207 | 0.721 | -0.746 | no |
| 266 | 472 | 589 | 2.11 | 0.0206 | 0.689 | -1.000 | yes |
| 267 | 347 | 432 | 3.59 | 0.0150 | 0.703 | -0.858 | no |
| 268 | 390 | 446 | 1.50 | 0.0137 | 0.708 | -1.000 | yes |
| 269 | 392 | 456 | 3.07 | 0.0258 | 0.656 | -1.000 | yes |
| 270 | 226 | 235 | 3.27 | 0.0239 | 0.680 | -0.500 | no |
| 271 | 260 | 311 | 2.82 | 0.0293 | 0.655 | -0.925 | no |
| 272 | 341 | 369 | 2.00 | 0.0179 | 0.530 | -1.000 | yes |
| 273 | 381 | 516 | 2.31 | 0.0197 | 0.606 | -0.954 | no |
| 274 | 508 | 583 | 3.22 | 0.0362 | 0.515 | -1.000 | yes |

Only the first ten durable updates were inspected. No live collection, configuration, guard, reward or boundary was changed.
