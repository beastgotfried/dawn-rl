# Run029 exact optimizer masks

Verified the frozen21 review using the saved policy264 CPU shuffle generator. All20 logged stopping minibatches match exactly in order; all21 optimizer step, exposure and coverage counter sets match. No model or optimizer ran.

The comparison remains zero-based rollouts1–10 versus11–20. Earlier coverage is100%; later3441/3889rows were directly optimized (88.48%). All448 skipped row identities are now known;370 previously unknown identities were resolved.

| Rollout | Maximum m | Optimized / submitted | Risk optimized / total | Recovery proxy optimized / total | Terminal row optimized |
|---:|---:|---:|---:|---:|---:|
|15|254|256/270|25/26|0/0|1/1|
|18|522|320/646|14/26|3/5|1/1|
|19|452|416/524|24/31|0/0|1/1|

| Later cohort category | Directly optimized / submitted | Coverage |
|---|---:|---:|
|confirmed_topple_risk|158/178|88.76%|
|high_tilt_outcome|550/592|92.91%|
|negative_topple_cost|134/151|88.74%|
|positive_measured_progress|2235/2554|87.51%|
|low_tilt_progress_within_one_second_after_confirmed_risk|11/13|84.62%|
|last_two_source_seconds|193/205|94.15%|
|terminal_row|10/10|100.00%|
|measured_distance_150_to_170m|349/361|96.68%|
|measured_distance_410_to_430m|61/85|71.76%|
|measured_distance_500_to_530m|161/189|85.19%|

Exact identities establish missing direct exposure; they do not establish a causal explanation or representative sampling under content-dependent KL stopping. Short151–169m failures began before incomplete first epochs. Failed partials remain excluded.

The recovery label is only low-tilt measured progress within one source second after confirmed risk. It does not establish wheel contact or a safe recovery. PPO computes GAE before minibatching, so skipped rows can still influence preceding rows’ targets.

Executed with one CPU Torch thread and one inter-op thread while trainer40086 was absent. No source/config/manifest edits, model construction, inference, optimizer run, device activity, or test suite.
