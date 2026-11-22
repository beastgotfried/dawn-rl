# Run024 startup lease failure timeline

The immediate stop is explained by measured processing delays exhausting the **previous200ms held-action lease**. The underlying reason those stages slowed remains unresolved. The run failed during startup validation after13partial transitions, before training status or a new checkpoint existed. Completed policy201 remains the resume checkpoint.

| Stage | Monotonic timestamp | Duration or remaining budget |
|---|---:|---:|
|Policy frame208 captured|141662.119751640|—|
|Frame208 selected|141662.147399166|27.647526ms old;73.181313ms oldlease remains|
|Collector copy starts|141662.177744708|30.345542ms after selection, unsplit|
|Collector copy ends|141662.177803333|0.058625ms copy|
|Inference starts|141662.177810375|58.058735ms input age|
|Inference ends|141662.219804625|41.994250ms inference;0.775854ms oldlease remains|
|Oldlease expires|141662.220580479|Origin frame202 captured141662.020580479 plus200ms|
|Failure latched|141662.220754375|0.173896ms after oldlease|
|Next control tick|141662.247277958|26.523583ms after failure|

The previous13inferences had median3.244709ms and maximum3.688000ms. The final41.994250ms inference is directly measured. The selected-frame input was58.058735ms old at inference entry, inside the80ms input gate. No new transport.apply call occurred: the prior-lease guard rejects before dispatch. Its exact check timestamp is not retained; it falls between lease expiry and the failure latch.

The30.345542ms interval after selection is **not a measured visual-reward duration**. Main-launcher instrumentation does not split reward estimation, result construction, environment image copies and other intervening work. No GC overlaps the critical interval.

Frame211 was already published at141662.214834083,4.970542ms before inference returned. Therefore the evidence does not support blaming an empty capture.latest wait at step entry. Nearby perception also slowed: frame209 took14.605583ms after shared take; frame210 took33.338792ms, including29.775459ms preprocessing; frame211 took9.880500ms and had31.525328ms source-to-callback delay. The211→212 source timestamp interval grew to35.948992ms. Native callback timing cannot identify when a producer finished or when network bytes arrived.

The native trace retains1905events with zero dropped/overwritten trace events; perception retains237rows with no ring overwrite. Nativeframe212 was decoded afterfailure and did not enter the perception trace; transport reports one consumer overwrite. Both savedPNGs show ordinary upright gameplay at1m and2m, without a terminal overlay. Cleanup reports closed transport and exited bridge/guardian workers.

Tightening selection alone to20ms would reject the chosen208frame. Subsequent209/210/211 publication ages were already24.50/45.62/43.47ms. A successful counterfactual replacement cannot be claimed.

No host sampler or split reward-stage profile exists for024. Wall-time minus calling-thread CPU is not used to infer host, scheduler, GIL, GPU, source or preview causality. No source change, restart, threshold change, test or device operation was performed.
