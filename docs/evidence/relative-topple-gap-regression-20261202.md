# Relative topple incident continuity correction

Offline review on 2026-12-02 found that retaining the paid incident balance alone was insufficient. A missing sample or source-context change erased the incident's confirmed status and direction. The next temporary sample chain could then use the weaker, unconfirmed 5-degree reversal rule or choose the opposite direction after inversion. Either path could falsely declare recovery and replenish a previously capped incident.

The correction separates two kinds of state:

| State | Evidence gap | Measured recovery | New episode |
| --- | --- | --- | --- |
| Temporary sample chain, relative rotation, local peak, current confirmation | Clear; next chain starts from zero motion | Clear | Clear |
| Confirmed incident flag and original rotation direction | Retain | Clear | Clear |
| Incident paid balance | Retain | Clear | Clear |
| Episode paid balance | Retain | Retain | Clear |

An incident that was confirmed before a gap keeps its **10-degree reversal requirement**, including while its new sample chain is still unconfirmed. Direction stays relative to the original confirmed incident rather than being inferred again from the sign of a post-gap image angle. Only freshly observed, contiguous angular increments enter the new relative rotation. No angle change, reversal, or charge is inferred across the missing interval. The new chain must meet the existing sample, duration, and outward-motion confirmation requirements before charging resumes. A qualified upright image below 60 degrees can still end the incident; the same sample that breaks provenance or violates motion bounds cannot claim that recovery.

New mandatory v3 audit fields expose the retained state:

- `topple_risk_incident_confirmed`: whether a confirmed incident remains unresolved, independently of current-chain confirmation.
- `topple_risk_incident_direction`: its original signed direction, or zero when no confirmed incident remains.

The collector checks these fields against active-row algebra, recovery claims, and paid balances. Independent monitor replay reconstructs them from raw pose, source, time, and eligibility evidence. A row-only check cannot establish past incident history; the stateful replay rejects a locally consistent forged reset after a six-degree dip.

The regression tests include both reported sequences at 0.1-second intervals and their mirrored directions:

1. `[70, 80, 90] + [95] * 22 + [None, 95, 89, 99, 109, 114, 119]`: after saturation, the six-degree dip no longer declares recovery. Incident and episode totals both remain 0.5; the post-gap sequence adds zero penalty.
2. `[150, 160, 174, 179, -179, -170, -160, -150]`, with a context break at `-160`: the retained direction remains positive, fresh rotation starts at zero at `-160`, and subsequent outward rotation does not claim reversal recovery. An extended sequence verifies reconfirmation before charging resumes.
3. `[70, 80, 90, 95, None, 130, 124, 120]`: the unobserved change to 130 degrees is not integrated; the freshly observed six-degree reversal is insufficient; the subsequent total ten-degree reversal resets the incident balance without refunding episode penalty or charging the recovery interval.

Coverage also includes a confirmed-but-not-yet-paid incident, qualified upright recovery after a missing sample, every existing evidence-break type, mandatory audit fields, forged provenance, and late-terminal preservation.

Validation: **451 tests passed**, covering v1/v2/v3 trackers, independent monitor replay, collector reward auditing, and live-training contracts. This is offline contract evidence. No native device run, visual pose-accuracy validation, or driving-performance improvement is claimed. Reward rates and caps remain unchanged.
