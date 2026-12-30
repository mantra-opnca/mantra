# Event processes: delayed entry, recurrence, assessments, competing causes

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just on-demand tte-processes`; a smoke run never writes it.

<!-- objective:start -->
| arm | largest relative difference | wrong likelihood | its difference at the truth |
|---|---:|---|---:|
| assessed (interval-censored) | 4.4e-08 | event imputed at the later visit | +204.4 nats |
| competing causes | 4.7e-08 | cause by cumulative hazard share | +2.1 nats |
| delayed entry, entrant population | 6.8e-08 | entry ignored | +71.3 nats |
| delayed entry, origin population | 1.6e-07 | frailty of the unselected population | +4.8 nats |
| recurrent, gap time | 3.0e-08 | total-time clock | +25.1 nats |
| recurrent, total time | 1.7e-08 | a first-event term per event | +942.5 nats |
<!-- objective:end -->

<!-- recovery:start -->
| arm | planned | fitted | converged | largest difference from the reference estimate | parameter | mean log error | SE | RMSE (log) | shift under the wrong likelihood |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| assessed (interval-censored) | 1 | 1 | 1 | 4.3e-07 | `G` | +0.834 | - | 0.834 | +2.111 |
|  |  |  |  |  | `H0` | -0.236 | - | 0.236 | -2.008 |
| competing causes | 1 | 1 | 1 | 8.1e-08 | `G` | -0.140 | - | 0.140 | +0.644 |
|  |  |  |  |  | `H0` | +0.026 | - | 0.026 | -0.227 |
| delayed entry, entrant population | 1 | 1 | 1 | 3.2e-06 | `G` | +0.387 | - | 0.387 | +2.258 |
|  |  |  |  |  | `H0` | -0.231 | - | 0.231 | -2.076 |
| delayed entry, origin population | 1 | 1 | 1 | 5.8e-06 | `G` | +0.794 | - | 0.794 | -0.389 |
|  |  |  |  |  | `H0` | -0.439 | - | 0.439 | +0.045 |
| recurrent, gap time | 1 | 1 | 1 | 1.8e-06 | `G` | +0.609 | - | 0.609 | -2.385 |
|  |  |  |  |  | `H0` | -0.203 | - | 0.203 | +0.502 |
|  |  |  |  |  | `OMEGA` | +0.135 | - | 0.135 | -0.769 |
| recurrent, total time | 1 | 1 | 1 | 1.4e-06 | `G` | -0.185 | - | 0.185 | +2.052 |
|  |  |  |  |  | `H0` | -0.007 | - | 0.007 | -2.084 |
|  |  |  |  |  | `OMEGA` | +0.036 | - | 0.036 | -5.008 |
<!-- recovery:end -->

<!-- simulation:start -->
| arm | replicates | failures | against the exact law | control |
|---|---:|---:|---|---|
| assessed (interval-censored) | 10 | 0 | events found at the first visit: z = +0.22 | - |
| competing causes | 10 | 0 | times: KS p = 0.85; causes: z = -0.21 | cumulative shares: z = +11.1 |
| delayed entry, entrant population | 10 | 0 | times: KS p = 0.81 | - |
| delayed entry, origin population | 10 | 0 | times: KS p = 0.77 | - |
| recurrent, gap time | 10 | 0 | times: KS p = 0.85; events per subject: p = 0.85 | frailty redrawn at each event: p = 1e-28 |
| recurrent, total time | 10 | 0 | times: KS p = 0.85; events per subject: p = 0.30 | frailty redrawn at each event: p = 1e-48 |
<!-- simulation:end -->

<!-- curves:start -->
| arm | quantity | estimator | largest difference from the reference | from R `survival` |
|---|---|---|---:|---:|
| assessed (interval-censored) | `event_free_by_assessment` | `turnbull` | 3e-07 | not run |
| competing causes | `cumulative_incidence` | `aalen_johansen` | 0e+00 | not run |
| delayed entry, entrant population | `event_free` | `kaplan_meier` | 0e+00 | not run |
| delayed entry, origin population | `event_free` | `kaplan_meier` | 0e+00 | not run |
| recurrent, gap time | `mean_cumulative_count` | `mean_cumulative_count` | 0e+00 | not run |
| recurrent, total time | `mean_cumulative_count` | `mean_cumulative_count` | 0e+00 | not run |
<!-- curves:end -->

<!-- evidence-tier: smoke -->
