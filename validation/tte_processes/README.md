# Event processes: delayed entry, recurrence, assessments, competing causes

Issue #401. A `time_to_event` endpoint may declare when a subject's risk starts, whether its events
recur, the visits an event is found at, and the causes that compete for it
([`docs/model-ir.md`](../../docs/model-ir.md), "Event processes"). This study asks, for each, whether
MANTRA scores, fits, simulates and checks that process, or a neighbouring one.

The reference, [`tte_process_oracle.py`](../scripts/tte_process_oracle.py), shares no code with the
engine. It writes each arm's hazard and cumulative hazard in closed form or by SciPy quadrature,
integrates the random effect itself, draws its own data by its own path simulator, and finds its own
estimates. Beside each arm it scores the plausible wrong likelihood, which the study must tell apart.
The criteria were fixed in [`tte_process_evidence.py`](../scripts/tte_process_evidence.py) before the
run, and its renderer refuses to write this page if one no longer holds.

## The objective

The largest relative difference between MANTRA's marginal objective and the reference integral over
three parameter points, and what the wrong likelihood would have said of the same data at the truth.

<!-- objective:start -->
| arm | largest relative difference | wrong likelihood | its difference at the truth |
|---|---:|---|---:|
| assessed (interval-censored) | 4.3e-08 | event imputed at the later visit | +406.9 nats |
| competing causes | 5.3e-08 | cause by cumulative hazard share | +8.1 nats |
| delayed entry, entrant population | 6.0e-08 | entry ignored | +153.8 nats |
| delayed entry, origin population | 1.5e-07 | frailty of the unselected population | +7.8 nats |
| recurrent, gap time | 2.9e-08 | total-time clock | +46.8 nats |
| recurrent, total time | 1.6e-08 | a first-event term per event | +2145.1 nats |
<!-- objective:end -->

## Recovery

Each data set is fitted by MANTRA and by the reference. The last column is the mean shift of the
wrong likelihood's estimate from the right one's, on the same data sets.

<!-- recovery:start -->
| arm | planned | fitted | converged | largest difference from the reference estimate | parameter | mean log error | SE | RMSE (log) | shift under the wrong likelihood |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| assessed (interval-censored) | 60 | 60 | 60 | 4.6e-05 | `G` | -0.064 | 0.060 | 0.464 | +2.205 |
|  |  |  |  |  | `H0` | +0.010 | 0.020 | 0.155 | -1.665 |
| competing causes | 60 | 60 | 60 | 3.6e-07 | `G` | +0.019 | 0.018 | 0.136 | +0.587 |
|  |  |  |  |  | `H0` | +0.007 | 0.013 | 0.101 | -0.227 |
| delayed entry, entrant population | 60 | 60 | 60 | 8.0e-06 | `G` | +0.020 | 0.067 | 0.517 | +3.103 |
|  |  |  |  |  | `H0` | -0.039 | 0.029 | 0.229 | -2.659 |
| delayed entry, origin population | 60 | 60 | 60 | 7.1e-06 | `G` | +0.050 | 0.057 | 0.444 | -0.361 |
|  |  |  |  |  | `H0` | -0.024 | 0.030 | 0.236 | -0.079 |
| recurrent, gap time | 60 | 60 | 60 | 2.5e-05 | `G` | -0.042 | 0.038 | 0.296 | -1.972 |
|  |  |  |  |  | `H0` | +0.003 | 0.015 | 0.116 | +0.283 |
|  |  |  |  |  | `OMEGA` | -0.026 | 0.023 | 0.178 | -0.561 |
| recurrent, total time | 60 | 60 | 60 | 7.8e-06 | `G` | +0.014 | 0.023 | 0.179 | +1.859 |
|  |  |  |  |  | `H0` | -0.010 | 0.015 | 0.118 | -2.080 |
|  |  |  |  |  | `OMEGA` | -0.019 | 0.019 | 0.147 | -11.401 |
<!-- recovery:end -->

![Estimates by arm, under the declared and the wrong likelihood](assets/recovery.png)

A first full run, of 60 data sets an arm, lost 2 of its 60 assessed fits. In each, one subject missed
every visit but a late last one, after the end of follow-up the study had declared: the fit converged,
and the simulation that follows it then had no visit to find that subject at. The study now declares
the end its visits can reach, and MANTRA refuses such a record by name before it fits. The other five
arms had met every criterion. The run above is of the same 60 data sets an arm, the two that were lost
among them.

## Simulation

Simulated event times against their exact marginal law, and the arm's own structure: the visit an
event is found at, the cause it is given, the count of events a subject has.

<!-- simulation:start -->
| arm | replicates | failures | against the exact law | control |
|---|---:|---:|---|---|
| assessed (interval-censored) | 60 | 0 | events found at the first visit: z = +1.85 | - |
| competing causes | 60 | 0 | times: KS p = 0.07; causes: z = -0.78 | cumulative shares: z = +38.2 |
| delayed entry, entrant population | 60 | 0 | times: KS p = 0.07 | - |
| delayed entry, origin population | 60 | 0 | times: KS p = 0.76 | - |
| recurrent, gap time | 60 | 0 | times: KS p = 0.07; events per subject: p = 0.61 | frailty redrawn at each event: p = 0e+00 |
| recurrent, total time | 60 | 0 | times: KS p = 0.07; events per subject: p = 0.64 | frailty redrawn at each event: p = 0e+00 |
<!-- simulation:end -->

## Curves

The observed curve of each arm's predictive check against the reference's estimate and R's
`survival`.

<!-- curves:start -->
| arm | quantity | estimator | largest difference from the reference | from R `survival` |
|---|---|---|---:|---:|
| assessed (interval-censored) | `event_free_by_assessment` | `turnbull` | 7e-06 | 1e-03 |
| competing causes | `cumulative_incidence` | `aalen_johansen` | 0e+00 | 2e-15 |
| delayed entry, entrant population | `event_free` | `kaplan_meier` | 0e+00 | 4e-16 |
| delayed entry, origin population | `event_free` | `kaplan_meier` | 0e+00 | 6e-16 |
| recurrent, gap time | `mean_cumulative_count` | `mean_cumulative_count` | 0e+00 | 5e-15 |
| recurrent, total time | `mean_cumulative_count` | `mean_cumulative_count` | 0e+00 | 4e-15 |

R's side: R version 4.6.1 (2026-06-24), `survival` 3.8.6.
<!-- curves:end -->

## What this does not cover

Recurrence ended by death, unknown or interval-censored causes, interval counts, events that change
the PK or PD, informative visits, and simulation above the subject level are refused by name, not
approximated. The arms have one random effect on the log hazard; nothing here speaks for sparse
designs, which are [`validation/discrete_geometry`](../discrete_geometry/README.md)'s subject.

## Reproduce

`just on-demand tte-processes` (R with `survival` and `jsonlite`). `just validation` runs one data set
an arm and writes [`README.smoke.md`](README.smoke.md).

<!-- evidence-tier: full -->
