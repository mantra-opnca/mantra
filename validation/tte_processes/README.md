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
<!-- objective:end -->

## Recovery

Each data set is fitted by MANTRA and by the reference. The last column is the mean shift of the
wrong likelihood's estimate from the right one's, on the same data sets.

<!-- recovery:start -->
<!-- recovery:end -->

![Estimates by arm, under the declared and the wrong likelihood](assets/recovery.png)

A first full run, of 60 data sets an arm, lost 2 of its 60 assessed fits. In each, one subject missed
every visit but a late last one, after the end of follow-up the study had declared: the fit converged,
and the simulation that follows it then had no visit to find that subject at. The study now declares
the end its visits can reach, and MANTRA refuses such a record by name before it fits. The other five
arms had met every criterion. The run above has 40 data sets an arm, the two that were lost among them,
to stay within the machine time set for it.

## Simulation

Simulated event times against their exact marginal law, and the arm's own structure: the visit an
event is found at, the cause it is given, the count of events a subject has.

<!-- simulation:start -->
<!-- simulation:end -->

## Curves

The observed curve of each arm's predictive check against the reference's estimate and R's
`survival`.

<!-- curves:start -->
<!-- curves:end -->

## What this does not cover

Recurrence ended by death, unknown or interval-censored causes, interval counts, events that change
the PK or PD, informative visits, and simulation above the subject level are refused by name, not
approximated. The arms have one random effect on the log hazard; nothing here speaks for sparse
designs, which are [`validation/discrete_geometry`](../discrete_geometry/README.md)'s subject.

## Reproduce

`just on-demand tte-processes` (R with `survival` and `jsonlite`). `just validation` runs one data set
an arm and writes [`README.smoke.md`](README.smoke.md).
