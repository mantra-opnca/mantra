# Simulation-estimation of population designs (issue #49)

On demand (`just design-simest`, the full tier: 200 keyed replicates per design). The report is
stamped with the revision it ran at. `README.smoke.md` is the every-commit slice (6 replicates, three
scenarios).

A design's information predicts how well the parameters will be estimated. This study simulates the
studies the designs describe and fits them, with no other way to the answer.

**How it runs.** `validation/scripts/design_simest_evidence.py` runs the real `mantra design-sampling`
CLI with `simulation_estimation` on each scenario. The baseline, rounded (where an allocation is
searched), selected and reference designs are each:
* materialized as the event document a study would run;
* simulated from the truth on common random numbers (the same random effects per subject id, the
  same residual per record);
* fitted replicate by replicate with the default `Rtr` from a start 20% away.

Every replicate stays in its denominator. Recovery is on each parameter's chart coordinate. Each
information operator's predicted SE sits beside the empirical SD, and each operator's predicted gain
over the baseline sits beside the realized one (`ln det` of the recovery parameters' covariance).

**Scenarios.** All are on the oral one-compartment model with combined error and IIV on CL, V and Ka
(CL-V correlated), unless noted.

| scenario | what varies |
|---|---|
| `base` | one group of 24, four movable samples in `(0, 24)` h; FO information with the Laplace and eta-zero operators as comparators |
| `sparse`, `rich` | three groups of 16 with two samples each (one schedule of two samples cannot inform eleven coordinates, and mantra refuses it as rank deficient); one group of 16 with six samples |
| `low_variability`, `high_variability` | Omega x 0.25 and residual SDs x 0.5; Omega x 4 and residual SDs x 2 |
| `allocation` | 30 subjects over three fixed elementary schedules: relaxed, rounded and exchanged allocations |
| `unbalanced` | two groups of 24 and 6, three movable samples each |
| `two_endpoint` | an indirect-response PK/PD model, concentration and response sampled alternately |
| `timing` | `base`, each sample taken at its design time plus a uniform error of up to 0.5 h |
| `misspecified` | `base`, simulated with CL 50% higher and Ka 40% lower than the design point; the designs for a narrow and a wide prior on log CL and log Ka are references |
| `laplace` | the Laplace expected information as the search's operator (256 virtual subjects; FO criterion as the Hessian model; re-evaluated on fresh draws), against the FO-optimal design |

## Denominators

<!-- denominators:start -->
<!-- denominators:end -->

## Recovery of the fixed effects

<!-- recovery:start -->
<!-- recovery:end -->

![SD over predicted SE](assets/sd_over_predicted.png)

## Predicted and realized gains

<!-- gains:start -->
<!-- gains:end -->

## The Laplace search

<!-- laplace:start -->
<!-- laplace:end -->

## Reproduce

```sh
just on-demand design-simest      # the full tier, on a clean tree; commit the reports
just design-simest-smoke          # the every-commit slice
```
