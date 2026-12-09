# Two-compartment IV bolus

Biexponential disposition: after an IV bolus the concentration falls quickly while the drug
distributes into a peripheral compartment, then slowly as it is eliminated. The example shows the
`mammillary_linear` component, the exact observed Hessian of the population objective and the
conditional diagnostics (`diagnostics`).

**Provenance:** inspired by the two-compartment model in Mould & Upton (2013, Part 2); illustrative
parameter values, not a reproduction of a published analysis.
**Status:** runnable. This example is a regression check, not validation; the mammillary kernel is
checked in [`validation/mammillary/`](../../../validation/mammillary/README.md) and
[`validation/analytical/`](../../../validation/analytical/README.md).

## Model

A `mammillary_linear` component with one peripheral compartment and `dosing: {mode: direct, route:
iv_bolus}`. With `k10 = CL_i/V1_i`, `k12 = Q_i/V1_i`, `k21 = Q_i/V2_i`:

    dA1/dt = -(k10 + k12) A1 + k21 A2        A1(0+) = Dose
    dA2/dt =  k12 A1 - k21 A2
    C(t)   = A1 / V1_i = (Dose / V1_i) * (c_a exp(-alpha t) + c_b exp(-beta t))

MANTRA evaluates it in closed form: `inspect-model` resolves the component to the
`analytical_spectral` backend (the spectral decomposition of the rate matrix, chosen from the
peripheral count; four or more peripherals would move to the matrix exponential with a notice).

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 10.0 | L/h | positive | clearance |
| V1 | 20.0 | L | positive | central volume |
| Q | 15.0 | L/h | positive | intercompartmental clearance |
| V2 | 60.0 | L | positive | peripheral volume |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD |

`CL_i = CL * exp(ETA_CL)`, `V1_i = V1 * exp(ETA_V1)`, `Q_i = Q`, `V2_i = V2`. One block `IIV` of
`(ETA_CL, ETA_V1)`, covariance `[[0.09, 0], [0, 0.04]]`, its covariance cell estimated (no declared
structure). [`build.sh`](build.sh) writes the package.

## Data

Synthetic: 16 subjects, 100 mg IV bolus at time 0, sampled at 0.1, 0.25, 0.5, 1, 1.5, 2, 4, 6, 8, 12,
24 and 36 h ([`design.py`](design.py); seed 2361104). No covariates or censoring.

## Likelihood and objective

`DV` uses `proportional_normal`. The objective is `LaplaceContinuous`, fitted by the default `rtr`
with the `full_observed_laplace_hessian` uncertainty step.

The `information` workflow reports `population_laplace_nll_observed_hessian` at the package's values:
the exact observed curvature (second total derivative) of the full `LaplaceContinuous` objective on
the realized data, through the conditional modes by the implicit function theorem, with no
expectation and no finite differencing. Its coordinates are the fit's charts: `log_CL`, `log_V1`,
`log_Q`, `log_V2`, `log_SIGMA_PROP` and Omega's three log-Cholesky coordinates.

The `diagnostics` workflow reports conditional diagnostics at the package's values: each subject's
empirical Bayes estimates (the conditional modes), eta shrinkage (`1 - SD(EBE)/omega`; about 18% for
CL and 36% for V1 here) and epsilon shrinkage.

## Running it

```sh
D=examples/models/two-compartment-iv
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra information $D/model.json $D/events.json --kind population_laplace_nll_observed_hessian --threads 1
target/release/mantra diagnostics $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1 --max-iterations 100
```

The checked fit starts from `CL = 6, V1 = 30, Q = 25, V2 = 40`. With the default budget of 30
iterations it stopped one step short of the gradient test (objective within 2e-7 of its optimum,
trust region shrinking around a step it could not resolve), so the workflow raises the budget to 100;
it then converges in 38 iterations with a qualified uncertainty report:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| CL (L/h) | 10.0 | 11.0 | 0.66 |
| V1 (L) | 20.0 | 19.9 | 0.69 |
| Q (L/h) | 15.0 | 14.9 | 0.35 |
| V2 (L) | 60.0 | 60.5 | 0.90 |
| SIGMA_PROP | 0.1 | 0.106 | 0.006 |
| Omega CL | 0.09 | 0.057 | |
| Omega V1 | 0.04 | 0.013 | |

The 16 drawn effects have sample variances 0.060 (CL) and 0.019 (V1) and an `ETA_CL` mean of 0.08,
which account for the variance estimates and the high CL.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. Every observed percentile lies inside its simulated interval.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- Q and V2 carry no between-subject variability.
- The diagnostics run at the generating values, not at the fit's estimates.

## References

- Mould DR, Upton RN. Basic concepts in population modeling, simulation, and model-based drug
  development - Part 2: introduction to pharmacokinetic modeling methods. CPT Pharmacometrics Syst
  Pharmacol. 2013;2:e38. [doi:10.1038/psp.2013.14](https://doi.org/10.1038/psp.2013.14)
