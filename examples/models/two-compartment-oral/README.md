# Two-compartment oral absorption

First-order absorption from a gut depot into a two-compartment system: a rise, a fast distribution
phase and a slow terminal phase. The example also shows a covariance structure in which CL and V1
are correlated while Ka varies independently, and a simulation from the fitted model.

**Provenance:** inspired by the two-compartment oral model in Mould & Upton (2013, Part 2);
illustrative parameter values, not a reproduction of a published analysis.
**Status:** runnable. This example is a regression check, not validation; the mammillary kernel and
its depots are checked in [`validation/mammillary/`](../../../validation/mammillary/README.md) and
[`validation/analytical/`](../../../validation/analytical/README.md).

## Model

A `mammillary_linear` component with one peripheral compartment and one first-order depot
(`dosing: {mode: depot, depots: [{rate_constant: KA_i, dosing: bolus}]}`), so each extravascular dose
enters the depot as a bolus:

    dAd/dt = -KA_i Ad
    dA1/dt =  KA_i Ad - (CL_i + Q_i)/V1_i A1 + Q_i/V2_i A2
    dA2/dt =  Q_i/V1_i A1 - Q_i/V2_i A2
    C(t)   =  A1 / V1_i

evaluated in closed form on the `analytical_spectral` backend (`inspect-model`). F is 1: CL, V1, Q
and V2 are apparent oral values.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 5.0 | L/h | positive | apparent clearance |
| V1 | 30.0 | L | positive | apparent central volume |
| Q | 8.0 | L/h | positive | intercompartmental clearance |
| V2 | 100.0 | L | positive | apparent peripheral volume |
| KA | 1.5 | 1/h | positive | absorption rate constant |
| SIGMA_ADD | 0.02 | mg/L | nonnegative | additive residual SD |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD |

`CL_i`, `V1_i` and `KA_i` are log-normal (variances 0.09, 0.04, 0.09); Q and V2 have no random effect.
The block declares the structure `[[ETA_CL, ETA_V1], [ETA_KA]]`: the CL-V1 covariance is estimated
(it starts at 0) and the covariances with `ETA_KA` are structural zeros. [`build.sh`](build.sh) writes
the package.

## Data

Synthetic: 20 subjects, 100 mg orally at time 0, sampled at 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 24,
48 and 72 h ([`design.py`](design.py); seed 2361105). No covariates or censoring.

## Likelihood and objective

`DV` uses `combined_normal`. The objective is `LaplaceContinuous`, fitted by the default `rtr` with the
`full_observed_laplace_hessian` uncertainty step.

## Running it

```sh
D=examples/models/two-compartment-oral
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1 --max-iterations 100 --output fit.json
target/release/mantra simulate $D/model.json $D/events.json --fit fit.json --seed 13 --threads 1
```

The fit starts from `CL = 3, V1 = 50, Q = 4, V2 = 150, KA = 0.8`. It needs more than the default 30
iterations (at 30 it stops unconverged, 4.4 nats above the optimum with a gradient norm of 1.5), so
the workflow sets 100; it converges
with a qualified uncertainty report:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| CL (L/h) | 5.0 | 5.12 | 0.38 |
| V1 (L) | 30.0 | 30.1 | 1.5 |
| Q (L/h) | 8.0 | 8.08 | 0.22 |
| V2 (L) | 100.0 | 100.3 | 3.6 |
| KA (1/h) | 1.5 | 1.74 | 0.11 |
| SIGMA_ADD (mg/L) | 0.02 | 0.018 | 0.003 |
| SIGMA_PROP | 0.1 | 0.105 | 0.007 |
| Omega CL, V1, KA | 0.09, 0.04, 0.09 | 0.107, 0.028, 0.027 | |
| Cov(CL, V1) | 0 | -0.013 | |

The 20 drawn `ETA_KA` values have a sample variance of 0.072 and a mean of 0.07, part of the reason
for the low Omega KA and the high KA.

`simulate --fit fit.json` simulates the design with the fit report's estimates replacing the
package's values, the raw material of a visual predictive check (`mantra vpc`).

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. Two observed 5th percentiles of 39 statistics (at 8 h and 72 h) fall just outside their intervals, about what 90% intervals lead one to expect.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- Q and V2 carry no between-subject variability; absorption has no lag.
- Twenty subjects estimate the Ka variance poorly.

## References

- Mould DR, Upton RN. Basic concepts in population modeling, simulation, and model-based drug
  development - Part 2: introduction to pharmacokinetic modeling methods. CPT Pharmacometrics Syst
  Pharmacol. 2013;2:e38. [doi:10.1038/psp.2013.14](https://doi.org/10.1038/psp.2013.14)
