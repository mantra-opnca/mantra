# Transit compartment absorption (continuous shape)

An absorption delay described as passage through a chain of transit compartments rather than a lag
time: the drug appears gradually, and the number of compartments is estimated as a continuous
quantity. MANTRA evaluates the resulting Gamma-shaped input in closed form.

**Provenance:** adapted from Savic et al. (2007): their transit compartment model with a continuous
number of compartments, in the special case where the absorption compartment empties at the transit
rate, so the whole delay is one chain of identical compartments. Changed: that special case instead
of a separate absorption rate constant, F not estimated (apparent CL and V), illustrative parameter
values and synthetic data.
**Status:** runnable. This example is a regression check, not validation; the kernel is compared with
independent matrix-exponential and quadrature oracles in
[`validation/transit_absorption/`](../../../validation/transit_absorption/README.md).

## Model

`transit_absorption_linear` with no peripheral compartment and `absorption: {model: transit, rate:
KTR_i, n: NN_i}`. A dose `D` given at time 0 enters the central compartment at the rate

    R_in(t) = D * KTR_i^NN * t^(NN - 1) * exp(-KTR_i t) / Gamma(NN)

the density of a chain of `NN` compartments each emptying at `KTR_i`, whose last stage empties into the
central compartment. Its mean, the mean input time, is `MTT = NN / KTR`; the model is parameterized by
`MTT` and `NN`, `KTR_i = NN / MTT_i`. In Savic et al.'s notation the `n` transit compartments deliver a
Gamma(`n + 1`, `ktr`) input into an absorption compartment that empties at `ka`; with `ka = ktr` the
input into the central compartment is Gamma(`n + 2`, `ktr`), so `NN` here is their `n + 2`, and `MTT`
here is their mean transit time plus `1/ka`. The
central compartment eliminates first order:

    dA/dt = R_in(t) - CL_i / V_i * A,   C = A / V_i

evaluated in closed form as the convolution of the Gamma input with the disposition, by positive-term
series (no catastrophic cancellation) for any real `NN > 0`. `inspect-model` reports no separate
backend (`resolved_backend: null`); the three random effects are mu-referenced on the log chart.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 10.0 | L/h | positive | apparent clearance |
| V | 50.0 | L | positive | apparent volume |
| MTT | 1.5 | h | positive | mean input (transit) time |
| NN | 4.0 | 1 | positive | number of transit compartments (continuous) |
| SIGMA_ADD | 0.02 | mg/L | nonnegative | additive residual SD |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD |

`CL_i`, `V_i` and `MTT_i` are log-normal (variances 0.09, 0.04, 0.09), block-diagonal (covariances
held at zero); `NN` has no random effect. [`build.sh`](build.sh) writes the package.

## Data

Synthetic: 20 subjects, 100 mg orally at time 0, sampled at 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4,
6, 8, 12 and 24 h: ten samples in the first 4 h, where the shape of the delay is informed
([`design.py`](design.py); seed 2361108). No covariates or censoring.

## Likelihood and objective

`DV` uses `combined_normal`. The objective is `LaplaceContinuous`, fitted by the default `rtr` with
the `full_observed_laplace_hessian` uncertainty step.

## Running it

```sh
D=examples/models/transit-absorption
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1
```

The fit starts from `CL = 7, V = 70, MTT = 1, NN = 2`, converges in 16 iterations and gives a
qualified uncertainty report:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| CL (L/h) | 10.0 | 10.7 | 0.80 |
| V (L) | 50.0 | 49.7 | 2.3 |
| MTT (h) | 1.5 | 1.52 | 0.11 |
| NN | 4.0 | 4.15 | 0.11 |
| SIGMA_ADD (mg/L) | 0.02 | 0.017 | 0.002 |
| SIGMA_PROP | 0.1 | 0.101 | 0.006 |
| Omega CL, V, MTT | 0.09, 0.04, 0.09 | 0.110, 0.038, 0.094 | 0.035, 0.013, 0.030 |

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. One observed percentile of 42 (the 95th at 4 h) falls just outside its interval.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- Savic et al.'s separate absorption rate constant is not included: with `ka = ktr` the absorption
  compartment is one more compartment of the chain. A distinct `ka` needs a two-stage input the
  `transit_absorption_linear` kernel does not declare; a `generic_ode` with `dosing: {mode: transit}`
  feeding a depot compartment can write it.
- `NN` has no between-subject variability here (the kernel allows it: `NN_i` is an ordinary
  individual parameter).

## References

- Savic RM, Jonker DM, Kerbusch T, Karlsson MO. Implementation of a transit compartment model for
  describing drug absorption in pharmacokinetic studies. J Pharmacokinet Pharmacodyn.
  2007;34(5):711-726. [doi:10.1007/s10928-007-9066-0](https://doi.org/10.1007/s10928-007-9066-0)
- Mould DR, Upton RN. Basic concepts in population modeling, simulation, and model-based drug
  development - Part 2: introduction to pharmacokinetic modeling methods. CPT Pharmacometrics Syst
  Pharmacol. 2013;2:e38. [doi:10.1038/psp.2013.14](https://doi.org/10.1038/psp.2013.14)
