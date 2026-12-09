# One-compartment IV bolus

The simplest disposition model: a dose injected into one well-stirred compartment and eliminated by
a first-order process. Use it to learn how a model package is built with `mantra model` commands,
what the compiled plan says about it (`inspect-model`), and how a population fit reports its
estimates and their uncertainty.

**Provenance:** inspired by the one-compartment intravenous model in Mould & Upton (2013, Part 2), a
textbook form with illustrative parameter values, not a reproduction of a published analysis.
**Status:** runnable. This example is a regression check, not validation. The closed-form kernel is
checked against analytical references in [`validation/analytical/`](../../../validation/analytical/README.md)
and the basic population workflow in [`validation/basic/`](../../../validation/basic/README.md).

## Model

The structural component is `one_compartment_linear` with `administration: iv_bolus`, evaluated in
closed form (the kernel has no separate execution backend: `inspect-model` reports
`resolved_backend: null` and no compilation notice):

    C(t) = Dose / V_i * exp(-(CL_i / V_i) * t)

summed over doses by superposition. The state is the central amount (mg); the endpoint is its
concentration `A / V` (mg/L).

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 5.0 | L/h | positive | clearance |
| V | 50.0 | L | positive | volume of distribution |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD |

Individual parameters are log-normal: `CL_i = CL * exp(ETA_CL)`, `V_i = V * exp(ETA_V)`. One
subject-level block `IIV` holds `(ETA_CL, ETA_V)` with covariance `[[0.09, 0], [0, 0.04]]`
(about 30% and 20% CV). The block declares no structure, so its covariance is a free parameter:
the zero is the starting value, and the fit estimates it.

The package is written by [`build.sh`](build.sh) with `mantra model` commands (`new`,
`add-structural`, `add-component`, `add-endpoint`); the check replays it and compares the semantic
hash.

## Data

Synthetic: 16 subjects, each given 500 mg as an IV bolus at time 0 (`administration: iv`) and sampled
at 0.25, 0.5, 1, 2, 4, 6, 8, 12 and 24 h (`DV`, mg/L). [`design.py`](design.py) writes the design;
`examples.py generate-data` simulates it from the model's own values with seed 2361101 (random
effects and residual noise drawn). There are no covariates, no censored or missing records, and the
dose precedes any record at the same time by `order`.

## Likelihood and objective

`DV` uses `proportional_normal`: `y ~ N(C, (SIGMA_PROP * C)^2)`. The population objective is
`LaplaceContinuous`. The fit uses the default optimizer, `rtr` (Riemannian trust region on the
product manifold of the parameter charts, with the Fisher information metric); `proportional_normal`
has an exact per-record Fisher weight, so the expected-information metric is available. The
uncertainty step reports `full_observed_laplace_hessian`: the observed Hessian of the Laplace
objective in the fit's charts (log for positive parameters, log-Cholesky for Omega), pushed to
natural units by the delta method.

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/one-compartment-iv-bolus
target/release/mantra model check $D/model.json
target/release/mantra inspect-model $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1
```

`inspect-model` shows the compiled plan: the component's authored kind and backend, that both
effects are mu-referenced on the log chart (proved structurally), and that the model reads no
clock. The checked fit starts from `CL = 3, V = 80` (set on a copy with `mantra model
set-parameter`), converges in well under a second and reports a qualified uncertainty report
(`expected/fit.json`):

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| CL (L/h) | 5.0 | 5.17 | 0.40 |
| V (L) | 50.0 | 49.2 | 2.2 |
| SIGMA_PROP | 0.1 | 0.094 | 0.006 |
| Omega CL | 0.09 | 0.092 | 0.033 |
| Omega V | 0.04 | 0.031 | 0.011 |
| Cov(CL, V) | 0 | 0.025 | 0.015 |

The 16 drawn `ETA_V` values have a sample variance of 0.034, so the low `Omega V` estimate is the
sample, not the fit.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. Every observed percentile lies inside its simulated interval.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- Sixteen subjects are a demonstration, not a recovery study.
- No covariates, no censoring; see `one-compartment-oral` for an LLOQ record and the
  variability-and-covariates section for covariate models.

## References

- Mould DR, Upton RN. Basic concepts in population modeling, simulation, and model-based drug
  development - Part 2: introduction to pharmacokinetic modeling methods. CPT Pharmacometrics Syst
  Pharmacol. 2013;2:e38. [doi:10.1038/psp.2013.14](https://doi.org/10.1038/psp.2013.14)
