# Oral absorption with a lag time, repeated dosing to steady state

A first-order oral absorption model with an absorption lag, given every 12 hours until the
concentrations reach steady state. It shows a model-declared dose quantity (the lag belongs to the
model, not to the dose records), troughs recorded immediately before a dose, and a dense simulated
profile on a sample grid.

**Provenance:** inspired by the first-order absorption model with a lag time in Mould & Upton (2013,
Part 2); illustrative parameter values, not a reproduction of a published analysis.
**Status:** runnable. This example is a regression check, not validation; the closed-form kernel is
checked in [`validation/analytical/`](../../../validation/analytical/README.md) and the population
workflow in [`validation/basic/`](../../../validation/basic/README.md).

## Model

`one_compartment_linear` with `administration: extravascular_first_order`, in closed form. A dose
`D` given at `t_d` enters the depot at `t_d + TLAG_i`; with `k = CL_i / V_i`, its contribution is

    C_d(t) = D * KA_i / (V_i * (KA_i - k)) * (exp(-k s) - exp(-KA_i s)),   s = t - t_d - TLAG_i > 0

and zero before, summed over all doses (F = 1; CL and V are apparent oral values). The lag is the
component's `dose_values.lag = {source: individual, id: TLAG_i}`, applied to every dose; a dose record
that also carried a lag would be refused at binding, never merged.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 5.0 | L/h | positive | apparent clearance |
| V | 50.0 | L | positive | apparent volume |
| KA | 1.0 | 1/h | positive | absorption rate constant |
| TLAG | 0.5 | h | positive | absorption lag |
| SIGMA_ADD | 0.05 | mg/L | nonnegative | additive residual SD |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD |

Each of CL, V, KA and TLAG is log-normal (`P_i = P * exp(ETA_P)`), with variances 0.09, 0.04, 0.09
and 0.04. The one subject-level block declares a block-diagonal structure with four singleton groups,
so every covariance is a structural zero that estimation keeps at zero; without the structure a
declared zero would only be a starting value. With 16 subjects a full 4x4 covariance is not
estimable: an earlier version without the structure converged to a near-singular Omega (eigenvalue
ratio about 1e7) and an unqualified uncertainty report. [`build.sh`](build.sh) adds the structure
with `mantra model set-block-structure`.

## Data

Synthetic: 16 subjects, 200 mg orally every 12 h for seven doses (0 to 72 h). Samples at 1, 2, 4 and
8 h after the first dose (none inside the lag, where the prediction is exactly zero), a trough at 12,
24, ..., 72 h recorded before the dose at that time, and nine samples over the last interval (72.75 to
96 h). A trough and the dose at the same time are ordered explicitly (`order` 0 for the trough, 1 for
the dose), so the trough never sees that dose. [`design.py`](design.py) writes the design
(`before_dose=True`); the data are simulated from the model's values with seed 2361103.

## Likelihood and objective

`DV` uses `combined_normal`, variance `SIGMA_ADD^2 + (SIGMA_PROP * C)^2`. The additive part keeps the
variance positive where a prediction is zero, so no record has a zero-variance density. The objective
is `LaplaceContinuous`, fitted by the default `rtr`, with the `full_observed_laplace_hessian`
uncertainty step.

The lag makes each prediction a kinked function of `TLAG_i` where `t - t_d - TLAG_i` crosses zero
(the new dose's contribution starts with a nonzero slope). The first sample after a dose is at least
0.75 h after it, so the kinks of typical subjects fall between samples; a subject whose lag reached a
sample time would have a one-sided Laplace curvature there.

## Running it

```sh
D=examples/models/oral-lag-repeated-dosing
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 11 --replicates 2 --threads 1
target/release/mantra simulate $D/model.json $D/events.json --seed 12 --sample-grid 0:96:1 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1
```

`--sample-grid 0:96:1` adds an hourly grid of prediction records to every subject (flagged `grid`) beside the recorded samples: the approach to steady state between the
troughs. The fit starts from `CL = 3, V = 70, KA = 0.5, TLAG = 0.3`, converges and gives a qualified
uncertainty report:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| CL (L/h) | 5.0 | 4.87 | 0.35 |
| V (L) | 50.0 | 48.7 | 2.7 |
| KA (1/h) | 1.0 | 1.14 | 0.10 |
| TLAG (h) | 0.5 | 0.498 | 0.037 |
| SIGMA_ADD (mg/L) | 0.05 | 0.032 | 0.022 |
| SIGMA_PROP | 0.1 | 0.094 | 0.005 |
| Omega CL, V, KA, TLAG | 0.09, 0.04, 0.09, 0.04 | 0.080, 0.043, 0.058, 0.027 | 0.028, 0.016, 0.033, 0.017 |

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. Over the first dose, the run to steady state and the last interval, one observed percentile of 57 (the 5th at 2 h) falls just outside its interval, about what 90% intervals lead one to expect.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- Steady state is reached by giving the doses: the events grammar (`mantra.events/v1alpha5`) has no
  steady-state or additional-dose shorthand, so every dose is a record.
- The lag is shared by every dose of a subject; inter-occasion variability of the lag is in the
  variability-and-covariates section.

## References

- Mould DR, Upton RN. Basic concepts in population modeling, simulation, and model-based drug
  development - Part 2: introduction to pharmacokinetic modeling methods. CPT Pharmacometrics Syst
  Pharmacol. 2013;2:e38. [doi:10.1038/psp.2013.14](https://doi.org/10.1038/psp.2013.14)
