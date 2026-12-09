# One-compartment constant-rate IV infusion

A zero-order input: the dose enters the central compartment at a constant rate over a declared
duration, then the concentration declines first-order. The example contrasts two infusion durations
and shows the `information` command with a declared information quantity.

**Provenance:** inspired by the one-compartment infusion model in Mould & Upton (2013, Part 2), a
textbook form with illustrative parameter values, not a reproduction of a published analysis.
**Status:** runnable. This example is a regression check, not validation; the closed-form kernel is
checked in [`validation/analytical/`](../../../validation/analytical/README.md) and the population
workflow in [`validation/basic/`](../../../validation/basic/README.md).

## Model

`one_compartment_linear` with `administration: infusion`, in closed form. For an infusion of `Dose`
over `Tinf` (rate `R = Dose / Tinf`), with `k = CL_i / V_i`:

    C(t) = R / CL_i * (1 - exp(-k t))                          0 <= t <= Tinf
    C(t) = R / CL_i * (1 - exp(-k Tinf)) * exp(-k (t - Tinf))  t > Tinf

The duration belongs to each dose record (`duration`, h), never to the model. The single-route
`administration: infusion` form accepts intravenous doses of either shape (a finite-duration dose, and
by its documented historical acceptance also a bolus, `docs/model-ir.md`); an extravascular dose is
refused by name.
`inspect-model` reports no separate backend (`resolved_backend: null`) and no notice.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 3.0 | L/h | positive | clearance |
| V | 30.0 | L | positive | volume |
| SIGMA_ADD | 0.2 | mg/L | nonnegative | additive residual SD |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD |

`CL_i = CL * exp(ETA_CL)`, `V_i = V * exp(ETA_V)`; one block `IIV` with covariance
`[[0.09, 0], [0, 0.04]]`. Without a declared structure the covariance cell is estimated (the zero is
its start). [`build.sh`](build.sh) writes the package with `mantra model` commands.

## Data

Synthetic: 16 subjects in two arms of eight, each given 600 mg at time 0, infused over 1 h (arm
`short`, 600 mg/h) or 4 h (arm `long`, 150 mg/h). The short arm is sampled at 0.25, 0.5, 1, 1.5, 2, 4,
6, 8, 12, 24 h; the long arm at 0.5, 1, 2, 3, 4, 4.5, 6, 8, 12, 24 h, so each arm has samples during
and after its infusion. Written by [`design.py`](design.py), simulated from the model's values with
seed 2361102. No covariates, censoring or missing records.

## Likelihood and objective

`DV` uses `combined_normal`, variance `SIGMA_ADD^2 + (SIGMA_PROP * C)^2`. The population objective
is `LaplaceContinuous`, fitted by the default `rtr`; its uncertainty step reports
`full_observed_laplace_hessian`.

The `information` workflow reports `individual_expected_fim_at_eta_zero`: the expected Fisher
information of the fixed effects `(log CL, log V)` on the log chart, from the continuous observation
model with every random effect at zero (a conditional point, not a marginalization over the random
effects), summed over the design's 16 subjects; the residual parameters are not among its
coordinates. It is a design quantity: it reads the sampling times and doses, never the observed
values. Because it leaves out the between-subject variance, its inverse is far smaller than the
population fit's sampling variance (about 1.2% for CL against the fit's 7%); it is the object an
experimental design for the typical individual optimizes (`docs/experimental-design.md`), not a
population standard error.

## Running it

```sh
D=examples/models/one-compartment-iv-infusion
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra information $D/model.json $D/events.json --kind individual_expected_fim_at_eta_zero --threads 1
target/release/mantra fit $D/model.json $D/events.json --threads 1
```

The checked fit starts from `CL = 5, V = 20`, converges and gives a qualified uncertainty report:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| CL (L/h) | 3.0 | 2.99 | 0.22 |
| V (L) | 30.0 | 29.6 | 1.8 |
| SIGMA_ADD (mg/L) | 0.2 | 0.18 | 0.06 |
| SIGMA_PROP | 0.1 | 0.099 | 0.007 |
| Omega CL | 0.09 | 0.081 | |
| Omega V | 0.04 | 0.057 | |

The drawn `ETA_V` values have a sample variance of 0.060.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. Prediction-corrected (`correction: prediction`), because the two infusion durations give different profiles on one time axis: each value is scaled by the typical prediction of its bin over its own. The two peaks follow the ends of the 1 h and the 4 h infusions.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- One structural model and a fixed design; the information workflow reports a matrix, not an
  optimized design (see the experimental-design capability, `mantra design`).
- No covariates and no censoring.

## References

- Mould DR, Upton RN. Basic concepts in population modeling, simulation, and model-based drug
  development - Part 2: introduction to pharmacokinetic modeling methods. CPT Pharmacometrics Syst
  Pharmacol. 2013;2:e38. [doi:10.1038/psp.2013.14](https://doi.org/10.1038/psp.2013.14)
