# Claret tumour size dynamics with resistance

How quickly does a patient's tumour shrink under chemotherapy, and when does it start to regrow?
Claret et al. (2009) described the sum of longest diameters (SLD) of colorectal-cancer lesions with
exponential growth and a drug-induced kill whose rate decays exponentially over time, a simple
stand-in for acquired resistance; model-predicted change in tumour size at week 7 then predicted
survival. This example fits the tumour-size model to two dose-intensity arms of an intermittent
oral regimen.

**Provenance:** adapted from Claret et al. (2009). Kept: exponential growth, a kill term
proportional to exposure and tumour size, and a kill rate `KD0 exp(-lambda t)`. Changed:
- **Exposure** is a dimensionless dose intensity `E(t)` (1 = the full dose during a treatment week,
  0 off treatment), not capecitabine's daily dose in its units.
- **Values.** `KL = 0.021` and `lambda = 0.053` are the numbers in the curated BioModels encoding of
  the model (MODEL1708310001). The encoding labels its time unit as days, but with time in days the
  tumour would double every 33 days without treatment. This example reads them per week, which
  could not be confirmed against the paper's table. `KD0 = 0.1 1/wk` per unit intensity and
  `Y0 = 100 mm` are illustrative choices, not estimates from the paper.
- **Variability and design.** The IIV, the residual error and the design are assumptions of the
  example.
- **Survival.** The paper's lognormal survival model is not included.

**Status:** runnable. This example is a regression check, not validation. Time-varying (series)
covariates read by a `generic_ode` are checked in
[`validation/covariates_time_varying/`](../../../validation/covariates_time_varying/README.md).

## Model

Time in weeks from the first dose; `Y` is the SLD (mm):

    dY/dt = KL Y - KD0 exp(-LAMBDA t) E(t) Y,        Y(0) = Y0

The decaying kill rate needs no clock: a second state `R` with `dR/dt = -LAMBDA R`, `R(0) = 1`
carries `exp(-LAMBDA t)` exactly, and the kill term is `KD0 R E(t) Y`. `E(t)` is the covariate
`EXPO`, read from the events as a time-varying series and declared `step_forward` in the model
(each value holds from its own record until the next), so the solver restarts exactly at every
on/off switch. The kill term multiplies two states, so the component runs on the ODE integrator
(`inspect-model` reports `product_of_states`).

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| Y0 | 100 | mm | positive | baseline SLD |
| KL | 0.021 | 1/wk | positive | exponential growth rate |
| KD0 | 0.1 | 1/wk per unit intensity | positive | initial kill rate at full intensity |
| LAMBDA | 0.053 | 1/wk | positive | resistance: decay rate of the kill rate (half-life 13 weeks) |
| SIGMA_ADD | 2.0 | mm | nonnegative | additive residual SD |
| SIGMA_PROP | 0.08 | 1 | nonnegative | proportional residual SD |

`Y0_i`, `KL_i` and `KD0_i` are lognormal (`P exp(ETA_P)`) with variances 0.09, 0.16 and 0.16, in one
subject-level block with a `block_diagonal` structure of singletons (uncorrelated by
declaration). A first fit with a dense block drove the `Y0`-`KL` correlation to 0.999 and did not
converge in 30 iterations; 24 patients do not inform three correlations.

## Data

Synthetic: 24 patients in two arms of 12, at full (1.0) and reduced (0.6) dose intensity, two weeks
on and one week off for eight cycles (24 weeks; `EXPO` series records at every switch). SLD at
baseline and every 6 weeks to week 36, 168 records, so the last two visits are 6 and 12 weeks
after treatment stops. A visit on the first day of a cycle reads that cycle's exposure (the series
record comes first by `order`). Simulated from the package's own values (`examples.py
generate-data`, seed 2361202). At the typical values the full-intensity arm shrinks by about 35% by
week 24 and then regrows; the reduced arm shrinks by about 10%.

The model declares a direct dose route into `Y` because a `generic_ode` must declare one; the
events carry no dose records, and a dose record would add to the tumour size.

## Likelihood and objective

`TUMOR_SIZE` uses `combined_normal`, variance `SIGMA_ADD^2 + (SIGMA_PROP Y)^2`. The population
objective is `LaplaceContinuous`; the fit uses the default optimizer `rtr`, and its uncertainty step
reports standard errors from `full_observed_laplace_hessian`.

## Running it

```sh
D=examples/models/claret-tumor-size
MANTRA=target/release/mantra MODEL=$D/model.json sh $D/build.sh     # rebuilds model.json
target/release/mantra model check $D/model.json
target/release/mantra inspect-model $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 15 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1     # full tier, about 35 s
```

The checked fit starts from `Y0 = 80, KL = 0.03, KD0 = 0.07, LAMBDA = 0.08` and converges in 24
iterations with a qualified uncertainty report; every estimate is within one standard error of its
generating value:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| Y0 (mm) | 100 | 99.4 | 7.7 |
| KL (1/wk) | 0.021 | 0.0192 | 0.0023 |
| KD0 (1/wk) | 0.1 | 0.101 | 0.010 |
| LAMBDA (1/wk) | 0.053 | 0.057 | 0.012 |
| SIGMA_ADD (mm) | 2.0 | 3.3 | 1.4 |
| SIGMA_PROP | 0.08 | 0.083 | 0.012 |
| omega² Y0, KL, KD0 | 0.09, 0.16, 0.16 | 0.137, 0.071, 0.051 | 0.041, 0.041, 0.030 |

The variances of `KL` and `KD0` are estimated lower than generated: the realized random effects of
this data set have variances 0.124 and 0.061, and 24 patients estimate a variance only roughly.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. The two dose-intensity arms are pooled. One observed percentile of 21 (the 95th at week 24, 199 against an upper bound of 196 mm) falls just outside its interval, where regrowth after the last cycle starts to spread the arms.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- Exposure is a dose intensity, not drug concentration or AUC. A concentration-driven kill would
  need a PK component in the same `generic_ode` (see the PK/PD composition example).
- The time origin is the first dose; the resistance clock does not restart between cycles or
  regimens.
- The survival part of the source (time to death from week-7 tumour size) is not included; see the
  time-to-event examples.
- The numeric values are not confirmed against the paper's table (see Provenance).

## References

- Claret L, Girard P, Hoff PM, Van Cutsem E, Zuideveld KP, Jorga K, Fagerberg J, Bruno R.
  Model-based prediction of phase III overall survival in colorectal cancer on the basis of phase II
  tumor dynamics. J Clin Oncol. 2009;27(25):4103-4108.
  [doi:10.1200/JCO.2008.21.0807](https://doi.org/10.1200/JCO.2008.21.0807)
- BioModels MODEL1708310001, Claret2009 - Predicting phase III overall survival in colorectal cancer:
  <https://www.ebi.ac.uk/biomodels/MODEL1708310001>
