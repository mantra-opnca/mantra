# Full random-effect covariate modelling (FREM)

Instead of writing a covariate into a parameter's expression and testing it, the full random
effects model (FREM) treats each baseline covariate as data drawn from a Gaussian jointly with the
model's random effects. One fit estimates the covariance between the covariates' coordinates and
the PK random effects; every covariate relation, for any subset of covariates, is then a conditional
Gaussian calculation on that fitted block. This example builds a FREM package for body weight and
age on a one-compartment oral model, with age missing in some subjects, fits it, and reads the
weight and age relations of CL and V off the fit with `mantra frem report`.

**Provenance:** inspired by Karlsson (2012, PAGE) and Yngman et al. (2022): their FREM structure (the
covariates as trailing rows of the random-effect covariance, a mean parameter per covariate,
coefficients `Omega_eta,S Omega_SS^-1` and remaining variability per covariate subset) is followed.
The drug, values, covariates and design are illustrative. The data are synthetic, generated from a
conventional covariate model (below), not from the FREM package. MANTRA's FREM is described in
[`docs/frem.md`](../../../docs/frem.md); nothing here claims agreement with PsN's FREM tooling.
**Status:** runnable. This example is a regression check, not validation; see
[`validation/frem/`](../../../validation/frem/README.md) for the exactness checks, recovery and the
comparisons behind FREM in MANTRA.

## Model

One compartment with first-order absorption (`one_compartment_linear`, `extravascular_first_order`,
F = 1), in closed form, with `CL_i = CL exp(ETA_CL)`, `V_i = V exp(ETA_V)`, `Ka_i = Ka exp(ETA_KA)`.
The model never reads WT or AGE directly (a FREM covariate acts through the joint block only; a
direct read is refused at compile time). Each covariate enters through a declared coordinate:

    Z_WT  = ln(WT / 70 kg)     (log transform, reference 70 kg)
    Z_AGE = AGE - 40 a         (identity transform, reference 40 years)

and the subject-level block is joint:

    (ETA_CL, ETA_V, Z_WT, Z_AGE) ~ N((0, 0, MU_WT, MU_AGE), Omega_joint),   ETA_KA ~ N(0, omega_KA)

(`structure: block_diagonal`, with `ETA_KA` in its own group, since the covariates' targets are
`ETA_CL` and `ETA_V` only).

| Parameter | Package value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 4.0 | L/h | positive | typical clearance |
| V | 20.0 | L | positive | typical volume |
| Ka | 1.2 | 1/h | positive | absorption rate constant |
| SIGMA_ADD | 0.05 | mg/L | nonnegative | additive residual SD |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD |
| MU_WT | -0.012 | 1 | real | mean of Z_WT (`covariate_mean`) |
| MU_AGE | 0.92 | a | real | mean of Z_AGE (`covariate_mean`) |

The response block starts at `diag(0.09, 0.04)` for `(ETA_CL, ETA_V)` and 0.16 for `ETA_KA`.
`mantra frem construct` (in `build.sh`, after the base model is written with `mantra model`
commands) sets the covariates' starting block to their sample covariance, the cross-covariances to
zero and the means to the coordinates' sample means. So `model.json` depends on `events.json`, and
`build.sh` reads it; the construction request is `construction-request.json`.

## Data

Synthetic, from `generate.py` (Python's seeded `random` and the closed-form solution; it does not
use MANTRA, because `mantra simulate` refuses a FREM package). 30 subjects, each given 100 mg orally
at time 0 and sampled at 0.5, 1, 2, 4, 8, 12 and 24 h (`DV`, mg/L; 210 observations). The generating
model is a conventional covariate model:

    ln(WT/70) ~ N(0, 0.35^2),  AGE - 40 ~ N(0, 12^2),  corr = 0.3      (recorded: WT 35.9-155.8 kg, AGE 23-64 a)
    CL_i = 4.0 L/h * (WT/70)^0.75 * exp(-0.008 (AGE - 40)) * exp(e_CL),   e_CL ~ N(0, 0.04)
    V_i  = 20.0 L * (WT/70) * exp(e_V),                                    e_V  ~ N(0, 0.02)
    Ka_i = 1.2 1/h * exp(e_KA),                                            e_KA ~ N(0, 0.16)
    DV   = C (1 + 0.1 e1) + 0.05 e2

so the generating truth is exactly a joint Gaussian of the FREM form: the CL and V coefficients on
`Z_WT` are 0.75 and 1, the CL coefficient on `Z_AGE` is -0.008 per year. In this draw of 30
subjects, an ordinary least-squares fit of the generating individual log CL and log V on both
coordinates gives 0.56 and 0.90 for weight and -0.0028 for age: those are the values 30 subjects
can show. Each subject has one `covariate_value` record per covariate at time 0. AGE is recorded
as missing (`not_recorded`, a declared missing state) in every sixth subject (5 of 30), completely
at random by construction. Some late concentrations are slightly negative, as the additive error
allows; no record is censored.

## Likelihood and objective

`DV` uses `combined_normal`: variance `SIGMA_ADD^2 + (SIGMA_PROP * C)^2`.

The population objective is `LaplaceContinuous` of the joint observed-data likelihood
`p(y, c_O)`: each subject contributes the Gaussian density of its observed covariates times the
Laplace approximation of its response marginal under `eta | z_O`. A missing AGE is marginalized
exactly (its row is left out), never imputed, and no covariate is observed through an artificial
residual error ([`docs/frem.md`](../../../docs/frem.md)). A FREM objective is not comparable with a
response-only objective. The fit uses the default `rtr`; the FREM block's metric is the complete-data
Fisher information of `z | w`. `frem report` takes its standard errors by the delta method on the
fit's own uncertainty report (`qualified: true` here).

## Running it

```sh
MANTRA=target/release/mantra MODEL=examples/models/frem-covariates/model.json sh examples/models/frem-covariates/build.sh
target/release/mantra evaluate-population examples/models/frem-covariates/model.json examples/models/frem-covariates/events.json
target/release/mantra fit start.model.json examples/models/frem-covariates/events.json --threads 1 --output fit.json
target/release/mantra frem report examples/models/frem-covariates/model.json examples/models/frem-covariates/events.json \
    --fit-result fit.json --request examples/models/frem-covariates/report-request.json
target/release/mantra frem simulate examples/models/frem-covariates/model.json examples/models/frem-covariates/events.json \
    --experiment conditional --fit-result fit.json --seed 5
target/release/mantra simulate examples/models/frem-covariates/model.json examples/models/frem-covariates/events.json --seed 1   # refused
```

`start.model.json` is the package with `CL = 6`, `V = 14` and `Ka = 0.8`. The fit converges in 19
iterations (about 1 s): CL 4.08 L/h (SE 0.24), V 19.2 L (1.2), Ka 1.13 1/h (0.08). The report:

| Subset | Effect | Coefficient on Z_WT (SE) | Coefficient on Z_AGE, per year (SE) | Remaining variance | Fraction explained |
|---|---|---|---|---|---|
| none | ETA_CL | | | 0.100 | 0 |
| WT | ETA_CL | 0.53 (0.12) | | 0.060 | 0.40 |
| AGE | ETA_CL | | -0.0042 (0.0053) | 0.097 | 0.03 |
| WT, AGE | ETA_CL | 0.53 (0.12) | -0.0031 (0.0043) | 0.058 | 0.41 |
| none | ETA_V | | | 0.108 | 0 |
| WT | ETA_V | 0.81 (0.08) | | 0.016 | 0.85 |
| WT, AGE | ETA_V | 0.81 (0.08) | -0.0014 (0.0026) | 0.015 | 0.86 |

A coefficient on `Z_WT` is the exponent of a power model in `WT/70` (the log link and log transform
make `exp(B ln(WT/70)) = (WT/70)^B`); the report also gives each contrast's ratio, conditional
median and conditional mean at the request's values (50 and 100 kg, 25 and 60 years). The weight
exponents (0.53 for CL, 0.81 for V) are near what these 30 subjects show (0.56, 0.90) and within
two standard errors of the generating 0.75 and 1; the age coefficient is not distinguishable from
zero at this size. Each subset's numbers are conditional on exactly that subset: the marginal and
mutually adjusted coefficients are different quantities, and both are associations under the fitted
joint model, not causal effects.

The last workflow is a declared refusal: plain `mantra simulate` would evaluate the response model
without the joint covariate density, so it refuses a FREM package by name; `frem simulate` names its
experiment instead (`conditional` here: response effects drawn given each subject's recorded
covariates).

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted
model under the joint experiment (`mantra frem simulate --experiment joint`: each replicate draws WT and AGE
with the response effects from the fitted joint block), compare the concentrations with them (`mantra vpc`,
request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`).
`mantra vpc` reads a FREM model only from a FREM simulation, which names its experiment, and the summary
says which (issue #405). The figure is compared byte for byte by `check`; it is a picture of this fit, not
validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval
of the same percentile across the replicates, its median dashed. One observed percentile of 21 (the median
at 8 h) falls just above its interval. Under the joint experiment the drawn covariates are checked as their
own variables in the summary's `frem` section (`expected/vpc.json`), not drawn in the figure: the observed
5th, 50th and 95th percentiles of WT over subjects (39.1, 65.7 and 142.2 kg) and of AGE (23.2, 40.0 and
63.0 years, five subjects with none recorded) all lie in their replicates' 90% intervals.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- The check is uncorrected: no population-prediction reference of a FREM model is built, so a corrected
  check is refused by name; the covariates' checks are in the summary, not the figure.
- Baseline (time-invariant) covariates only; a covariate measured with error over time is the
  longitudinal FREM (`frem.trajectories`, `validation/frem/longitudinal/`), and categorical ones take
  the general location model (`validation/frem/categorical/`). Neither is shown.
- Missing covariates are marginalized under the model; that is valid only where missingness is
  ignorable (MCAR or MAR), which holds here by construction.
- `mantra simulate`, `diagnostics` and other commands not taught the joint objective refuse a FREM
  package; `evaluate-population`, `fit`, `uncertainty`, `sir`, `explore`, `information` and `frem`
  support it.
- No comparison with a stepwise covariate search or a full fixed-effects model is made here.

## References

- Karlsson MO. A full model approach based on the covariance matrix of parameters and covariates.
  PAGE 21 (2012) Abstr 2455.
  <https://www.page-meeting.org/Abstracts/a-full-model-approach-based-on-the-covariance-matrix-of-parameters-and-covariates/>
- Yngman G, Bjugård Nyberg H, Nyberg J, Jonsson EN, Karlsson MO. An introduction to the full random
  effects model. CPT Pharmacometrics Syst Pharmacol. 2022;11:149-160.
  [doi:10.1002/psp4.12741](https://doi.org/10.1002/psp4.12741)
