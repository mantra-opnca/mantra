# Alzheimer's disease progression with symptomatic and protective drug effects

Does a drug only improve cognition while it is taken, or does it also slow the disease? A
disease-progress model separates the two. The natural history is a line: the ADAS-cog score (higher
is worse) rises from a baseline at a constant rate. A **symptomatic** effect lowers the score by an
offset that comes and goes with the drug. A **protective** effect slows the rate, so its benefit
remains after the drug is stopped. A withdrawal phase after treatment shows which effect is
present. This example has both effects, a placebo arm and two dose arms, and 26 weeks off
treatment.

**Provenance:** inspired by Holford and Peace (1992) and the classification of drug effects on
disease progress by Chan and Holford (2001). Holford and Peace's tacrine analysis gives the
baseline (`S0 = 28.7`), the natural progression rate (6.17 points/year), the symptomatic offset at
80 mg/d (2.99 points), the half-time of its onset (20.9 d) and the residual SD (3.14). The
protective fraction `EPROT = 0.5` at 80 mg/d is an assumption of this example: tacrine was not
found to be protective. The IIV, the dose-proportional effects, the arms and the visit schedule
are also illustrative. Not a reproduction of the tacrine trial.
**Status:** runnable. This example is a regression check, not validation. The dynamics are affine
and run on the matrix exponential, checked in
[`validation/generic_ode_affine/`](../../../validation/generic_ode_affine/README.md); held
parameters are checked in
[`validation/parameter_holding/`](../../../validation/parameter_holding/README.md).

## Model

Time in days. The dose rate `R(t)` (mg/d, a constant-rate input while on treatment) enters an
effect compartment `A`, whose outflow `Ce = KEQ A` follows `R` with half-time `ln 2 / KEQ`. `P` is
the progression accumulated since baseline:

    dA/dt = R(t) - KEQ A
    dP/dt = ALPHA_i (1 - EPROT Ce / 80)                        P(0) = 0
    ADAS  = S0_i + P - EOFF Ce / 80

With `Ce` in mg/d, `Ce / 80` is the fraction of the 80 mg/d effect: both effects are proportional
to the equilibrated dose rate, with no saturation. On 80 mg/d the progression rate falls by half
and the score drops by `EOFF`. After withdrawal the offset is lost with half-time 20.9 d; the
progression slowed while on treatment is never regained. Every right-hand side is affine in the
state, so the `generic_ode` executes on the matrix exponential (notice
`proved_affine_matrix_exponential_backend`, printed on stderr). A comparison with the integrator
agreed to 2e-7 points, and the typical 80 mg/d profile agreed to 1e-4 with a direct quadrature
of the closed form.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| S0 | 28.7 | ADAS-cog points | positive | baseline score |
| ALPHA | 0.01689 | points/d | positive | natural progression rate (6.17 points/year) |
| KEQ | 0.03316 | 1/d | positive | effect-compartment rate (half-time 20.9 d); held in the fit |
| EOFF | 2.99 | points | positive | symptomatic offset at 80 mg/d |
| EPROT | 0.5 | 1 | positive | protective fraction of the progression rate at 80 mg/d (assumed) |
| SIGMA_ADAS | 3.14 | points | nonnegative | additive residual SD |

The score is written with the dimensionless unit `1` in the package. `S0_i = S0 exp(ETA_S0)` and
`ALPHA_i = ALPHA exp(ETA_ALPHA)`, variances 0.1 and 0.09, uncorrelated by a `block_diagonal`
structure.

## Data

Synthetic: 30 patients in three arms of 10: placebo, and 40 or 80 mg/d as a constant-rate input
from day 0 to day 364 (an infusion record: amount `364 x rate`, duration 364 d). ADAS-cog at days
0, 14, 28, 56, 91, 182, 273 and 364 on treatment, and 420, 476 and 546 after withdrawal (330
records; the day-0 visit precedes the start of treatment). Simulated from the package's own values
(`examples.py generate-data`, seed 2361205).

## Likelihood and objective

`ADAS_COG` uses `additive_normal`. The population objective is `LaplaceContinuous`. The fit holds
`KEQ` at its value by a held-parameter request (`held-keq.json`,
`mantra.held-parameter-request/v1alpha1`): the onset half-time is the published one, and the fit
reports `KEQ` as held with no standard error. It uses the default optimizer `rtr`, and its
uncertainty step reports standard errors from `full_observed_laplace_hessian`. The `information`
workflow writes the observed Hessian of the `LaplaceContinuous` objective at the package's values
(`population_laplace_nll_observed_hessian`, log charts for the fixed effects and log-Cholesky
coordinates for Omega, `KEQ` included).

## Running it

```sh
D=examples/models/alzheimer-disease-progression
MANTRA=target/release/mantra MODEL=$D/model.json sh $D/build.sh     # rebuilds model.json
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 16 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --held-request $D/held-keq.json --threads 1
target/release/mantra information $D/model.json $D/events.json \
  --kind population_laplace_nll_observed_hessian --threads 1
```

The checked fit starts from `S0 = 25, ALPHA = 0.025, EOFF = 1.5, EPROT = 0.2` and converges in
about 4 s with a qualified uncertainty report:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| S0 | 28.7 | 30.39 | 2.15 |
| ALPHA (points/d) | 0.01689 | 0.0119 | 0.0021 |
| EOFF | 2.99 | 3.62 | 0.67 |
| EPROT | 0.5 | 0.087 | 0.29 |
| SIGMA_ADAS | 3.14 | 3.15 | 0.14 |
| omega² S0, ALPHA | 0.1, 0.09 | 0.145, 0.245 | 0.038, 0.105 |

**This is a correct estimate, not a failed fit.** The same fit started at the generating values
reaches the same optimum (objective 937.78, against 944.36 at the generating values), so it is the
maximum-likelihood estimate for this data set. The data inform the protective fraction weakly: its
standard error at the estimate is three times its value. It is also tied to `ALPHA`, since only
the 10 placebo patients see the natural rate alone, and here a lower `ALPHA` with little protection
fits as well as the truth. Three data sets simulated from the same model and design with other
seeds (11, 12, 13) gave `EPROT` 0.21, 0.55 and 0.31 and `ALPHA` 0.0158, 0.0158 and 0.0175. Telling a
protective effect apart reliably needs more patients, a longer withdrawal or a delayed-start
design.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. The check pools the placebo arm and the two dose arms. Every observed percentile lies inside its simulated interval.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- The drug effects are linear in the equilibrated dose rate; no PK, no Emax.
- Progression is linear; later disease-progress models of ADAS-cog use nonlinear (for example
  logistic) natural histories.
- Dropout, which is informative in Alzheimer trials, is not modelled; every visit is observed.
- The protective effect is assumed, not a tacrine finding.

## References

- Holford NHG, Peace KE. Methodologic aspects of a population pharmacodynamic model for cognitive
  effects in Alzheimer patients treated with tacrine. Proc Natl Acad Sci U S A.
  1992;89(23):11466-11470. [doi:10.1073/pnas.89.23.11466](https://doi.org/10.1073/pnas.89.23.11466)
- Holford NHG, Peace KE. Results and validation of a population pharmacodynamic model for cognitive
  effects in Alzheimer patients treated with tacrine. Proc Natl Acad Sci U S A.
  1992;89(23):11471-11475. [doi:10.1073/pnas.89.23.11471](https://doi.org/10.1073/pnas.89.23.11471)
- Chan PLS, Holford NHG. Drug treatment effects on disease progression. Annu Rev Pharmacol Toxicol.
  2001;41:625-659.
  [doi:10.1146/annurev.pharmtox.41.1.625](https://doi.org/10.1146/annurev.pharmtox.41.1.625)
