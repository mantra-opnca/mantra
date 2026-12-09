# Effect compartment with a sigmoid Emax response

The effect of many drugs lags behind their plasma concentration: plotted against concentration, the
effect traces a loop (hysteresis), not a curve. Sheiner and colleagues resolved this with a
hypothetical effect compartment, linked to plasma by a first-order rate constant `ke0` and too
small to change the plasma kinetics, whose concentration drives the effect through the Hill
(sigmoid Emax) equation. This example fits that model to plasma concentrations and paralysis after
short infusions of a neuromuscular blocker.

**Provenance:** adapted from Sheiner, Stanski, Vozeh, Miller & Ham (1979), the effect-compartment
model applied to d-tubocurarine. The structure is the paper's: plasma kinetics, an effect site
linked by `ke0`, and the Hill equation for paralysis. `ke0 = 0.13 1/min` and the steady-state
concentration for 50% paralysis, `0.37 ug/mL`, are the paper's mean estimates (its abstract); the
plasma kinetics, the Hill coefficient, the variability, the residual errors and the design are the
example's own choices, not estimates from the paper.
**Status:** runnable. This example is a regression check, not validation. The `generic_ode` here
is proved affine and executes on the matrix exponential, which is checked in
[`validation/generic_ode_affine/`](../../../validation/generic_ode_affine/README.md); a composed
PK/effect-compartment model of the same form is in
[`validation/model_composition/`](../../../validation/model_composition/README.md).

## Model

Two-compartment plasma kinetics (time in minutes), with the effect site as a third state:

    dA1/dt = -(CL/V1) A1 - (Q/V1) A1 + (Q/V2) A2          Cp = A1 / V1   (mg/L = ug/mL)
    dA2/dt =  (Q/V1) A1 - (Q/V2) A2
    dCe/dt = ke0 (Cp - Ce)                                 Ce(0) = 0
    E      = Emax (Ce/Ce50)^gamma / (1 + (Ce/Ce50)^gamma)  (% paralysis)

The effect compartment receives no mass from plasma's point of view: `Ce` follows `Cp` with the
time constant `1/ke0` (half-life `ln 2 / 0.13 = 5.3 min`). At steady state `Ce = Cp`, so `Ce50` is
the steady-state plasma concentration for half the maximal effect. The Hill equation is written on
the dimensionless base `Ce / Ce50`, which MANTRA's unit check requires for a non-literal exponent.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 0.15 | L/min | positive | clearance |
| V1 | 7 | L | positive | central volume |
| Q | 0.5 | L/min | positive | intercompartmental clearance |
| V2 | 14 | L | positive | peripheral volume |
| KE0 | 0.13 | 1/min | positive | effect-site equilibration rate constant (Sheiner et al.) |
| CE50 | 0.37 | mg/L | positive | effect-site concentration for 50% of Emax (Sheiner et al.) |
| GAMMA | 4 | 1 | positive | Hill coefficient (chosen) |
| EMAX | 100 | % | positive | maximal effect: complete paralysis |
| PROP_CP | 0.1 | 1 | nonnegative | proportional residual SD, concentration |
| SD_EFFECT | 3 | % | nonnegative | additive residual SD, paralysis |

Individual parameters are lognormal on CL, V1, KE0 and CE50 (variances 0.09, 0.04, 0.09, 0.04 in
one block IIV, diagonal at the generating values; the fit estimates the full 4x4 block). Q, V2,
GAMMA and EMAX have no random effect.

## Data

The data are synthetic: 24 subjects, a 2-minute IV infusion of 6, 10 or 15 mg (8 per arm), plasma
concentrations at 2, 5, 10, 20, 40, 60, 90 and 120 min (`CONC`) and paralysis at 1, 2, 3, 5, 7, 10,
15, 20, 30, 45, 60, 90 and 120 min (`PARALYSIS`). The three doses take the typical peak effect from
about 60% to near 100%, so the design spans the steep part of the Hill curve and its ceiling. Data
were simulated from the model's own values (`mantra simulate --seed 2361301`); simulated paralysis
can be slightly negative or above 100% because the additive error is normal and unbounded.

## Likelihood and objective

`CONC` uses `proportional_normal`; `PARALYSIS` uses `additive_normal` with SD `SD_EFFECT`. The
population objective is `LaplaceContinuous`. The fit uses the default optimizer `rtr`; its
uncertainty step reports standard errors from `full_observed_laplace_hessian`, pushed to natural
units by the delta method. The `information` workflow reports `individual_expected_fim_at_eta_zero`:
the expected Fisher information of the eight structural parameters in log charts, summed over
subjects with every random effect at zero. It is conditional on `eta = 0`, not a marginal
information, and it is evaluated at the package's (generating) values.

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/sigmoid-emax-effect-compartment
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 12 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra information $D/model.json $D/events.json --kind individual_expected_fim_at_eta_zero --threads 1
target/release/mantra fit $D/model.json $D/events.json --threads 1 --max-iterations 80
```

The checked fit (`full` tier, under a minute) starts from `CL = 0.2, V1 = 9, KE0 = 0.08,
CE50 = 0.5, GAMMA = 2.5, EMAX = 90` and converges with a qualified uncertainty report:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| CL (L/min) | 0.15 | 0.161 | 0.0097 |
| V1 (L) | 7 | 6.75 | 0.27 |
| Q (L/min) | 0.5 | 0.488 | 0.014 |
| V2 (L) | 14 | 14.2 | 0.43 |
| KE0 (1/min) | 0.13 | 0.126 | 0.0079 |
| CE50 (mg/L) | 0.37 | 0.386 | 0.016 |
| GAMMA | 4 | 3.93 | 0.081 |
| EMAX (%) | 100 | 99.8 | 0.66 |
| omega² CL / V1 / KE0 / CE50 | 0.09 / 0.04 / 0.09 / 0.04 | 0.077 / 0.031 / 0.082 / 0.039 | 0.024 / 0.011 / 0.026 / 0.012 |

## Predictive check

The `vpc-conc-*` and `vpc-paralysis-*` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, requests `vpc-conc-request.json` and `vpc-paralysis-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figures are compared byte for byte by `check`; they are pictures of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. The concentration check is prediction-corrected (the three dose arms); the paralysis check is not, since the effect saturates. One observed percentile of each endpoint falls just outside its interval (the concentration's 5th at 10 min; paralysis's 95th at 30 min). The paralysis percentiles reach slightly past 0 and 100% because the residual error is additive on a bounded scale.

![Prediction-corrected predictive check of the concentrations](figures/vpc-conc.svg)

![Visual predictive check of the paralysis](figures/vpc-paralysis.svg)

## Limitations

- `EMAX` is estimated although paralysis cannot exceed 100%; the data near the ceiling pin it to
  99.8 ± 0.7. A bounded effect could also be modelled on a logit scale, which this example does not.
- The additive normal error lets simulated paralysis leave [0, 100] %; a censored or bounded
  likelihood would respect the scale.
- The source fitted by nonlinear least squares and reports means and SDs over 7 subjects; this
  example fits a population model (`LaplaceContinuous`) to synthetic data and claims nothing about
  d-tubocurarine.

## References

- Sheiner LB, Stanski DR, Vozeh S, Miller RD, Ham J. Simultaneous modeling of pharmacokinetics and
  pharmacodynamics: application to d-tubocurarine. Clin Pharmacol Ther. 1979;25(3):358-371.
  [doi:10.1002/cpt1979253358](https://doi.org/10.1002/cpt1979253358) (PMID 761446)
