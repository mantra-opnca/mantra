# Tolerance and rebound through a feedback moderator

A drug that stimulates the production of a response, and a body that pushes back: a moderator `M`
follows the response with a first-order delay and divides its production. During a constant
infusion the response first overshoots, then fades towards a lower plateau (tolerance); when the
infusion stops, the moderator is still raised, so the response falls *below* its baseline before it
recovers (rebound). The example shows how one extra state turns an indirect-response model into a
model of acute tolerance, and what a design needs to estimate the rate of tolerance.

**Provenance:** inspired by the feedback (moderator) family of tolerance models analysed by
Gabrielsson & Peletier (2008), in which the moderator reduces the production of the response by a
factor `1/M` and turns over with a single rate constant `ktol`, and by Wakelkamp et al. (1996), who
added a "modifier" compartment to an indirect-response model of furosemide tolerance. Neither
paper's full equations or estimates were available to check, so the parameterization below (a
dimensionless moderator equal to 1 at baseline, following `R / R0`) and every value are the
example's own choices, not either paper's.
**Status:** runnable. This example is a regression check, not validation. `generic_ode` execution
is checked in [`validation/ode/`](../../../validation/ode/README.md).

## Model

    dA/dt = -(CL / V) A                                   C = A / V   (mg/L)
    dR/dt = kin * S(C) / M - kout * R                     R(0) = R0 = kin / kout
    dM/dt = ktol * (R / R0 - M)                           M(0) = 1
    S(C)  = 1 + Emax * C / (EC50 + C)

At baseline `R = R0` and `M = 1`. Holding `C` constant, the steady state has `M = R / R0` and
`R = R0 S / M`, so `R = R0 sqrt(S(C))`: a drug that would raise the response `S`-fold without
feedback raises it only `sqrt(S)`-fold once the moderator has caught up. How fast that happens is
`ktol` (here a half-life of `ln 2 / 0.07 = 9.9 h`), slower than the response's own turnover
(`kout = 1 1/h`), so the response first rises towards `R0 S` and then fades. After the infusion
`S` returns to 1 while `M` is still about `sqrt(S)`, so the response heads for `R0 / M`, below
baseline, and both return to baseline at the rate `ktol`.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 10 | L/h | positive | clearance |
| V | 20 | L | positive | volume |
| KIN | 100 | 1/h | positive | zero-order production of R (R in arbitrary units) |
| KOUT | 1.0 | 1/h | positive | first-order loss of R |
| EMAX | 3 | 1 | positive | maximal fractional stimulation of production |
| EC50 | 2 | mg/L | positive | concentration for half-maximal stimulation |
| KTOL | 0.07 | 1/h | positive | turnover rate constant of the moderator |
| PROP_CP | 0.1 | 1 | nonnegative | proportional residual SD, concentration |
| PROP_R | 0.08 | 1 | nonnegative | proportional residual SD, response |

`R0 = 100`. Individual parameters are lognormal: `CL_i = CL exp(ETA_CL)`, `KIN_i = KIN exp(ETA_KIN)`
(so `R0_i = KIN_i / KOUT` varies) and `EC50_i = EC50 exp(ETA_EC50)`; one block IIV holds variances
0.09, 0.04 and 0.09 (diagonal at the generating values; the fit estimates the full block). The
moderator follows `R / R0_i`, each subject's own baseline.

## Data

The data are synthetic: 24 subjects, a 24-hour IV infusion at 10, 20 or 40 mg/h (240, 480 or 960 mg;
steady-state concentrations 1, 2 and 4 mg/L; 8 per arm), concentrations at 2, 6, 12, 23.5, 26 and
30 h (`CONC`) and the response at baseline and 1, 2, 4, 6, 9, 12, 18, 24, 26, 28, 30, 32, 36, 40, 48,
60 and 72 h (`RESPONSE`), dense enough to see the peak, the fade and the undershoot. The baseline
response is recorded before the infusion starts at time 0 (`order`). Data were simulated from the
model's own values (`mantra simulate --seed 2361401`).

The typical subject of the 40 mg/h arm (`typical-profile`) peaks at about 237 near 4 h, fades to
176 by the end of the infusion (`R0 sqrt(3) = 173` at steady state) and undershoots to about 77
around 34 h before returning to 100.

## Likelihood and objective

Both endpoints use `proportional_normal`. The population objective is `LaplaceContinuous`. The fit
uses the default optimizer `rtr`; its uncertainty step reports standard errors from
`full_observed_laplace_hessian`, pushed to natural units by the delta method.

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/tolerance-moderator
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 12 --threads 1
target/release/mantra simulate $D/model.json $D/events.json --no-random-effects --no-residual-noise --seed 1 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1 --max-iterations 80
```

The checked fit (`full` tier, one to two minutes) starts from `CL = 8, KIN = 80, KOUT = 0.7,
EMAX = 2, EC50 = 3, KTOL = 0.12` and converges with a qualified uncertainty report:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| CL (L/h) | 10 | 8.87 | 0.54 |
| V (L) | 20 | 19.3 | 0.26 |
| KIN (1/h) | 100 | 97.5 | 8.1 |
| KOUT (1/h) | 1.0 | 1.02 | 0.067 |
| EMAX | 3 | 2.95 | 0.19 |
| EC50 (mg/L) | 2 | 1.96 | 0.19 |
| KTOL (1/h) | 0.07 | 0.0708 | 0.007 |
| omega² ETA_CL / ETA_KIN / ETA_EC50 | 0.09 / 0.04 / 0.09 | 0.086 / 0.047 / 0.063 | 0.025 / 0.014 / 0.028 |

`KTOL` is recovered to within 1%: the design samples both the fade during the infusion and the
undershoot after it, and both carry information on the moderator's turnover. CL lands about two standard errors low; the objective there (1605.1) is 8.7 below its value
at the generating parameters (1613.7, `expected/evaluate.json`).

## Predictive check

The `vpc-conc-*` and `vpc-response-*` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, requests `vpc-conc-request.json` and `vpc-response-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figures are compared byte for byte by `check`; they are pictures of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. The concentration check is prediction-corrected (three infusion rates); the response check is not. Every observed percentile lies inside its interval (18 concentration and 54 response statistics); the peak, the fade during the infusion and the undershoot below baseline after it stops are all within the replicates.

![Prediction-corrected predictive check of the concentrations](figures/vpc-conc.svg)

![Visual predictive check of the response](figures/vpc-response.svg)

## Limitations

- The moderator is driven by the response itself (`R / R0`); variants in which it is driven by the
  concentration, or acts on the loss `kout` instead of production, are the same few lines changed.
- An antagonist-based tolerance model (Porchet, Benowitz & Sheiner 1988: a hypothetical antagonist
  formed in proportion to the agonist concentration) gives tolerance without rebound; it is not this
  example.
- The values are chosen to show tolerance and rebound clearly in a small design, not taken from a
  drug.

## References

- Gabrielsson J, Peletier LA. A flexible nonlinear feedback system that captures diverse patterns of
  adaptation and rebound. AAPS J. 2008;10(1):70-83.
  [doi:10.1208/s12248-008-9007-x](https://doi.org/10.1208/s12248-008-9007-x) (PMID 18446507)
- Wakelkamp M, Alván G, Gabrielsson J, Paintaud G. Pharmacodynamic modeling of furosemide tolerance
  after multiple intravenous administration. Clin Pharmacol Ther. 1996;60:75-88.
  [doi:10.1016/S0009-9236(96)90170-8](https://doi.org/10.1016/S0009-9236(96)90170-8) (PMID 8689815)
- Porchet HC, Benowitz NL, Sheiner LB. Pharmacodynamic model of tolerance: application to nicotine.
  J Pharmacol Exp Ther. 1988;244(1):231-236. PMID 3336000.
