# Indirect response model IV: stimulation of loss

A response that is produced at a zero-order rate `kin` and lost by a first-order process `kout`,
with the drug acting on the *loss*: it stimulates `kout` up to `(1 + Emax)`-fold. The response falls
below its baseline `R0 = kin / kout` towards at least `R0 / (1 + Emax)`, and its lowest point moves
little with dose. This is the fourth of four parallel examples of Dayneka, Garg and Jusko's basic
indirect-response models; the four `build.sh` files differ only in the lines that say which rate the
drug acts on and in `kout`, so `diff` shows exactly what changes between them.

**Provenance:** adapted from Dayneka, Garg & Jusko (1993), model IV, with their Table I values. The
source simulated a single typical subject; this example adds inter-individual variability, a
residual error on both endpoints and a below-quantification rule for the concentrations (all
choices of the example), and estimates the parameters from simulated data.
**Status:** runnable. This example is a regression check, not validation. `generic_ode` execution
is checked in [`validation/ode/`](../../../validation/ode/README.md); an indirect-response model of
this family is used in [`validation/derived_metrics/`](../../../validation/derived_metrics/README.md).

## Model

Plasma kinetics are one compartment with an IV bolus; the response has its own turnover:

    dA/dt = -(CL / V) A                       C = A / V   (ug/L, the same as ng/mL)
    dR/dt = kin - kout * S(C) * R             R(0) = R0 = kin / kout
    S(C)  = 1 + Emax * C / (EC50 + C)

The drug acts on **loss** (`kout`), so the response **falls**, bounded below by
`R0 / (1 + Emax)` (5.1 here). The fall is faster than in model I, since the stimulated loss rate is
up to five times `kout`, and the time of the lowest value shifts only a little with dose.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 24.94 | L/h | positive | clearance (`kel * V`, `kel = 0.29 1/h`) |
| V | 86 | L | positive | volume |
| KIN | 6.10 | 1/h | positive | zero-order production of R (R in arbitrary units) |
| KOUT | 0.24 | 1/h | positive | first-order loss of R |
| EMAX | 4 | 1 | positive | maximal fractional stimulation of `kout` |
| EC50 | 8.06 | ug/L | positive | concentration for half-maximal stimulation |
| PROP_CP | 0.1 | 1 | nonnegative | proportional residual SD, concentration |
| PROP_R | 0.08 | 1 | nonnegative | proportional residual SD, response |

`R0 = KIN / KOUT = 25.4`. Individual parameters are lognormal: `CL_i = CL exp(ETA_CL)`,
`KIN_i = KIN exp(ETA_KIN)` (so the baseline `R0_i = KIN_i / KOUT` varies) and
`EC50_i = EC50 exp(ETA_D50)`. One diagonal block IIV holds variances 0.09, 0.04 and 0.09; the fit
estimates the full 3x3 block. V and KOUT have no random effect.

## Data

The data are synthetic: 24 subjects, a single IV bolus of 10, 100 or 1000 mg (8 per arm; doses are
written in ug, 1e4 to 1e6, so that `A / V` is in ug/L), concentrations at 0.25, 0.5, 1, 2, 4, 8, 12
and 24 h (`CONC`) and the response at baseline and 1, 2, 4, 6, 8, 12, 18, 24, 36, 48 and 72 h
(`RESPONSE`). The baseline response is recorded before the dose at time 0 (`order`). Data were
simulated from the model's own values (`mantra simulate --seed 2361204`); the 10 simulated
concentrations below 0.5 ug/L are written as `censored_observation` records with `lloq: 0.5`.

## Likelihood and objective

Both endpoints use `proportional_normal` (variance `(sigma * prediction)^2`); a censored
concentration contributes `P(Y < LLOQ)` under that normal, and it is never dropped. The population
objective is `LaplaceContinuous`. The fit uses the default optimizer `rtr`; its uncertainty step
reports standard errors from `full_observed_laplace_hessian` (the observed Hessian of the Laplace
objective in the declared charts), pushed to natural units by the delta method.

## Running it

From the repository root, after `cargo build --release -p mantra-cli`:

```sh
D=examples/models/indirect-response-type-4
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 12 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1 --max-iterations 80
target/release/mantra inspect-model $D/model.json
```

The checked fit (`full` tier, about a minute) starts from `CL = 18, KIN = 4.5, KOUT = 0.35, EMAX = 3, EC50 = 15`, set on a copy with
`mantra model set-parameter`, and converges in 47 iterations (`--max-iterations 80` leaves room; the
default is 30). The uncertainty report is qualified:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| CL (L/h) | 24.94 | 25.1 | 1.6 |
| V (L) | 86 | 85.8 | 0.82 |
| KIN (1/h) | 6.10 | 6.05 | 0.29 |
| KOUT (1/h) | 0.24 | 0.231 | 0.006 |
| EMAX | 4 | 4.11 | 0.067 |
| EC50 (ug/L) | 8.06 | 6.59 | 0.47 |
| omega² ETA_CL / ETA_KIN / ETA_D50 | 0.09 / 0.04 / 0.09 | 0.097 / 0.038 / 0.031 | 0.028 / 0.011 / 0.024 |

EC50 lands about three standard errors below its generating value, with its variance a third of
the generating one. That is this data set, not a stopped search: the objective at the estimates
(1325.4) is 11.6 lower than at the generating values (1337.0, `expected/evaluate.json`). Every dose
starts far above EC50 (about 116 ug/L after 10 mg), so EC50 is informed only by the declining tail
of each profile, and 24 subjects inform it and its variance loosely.

`inspect-model` prints the compiled plan as the runtime sees it, including that the component
executes on the integrator (the drug term makes the response equation non-affine in the state).

## Predictive check

The `vpc-conc-*` and `vpc-response-*` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, requests `vpc-conc-request.json` and `vpc-response-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figures are compared byte for byte by `check`; they are pictures of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. The concentration check is prediction-corrected (three dose arms) and censored at the 0.5 ug/L LLOQ as the data are; the response check is not corrected. Three observed response percentiles of 36, all 5th percentiles, fall at or just outside their intervals, and one concentration median of 23 (at 0.5 h).

![Prediction-corrected predictive check of the concentrations](figures/vpc-conc.svg)

![Visual predictive check of the response](figures/vpc-response.svg)

## Limitations

- One structural component holds the plasma kinetics and the response together: the response
  does not feed back on the drug.
- `Emax` is estimated; the source's `Emax = 4` is its generating value.
- 24 subjects estimate the 3x3 covariance only roughly; the fit is a demonstration, not a recovery
  study.
- The source's Table I gives `kin = 6.10` and `R0 = 25` with `kout = 0.24`; the example keeps
  `kin` and `kout` and derives `R0 = 25.4`.

## References

- Dayneka NL, Garg V, Jusko WJ. Comparison of four basic models of indirect pharmacodynamic
  responses. J Pharmacokinet Biopharm. 1993;21(4):457-478.
  [doi:10.1007/BF01061691](https://doi.org/10.1007/BF01061691) (PMID 8133465)
