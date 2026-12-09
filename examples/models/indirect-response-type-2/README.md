# Indirect response model II: inhibition of loss

A response that is produced at a zero-order rate `kin` and lost by a first-order process `kout`,
with the drug acting on the *loss*: it inhibits `kout`. The response rises above its baseline
`R0 = kin / kout`; early on the rise is nearly the same at every dose (production goes on at `kin`
while loss is blocked), and at higher doses it simply lasts longer, so the peak is higher and later.
This is the second of four parallel examples of Dayneka, Garg and Jusko's basic indirect-response
models; the four `build.sh` files differ only in the lines that say which rate the drug acts on and
in `kout`, so `diff` shows exactly what changes between them.

**Provenance:** adapted from Dayneka, Garg & Jusko (1993), model II, with their Table I values. The
source simulated a single typical subject; this example adds inter-individual variability, a
residual error on both endpoints and a below-quantification rule for the concentrations (all
choices of the example), and estimates the parameters from simulated data.
**Status:** runnable. This example is a regression check, not validation. `generic_ode` execution
is checked in [`validation/ode/`](../../../validation/ode/README.md); an indirect-response model of
this family is used in [`validation/derived_metrics/`](../../../validation/derived_metrics/README.md).

## Model

Plasma kinetics are one compartment with an IV bolus; the response has its own turnover:

    dA/dt = -(CL / V) A                       C = A / V   (ug/L, the same as ng/mL)
    dR/dt = kin - kout * I(C) * R             R(0) = R0 = kin / kout
    I(C)  = 1 - C / (IC50 + C)                (full inhibition at high C: Imax = 1)

The drug acts on **loss** (`kout`), so the response **rises**. While the inhibition is near
complete, `R` grows almost linearly at `kin`, the same at every dose; a higher dose prolongs the
rise, so the peak grows and comes later with dose, and the return is governed by `kout`, the
fastest of the four models here (`kout = 1.22 1/h`).

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 24.94 | L/h | positive | clearance (`kel * V`, `kel = 0.29 1/h`) |
| V | 86 | L | positive | volume |
| KIN | 6.10 | 1/h | positive | zero-order production of R (R in arbitrary units) |
| KOUT | 1.22 | 1/h | positive | first-order loss of R |
| IC50 | 8.06 | ug/L | positive | concentration for half-maximal inhibition |
| PROP_CP | 0.1 | 1 | nonnegative | proportional residual SD, concentration |
| PROP_R | 0.08 | 1 | nonnegative | proportional residual SD, response |

`R0 = KIN / KOUT = 5.0`. Individual parameters are lognormal: `CL_i = CL exp(ETA_CL)`,
`KIN_i = KIN exp(ETA_KIN)` (so the baseline `R0_i = KIN_i / KOUT` varies) and
`IC50_i = IC50 exp(ETA_D50)`. One diagonal block IIV holds variances 0.09, 0.04 and 0.09; the fit
estimates the full 3x3 block. V and KOUT have no random effect.

## Data

The data are synthetic: 24 subjects, a single IV bolus of 10, 100 or 1000 mg (8 per arm; doses are
written in ug, 1e4 to 1e6, so that `A / V` is in ug/L), concentrations at 0.25, 0.5, 1, 2, 4, 8, 12
and 24 h (`CONC`) and the response at baseline and 1, 2, 4, 6, 8, 12, 18, 24, 36, 48 and 72 h
(`RESPONSE`). The baseline response is recorded before the dose at time 0 (`order`). Data were
simulated from the model's own values (`mantra simulate --seed 2361202`); the 12 simulated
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
D=examples/models/indirect-response-type-2
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 12 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1 --max-iterations 80
target/release/mantra information $D/model.json $D/events.json --kind population_laplace_nll_observed_hessian --threads 1
```

The checked fit (`full` tier, about a minute) starts from `CL = 18, KIN = 4.5, KOUT = 1.7, IC50 = 15`, set on a copy with
`mantra model set-parameter`, and converges in 26 iterations (`--max-iterations 80` leaves room; the
default is 30). The uncertainty report is qualified:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| CL (L/h) | 24.94 | 24.7 | 1.7 |
| V (L) | 86 | 85.4 | 0.86 |
| KIN (1/h) | 6.10 | 6.21 | 0.26 |
| KOUT (1/h) | 1.22 | 1.215 | 0.016 |
| IC50 (ug/L) | 8.06 | 8.32 | 0.60 |
| omega² ETA_CL / ETA_KIN / ETA_D50 | 0.09 / 0.04 / 0.09 | 0.114 / 0.040 / 0.110 | 0.033 / 0.012 / 0.036 |

`information` reports `population_laplace_nll_observed_hessian`: the observed Hessian of the
`LaplaceContinuous` objective in the declared charts (log for positive parameters, log-Cholesky for
the covariance), at the package's values, the values that generated the data. It factors
(`spd_cholesky`), so every coordinate is locally informed at the truth by this design.

## Predictive check

The `vpc-conc-*` and `vpc-response-*` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, requests `vpc-conc-request.json` and `vpc-response-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figures are compared byte for byte by `check`; they are pictures of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. The concentration check is prediction-corrected (three dose arms) and censored at the 0.5 ug/L LLOQ as the data are; the response check is not corrected. Two observed response percentiles of 36 fall outside their intervals, both at 18 h (the median and the 95th, 140 against an upper bound of 125). With the three dose arms pooled, the 95th percentile there is the 1000 mg arm's extreme and the median falls between arms; two misses in 36 is fewer than 90% intervals lead one to expect.

![Prediction-corrected predictive check of the concentrations](figures/vpc-conc.svg)

![Visual predictive check of the response](figures/vpc-response.svg)

## Limitations

- One structural component holds the plasma kinetics and the response together: the response
  does not feed back on the drug.
- `Imax` is fixed at 1, as in the source's model II. A partial inhibitor needs an `IMAX` parameter
  in `I(C) = 1 - IMAX C / (IC50 + C)`.
- 24 subjects estimate the 3x3 covariance only roughly; the fit is a demonstration, not a recovery
  study.
- The source's Table I gives `kin = 6.10`, `kout = 1.22` and `R0 = 5` for this model; the example
  keeps `kin` and `kout` and derives `R0 = 5.0`.

## References

- Dayneka NL, Garg V, Jusko WJ. Comparison of four basic models of indirect pharmacodynamic
  responses. J Pharmacokinet Biopharm. 1993;21(4):457-478.
  [doi:10.1007/BF01061691](https://doi.org/10.1007/BF01061691) (PMID 8133465)
