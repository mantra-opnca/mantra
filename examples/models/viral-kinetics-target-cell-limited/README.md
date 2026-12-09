# Target-cell-limited influenza viral kinetics

How fast does influenza virus grow and clear in an untreated infection, and what can be estimated
from log10 viral titres when the assay cannot quantify the early and late samples? This is the
target-cell-limited model of Baccam et al. (2006): susceptible epithelial cells are infected by
free virus, infected cells produce virus and die, and free virus is cleared. The early exponential
growth and the decline after the target cells run out are fitted to log10 viral load, with values
below the quantification limit kept as left-censored records.

**Provenance:** adapted from Baccam et al. (2006). The equations are theirs; the parameterization
is the repository's identifiable one (`validation/global_start/IDENTIFIABILITY.md`): `T0` is fixed,
the cell states are fractions of `T0`, so `p` and `T0` enter only as their product `PT0 = p T0`,
and the virus is carried as its logarithm. The values are of the order of Baccam's influenza
estimates, not a reproduction of their fits. The package is the validation fixture
`validation/global_start/fixtures/tcl_viral_censored.model.json` with only its `id` changed; the
design here is smaller (20 subjects).
**Status:** runnable. This example is a regression check, not validation; the formulation, its
structural identifiability and its recovery are in
[`validation/global_start/IDENTIFIABILITY.md`](../../../validation/global_start/IDENTIFIABILITY.md).

## Model

Baccam's model, with `T` target cells, `I` infected cells and `V` free virus (TCID50/mL), time in
days:

    dT/dt = -beta T V
    dI/dt =  beta T V - delta I
    dV/dt =  p I - c V

The package's states are `TAU = T / T0` (target fraction, starts at 1), `IOTA = 1e6 I / T0`
(infected cells per million baseline target cells, starts at 0) and `W = ln(V / V_REF)` with
`V_REF = 1e-6` TCID50/mL, so that `W(0) = ln(V0 / V_REF)` is positive as an initial amount must be:

    d(TAU)/dt  = -beta TAU V
    d(IOTA)/dt =  1e6 beta TAU V - delta IOTA
    d(W)/dt    =  PT0 IOTA exp(-W) - c                  with V = V_REF exp(W)

The observation is `log10 V = (W + ln V_REF) / ln 10`. Counting infected cells per million keeps the
early infected fraction (about 1e-7 of `T0`) well above the solver's absolute tolerance
(`validation/global_start/IDENTIFIABILITY.md`, "The viral load is now carried as ...").

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| BETA | 2.7e-5 | (TCID50/mL)^-1 d^-1 | positive | infection rate constant `beta` |
| DELTA | 4.0 | 1/d | positive | infected-cell death rate `delta` |
| PT0 | 4.8e6 | TCID50/mL per d, per unit infected fraction | positive | `p T0`, virus production per infected-cell fraction (`p = 1.2e-2`, `T0 = 4e8` cells/mL) |
| CLEAR | 3.0 | 1/d | positive | virus clearance rate `c` |
| V0 | 0.093 | TCID50/mL | positive | initial viral titre |
| SIGMA_LOG10V | 0.25 | log10 units | nonnegative | additive residual SD on log10 V |

The package writes `BETA`, `PT0` and `V0` with the units `1/d`, `1/d` and `1` because V is carried as
a plain number (TCID50/mL is not a UCUM unit the compiler can check, and a literal such as `V_REF`
cannot carry a unit); the table gives what they mean. `R0 = beta PT0 / (delta c) = 10.8` and the
early growth rate is 7.9 /d.

Random effects: `BETA_i = BETA exp(ETA_BETA)`, `DELTA_i = DELTA exp(ETA_DELTA)`, one subject-level
block with variances 0.09 and 0.09. The block has no `structure`, so the fit estimates the
covariance too (generated as 0). `PT0`, `CLEAR` and `V0` have no random effect.

## Data

Synthetic: 20 untreated subjects, each sampled at 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8 and 10 days
post infection (240 records, endpoint `LOG10_VIRAL_LOAD`), simulated from the package's own values
(`design.py`, then `examples.py generate-data`, seed 2361203, random effects and residual noise
drawn). The 61 values
below 0.5 log10 TCID50/mL (mostly at 0.5 d and after day 6) are written as `censored_observation`
records with `lloq: 0.5`. No doses: the infection starts from `V0` (the package declares an IV
route into `IOTA` because a `generic_ode` must declare one; the events use none).

## Likelihood and objective

`LOG10_VIRAL_LOAD` uses `additive_normal` on the log10 scale. A censored record contributes
`P(Y < 0.5)` under that normal (Beal's M3); it is never replaced by a value at the limit, and never
dropped. The population objective is `LaplaceContinuous`; the fit uses the default optimizer `rtr`
and its uncertainty step reports standard errors from `full_observed_laplace_hessian`.

## Running it

```sh
D=examples/models/viral-kinetics-target-cell-limited
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 13 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1 --output fit.json   # full tier
target/release/mantra simulate $D/model.json $D/events.json --fit fit.json --seed 21 --replicates 2 --threads 1
```

The checked fit starts from `BETA = 4e-5, DELTA = 3.2, PT0 = 3.5e6, CLEAR = 2.5, V0 = 0.15` and
converges in 13 iterations (about a minute, half of it the uncertainty step) to the values below, with a
qualified uncertainty report. Every estimate is within 1.5 standard errors of the value that
generated the data.

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| BETA | 2.7e-5 | 3.08e-5 | 3.4e-6 |
| DELTA | 4.0 | 3.54 | 0.34 |
| PT0 | 4.8e6 | 4.42e6 | 3.9e5 |
| CLEAR | 3.0 | 3.11 | 0.10 |
| V0 | 0.093 | 0.093 | 0.017 |
| SIGMA_LOG10V | 0.25 | 0.224 | 0.013 |

`simulate --fit` then simulates the design at the fitted estimates (`simulate-fit` workflow).

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. The simulation is censored at the 0.5 log10 TCID50/mL LLOQ, as the data are, and a percentile among censored records is undefined on both sides alike (the gaps at 0.5 d and after day 6). Two observed percentiles of 25 fall just outside their intervals.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- **Decay-rate exchange.** The input-output equation is symmetric in `delta` and `c`; only the
  initial slope separates them, and it has decayed by the first sample. A second optimum with the
  two exchanged (and `V0` rescaled) fits the design almost exactly
  (`validation/global_start/IDENTIFIABILITY.md`). A fit started near it ends there.
- `T0` is fixed; `beta`, `p` and `T0` cannot all be estimated from viral load alone.
- Baccam's eclipse-phase and interferon models are not included.
- The simulated data are not the published nasal-wash titres.

## References

- Baccam P, Beauchemin C, Macken CA, Hayden FG, Perelson AS. Kinetics of influenza A virus infection
  in humans. J Virol. 2006;80(15):7590-7599.
  [doi:10.1128/JVI.01623-05](https://doi.org/10.1128/JVI.01623-05)
- Beal SL. Ways to fit a PK model with some data below the quantification limit. J Pharmacokinet
  Pharmacodyn. 2001;28:481-504. [doi:10.1023/A:1012299115260](https://doi.org/10.1023/A:1012299115260)
