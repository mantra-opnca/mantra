# Clearance following a time-varying renal function

A drug cleared by the kidney follows the patient's renal function, and in hospitalized patients
renal function changes during treatment: it recovers after an acute kidney injury or declines with
sepsis or nephrotoxic co-medication. This example declares creatinine clearance (CRCL) as a
time-varying covariate, measured each morning, so that each subject's vancomycin clearance changes
when its CRCL does, and compares that with the common shortcut of keeping the baseline value.

**Provenance:** inspired by Matzke et al. (1984), who reported vancomycin serum clearance as a linear
function of creatinine clearance, `CLS = 3.66 + 0.689 CLCR` (mL/min), with monoexponential decay and a
steady-state volume of 0.72-0.90 L/kg. That relation, converted to L/h, gives the intercept and slope
here, and the volume (50 L) is about 0.72 L/kg for a 70 kg adult. The relation was derived from single
doses in patients with stable renal function; reading it at a renal function that changes from day to
day, the variability, residual error, dosing and design are this example's assumptions. Creatinine
clearance is the covariate in the sense of Cockcroft & Gault (1976); this example does not compute it
from serum creatinine. The data are synthetic.
**Status:** runnable. This example is a regression check, not validation; see
[`validation/covariates_time_varying/`](../../../validation/covariates_time_varying/README.md) for the
closed-form oracle of a series breakpoint on each kernel and the series-aware vs naive recovery study,
and [`validation/covariates/`](../../../validation/covariates/README.md) for time-invariant covariates.

## Model

One compartment with a zero-order IV infusion (`one_compartment_linear`, `infusion`), closed form
within each interval in which the parameters are constant:

    CL_i(t) = (CLNR + SLOPE * CRCL_i(t)) * exp(ETA_CL)
    V_i     = V * exp(ETA_V)

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CLNR | 0.22 | L/h | positive | non-renal clearance (3.66 mL/min) |
| SLOPE | 0.0413 | L/h/(mL/min) | positive | clearance per unit CRCL (0.689) |
| V | 50.0 | L | positive | volume |
| SIGMA_ADD | 1.0 | mg/L | nonnegative | additive residual SD |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD |

One subject-level block `IIV` holds `(ETA_V, ETA_CL)` with generating covariance `diag(0.04, 0.06)`
(20% and 25% CV), a dense block.

**How CRCL is read.** The model reads `covariate(CRCL)`, and whether that is one value or a series
is decided by the events, never the model: these events declare `CRCL` as a numeric **series** whose
`series_event` records are its measurements. Between measurements the model declares the imputation
itself, `"covariates": [{"id": "CRCL", "imputation": "step_forward"}]` (last observation carried
forward, the default, written out here so the assumption is visible): a morning's value is in force
from that record until the next one, and the analytical kernel restarts its closed form at each
change with the state carried across ([`docs/model-ir.md`](../../../docs/model-ir.md), series-backed
covariates). An input port `CRCL_IN` gives the covariate its unit, `mL/min`, so the unit check reads
`SLOPE * CRCL` as L/h and events that record CRCL in another unit are refused unless a data binding
converts them.

`build.sh` writes the package with `mantra model` commands; the input port and the imputation are
`add-input` and `set-imputation`.

## Data

Synthetic: 20 adults, each given 1000 mg IV over 1 h every 12 h from 0 to 84 h (8 doses). CRCL is
measured at 0, 24, 48 and 72 h; each value is ordered before the dose at the same time (explicit
`order`), so it is in force for that dose. Seven subjects' renal function recovers (for example 30,
50, 70, 90 mL/min), six decline (for example 120 to 45), and seven are roughly stable; the
trajectories are written in `design.py` for illustration. Concentrations (`DV`, mg/L) are taken 1 h
after the end of the morning infusion and just before the evening dose on each day, then at 86, 90
and 96 h: 11 a subject, 220 in all. Values were simulated from the model's own values with seed
2361106. No record is censored or missing.

`naive-baseline.events.json` is the naive analysis's data, derived from `events.json` by
`naive_events.py`: the same records, with CRCL declared as a time-invariant covariate holding each
subject's first value. Rerun `naive_events.py` after `generate-data`.

## Likelihood and objective

`DV` uses `combined_normal`: variance `SIGMA_ADD^2 + (SIGMA_PROP * C)^2`. The population objective is
`LaplaceContinuous`; the fit uses the default `rtr` with the default uncertainty step.

## Running it

```sh
target/release/mantra model check examples/models/time-varying-renal-function/model.json
target/release/mantra model review examples/models/time-varying-renal-function/model.json \
    --events examples/models/time-varying-renal-function/events.json --format json
target/release/mantra simulate examples/models/time-varying-renal-function/model.json \
    examples/models/time-varying-renal-function/events.json --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population examples/models/time-varying-renal-function/model.json \
    examples/models/time-varying-renal-function/events.json
target/release/mantra fit start.model.json examples/models/time-varying-renal-function/events.json --threads 1
target/release/mantra fit start.model.json examples/models/time-varying-renal-function/naive-baseline.events.json --threads 1
```

`model review` reports CRCL as `declared: a series` against `events.json` and as a time-invariant
covariate against the naive file: the same model, read two ways by the data. `start.model.json` is
the package with `CLNR = 0.5`, `SLOPE = 0.03` and `V = 35`. Both fits converge in well under a second:

| Quantity | Generating | Series fit (SE) | Naive baseline fit (SE) |
|---|---|---|---|
| CLNR (L/h) | 0.22 | 0.13 (0.16) | 2.59 (0.62) |
| SLOPE (L/h per mL/min) | 0.0413 | 0.0462 (0.0032) | 0.0100 (0.0088) |
| V (L) | 50.0 | 54.6 (3.3) | 56.1 (4.4) |
| Omega CL | 0.06 | 0.045 (0.015) | 0.066 (0.023) |
| Omega V | 0.04 | 0.064 (0.022) | 0.097 (0.039) |
| SIGMA_ADD (mg/L) | 1.0 | 0.49 (0.28) | 2.37 (0.64) |
| SIGMA_PROP | 0.1 | 0.119 (0.008) | 0.169 (0.025) |
| objective (`LaplaceContinuous`) | | 569.2 | 682.3 |

The series fit recovers the renal slope within two standard errors; the intercept, small beside
`SLOPE * CRCL` at these renal functions, is imprecise. Keeping the baseline CRCL hides the renal
effect: the naive slope is a quarter of the generating one and indistinguishable from zero, the
unexplained change in clearance moves into the intercept, the random effects and above all the
residual error, and the objective is 113 higher on the same concentrations.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. Prediction-corrected, because each subject's clearance follows their own creatinine clearance series, so peaks and troughs differ by subject. One observed percentile of 33 (the 95th at 83.5 h) falls just outside its interval.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- Last observation carried forward is a modelling assumption, declared in the model; a renal
  function that changes continuously between mornings could instead be declared `smooth` (linear or
  log interpolation), which the closed-form kernel resamples at the subject's event times (a named
  approximation; a `generic_ode` evaluates it continuously).
- CRCL is treated as known without error; a covariate measured with error over time would be a
  longitudinal FREM trajectory (`docs/frem.md`).
- The linear relation is Matzke's single-dose regression, not a population model fitted to changing
  renal function; no claim is made that it holds outside the range of renal function they studied.

## References

- Matzke GR, McGory RW, Halstenson CE, Keane WF. Pharmacokinetics of vancomycin in patients with
  various degrees of renal function. Antimicrob Agents Chemother. 1984;25(4):433-437.
  [doi:10.1128/AAC.25.4.433](https://doi.org/10.1128/AAC.25.4.433)
- Cockcroft DW, Gault MH. Prediction of creatinine clearance from serum creatinine. Nephron.
  1976;16(1):31-41. [doi:10.1159/000180580](https://doi.org/10.1159/000180580)
