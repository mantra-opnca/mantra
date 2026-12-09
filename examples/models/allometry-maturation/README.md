# Size and maturation: allometry and a sigmoid maturation function

Clearance in children differs from adults for two reasons that are worth keeping apart: size and
maturity. Anderson and Holford standardize every parameter to a 70 kg adult, scale clearances by
`(WT/70)^(3/4)` and volumes by `WT/70` (exponents fixed by theory, not estimated), and describe the
immaturity of clearance in early life by a sigmoid (Hill) function of postmenstrual age (PMA). This
example fits that model to IV paracetamol data from 30 subjects between a 28-week preterm neonate and
an adult.

**Provenance:** adapted from Anderson & Holford's IV paracetamol model as summarized in their 2009
review (Table 1), within the size-and-maturity framework of their 2008 review. Kept: the two-compartment
structure, the standardized parameter values (CL 16.2 L/h/70 kg, V1 35.4 L/70 kg, Q 21.1 L/h/70 kg,
V2 27.8 L/70 kg), the maturation of CL with TM50 52.2 weeks and Hill 3.43, and the residual error
(0.53 mg/L additive, 10.5% proportional). Changed: only IV dosing (the source also had oral and rectal
formulations with lags and bioavailabilities), between-subject variability on CL and V1 only (their
45% and 61% CVs taken as lognormal variances, `ln(1 + CV^2)`, about 0.185 and 0.315; the source also had it on Q and V2, and
between-occasion variability), maturation on CL only, no fat-free-mass size descriptor, and a
synthetic population and design. The data are synthetic.
**Status:** runnable. This example is a regression check, not validation; the closed-form
two-compartment kernel is checked in [`validation/mammillary/`](../../../validation/mammillary/README.md)
and a basic covariate fit in [`validation/basic/`](../../../validation/basic/README.md).

## Model

Two compartments with an IV infusion into the central one (`mammillary_linear`, dosing `direct`,
route `infusion`), evaluated in closed form. For subject `i`:

    FSIZE_CL = (WT / WT_REF)^0.75          FSIZE_V = WT / WT_REF
    MF       = (PMA / TM50)^HILL / (1 + (PMA / TM50)^HILL)
    CL_i = CL * FSIZE_CL * MF * exp(ETA_CL)       V1_i = V1 * FSIZE_V * exp(ETA_V1)
    Q_i  = Q  * FSIZE_CL                          V2_i = V2 * FSIZE_V

`MF` is the Hill maturation function `PMA^Hill / (TM50^Hill + PMA^Hill)`, written with the ratio
`PMA/TM50` so that a dimensioned quantity is never raised to an estimated power (the unit check
refuses that). A subject at `PMA = TM50` has half the mature clearance of an adult of its size.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL | 16.2 | L/h | positive | mature clearance, 70 kg |
| V1 | 35.4 | L | positive | central volume, 70 kg |
| Q | 21.1 | L/h | positive | intercompartmental clearance, 70 kg |
| V2 | 27.8 | L | positive | peripheral volume, 70 kg |
| TM50 | 52.2 | wk | positive | PMA at half-mature clearance |
| HILL | 3.43 | 1 | positive | steepness of maturation |
| WT_REF | 70.0 | kg | positive | reference weight, held (a declared constant) |
| SIGMA_ADD | 0.53 | mg/L | nonnegative | additive residual SD |
| SIGMA_PROP | 0.105 | 1 | nonnegative | proportional residual SD |

One subject-level block `IIV` holds `(ETA_CL, ETA_V1)` with generating covariance
`diag(0.185, 0.315)`, a dense block. The allometric exponents 0.75 and 1 are literals: theory, not
estimates.

**Units.** `WT_REF` is a parameter rather than a literal 70 because the grammar has no literal with a
unit: `WT / WT_REF` is then dimensionless by the unit check. The model declares two input ports,
`WT_IN` (covariate `WT`, `kg`) and `PMA_IN` (covariate `PMA`, `wk`), so the unit check reads the
covariates in those units and the model/data boundary compares them with the events' declarations:
an event file that records PMA in days is refused by name (`input port PMA_IN reads covariate PMA in
wk but the events declare it in d; convert it in the data binding`). Without the ports, a
`covariate(...)` read carries no unit, and nothing would catch a PMA recorded in days. The fit holds
`WT_REF` with `held-request.json`.

`build.sh` writes the package with `mantra model` commands; the input ports are one `patch`.

## Data

Synthetic: 30 subjects with (PMA, weight) pairs from (28 weeks, 1.0 kg) through infancy and childhood
to (2640 weeks, about 50 years, 80 kg); the pairs are rounded, plausible growth values chosen for
illustration (`design.py`), not a growth-chart reference. Fourteen of the 30 subjects are under 80 weeks PMA, so
the maturation curve is informed. Each subject received 15 mg/kg of paracetamol IV over 15 minutes at
time 0 and was sampled at 0.25, 0.5, 1, 2, 4, 6, 8 and 12 h (`DV`, mg/L; 240 records). Each subject has
one `covariate_value` record for `PMA` and one for `WT` at time 0 (time-invariant over the 12 h).
Values were simulated from the model's own values with seed 2361105; the 16 below 0.5 mg/L are written
as `censored_observation` records with `lloq: 0.5` (the generator's rule, not the model's). The dose
comes before any record at the same time, by `order`.

## Likelihood and objective

`DV` uses `combined_normal`: variance `SIGMA_ADD^2 + (SIGMA_PROP * C)^2`. A censored record
contributes `P(Y < 0.5 mg/L)` under that normal (Beal's M3), never a value. The population objective
is `LaplaceContinuous`; the fit uses the default `rtr` with its expected-information metric, and the
default uncertainty step.

## Running it

```sh
target/release/mantra model check examples/models/allometry-maturation/model.json
target/release/mantra model review examples/models/allometry-maturation/model.json \
    --events examples/models/allometry-maturation/events.json --format json
target/release/mantra simulate examples/models/allometry-maturation/model.json examples/models/allometry-maturation/events.json \
    --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population examples/models/allometry-maturation/model.json examples/models/allometry-maturation/events.json
target/release/mantra fit start.model.json examples/models/allometry-maturation/events.json --threads 1 \
    --held-request examples/models/allometry-maturation/held-request.json --output fit.json
target/release/mantra simulate examples/models/allometry-maturation/model.json examples/models/allometry-maturation/events.json \
    --fit fit.json --seed 12 --threads 1
```

`start.model.json` is the package with CL 10, V1 25, Q 15, V2 40, TM50 40 and HILL 2.5. The fit
converges in 9 iterations (under 1 s), with a qualified uncertainty report:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| CL (L/h/70 kg) | 16.2 | 15.8 | 1.9 |
| V1 (L/70 kg) | 35.4 | 33.1 | 3.7 |
| Q (L/h/70 kg) | 21.1 | 18.2 | 1.2 |
| V2 (L/70 kg) | 27.8 | 29.7 | 1.3 |
| TM50 (weeks) | 52.2 | 48.9 | 6.9 |
| HILL | 3.43 | 3.88 | 1.27 |
| Omega CL | 0.185 | 0.178 | 0.048 |
| Omega V1 | 0.315 | 0.350 | 0.094 |
| SIGMA_ADD (mg/L) | 0.53 | 0.58 | 0.06 |
| SIGMA_PROP | 0.105 | 0.101 | 0.009 |

Every estimate is within about two standard errors of its generating value. `model review` shows
what the model reads from the data (WT by the two size factors, PMA by `MF`) and that both units
agree with the events.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. Prediction-corrected (`correction: prediction`), because dose and clearance scale with weight and maturation from neonates to adults: uncorrected, the concentrations of one time axis would mix very different typical profiles. The simulation is censored at the 0.5 mg/L LLOQ, as the data are.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- Allometric exponents are fixed at 3/4 and 1, as the framework prescribes; estimating them, or using
  fat-free or normal fat mass as the size descriptor, is not shown.
- Weight and PMA are constant over each subject's 12 h; for longer paediatric studies they change
  with time (a time-varying covariate, see `time-varying-renal-function`).
- The maturation is the plain Hill function; the asymmetric (two-Hill or `d`-parameter) variants in
  the source review are not used.
- The source's oral and rectal routes, their absorption lags, and its between-occasion variability are
  left out.

## References

- Anderson BJ, Holford NHG. Mechanism-based concepts of size and maturity in pharmacokinetics. Annu
  Rev Pharmacol Toxicol. 2008;48:303-332.
  [doi:10.1146/annurev.pharmtox.48.113006.094708](https://doi.org/10.1146/annurev.pharmtox.48.113006.094708)
- Anderson BJ, Holford NHG. Mechanistic basis of using body size and maturation to predict clearance
  in humans. Drug Metab Pharmacokinet. 2009;24(1):25-36.
  [doi:10.2133/dmpk.24.25](https://doi.org/10.2133/dmpk.24.25)
