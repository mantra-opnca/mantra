# Bergman glucose minimal model of the IVGTT

How sensitive is a subject's glucose disposal to insulin, and how much glucose is cleared without
any insulin action? The minimal model of Bergman et al. (1979) answers both from an intravenous
glucose tolerance test (IVGTT): glucose returns to its basal level at a rate set by glucose
effectiveness `SG` plus a remote insulin action `X`, and `X` follows plasma insulin above its basal
level with insulin sensitivity `SI`. Plasma insulin is not modelled: the measured insulin is the
model's input. This example is the population version of Denti et al. (2010) on synthetic data.

**Provenance:** adapted from Denti et al. (2010), who fitted the minimal model as a nonlinear
mixed-effects model to insulin-modified IVGTTs of 204 subjects. The equations are Bergman's in
Denti's parameterization (glucose mass per kg, a distribution volume `VOL`), and the typical
values of `SG`, `VOL`, `SI` and `P2`, the IIV of `SG`, `VOL` and `SI`, the `SG`-`VOL` correlation
and the residual error are Denti's covariate-free reference values. They are taken from the
nlmixr2lib encoding of the paper (`Denti_2010_glucoseMinimal`); the original table was not
accessible to the author of this example. Changed:
- **P2.** Denti's IIV on `P2` and its correlation with `SI` are left out: 16 subjects drove that
  pair to a correlation of 1.000 and Omega to near-singular.
- **Data.** The insulin profiles, basal values, subjects and sampling are synthetic.

**Status:** runnable. This example is a regression check, not validation. A series covariate read
inside a `generic_ode` is checked in
[`validation/covariates_time_varying/`](../../../validation/covariates_time_varying/README.md).

## Model

Time in minutes. `G` is glucose mass per body weight (mg/kg), `X` the remote insulin action (1/min),
`I(t)` the measured plasma insulin (pmol/L) and `Ib`, `Gb` the subject's basal insulin and fasting
plasma glucose:

    dG/dt = SG Gb VOL - (SG + X) G,          G(0) = Gb VOL
    dX/dt = -P2 X + P2 SI (I(t) - Ib),       X(0) = 0
    glucose concentration = G / VOL  (mg/dL)

Production `SG Gb VOL` holds `G` at its basal value while `X = 0`; the bolus is a dose into `G`.

**Insulin, without loss.** `I(t)` is the events' series `INS` (20 samples per subject), declared
in the model with `{"smooth": {"curve": "linear"}}` imputation. The right-hand side reads it by
linear interpolation between samples at every solver step, which is how the minimal model treats
insulin (Denti's code reads `linear(INS)`). Insulin is therefore data, never simulated and never a
fitted parameter. `Gb` and `Ib` are time-invariant covariates `FPG` and `INS_BL`.

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| SG | 0.0192 | 1/min | positive | glucose effectiveness |
| VOL | 1.70 | dL/kg | positive | glucose distribution volume |
| SI | 5.83e-5 | L/(pmol·min) | positive | insulin sensitivity (`SI` x insulin in pmol/L is a rate in 1/min) |
| P2 | 0.0254 | 1/min | positive | rate constant of remote insulin action |
| SIGMA_ADD | 4.28 | mg/dL | nonnegative | additive residual SD |
| SIGMA_PROP | 0.0227 | 1 | nonnegative | proportional residual SD |

Individual parameters: `SG`, `VOL` and `SI` are lognormal (`P exp(ETA_P)`) with variances 0.0441,
0.0108 and 0.2256 and covariance `Cov(ETA_SG, ETA_VOL) = -0.01701` (correlation -0.78); `P2` is a
typical value. One subject-level block with a `block_diagonal` structure `[[SG, VOL], [SI]]`, so `SI`
is uncorrelated with the other two by declaration.

## Data

Synthetic: 16 subjects with fasting glucose 82-100 mg/dL and basal insulin 18-40 pmol/L. Each gets
300 mg/kg glucose IV at time 0 and has plasma glucose measured at baseline (before the bolus) and at
18 times from 2 to 240 min (304 glucose records). The insulin series (20 samples each) is a synthetic
design input: basal, a first-phase peak, the peak of an insulin infusion after 20 min, and a small
second phase (`design.py`, seeded). Glucose is simulated from the package's own values
(`examples.py generate-data`, seed 2361204). At one time the records are ordered as covariate
values, the insulin sample, the basal glucose sample, the bolus and then any later sample.

## Likelihood and objective

`PLASMA_GLUCOSE` uses `combined_normal`, variance `SIGMA_ADD^2 + (SIGMA_PROP G/VOL)^2`. The
population objective is `LaplaceContinuous`; the fit uses the default optimizer `rtr`, and its
uncertainty step reports standard errors from `full_observed_laplace_hessian`.

## Running it

```sh
D=examples/models/glucose-insulin-minimal-model
MANTRA=target/release/mantra MODEL=$D/model.json sh $D/build.sh     # rebuilds model.json
target/release/mantra model check $D/model.json
target/release/mantra simulate $D/model.json $D/events.json --seed 17 --threads 1
target/release/mantra evaluate-population $D/model.json $D/events.json
target/release/mantra fit $D/model.json $D/events.json --threads 1     # full tier, about 40 s
```

The checked fit starts from `SG = 0.03, VOL = 1.4, SI = 4e-5, P2 = 0.04` and converges in 14
iterations with a qualified uncertainty report:

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| SG (1/min) | 0.0192 | 0.0194 | 0.0011 |
| VOL (dL/kg) | 1.70 | 1.746 | 0.035 |
| SI (L/(pmol·min)) | 5.83e-5 | 4.56e-5 | 3.2e-6 |
| P2 (1/min) | 0.0254 | 0.0242 | 0.0030 |
| SIGMA_ADD (mg/dL) | 4.28 | 5.39 | 0.49 |
| SIGMA_PROP | 0.0227 | 0.0133 | 0.0053 |
| omega² SG, VOL, SI | 0.0441, 0.0108, 0.2256 | 0.027, 0.0061, 0.047 | 0.013, 0.0023, 0.023 |

`SI` is estimated about four standard errors below its generating value, and its variance well
below. Neither is a fitting failure. The 16 random effects of `SI` drawn for this data set have mean
-0.25 and variance 0.053, so their typical value is `5.83e-5 exp(-0.25) = 4.5e-5`, and the
estimates describe this sample. The standard error is conditional on the sample; it does not cover
the draw of the subjects. The two residual parameters trade against each other over this narrow
concentration range.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. The intervals are narrow because each subject has one test with 19 samples. Three observed percentiles of 57 fall just outside their intervals (the 95th at 120 and 180 min, the median at 240 min), about what 90% intervals lead one to expect.

![Visual predictive check of the fit](figures/vpc.svg)

## Limitations

- Insulin is a known input, as in the minimal model; its measurement error is ignored, and a
  subject without insulin samples cannot be analysed.
- `P2` has no IIV here; Denti estimated one, strongly correlated with `SI`.
- Denti's covariate model (age, sex, BMI and others) is not included.
- The insulin profiles are synthetic, not insulin-modified IVGTT data.

## References

- Bergman RN, Ider YZ, Bowden CR, Cobelli C. Quantitative estimation of insulin sensitivity. Am J
  Physiol. 1979;236(6):E667-E677.
  [doi:10.1152/ajpendo.1979.236.6.E667](https://doi.org/10.1152/ajpendo.1979.236.6.E667)
- Denti P, Bertoldo A, Vicini P, Cobelli C. IVGTT glucose minimal model covariate selection by
  nonlinear mixed-effects approach. Am J Physiol Endocrinol Metab. 2010;298(5):E950-E960.
  [doi:10.1152/ajpendo.00656.2009](https://doi.org/10.1152/ajpendo.00656.2009)
- nlmixr2lib, `Denti_2010_glucoseMinimal` (secondary source of the values):
  <https://github.com/nlmixr2/nlmixr2lib>
