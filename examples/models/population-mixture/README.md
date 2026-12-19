# Two-subpopulation mixture: extensive and poor metabolizers

When a drug is cleared mainly by a polymorphic enzyme such as CYP2D6, the population falls into
groups whose typical clearance differs several-fold, and a phenotype is often unknown at analysis
time. A finite mixture model handles this: each subject belongs to one of K classes with
unknown membership, each class has its own typical parameter, the class proportions are estimated,
and each subject's likelihood is the proportion-weighted sum over classes. This example fits two
classes, extensive (EM) and poor (PM) metabolizers, that differ only in typical clearance, and then
classifies each subject by its posterior class probability.

**Provenance:** inspired by Kaila, Straka & Brundage (2007), who studied how well a mixture model
classifies subjects into subpopulations and applied it to metoprolol and CYP2D6 phenotype. Their
model structure (a class-specific clearance, an estimated mixing proportion, classification by
posterior probability) is followed; the drug, parameter values and design are not theirs. The
values are illustrative (a fivefold clearance separation and a 25% PM fraction, chosen so that 30
subjects contain a handful of PMs), not metoprolol estimates. The data are synthetic.
**Status:** runnable. This example is a regression check, not validation; see
[`validation/population_mixture/`](../../../validation/population_mixture/README.md) for the
two-class recovery study, the naive single-class control and the optimizer coverage.

## Model

One compartment with first-order absorption (`one_compartment_linear`, `extravascular_first_order`,
F = 1), in closed form:

    C(t) = Dose * Ka_i / (V_i * (Ka_i - CL_i/V_i)) * (exp(-(CL_i/V_i) t) - exp(-Ka_i t))

A `population_mixture` named `PHENOTYPE` has classes `EM` and `PM`. Clearance reads the class:

    CL_i = mixture_select(PHENOTYPE: EM -> CL_EM, otherwise CL_PM) * exp(ETA_CL)
    V_i  = V  * exp(ETA_V)
    Ka_i = Ka * exp(ETA_KA)

| Parameter | Value | Unit | Domain | Role |
|---|---|---|---|---|
| CL_EM | 10.0 | L/h | positive | typical clearance, extensive metabolizers |
| CL_PM | 2.0 | L/h | positive | typical clearance, poor metabolizers |
| V | 50.0 | L | positive | volume |
| Ka | 1.0 | 1/h | positive | absorption rate constant |
| SIGMA_ADD | 0.02 | mg/L | nonnegative | additive residual SD |
| SIGMA_PROP | 0.1 | 1 | nonnegative | proportional residual SD |
| weights (EM, PM) | 0.75, 0.25 | 1 | simplex | mixing proportions, fitted (`kind: fit`) |

One subject-level block `IIV` holds `(ETA_CL, ETA_V, ETA_KA)` with generating covariance
`diag(0.04, 0.04, 0.09)` (20%, 20% and 30% CV), a dense block whose covariances a fit estimates. The
random effects are shared by the two classes: a class moves the typical clearance only.

`build.sh` builds the one-class model and then runs `mantra model add-mixture`, which splits `CL`
into `CL_EM` and `CL_PM` and rewrites every read of it as a `mixture_select`. The weights are fitted
on the additive-log-ratio chart of the simplex.

## Data

Synthetic: 30 subjects, each given 100 mg orally at time 0 and sampled at 0.5, 1, 2, 4, 8, 12, 24
and 48 h (`DV`, mg/L; 240 observations). The design is written by `design.py`. The values were
simulated from the model's own values with seed 2361102: each subject's class was drawn with
probabilities 0.75/0.25 (23 EM and 7 PM subjects), then the random effects and residual noise. No
record is censored or missing.

## Likelihood and objective

`DV` uses `combined_normal`: variance `SIGMA_ADD^2 + (SIGMA_PROP * C)^2`.

The population objective is `LaplaceContinuous` over the mixture: subject `i` contributes
`-ln sum_k w_k L_ik`, where `L_ik` is the Laplace approximation of the subject's marginal
likelihood under class `k`, each class at its own conditional mode. `classify` reports the posterior
class probabilities `P(k | y_i) = w_k L_ik / sum_j w_j L_ij` and the most probable class.

The fit uses the default `rtr` (`riemannian_trust_region_product_manifold`). A mixture has no
per-record Fisher weight in closed form, so its metric is the Monte Carlo score outer product (12
assemblies of 16 simulated replicates, seed 20260921), a preconditioner that the exact objective
corrects at every step. The uncertainty step reports standard errors from the
`full_observed_laplace_hessian` of the mixture objective, the weight block included.

## Running it

```sh
target/release/mantra model check examples/models/population-mixture/model.json
target/release/mantra simulate examples/models/population-mixture/model.json examples/models/population-mixture/events.json \
    --seed 11 --replicates 2 --threads 1
target/release/mantra evaluate-population examples/models/population-mixture/model.json examples/models/population-mixture/events.json
target/release/mantra classify examples/models/population-mixture/model.json examples/models/population-mixture/events.json
target/release/mantra fit start.model.json examples/models/population-mixture/events.json --threads 1 --output fit.json
target/release/mantra diagnostics examples/models/population-mixture/model.json examples/models/population-mixture/events.json   # refused
```

`start.model.json` is the package with `CL_EM = 7`, `CL_PM = 3.5`, `V = 40` and `Ka = 0.7` (the fit
workflow's `start`). The workflow's `start` can only move population parameters, so the mixing
weights start at their generating 0.75/0.25. The fit converges in 12 iterations (about 11 s, the
`full` tier):

| Parameter | Generating | Estimate | SE |
|---|---|---|---|
| CL_EM (L/h) | 10.0 | 10.38 | 0.53 |
| CL_PM (L/h) | 2.0 | 1.95 | 0.18 |
| V (L) | 50.0 | 52.7 | 2.3 |
| Ka (1/h) | 1.0 | 0.94 | 0.04 |
| weight PM | 0.25 | 0.233 | 0.077 |
| Omega CL | 0.04 | 0.057 | 0.016 |
| Omega V | 0.04 | 0.046 | 0.016 |
| Omega Ka | 0.09 | 0.018 | 0.013 |
| SIGMA_ADD (mg/L) | 0.02 | 0.020 | 0.002 |
| SIGMA_PROP | 0.1 | 0.106 | 0.008 |

The estimated PM weight is the realized sample proportion (7 of 30 = 0.233), and every subject is
classified into the class it was simulated in with posterior probability above 0.999. The Ka
variance is underestimated (0.018 against 0.09): with the first sample at 0.5 h and Ka near 1/h,
the design says little about the absorption phase of each subject.

The uncertainty report is qualified (status `ok`). The standard errors above come from the observed
Laplace Hessian; the note that the fit's own metric was a Monte Carlo score outer product is
`fit_metric_provenance`, which says how the fit moved, not where it stopped, so it does not
unqualify the report (issue #390; before it, this report was `warning`).

The last workflow is a declared refusal: residual diagnostics (IWRES, CWRES, NPDE, epsilon
shrinkage) assume one continuous eta per subject and refuse a `population_mixture` model by name.

## Predictive check

The `vpc-simulation`, `vpc`, `vpc-plot` and `vpc-figure` workflows simulate 200 replicates of the fitted model on the observed design (`mantra simulate --fit`), compare them with the data (`mantra vpc`, request `vpc-request.json`) and draw the check (`mantra plot vpc`, then `mantra plot render --format svg`). The figure is compared byte for byte by `check`; it is a picture of this fit, not validation evidence.

Lines are the observed 5th, 50th and 95th percentiles at each nominal time; each band is the 90% interval of the same percentile across the replicates, its median dashed. The check is uncorrected (`correction: none`), which reads no population prediction (issue #393). Each replicate draws every subject's class from the fitted proportions. The two classes show in the percentiles: the 95th follows the poor metabolizers, whose concentrations stay high to 48 h, while the median and the 5th follow the extensive metabolizers. The observed 5th percentile at 48 h sits on its interval's lower bound (the additive error takes it below zero); every other observed percentile lies inside its interval.

![Visual predictive check of the fit](figures/vpc.svg)

The `pcvpc`, `pcvpc-plot` and `pcvpc-figure` workflows correct the same check by prediction (request
`pcvpc-request.json`). A population mixture's population prediction is not one profile, so the request
declares its reference (`reference_prediction: mixture_expected`, issue #405): each class's prediction at
zero random effects, weighted by the fitted class proportions, which the summary names. Each record is
scaled by its bin's median reference over its own. The two classes show again: the upper band follows the poor metabolizers to 48 h.
One observed percentile of 24 falls outside its interval: the 5th at 48 h, just below it, where the
additive error takes corrected values below zero (as in the uncorrected check).

![Prediction-corrected check of the fit](figures/pcvpc.svg)

## Limitations

- Classes differ here in a typical clearance only; a mixture may also split variances or other
  parameters (`add-mixture --split` per parameter), not shown.
- Label switching: the likelihood is invariant to swapping the class labels when the classes'
  parameters are swapped. The start (CL_EM above CL_PM) keeps the labels' meaning.
- `classify` evaluates at the package's values; it takes no fit result, so it shows classification
  at the generating values.
- Residual diagnostics, and the uncertainty qualification explained above, are not available for a
  mixture.

## References

- Kaila N, Straka RJ, Brundage RC. Mixture models and subpopulation classification: a
  pharmacokinetic simulation study and application to metoprolol CYP2D6 phenotype. J Pharmacokinet
  Pharmacodyn. 2007;34:141-156.
  [doi:10.1007/s10928-006-9038-9](https://doi.org/10.1007/s10928-006-9038-9)
