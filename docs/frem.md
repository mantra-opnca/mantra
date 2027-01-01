# Full random-effects models (FREM)

Issue #212. A full random-effects model treats a subject's baseline covariates as data drawn
jointly with the model's random effects. One joint Gaussian over the response effects and the
covariates' coordinates carries the associations. From that one fit, conditional Gaussian
calculations give each covariate subset's coefficients and the variability it leaves. These are
associations the model is conditioned on, not causal effects, and the subset each number is
conditional on is always named.

The baseline stage is most of this page, its categorical covariates (issue #302) a
[section of their own](#categorical-covariates). The longitudinal stage (covariate trajectories measured
with error) is [its own section](#longitudinal-frem-trajectories-measured-with-error), with its
evidence in `validation/frem/longitudinal/`.

## The model

Each covariate `c_k` enters through a fixed, declared transform: `z_k = c_k - reference` or
`z_k = ln(c_k / reference)`, with `c_k` in a declared unit. With `eta` the model's response
effects,

$$
\begin{pmatrix}\eta\\ z\end{pmatrix} \sim \mathcal N\left[\begin{pmatrix}0\\ \mu\end{pmatrix},
\Omega = \begin{pmatrix}\Omega_{\eta\eta} & \Omega_{\eta z}\\ \Omega_{z\eta} & \Omega_{zz}\end{pmatrix}\right].
$$

A subject with observed covariates `O` contributes the joint observed-data likelihood

$$
p(y, c_O) = \phi(z_O; \mu_O, \Omega_{OO}) \left|\frac{dz_O}{dc_O}\right| \int p(y \mid \eta)\,
\phi(\eta; m, V)\, d\eta,
$$

where `m` and `V` are the conditional mean and covariance of `eta` given `z_O`. The integral is
taken by `LaplaceContinuous`, as for any other model. A missing covariate is marginalized out
exactly (its row is left out), which is valid where missingness is ignorable (MCAR or MAR) for
the model and protects against nothing else. A subject with every covariate missing contributes
its response marginal. Nothing is imputed, and no covariate is observed through an artificial
small residual error: the density is exact.

### How the engine scores it

The joint block is declared with the response effects first. With its lower factor
`L = [[Lee, 0], [Lze, Lzz]]`, the response effects are `eta = Lee w` and the covariates are
`z | w ~ N(mu + Lze w, Lzz Lzz')`. Each subject's observed covariates add a Gaussian term in `w`
(`mantra_model::frem::FremSubjectTerm`):

```text
g = 0.5 |T^-1 (z_O - mu_O - Lze_O w)|^2 + sum ln T_kk + |O|/2 ln 2 pi - ln |dz/dc|,
T T' = (Lzz Lzz')_OO.
```

Pointwise in `eta`, `p(z_O | eta) p(eta) = phi(z_O; mu_O, Omega_OO) phi(eta; m, V)`. So the
integrand, and therefore its Laplace approximation, is the formula above exactly. The prior stays
`N(0, Omega_eta_eta)`, the plan's Omega is the response block, and the search and every whitened
basis are the ones every other model uses. The term is added where the prior is: to the
conditional-mode search (`EtaSearchBasis`), to the Laplace value, and in the closures' derivatives
over `[fixed; residual; omega; frem; w]`. In the closures it is evaluated on their own dual type
by a Givens QR (`mantra-information`'s `frem_term.rs`). The engine computes the same number in
`f64` by a Householder QR, a different algorithm that the tests compare.

The conditional-Hessian audit (#271) whitens a FREM block against its conditional prior
`N(m, V)`. An eigenvalue is then 1 where the response data say nothing beyond the covariates, as
for any other model.

In the objective decomposition (issue #225, `docs/objective-decomposition.md`) the observed
covariates' term inside the conditional objective is its own shared term, `frem_covariate_term
(subject)`, beside the random-effect prior and never part of a response endpoint's term.

## The package

A FREM package is an ordinary package with a `frem` section:

```json
"random_effects": [{"id": "IIV",
  "effects": ["ETA_CL", "ETA_V", "ETA_KA", "Z_WT", "Z_AGE"],
  "covariance": [...],
  "structure": {"kind": "block_diagonal", "blocks": [["ETA_CL", "ETA_V", "Z_WT", "Z_AGE"], ["ETA_KA"]]}}],
"frem": {"covariates": [
  {"effect": "Z_WT", "covariate": "WT", "transform": {"kind": "log", "reference": 70.0},
   "unit": {"symbol": "kg"}, "mean": "MU_WT"},
  {"effect": "Z_AGE", "covariate": "AGE", "transform": {"kind": "identity", "reference": 40.0},
   "unit": {"symbol": "a"}, "mean": "MU_AGE"}]}
```

- The covariate coordinates are the block's trailing rows, in the section's order.
- Each mean is a parameter with role `covariate_mean` and domain `real`. Its unit is the
  covariate's own under an identity transform and `1` under a log transform.
- **Targets.** The response effects the covariates are associated with are whole groups of a
  `block_diagonal` structure. A target set that cuts a group of correlated effects is refused,
  because a zero in `Omega` inside a group is not a zero in its factor.
- **Refused at compile time, each by name:**
  - a direct read of a FREM covariate or of its coordinate anywhere in the model (a `covariate`
    expression, an input port, a series imputation): a FREM covariate acts on the response
    through the joint block alone;
  - `same` replication on the block;
  - transforms, bounded variability or residual effects on a coordinate;
  - occasion, period or group blocks, population mixtures and `iov_lumped`;
  - a covariate in a group with no response effect;
  - a block that is not positive definite (a constant or duplicated covariate), which is never
    repaired.
- **What the events must declare.** Each FREM covariate is a time-invariant numeric `covariates`
  declaration, with missing states allowed, and each subject carries exactly one
  `covariate_value` record for it. Under a log transform the declaration must bound it below by a
  positive number. A value recorded in another unit of the same dimension is converted, and its
  density is per recorded unit, so a unit change shifts the objective by the log of the unit
  scale for each observed value.

## The workflow

```sh
mantra frem construct base.model.json events.json --request construction.json --package frem.model.json
mantra fit frem.model.json events.json > fit.json
mantra frem report frem.model.json events.json --fit-result fit.json --request report.json
mantra frem simulate frem.model.json events.json --experiment joint --fit-result fit.json
mantra frem predict frem.model.json events.json --fit-result fit.json --request prediction.json
```

### `frem construct`

Takes a `mantra.frem-construction-request/v1alpha1`: the covariates, each with its transform and
reference (declared, never read off the data), optional unit and ids, optional targets, and
whether to hold the response covariance or the means. The base model's block becomes the joint
block. The response block is kept to the bit, the covariates' block starts at the coordinates'
pairwise sample covariance, the cross-covariance starts at zero, and the means start at the
coordinates' sample means. The edit is the authoring vocabulary's (`add_parameter` and one
recorded patch), and its diff is printed.

The record says what the data held: counts, missing states, missingness patterns, pairwise
co-observation, initial values and diagnostics. A pair of covariates observed together in fewer
than 5 subjects, or correlated beyond 0.95, is named in the diagnostics. A covariate observed in
fewer than 2 subjects, a constant one, a pair never observed together, and a sample covariance
that is not positive definite are each refused.

The pairwise covariance is centred at each covariate's mean over every subject that records it
and summed over the subjects that record both. Under missing values those are different subjects,
and the matrix can fail to be positive definite for data in which no covariate determines another
(issue #213: 2 of 20 simulated populations with two covariates correlated 0.85, one missing in a
fifth of the subjects and the other in three tenths). Only then, each off-diagonal cell is rebuilt
from the pair's own correlation over the subjects that record both; where that matrix has a
factor it is the starting value, and a diagnostic says so. It is a starting value only, and a
covariate that is a function of another on the subjects that record both is still refused.

Holding the response covariance gives the PsN FREM's intermediate model: the covariate block is
estimated with the response effects' marginal covariance fixed. A held covariate mean is not a
chart coordinate.

### Fitting

`mantra fit` fits a FREM package with every marginal optimizer: `rtr` (the default), `rbfgs`,
`bfgs`, `lbfgs`, `natural-gradient`, `fisher`, `euclidean`, the population searches, and
`joint-simultaneous`, which carries the effects in its non-centered state there. The EM, variational,
sampling and first-order stages take one too, each in its own document;
`validation/optimizer_capabilities` lists every pair.

- **The chart.** The FREM block is the joint log-Cholesky chart's coordinates past the response
  block, plus the free means. Its units are each covariate coordinate's marginal standard
  deviation (a logged diagonal is unit-free), so a fit does not depend on the unit the covariate
  is declared in.
- **The metric block.** The FREM block's metric is the complete-data Fisher information of
  `z | w` summed over the subjects' patterns (`mantra-fit`'s `frem_metric.rs`). It shapes a step
  and is reported as nothing.
- **Refused.** The adaptive Gauss-Hermite objective, the group LASSO (a FREM block has no
  coefficients to shrink) and `npag` are refused by name.
- **What the fit reports.** The fit's evaluation carries a `frem` declaration: the objective is
  `joint_observed_data`, the covariates are listed with their transforms, and the summed covariate
  density is given. A subject's `covariate_density_nll` is the part of its term that does not
  depend on the response data. Raw FREM objectives are never compared with response-only ones;
  project comparisons name the FREM objective apart.

### `frem report`

For no covariate, each covariate alone (marginal), all of them (mutually adjusted) and any
requested subset, the report gives the following, conditional on exactly that subset:

- each response effect's coefficients `B_S = Omega_eta_S Omega_SS^-1`, per unit of each
  coordinate;
- the remaining variance `V_S` and the fraction explained;
- reference-to-value contrasts `B_S,k h(c)`, by default at the 5th and 95th percentiles of the
  recorded values.

A parameter is back-transformed only through a recognized mapping:

- **Log link** (`theta * exp(eta)`, or `bounded_variability`'s `exponential` form): the ratio
  `exp(shift)`, the conditional median `theta exp(m)` and the conditional mean
  `theta exp(m + V/2)`, kept apart.
- **Identity link** (`theta + eta`, `additive`): `theta + m`.
- **Any other expression:** reported on the random-effect scale only.

Uncertainty comes from the fit's own report, or from `--uncertainty`:

- the delta method on the fitted point's coordinate covariance, with exact first-order
  derivatives of every quantity;
- each quantity at every successful draw (its quantiles), where the report has draws, with
  failed draws counted.

`--bundle DIR` (issue #380) writes the report as a run bundle, beside its request and the fit: what a
project records and a plotset reads (`docs/plotting.md`, "Covariate analyses" and section 6). Two
request fields serve the figures, both off by default, so a report that asks for neither keeps its
bytes:

- `retain_draws: true` keeps every contrast and level quantity at every draw of the uncertainty
  report as `mantra.frem-contrast-draws/v1alpha1`, an NDJSON artifact beside the report (or at
  `--draws-output`): a header line naming each quantity (subset, effect, covariate, value or level
  and what it is against, `shift` or `ratio`), then one line per draw. A failed draw keeps its line,
  with its reason and no values. The report records the file's name, SHA-256, quantities, rows and
  failed draws in `contrast_draws`, and a reader holds the artifact to that record. It needs an
  uncertainty report with draws.
- `joint_covariance: true` adds `joint`: the fitted joint covariance of the response effects and the
  covariate coordinates, with their labels.

`mantra plot covariate-effects`, `frem-variability` and `covariate-correlation --view joint` draw the
report; `mantra project starter-plotset --kind covariate-frem` writes the plotset.

### `frem simulate`

Simulation names its experiment; neither is a default.

- **`joint`** draws the response effects and the covariates together, from the joint block. The
  covariates drawn are reported, and the recorded ones are not read.
- **`conditional`** draws the response effects from their conditional distribution given each
  subject's recorded covariates, or from the marginal where none is recorded.

`mantra simulate --experiment` runs the same experiments (issue #512). With random effects off, a
conditional simulation is read at the effects' mean given everything recorded, the ordinal levels
included.

### `frem predict`

History-conditioned prediction from a `mantra.frem-prediction-request/v1alpha1`. The request
names its conditioning, and neither mode is a default:

- **`prospective`** reads only the records at or before the request's `cutoff`. Every later
  observation-class record, whether a covariate measurement or a response, is kept as an excluded
  record. It is predicted and labelled `excluded_after_cutoff`, but never read, so changing any
  value after the cutoff leaves the report bit-identical. Doses and the other model actions after
  the cutoff are kept, as the regimen the prediction is made under. A marker may be an outcome
  (an onset, a diagnosis) rather than part of a regimen, so a model with a clock anchored on a
  marker series is refused by name for a subject with an occurrence of that series after the
  cutoff (issue #303): remove the occurrence from the events or predict retrospectively.
- **`retrospective`** reads every record (smoothing) and takes no cutoff.

The method is named `laplace_posterior`. At each parameter set, the subject's random effects,
response and trajectory effects alike, are drawn from `N(mode, H^-1)` at their conditional mode
and propagated through the model's own solve, without residual noise. That is the posterior
exactly only where the model is linear-Gaussian in the random effects.

With an uncertainty report that has draws (the fit's own, or `--uncertainty`), replicate `r`
takes the `r mod n`-th successful draw, so the spread is posterior and parameter uncertainty
together. Without draws, the spread is the posterior at the fitted point, and the report says
which. Failed draws and replicates are counted.

Requested `times` are predicted on every endpoint, except on a trajectory's endpoint outside its
observation window, where the trajectory is not declared; those are counted per subject.

`validation/frem/longitudinal/` compares both modes with the linear oracle's posterior
predictive.

## What supports a FREM model

**Supported:**
- `evaluate-population`;
- `fit`, with the optimizers above;
- `uncertainty`, with the full observed Laplace Hessian and its draws;
- `sir`, under its own rules: it refuses a structural-zero natural cell, as for any block-diagonal
  Omega;
- `explore`;
- `information --kind population_observed_hessian`, or for a model with a categorical cell table
  (issue #302) `--kind population_mixture_laplace_nll_observed_hessian`;
- `information --kind complete_data_louis` and the `complete_data_louis_information` uncertainty
  metric (issue #213, `docs/saem.md` section 4), for continuous baseline covariates: the observed
  information of the joint observed-data likelihood with no Laplace approximation, estimated
  stochastically. A categorical cell table, an ordinal covariate and a `same` replica are refused
  by name;
- the `iterative-two-stage`, `saem`, `importance-em` and `importance-sampling` stages (issue #308,
  `docs/saem.md` "Scope"), for continuous baseline covariates and, since issue #494, categorical
  ones under the general location model and ordinal ones under the latent threshold model: the
  complete data are the effects, the covariates and the cell together, so a missing covariate enters
  by its conditional mean and covariance, a missing category by its cells' probabilities, and a
  recorded ordinal level by its interval's truncated moments (`docs/iterative-two-stage.md`,
  "Categorical FREM covariates" and "Ordinal FREM covariates"). The EM stages refuse a `same`
  replica and a held covariance;
- the `full-fisher-rao-trust-region` stage under `FirstOrderGaussianContinuous` (issue #494,
  `docs/first-order-recovery.md`), for continuous baseline covariates: the records and the observed
  covariates as one Gaussian law linearized at zero effects. Categorical and ordinal covariates are
  refused by name, and so is every covariate under the conditional and prior-moment laws;
- `frem construct`, `report`, `simulate` and `predict`;
- `simulate` (issue #512), under a named `--experiment`: the same draws as `frem simulate`, with
  everything else `mantra simulate` does (a time grid, parameter uncertainty, measured guards, event
  times). What was drawn beside the records is the report's `frem`. Without draws, `joint` gives the
  prediction at zero effects and `conditional` the one at the effects' mean given the covariates;
- `metrics` (issue #512): `population` and `parameter_uncertainty` need the request's
  `frem_experiment`; `typical` is every effect at zero and `individual` the effects given, and neither
  takes one. Each drawn subject's covariates and cell are its result's `frem`;
- `outputs` (issue #512). Under a cell table `outputs`, `typical` and `individual` read each subject in
  the cell its recorded categories give, and a subject with a category missing is refused by name: it
  has a curve in each cell and none of its own;
- `vpc` (issue #405, `docs/vpc.md` "FREM models"), against a simulation under a named experiment: uncorrected,
  under either experiment; under `joint` the drawn covariates are checked as their own variables, and a
  stratification or selection that reads one is refused by name;
- `classify` (issue #512), for a categorical covariate: the posterior probabilities of the cells;
- `diagnostics` (issue #512): the subject's prior is the one its recorded covariates give, so PRED is
  read at that prior's mean, CWRES and the leverage take its covariance, and NPDE is of responses
  simulated given the covariates. `frem` in the report lists each subject's conditional mean and SD.
  Shrinkage is against the marginal Omega, with each subject's against its conditional prior beside
  it. The prior given an ordinal covariate's level is not Gaussian, so a subject with one recorded
  has no PRED, CWRES or leverage, and the report counts those records and says why;
- `inspect-model` and `lower-model`, which carry the section.

**Refused by name:**
- every expected-information kind and the expected block-product uncertainty metric;
- the `nuts`, `metropolis-gibbs`, `npag` and `variational` stages, and adaptive Gauss-Hermite
  quadrature;
- `geometry`, `identifiability`, `laplace-adequacy`, `design` and `design-sampling`;
- `screen-models` and `screen-covariates`;
- the occasion and group commands;
- composition of a FREM child;
- the PharmPy export, since no PharmPy model holds the exact covariate density.

`crates/mantra-cli/tests/frem_cli.rs` runs the matrix, and `crates/mantra-cli/tests/predictive_checks_cli.rs`
its `vpc` row.

## Categorical covariates

Issue #302. A FREM section can model baseline categorical covariates: binary, nominal with any
number of levels, and ordinal. The user declares a covariate once, with its levels and a reference
level, and `frem construct` generates every parameter the model needs. Nobody writes indicator
columns, their means or their covariance rows.

A categorical covariate is not modelled as one or more Gaussian columns (the 0/1 surrogate of the
Pharmpy and PMXFrem tutorials). Indicators of one covariate are mutually exclusive and exhaustive.
A Gaussian, or independent per-indicator, model of them puts probability on two levels at once, or
none. Its likelihood is then not the likelihood of the data.

### The general location model

The default, for any categorical covariate (Olkin & Tate 1961; Schafer 1997). With levels `1..K`
and reference `r`:

```text
P(c = k) = pi_k,          (eta, z) | c = k ~ N((delta_k^eta, mu + delta_k^z), Omega),   delta_r = 0.
```

Within a level, the response effects and the continuous coordinates share the joint block. Only
their mean depends on the level.

- **Probabilities.** `pi` is given by relative logits: `ln(pi_k / pi_r)`, the reference's zero, the
  convention of `mixed_likelihood` and the hidden Markov likelihood.
- **Several categorical covariates.** They form a cell table, the product of their levels.
  - **Cell probabilities are saturated:** one logit per cell but the reference cell (every
    covariate at its reference). No independence between the covariates is assumed.
  - **Shifts are additive:** a main effect per covariate and level, plus the `interactions` the
    section declares. A cell's shift is the sum of the terms it matches.
- **An observed category.** The subject's term is `-ln pi_k` plus its term with the cell's means.
- **A missing category.** It is the exact finite mixture over the cells the subject's observed
  categories allow, weighted by their probabilities. It is never imputed. A subject is evaluated
  under its allowed cells only: one where every category is recorded, all of them where none is.
- **How it compiles.**
  - The cells are the classes of a synthetic population mixture, with the reference cell last.
    So the mixture's additive-log-ratio chart coordinates are exactly the logits, and the mixture
    machinery (issue #175: the Louis-identity derivatives, the weight block, uncertainty) is the
    categorical covariate's.
  - Each per-class loop runs over a subject's allowed cells only. Elsewhere its posterior is zero,
    which is the exact derivative there.
  - A user's own `population_mixture` beside a FREM section stays refused.
- **The response effects' shift is a change of variable.** With `eta' = eta - delta_k^eta`, the
  prior of the effects the engine integrates stays `N(0, Omega_eta)`. Every read of a shifted
  effect in the model becomes `eta' + delta_k^eta`, inside any random-effect transform. The shift
  parameters are then fixed effects of the compiled model, whose derivatives every closure already
  takes. Laplace is invariant under a translation, so this is the same objective.
  - **A subject's reported conditional mode of a shifted effect is `eta'`, its effect within its
    cell.** The objective declaration says so, and `frem predict` names the cell its reported mode
    is in (`mode_cell`). The absolute effect is `eta'` plus that cell's shift.
  - A residual-effect binding on a shifted effect is refused, since it reads the effect by position.
- **The continuous coordinates' shifts** move the mean of the FREM term, and are FREM chart
  coordinates beside the means.

```json
"frem": {
  "covariates": [{"effect": "Z_WT", "covariate": "WT", "transform": {"kind": "log", "reference": 70.0},
                  "unit": {"symbol": "kg"}, "mean": "MU_WT"}],
  "categorical": [{"covariate": "RACE", "levels": ["W", "B", "A"], "reference": "W",
    "model": {"kind": "general_location", "shifts": [
      {"level": "B", "parameters": {"ETA_CL": "D_RACE_B_ETA_CL", "Z_WT": "D_RACE_B_Z_WT"}},
      {"level": "A", "parameters": {"ETA_CL": "D_RACE_A_ETA_CL"}}]}}],
  "cells": {"logits": [{"levels": {"RACE": "B"}, "parameter": "LOGIT_RACE_B"},
                       {"levels": {"RACE": "A"}, "parameter": "LOGIT_RACE_A"}]}
}
```

- **Parameter roles.** Shift parameters have role `covariate_level_shift` (domain `real`; a shift
  of a coordinate is in its mean's unit). Logits have role `covariate_cell_logit`. An expression
  that reads either is refused, since the section alone applies them.
- **What the event document must declare.** Each categorical covariate is a time-invariant
  `categorical` declaration with exactly the model's levels. Missing states are allowed.

### The latent threshold model, for ordinal covariates

A declared alternative for an ordinal covariate whose levels are in their order. Level `k` is
observed exactly when a latent Gaussian coordinate `l` lies in `(tau_{k-1}, tau_k]`.

- **Its place in the block.** The latent coordinate is a trailing row of the joint block, after the
  continuous covariates' rows. Its mean is zero and its joint factor diagonal is one, which is what
  identifies the thresholds. Declare the block by `covariance_cholesky` with that entry one.
- **The thresholds.** They are `K - 1` increasing `covariate_threshold` parameters. Their chart is
  the first threshold, then the log of each gap.
- **The subject term.** Given the response effects and the observed continuous coordinates, the
  latents of a subject's recorded ordinal covariates are Gaussian. The term is the probability of
  the recorded levels' rectangle: one interval, or a bivariate rectangle for two ordinal
  covariates. Three or more ordinal covariates under the threshold model are refused by name. A
  missing level leaves its row out, marginalized exactly.
- **Two implementations of the same probability.**
  - The closures differentiate Genz's bivariate normal (Gauss-Legendre quadrature of the Plackett
    integral, fixed nodes) on their own derivative type.
  - The engine evaluates the same value with closed-form derivatives in the conditional means.
  - [`validation/frem/categorical/exactness/`](../validation/frem/categorical/exactness/README.md)
    compares both with an adaptive quadrature.
- **Laplace is not exact here.** With a rectangle probability in the integrand, `LaplaceContinuous`
  is no longer exact, even for a linear-Gaussian response. The exactness page measures its gap to
  the exact density, which shrinks as the subject's response records grow.

### Fitting, reporting, simulating, predicting

- **`frem construct`** takes `categorical` entries:

  ```json
  {"covariate": "RACE", "reference": "W", "model": "general_location", "shifts": ["ETA_CL", "WT"]}
  ```

  `model` is `general_location` (the default) or `threshold`. `shifts` defaults to the response
  targets and every continuous covariate. The request also takes `interactions` and
  `minimum_cell_subjects` (default 5).
  - **Refusals.** A cell, or an ordinal level, recorded in fewer subjects than
    `minimum_cell_subjects` is refused by name. It is never pooled with another.
  - **Starting point.** The logits come from the cell frequencies. Each level's shift of a
    coordinate is its mean there less the reference level's, and the response shifts start at
    zero. The continuous block is the within-cell one. The thresholds are `Phi^-1` of the
    cumulative level frequencies.
- **Fitting.** Every single-level optimizer the FREM block's metric is assembled for fits it.
  - **The metric of a cell table.** Each fixed-effect, Omega and residual block is the
    complete-data information over the cells: each subject in its observed cell, or over its
    allowed cells weighted by the cell probabilities renormalized over them. The logits take the
    BHHH weight block. The fit's `metric` says so.
  - **Thresholds** take the expected information of the levels under the latent's marginal law.
  - **Held parameters.** The logits are held all together or not at all, as are an ordinal
    covariate's thresholds.
- **`frem report`** adds a `categorical` section:
  - each cell's probability and each level's;
  - each level's contrast against the reference and against every other level, on each response
    effect (with its ratio under a log link) and on each continuous coordinate;
  - each contrast adjusted for every reported subset of continuous covariates,
    `delta^eta - B_S delta^z_S`;
  - each continuous covariate's effect *not* adjusted for the categorical ones, named a mixture
    over the cells: `sum_k P(k | z) (delta_k + B (z - mu - delta_k^z))`;
  - each subject with a missing category, with its cells' posterior probabilities.

  An ordinal covariate reports its thresholds, its level probabilities, and each level's contrast
  through the truncated latent's means. Every subset's continuous coefficients are within a cell,
  so they are adjusted for the categorical covariates.
- **`frem simulate`.** The joint experiment draws each subject's cell from the probabilities and cuts
  each latent at its thresholds. The conditional experiment keeps a recorded cell. It draws a
  missing one from its posterior given the recorded continuous covariates, and draws the response
  effects given a recorded ordinal level exactly, by rejection.
- **`frem predict`.** Each replicate draws its cell from the subject's posterior, then the response
  effects from that cell's Laplace posterior.
- **`information`.** `--kind population_mixture_laplace_nll_observed_hessian` is the observed Hessian
  of a model with a cell table. One with ordinal covariates alone takes
  `population_observed_hessian`.

`validation/frem/categorical/` is the evidence. It recovers a four-level nominal covariate with a
sparse level beside two naive controls, Gaussian dummies and independent per-dummy thresholds, and
measures the mass each puts on impossible combinations, with an ordinal arm alongside.
[`validation/frem/categorical/example/`](../validation/frem/categorical/example/README.md) works
the tutorials' binary case against Pharmpy's post-processing of their surrogate.

## Longitudinal FREM: trajectories measured with error

A covariate that changes over time and is measured with error, such as a neonate's weight, is a
**trajectory** `q(t) = g(t; alpha, b_i)`, with population parameters `alpha` and subject-level
random effects `b_i`. It is one of two things:

- a `generic_ode` **state** whose dynamics and initial value carry them;
- a **curve** (issue #216): an individual parameter that is an explicit function of a clock,
  declared as `curve` in place of `state` and observed through an output port that is exactly that
  parameter. `mantra model add-trajectory` writes the named forms (linear, exponential approach,
  logistic, sigmoid Emax, a restricted cubic spline in time) from ordinary operations.
  [`docs/covariate-trajectories.md`](covariate-trajectories.md) is the contract and the resolution
  of issue #216's questions.

`b_i` may be empty when `alpha` is estimated: a population curve. Holding every parameter of such
a trajectory is refused, since a trajectory with nothing to estimate is a known function of time. Its measurements are the
event document's `covariate_measurement` records (`docs/data-binding.md`). Each one is scored by
the endpoint the trajectory names, with additive Gaussian error on a fixed identity
(`additive_normal`) or log (`log_normal`) scale. That error is distinct from the
between-subject variability of the trajectory.

```json
"frem": {"trajectories": [{
  "covariate": "WT", "state": "W", "endpoint": "WT_OBS",
  "scale": "identity", "domain": "positive",
  "effects": ["ETA_B0", "ETA_B1"],
  "associated_effects": ["ETA_CL"],
  "structural": true, "structural_parameters": ["BWCL"],
  "time_origin": 0.0, "window": {"start": 0.0, "end": 672.0}
}]}
```

`time_origin` is where the trajectory's `generic_ode` takes its declared `initial_state`, which is
the subject's state start (issue #303): either `{"anchor": "state_start"}`, which follows each
subject's own, or an event time every subject's state start must equal (refused by name for a
subject whose state starts elsewhere). The window lies at or after a numeric origin.

**The objective.** `LaplaceContinuous` integrates the response effects and the trajectory
effects together, under the joint Omega:

`L_i = ∫ p(y_i | eta_i, q_i(.)) Π_{k in O_i} p(c_ik | q_i(t_ik)) phi((eta_i, b_i); 0, Omega)`.

- **One solve.** The trajectory is a state of the same solve as the response, or a curve the
  response's dynamics read at the solver's own time, so it is evaluated at every time the response
  solver needs it, with its derivatives through `alpha` and `b_i`. No
  trajectory is fitted alone, frozen at its empirical Bayes prediction and plugged in.
- **Exact only where proven.** Laplace is exact only where the model is linear-Gaussian in
  `(eta, b)`, as the linear oracle is. For nonlinear trajectories it is the declared
  approximation, and no observed value is treated as an exact latent coordinate.
- **Every record counts once.** A named missing measurement adds no density. A response time
  without a measurement reads the model's `q(t)`.
- **Repeats stay separate.** Equal repeated measurements are separate observations.

**Two pathways, both declared.** The response may depend on the trajectory in two ways, and
compilation holds the model to its declaration:

- **Structural dependence:** the response's dynamics or predictions read the trajectory state
  (`structural: true`), as clearance reading `W(t)` does.
- **Covariance-mediated association:** the response effects named in `associated_effects` share
  free Omega cells with the trajectory effects. Every other cell between a trajectory effect and a
  response effect must be a structural zero (`block_diagonal`).

A trajectory that declares both overlaps, and its fit checks that the two are identifiable apart
(`pathway_overlap`). The response may never read a trajectory effect directly, which would count
the covariate's effect twice.

**The overlap check.** At the fit's starting point, every fit of a trajectory declaring both
pathways reads one named operator, the Laplace expected score information. That is each virtual
subject's exact score on the data's own design, eight per subject under a fixed seed, both
recorded.

- **What it tests.** The tested coordinates are the structural parameters' chart coordinates and
  the Omega log-Cholesky coordinates between the trajectory's effects and its associated effects.
  Every other coordinate is profiled out (the efficient information, a Schur complement).
- **The statistic.** The smallest eigenvalue of that efficient information scaled to unit
  diagonal: an efficiency in `[0, 1]`, recorded with its eigenvector in the fit result's
  `pathway_overlap`.
- **Refusal.** Below `1e-10`, the repository's null cutoff, the fit is refused by name.
- **Why the null is reliable.** A null of the model leaves every subject's law unchanged, so
  every virtual subject's score is orthogonal to it: it shows as rounding, never as Monte Carlo
  error.
- **The textbook null.** A trajectory with no time course, `q_i = a + b_i`, read linearly by the
  response: the response then depends on `eta_i + gamma b_i` only, and `gamma` trades against
  `Cov(eta, b)`. In `validation/frem/longitudinal/fixtures/flat_trajectory.model.json` the
  statistic is at rounding (about `1e-14`), along equal and opposite parts of the two pathways.
  With a random slope the response's records sample the trajectory's movement within a subject,
  and the statistic is well away from zero. That value is a Monte Carlo estimate and moves with
  the seed and the design; the null does not.
  [`validation/frem/longitudinal/exactness/`](../validation/frem/longitudinal/exactness/README.md)
  has both.
- **Undecided.** Where the operator or the profiling cannot be formed (a virtual subject failed,
  or a null outside the pathways leaves the profiled coordinates uninformed), the check is
  `indeterminate`. The fit runs, and a boundary diagnostic names the trajectory and the
  reason.

**What compilation refuses, by name:**
- Dynamics that read another state (response-to-covariate feedback).
- A dose into the trajectory (a treatment-driven covariate).
- A model that reads the measured covariate as known data.
- `effects` that are not exactly what the trajectory reads.
- An endpoint that does not predict the state itself.
- A likelihood that is not the declared scale's.
- A missing `initial_state`.
- A time origin other than the subject's time zero.
- A trajectory that is also a baseline FREM covariate.
- A curve observed through anything but an output port that is exactly the curve, a curve that
  reads a state or a processed value, and a trajectory declared as both or neither of a state and
  a curve.
- A trajectory that reads no random effect and no population parameter.

**What binding refuses.** The event document must declare the trajectory's covariate under
`measured_covariates`, in the endpoint's unit, and every measured covariate it declares must
have a trajectory. Each measurement must lie inside the declared observation `window`, and a
`positive` trajectory's values must be positive.

**Commands.** A model whose `frem` section declares only trajectories has no covariate density
beyond its endpoints, so every command that supports its other features supports it. Baseline
covariates in the same section bring the baseline stage's rules.

- **Simulation.** `mantra simulate --with-variability` is the joint experiment: it draws the
  response and trajectory effects together and simulates the measurements and the responses
  (each record on its endpoint, the measurements on the trajectory's). `mantra frem predict` is
  the history-conditional one.
- **Diagnostics.** `mantra diagnostics` reports the trajectory's measurements beside the
  responses, each on its own endpoint, so a measurement's individual prediction and residual are
  the trajectory's.
- **Sparse designs.** A design may not identify what the trajectory declares. With one
  measurement per subject, the intercept variance trades against the measurement error, and a
  random slope is not informed at all. With two measurement times, the two variances, their
  covariance and the error are four unknowns against three moments. A repeat or a third time
  identifies them. The identification section of
  [`validation/frem/longitudinal/exactness/`](../validation/frem/longitudinal/exactness/README.md)
  shows each null. Before a fit, `mantra identifiability` sees them with its
  `laplace_expected_score_information` operator, which covers every coordinate together (issue
  #216). Hold what the fit holds (`--held-request`). The separately named fixed-effect, Omega and
  residual operators cannot see a null that mixes their blocks, such as the two-times one
  ([`validation/covariate_trajectories/exactness/`](../validation/covariate_trajectories/exactness/README.md)).
  The identifiability report also carries the pathway-overlap check of any trajectory that declares
  both pathways.
- **The worked example.**
  [`validation/frem/longitudinal/`](../validation/frem/longitudinal/README.md) is a neonatal
  weight/paracetamol model after Krzyzanski et al. (2019), built as a composition (issue #34)
  whose weight child drives the PK child. It is fitted jointly, and beside three controls: the
  weight at the first dose, the measured weights interpolated, and each subject's weight
  trajectory frozen at its modes from a weight-only fit (`compose-stage ipp`).

## Association and information (issue #213)

`validation/frem_geometry/` is a preregistered research study of two things a fitted baseline FREM
says, kept apart: how strongly the response effects and the covariates are associated in the joint
model (the Gaussian mutual information `A(S)`, its increment `A(T | S)` and the canonical
correlations, in nats), and how well the realized experiment identifies it (the exact marginal
`p(y, c_O)` under a fixed covariate mask, by an independent quadrature oracle). The summaries are
not Fisher information, causal effects, tests or predictive guarantees.

Its frozen rule gave `no_go` for an association section in `frem report` (one of 35 primary
intervals covered every replicate, outside a band frozen with both sides) and `not_needed` for an
observed-data information beyond the observed Laplace Hessian, whose standard errors were within a
few percent of the exact marginal's in every gated cell. `frem report` is unchanged. What the
issue did change in production: the Louis information covers baseline FREM plans (above, and
`docs/saem.md` section 4), and `frem construct` starts from pair correlations where missing values
break the pairwise covariance.

## What it is not

FREM here is not a claim of NONMEM or PsN compatibility. Censored covariates, occasion-level FREM,
fitted transforms and MNAR mechanisms are out of scope. A Gaussian surrogate for a categorical
covariate is not accepted: categorical covariates have their own distribution
([Categorical covariates](#categorical-covariates)). `validation/frem/README.md` is the
baseline stage's evidence: the oracle, the adversarial checks, the fixed-effect identity, the
small-residual limit, recovery and the Pharmpy comparison. `validation/frem/longitudinal/` is the
longitudinal stage's.
