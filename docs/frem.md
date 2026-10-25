# Full random-effects models (FREM)

Issue #212. A full random-effects model treats a subject's baseline covariates as data drawn
jointly with the model's random effects. One joint Gaussian over the response effects and the
covariates' coordinates carries the associations. From that one fit, conditional Gaussian
calculations give each covariate subset's coefficients and the variability it leaves. These are
associations the model is conditioned on, not causal effects, and the subset each number is
conditional on is always named.

The baseline stage is most of this page. The longitudinal stage (covariate trajectories measured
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

Holding the response covariance gives the PsN FREM's intermediate model: the covariate block is
estimated with the response effects' marginal covariance fixed. A held covariate mean is not a
chart coordinate.

### Fitting

`mantra fit` fits a FREM package with every single-level optimizer: `rtr` (the default), `rbfgs`,
`bfgs`, `lbfgs`, `natural-gradient`, `fisher` and `euclidean`.

- **The chart.** The FREM block is the joint log-Cholesky chart's coordinates past the response
  block, plus the free means. Its units are each covariate coordinate's marginal standard
  deviation (a logged diagonal is unit-free), so a fit does not depend on the unit the covariate
  is declared in.
- **The metric block.** The FREM block's metric is the complete-data Fisher information of
  `z | w` summed over the subjects' patterns (`mantra-fit`'s `frem_metric.rs`). It shapes a step
  and is reported as nothing.
- **Refused.** `joint_simultaneous` and the adaptive Gauss-Hermite objective are refused by name.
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

### `frem simulate`

Simulation names its experiment; neither is a default.

- **`joint`** draws the response effects and the covariates together, from the joint block. The
  covariates drawn are reported, and the recorded ones are not read.
- **`conditional`** draws the response effects from their conditional distribution given each
  subject's recorded covariates, or from the marginal where none is recorded.

### `frem predict`

History-conditioned prediction from a `mantra.frem-prediction-request/v1alpha1`. The request
names its conditioning, and neither mode is a default:

- **`prospective`** reads only the records at or before the request's `cutoff`. Every later
  observation-class record, whether a covariate measurement or a response, is kept as an excluded
  record. It is predicted and labelled `excluded_after_cutoff`, but never read, so changing any
  value after the cutoff leaves the report bit-identical. Doses and the other model actions after
  the cutoff are kept, as the regimen the prediction is made under.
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
- `information --kind population_observed_hessian`;
- `frem construct`, `report` and `simulate`;
- `inspect-model` and `lower-model`, which carry the section.

**Refused by name:**
- `simulate`, `diagnostics` (PRED, CWRES, NPDE and shrinkage are defined against the marginal
  prior), `metrics` and `outputs`;
- every expected-information kind and the expected block-product uncertainty metric;
- `geometry`, `identifiability`, `laplace-adequacy`, `design` and `design-sampling`;
- `screen-models` and `screen-covariates`;
- the occasion, group and mixture commands;
- composition of a FREM child;
- the PharmPy export, since no PharmPy model holds the exact covariate density.

`crates/mantra-cli/tests/frem_cli.rs` runs the matrix.

## Longitudinal FREM: trajectories measured with error

A covariate that changes over time and is measured with error, such as a neonate's weight, is a
**trajectory**. It is a `generic_ode` state `q(t) = g(t; alpha, b_i)` whose dynamics and initial
value carry the trajectory's own subject-level random effects `b_i`. Its measurements are the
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

**The objective.** `LaplaceContinuous` integrates the response effects and the trajectory
effects together, under the joint Omega:

`L_i = ∫ p(y_i | eta_i, q_i(.)) Π_{k in O_i} p(c_ik | q_i(t_ik)) phi((eta_i, b_i); 0, Omega)`.

- **One solve.** The trajectory is a state of the same solve as the response, so it is evaluated
  at every time the response solver needs it, with its derivatives through `alpha` and `b_i`. No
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
  shows each null, and `mantra identifiability` assesses a design before it is fitted.
- **The worked example.**
  [`validation/frem/longitudinal/`](../validation/frem/longitudinal/README.md) is a neonatal
  weight/paracetamol model after Krzyzanski et al. (2019), built as a composition (issue #34)
  whose weight child drives the PK child. It is fitted jointly, and beside three controls: the
  weight at the first dose, the measured weights interpolated, and each subject's weight
  trajectory frozen at its modes from a weight-only fit (`compose-stage ipp`).

## What it is not

FREM here is not a claim of NONMEM or PsN compatibility. Categorical covariates (issue #302 proposes a general location model for binary and nominal levels and a latent threshold for ordinal ones), censored
covariates, occasion-level FREM, fitted transforms and MNAR mechanisms are out of scope, and a
Gaussian surrogate for a binary covariate is not accepted. `validation/frem/README.md` is the
baseline stage's evidence: the oracle, the adversarial checks, the fixed-effect identity, the
small-residual limit, recovery and the Pharmpy comparison. `validation/frem/longitudinal/` is the
longitudinal stage's.
