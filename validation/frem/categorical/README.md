# Categorical FREM covariates: recovery against naive controls (issue #302)

A FREM model treats baseline categorical covariates by the **general location model**. A
categorical covariate's levels have relative-logit probabilities. Within a level, the response
effects and the continuous covariate coordinates are jointly Gaussian with a shared covariance,
and only their mean shifts by level. A missing category is the exact finite mixture over the
levels the subject could be in. An ordinal covariate may instead use the **latent threshold
model**: a latent Gaussian row of the joint block, cut at fitted thresholds. `docs/frem.md` has
both, and [`exactness/`](exactness/README.md) holds each objective to an independent oracle.

This page asks whether the estimates are right, and what the treatments the issue rules out would
give instead. It is the full tier, on demand (`just frem-categorical-recovery`), and every table
below is rendered from `reports/recovery.json` by `render_frem_categorical.py --page recovery
--mode full`. The every-commit slice is [`README.smoke.md`](README.smoke.md).

## The study

`validation/scripts/frem_categorical_evidence.py` simulates every population with numpy. The
pharmacokinetics are closed-form one-compartment oral, and nothing of the engine generates data.
Each replicate then runs the workflow as a user would: `mantra frem construct` from the base model
and the declared covariates, `mantra fit` (the default `Rtr`, with its default uncertainty), and
`mantra frem report`.

### The nominal arm

- **The covariate.** RACE has four levels: W, B, A and O, with probabilities 0.5, 0.3, 0.15 and
  0.05. W is the reference. Each level shifts ETA_CL, ETA_V and the log-weight coordinate, and
  the within-cell block is shared.
- **The population.** Each replicate has 250 subjects, sampled richly. A fifth of the categories
  and a fifth of the weights are missing completely at random.
- **The sparse level.** About ten subjects record level O. The construction refuses a cell with
  fewer than `minimum_cell_subjects` (5) subjects. A replicate it refuses is counted apart, as the
  designed behaviour, never as a failure.

Each replicate is fitted three ways:

- **General location** (the contract): one fit.
- **Gaussian dummies** (the tutorials' surrogate): three 0/1 indicators. Each is a continuous FREM
  covariate whose mean is its proportion, and all three are missing where the category is. Their
  mutually adjusted coefficients are the level contrasts adjusted for weight.
- **Per-dummy thresholds**: each indicator is a binary covariate under the threshold model, fitted
  one at a time. Its contrast is "this level against every other level", not against the
  reference.

The **mass on impossible combinations** is the probability a fitted law puts on two levels at once:

- For the dummies, by Monte Carlo of the fitted Gaussian, rounded at one half.
- For the per-dummy thresholds, from the product of the fitted marginals.
- Under the general location model it is exactly zero: its cells are the only outcomes.

### The ordinal arm

- **The covariate.** SEV has three levels under the threshold model. Its latent row is correlated
  with ETA_CL and the weight, and a fifth of the levels are missing.
- **The estimands.** The thresholds, the level probabilities, and the contrast of each level
  against the reference on ETA_CL, through the truncated latent's means.
- **The approximation.** `LaplaceContinuous` is not exact with a rectangle probability in its
  integrand ([`exactness/`](exactness/README.md) measures the gap). This arm's bias includes that.

### Tolerances and verdicts

The tolerances were declared before the run, and only the general location and threshold models
carry verdicts:

- a relative bias within 0.15, or a bias within two Monte Carlo standard errors;
- a delta-method 95% coverage in `[0.88, 0.99]`;
- a failure rate within 0.05.

The controls carry no verdict: they are what the issue rules out.

## Results

<!-- verdicts:start -->
<!-- verdicts:end -->

<!-- counts:start -->
<!-- counts:end -->

<!-- recovery:start -->
<!-- recovery:end -->

<!-- impossible:start -->
<!-- impossible:end -->

### The draws themselves

A coverage short of nominal can come from the estimator or from the simulated draws. To tell them
apart, the study records each level's proportion among all of a replicate's subjects: every
category, none missing, as an ideal estimator that saw them all would estimate it. It reports that
proportion's mean over the replicates and the coverage of its binomial 95% interval. Where the
draws alone cover short of nominal, an estimator that sees a fifth fewer categories cannot do
better, and a missed coverage verdict for that level is the draws', not the model's.

<!-- draws:start -->
<!-- draws:end -->

<!-- figures:start -->
<!-- figures:end -->
