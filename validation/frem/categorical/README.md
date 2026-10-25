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

<!-- findings:start -->
- **general location, probability[A]: the draws', not the model's.** Its coverage is 0.867, short of 0.88. But on the same draws, the level's proportion among every subject (an estimator that saw every category) covers only 0.88, with mean 0.1441 against 0.15, and the estimate's mean, 0.1424, follows the draws.
- **Gaussian dummies.** Their weight-adjusted contrasts are within 6% of the truth here (categories missing completely at random, linear contrasts). What they get wrong is the law: they put 0.036 of their probability on two levels at once, and their objective is not the likelihood of the data.
- **Per-dummy thresholds.** Each indicator's contrast is its level against every other level, not against the reference, so shift[ETA_CL,A] is off by -53%; they put 0.062 of their probability on two levels at once.
- **General location.** Every shift, contrast, probability and coefficient is within 8% of the truth. The threshold model's every verdict holds, its approximation included.
<!-- findings:end -->

<!-- verdicts:start -->
Revision `958edc96f2bd`. Tolerances missed: general location probability[A].
<!-- verdicts:end -->

<!-- counts:start -->
| model | replicates | refused (sparse cell) | failed | unconverged |
|---|---:|---:|---:|---:|
| general location | 98 | 2 | 0 | 0 |
| Gaussian dummies | 98 | 0 | 0 | 0 |
| per-dummy thresholds | 98 | 0 | 0 | 0 |
| threshold model | 100 | 0 | 0 | 0 |
<!-- counts:end -->

<!-- recovery:start -->
| model | estimand | truth | mean | relative bias | RMSE | 95% coverage | verdict |
|---|---|---:|---:|---:|---:|---:|---:|
| general location | shift[ETA_CL,B] | 0.25 | 0.2419 | -0.032 | 0.0503 | 0.94 | ok |
| general location | shift[ETA_V,B] | 0 | -0.001151 |  | 0.0379 | 0.98 | ok |
| general location | shift[Z_WT,B] | -0.1 | -0.1022 | -0.022 | 0.0368 | 0.93 | ok |
| general location | adjusted[ETA_CL,B\|WT] | 0.34 | 0.3345 | -0.016 | 0.0444 | 0.95 | ok |
| general location | shift[ETA_CL,A] | -0.2 | -0.2008 | -0.004 | 0.0637 | 0.92 | ok |
| general location | shift[ETA_V,A] | 0.15 | 0.1582 | 0.055 | 0.0633 | 0.92 | ok |
| general location | shift[Z_WT,A] | -0.15 | -0.1459 | 0.027 | 0.0497 | 0.91 | ok |
| general location | adjusted[ETA_CL,A\|WT] | -0.065 | -0.06943 | -0.068 | 0.0516 | 0.95 | ok |
| general location | shift[ETA_CL,O] | 0.4 | 0.3936 | -0.016 | 0.109 | 0.94 | ok |
| general location | shift[ETA_V,O] | -0.1 | -0.1066 | -0.066 | 0.102 | 0.94 | ok |
| general location | shift[Z_WT,O] | 0.05 | 0.04596 | -0.081 | 0.0736 | 0.95 | ok |
| general location | adjusted[ETA_CL,O\|WT] | 0.355 | 0.353 | -0.006 | 0.0844 | 0.96 | ok |
| general location | probability[W] | 0.5 | 0.4991 | -0.002 | 0.033 | 0.98 | ok |
| general location | probability[B] | 0.3 | 0.3065 | 0.022 | 0.0316 | 0.97 | ok |
| general location | probability[A] | 0.15 | 0.1424 | -0.050 | 0.0267 | 0.87 | MISSED |
| general location | probability[O] | 0.05 | 0.05199 | 0.040 | 0.0137 | 0.98 | ok |
| general location | coefficient[ETA_CL,WT] | 0.9 | 0.9009 | 0.001 | 0.0861 | 0.94 | ok |
| Gaussian dummies | adjusted[ETA_CL,B\|WT] | 0.34 | 0.3349 | -0.015 | 0.0447 | 0.95 |  |
| Gaussian dummies | adjusted[ETA_CL,A\|WT] | -0.065 | -0.06915 | -0.064 | 0.053 | 0.95 |  |
| Gaussian dummies | adjusted[ETA_CL,O\|WT] | 0.355 | 0.3526 | -0.007 | 0.0834 | 0.96 |  |
| per-dummy thresholds | shift[ETA_CL,B] | 0.25 | 0.2488 | -0.005 | 0.0447 | 0.97 |  |
| per-dummy thresholds | shift[ETA_CL,A] | -0.2 | -0.3052 | -0.526 | 0.122 | 0.58 |  |
| per-dummy thresholds | shift[ETA_CL,O] | 0.4 | 0.3535 | -0.116 | 0.115 | 0.94 |  |
| threshold model | threshold[1] | -0.5 | -0.5082 | -0.016 | 0.1 | 0.97 | ok |
| threshold model | threshold[2] | 0.8 | 0.7918 | -0.010 | 0.12 | 0.93 | ok |
| threshold model | probability[mild] | 0.339 | 0.339 | -0.000 | 0.0306 | 0.96 | ok |
| threshold model | probability[moderate] | 0.4078 | 0.4018 | -0.015 | 0.0373 | 0.93 | ok |
| threshold model | probability[severe] | 0.2532 | 0.2593 | 0.024 | 0.0323 | 0.92 | ok |
| threshold model | contrast[ETA_CL,moderate] | 0.1783 | 0.175 | -0.018 | 0.0248 | 0.95 | ok |
| threshold model | contrast[ETA_CL,severe] | 0.3503 | 0.3442 | -0.017 | 0.0483 | 0.95 | ok |
<!-- recovery:end -->

<!-- impossible:start -->
| model | mean probability of two levels at once | replicates |
|---|---:|---:|
| general location | 0 (its cells are the only outcomes) |  |
| Gaussian dummies (rounded at one half) | 0.0361 | 98 |
| per-dummy thresholds (independent marginals) | 0.0624 | 98 |
<!-- impossible:end -->

### The draws themselves

A coverage short of nominal can come from the estimator or from the simulated draws. To tell them
apart, the study records each level's proportion among all of a replicate's subjects: every
category, none missing, as an ideal estimator that saw them all would estimate it. It reports that
proportion's mean over the replicates and the coverage of its binomial 95% interval. Where the
draws alone cover short of nominal, an estimator that sees a fifth fewer categories cannot do
better, and a missed coverage verdict for that level is the draws', not the model's.

<!-- draws:start -->
| level | probability | mean drawn proportion (every subject) | binomial 95% coverage |
|---|---:|---:|---:|
| W | 0.5 | 0.4994 | 0.97 |
| B | 0.3 | 0.3061 | 0.97 |
| A | 0.15 | 0.1441 | 0.88 |
| O | 0.05 | 0.05036 | 0.97 |
<!-- draws:end -->

<!-- figures:start -->
![Level contrasts and impossible mass](assets/recovery.png)
<!-- figures:end -->

<!-- evidence-tier: full -->
