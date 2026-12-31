# What each optimizer takes

Issue #308. Every optimizer and stage of the catalog is run for a few iterations on one small plan
per model feature. A cell is `runs`, or `refused` with the text the user gets. Running is not
evidence that the estimate is right: the tests listed below hold the results.

`crates/mantra-fit/tests/capability_matrix.rs` writes `reports/matrix.json` and fails when it
differs from what the code does (`just check-heavy`; `MANTRA_UPDATE_GOLDEN=1` rewrites it). Its
columns are `OptimizerKind::ALL`, and its rows are held to exhaustive matches over the latent
structures and likelihood families, so a new optimizer, structure or family does not compile
without a row or column. It also fails on a refusal that gives no reason ("not yet", "first
release", "not shown" and the like).

## The matrix

Each stage in the third table has an objective of its own (`docs/fit-pipeline.md`): two that run
the same feature do not estimate the same quantity.

<!-- matrix:start -->
**Marginal optimizers**

| Feature | `natural-gradient` | `fisher` | `euclidean` | `bfgs` | `lbfgs` | `rbfgs` | `rtr` | `joint-simultaneous` | `group-lasso` |
|---|---|---|---|---|---|---|---|---|---|
| closed-form kernel | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| generic_ode | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| several endpoints | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| left-censored records | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| poisson | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| negative_binomial | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| bernoulli_logit | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| exponential_tte | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| library distribution (ordered_logistic) | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| mixed likelihood | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| observed-lag likelihood | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| hidden Markov likelihood | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| time_to_event along the solve | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| censored aggregate record | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| process noise | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| geometric distance | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| occasion effects | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| lumped occasion effects | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| group effects | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| nested group effects | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| group and occasion effects | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| population mixture | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| FREM, continuous | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| FREM, categorical | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| FREM, ordinal | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| residual-error random effect | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| omega read in an expression | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| model-triggered events | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| random effect held at zero | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| no random effect | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| occasion and period effects | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| group, occasion and period effects | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| occasion effects, left-censored records | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| group effects, left-censored records | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| FREM, continuous, left-censored records | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| population mixture, fitted weights, left-censored records | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| occasion effects, model-triggered events | runs | runs | runs | runs | runs | runs | runs | runs | runs |

**Population searches**

| Feature | `gage` | `cma-es` | `multistart` | `ess` |
|---|---|---|---|---|
| closed-form kernel | runs | runs | runs | runs |
| generic_ode | runs | runs | runs | runs |
| several endpoints | runs | runs | runs | runs |
| left-censored records | runs | runs | runs | runs |
| poisson | runs | runs | runs | runs |
| negative_binomial | runs | runs | runs | runs |
| bernoulli_logit | runs | runs | runs | runs |
| exponential_tte | runs | runs | runs | runs |
| library distribution (ordered_logistic) | runs | runs | runs | runs |
| mixed likelihood | runs | runs | runs | runs |
| observed-lag likelihood | runs | runs | runs | runs |
| hidden Markov likelihood | runs | runs | runs | runs |
| time_to_event along the solve | runs | runs | runs | runs |
| censored aggregate record | runs | runs | runs | runs |
| process noise | runs | runs | runs | runs |
| geometric distance | runs | runs | runs | runs |
| occasion effects | runs | runs | runs | runs |
| lumped occasion effects | runs | runs | runs | runs |
| group effects | runs | runs | runs | runs |
| nested group effects | runs | runs | runs | runs |
| group and occasion effects | runs | runs | runs | runs |
| population mixture | runs | runs | runs | runs |
| FREM, continuous | runs | runs | runs | runs |
| FREM, categorical | runs | runs | runs | runs |
| FREM, ordinal | runs | runs | runs | runs |
| residual-error random effect | runs | runs | runs | runs |
| omega read in an expression | runs | runs | runs | runs |
| model-triggered events | runs | runs | runs | runs |
| random effect held at zero | runs | runs | runs | runs |
| no random effect | runs | runs | runs | runs |
| occasion and period effects | runs | runs | runs | runs |
| group, occasion and period effects | runs | runs | runs | runs |
| occasion effects, left-censored records | runs | runs | runs | runs |
| group effects, left-censored records | runs | runs | runs | runs |
| FREM, continuous, left-censored records | runs | runs | runs | runs |
| population mixture, fitted weights, left-censored records | runs | runs | runs | runs |
| occasion effects, model-triggered events | runs | runs | runs | runs |

**Stages with their own objective**

| Feature | `full-fisher-rao-trust-region` | `iterative-two-stage` | `saem` | `importance-sampling` | `importance-em` | `variational` | `nuts` | `metropolis-gibbs` | `npag` |
|---|---|---|---|---|---|---|---|---|---|
| closed-form kernel | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| generic_ode | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| several endpoints | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| left-censored records | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| poisson | refused | runs | runs | runs | runs | runs | runs | runs | runs |
| negative_binomial | refused | runs | runs | runs | runs | runs | runs | runs | runs |
| bernoulli_logit | refused | runs | runs | runs | runs | runs | runs | runs | runs |
| exponential_tte | refused | runs | runs | runs | runs | runs | runs | runs | runs |
| library distribution (ordered_logistic) | refused | runs | runs | runs | runs | runs | runs | runs | runs |
| mixed likelihood | refused | runs | runs | runs | runs | runs | runs | runs | runs |
| observed-lag likelihood | refused | runs | runs | runs | runs | runs | runs | runs | runs |
| hidden Markov likelihood | refused | runs | runs | runs | runs | runs | runs | runs | runs |
| time_to_event along the solve | refused | runs | runs | runs | runs | runs | runs | runs | runs |
| censored aggregate record | refused | runs | runs | runs | runs | runs | runs | runs | runs |
| process noise | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| geometric distance | refused | runs | runs | runs | runs | runs | runs | runs | runs |
| occasion effects | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| lumped occasion effects | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| group effects | runs | runs | runs | runs | runs | runs | runs | runs | refused |
| nested group effects | runs | runs | runs | runs | runs | runs | runs | runs | refused |
| group and occasion effects | runs | runs | runs | runs | runs | runs | runs | runs | refused |
| population mixture | refused | runs | runs | runs | runs | runs | runs | runs | refused |
| FREM, continuous | runs | runs | runs | runs | runs | runs | runs | runs | refused |
| FREM, categorical | refused | runs | runs | runs | runs | runs | runs | runs | refused |
| FREM, ordinal | refused | runs | runs | runs | runs | runs | runs | runs | refused |
| residual-error random effect | refused | runs | runs | runs | runs | runs | runs | runs | runs |
| omega read in an expression | runs | runs | runs | runs | runs | runs | runs | runs | refused |
| model-triggered events | runs | runs | runs | runs | runs | refused | runs | runs | runs |
| random effect held at zero | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| no random effect | refused | refused | refused | runs | refused | refused | runs | runs | refused |
| occasion and period effects | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| group, occasion and period effects | runs | runs | runs | runs | runs | runs | runs | runs | refused |
| occasion effects, left-censored records | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| group effects, left-censored records | runs | runs | runs | runs | runs | runs | runs | runs | refused |
| FREM, continuous, left-censored records | runs | runs | runs | runs | runs | runs | runs | runs | refused |
| population mixture, fitted weights, left-censored records | refused | runs | runs | runs | runs | runs | runs | runs | refused |
| occasion effects, model-triggered events | runs | runs | refused | runs | refused | refused | runs | runs | runs |

776 of 814 cells run; the other 38 are refused by name before any step.
<!-- matrix:end -->

## Why each refused cell is refused

<!-- refusals:start -->
| Feature | Optimizers | What the refusal says |
|---|---|---|
| poisson | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous: endpoint DV has a custom likelihood; the first-order law is a normal density of the records, whose mean and variance it reads from the built-in normal family or the log-normal residual, and this likelihood states neither. `rtr` and the other marginal optimizers fit it |
| negative_binomial | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous: endpoint Y has a custom likelihood; the first-order law is a normal density of the records, whose mean and variance it reads from the built-in normal family or the log-normal residual, and this likelihood states neither. `rtr` and the other marginal optimizers fit it |
| bernoulli_logit | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous: endpoint Y has a custom likelihood; the first-order law is a normal density of the records, whose mean and variance it reads from the built-in normal family or the log-normal residual, and this likelihood states neither. `rtr` and the other marginal optimizers fit it |
| exponential_tte | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous: endpoint Y has a custom likelihood; the first-order law is a normal density of the records, whose mean and variance it reads from the built-in normal family or the log-normal residual, and this likelihood states neither. `rtr` and the other marginal optimizers fit it |
| library distribution (ordered_logistic) | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous: endpoint Y has a custom likelihood; the first-order law is a normal density of the records, whose mean and variance it reads from the built-in normal family or the log-normal residual, and this likelihood states neither. `rtr` and the other marginal optimizers fit it |
| mixed likelihood | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous: endpoint Y has a custom likelihood; the first-order law is a normal density of the records, whose mean and variance it reads from the built-in normal family or the log-normal residual, and this likelihood states neither. `rtr` and the other marginal optimizers fit it |
| observed-lag likelihood | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous: an observed-lag likelihood conditions each record on the previous observation, which the first-order Gaussian law of the records does not |
| hidden Markov likelihood | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous: endpoint SEIZURES has a custom likelihood; the first-order law is a normal density of the records, whose mean and variance it reads from the built-in normal family or the log-normal residual, and this likelihood states neither. `rtr` and the other marginal optimizers fit it |
| time_to_event along the solve | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous: endpoint EVENT has a custom likelihood; the first-order law is a normal density of the records, whose mean and variance it reads from the built-in normal family or the log-normal residual, and this likelihood states neither. `rtr` and the other marginal optimizers fit it |
| censored aggregate record | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous: endpoint conc has a custom likelihood; the first-order law is a normal density of the records, whose mean and variance it reads from the built-in normal family or the log-normal residual, and this likelihood states neither. `rtr` and the other marginal optimizers fit it |
| geometric distance | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous: endpoint DV has a custom likelihood; the first-order law is a normal density of the records, whose mean and variance it reads from the built-in normal family or the log-normal residual, and this likelihood states neither. `rtr` and the other marginal optimizers fit it |
| group effects | `npag` | npag: a group-level effect ties a group's subjects together, so the likelihood is the logarithm of an integral, over that effect, of a product of the subjects' mixtures. It is not concave in the support's weights, so neither the interior point's optimum nor the fixed-grid certificate exists; and groups of different sizes share no one support to mix over instead |
| nested group effects | `npag` | npag: a group-level effect ties a group's subjects together, so the likelihood is the logarithm of an integral, over that effect, of a product of the subjects' mixtures. It is not concave in the support's weights, so neither the interior point's optimum nor the fixed-grid certificate exists; and groups of different sizes share no one support to mix over instead |
| group and occasion effects | `npag` | npag: a group-level effect ties a group's subjects together, so the likelihood is the logarithm of an integral, over that effect, of a product of the subjects' mixtures. It is not concave in the support's weights, so neither the interior point's optimum nor the fixed-grid certificate exists; and groups of different sizes share no one support to mix over instead |
| population mixture | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous does not define an information for a population_mixture model (issue #175): a mixture's marginal law is a weighted sum over the classes, and this information is one class's; the observed Laplace Hessian covers the sum |
| population mixture | `npag` | npag: a population mixture's classes are a second discrete mixing distribution over the one the stage estimates, and the likelihood does not tell the two apart: the support itself shows a subpopulation as points of its own. Remove the mixture, or fit it with `rtr` |
| FREM, continuous | `npag` | npag: a FREM model takes the covariates and the effects as jointly normal and reads each covariate effect off their covariance, and a discrete distribution of the effects has no such joint law. Read the covariates in the individual parameters instead, or fit this model with `rtr` |
| FREM, categorical | `full-fisher-rao-trust-region` | the first-order Gaussian law covers a FREM plan's continuous baseline covariates; this plan has a categorical covariate, whose cells make the records' law a mixture, and no Gaussian law of the records and the covariates has that term |
| FREM, categorical | `npag` | npag: a FREM model takes the covariates and the effects as jointly normal and reads each covariate effect off their covariance, and a discrete distribution of the effects has no such joint law. Read the covariates in the individual parameters instead, or fit this model with `rtr` |
| FREM, ordinal | `full-fisher-rao-trust-region` | the first-order Gaussian law covers a FREM plan's continuous baseline covariates; this plan has an ordinal covariate, seen as an interval of its latent coordinate, and no Gaussian law of the records and the covariates has that term |
| FREM, ordinal | `npag` | npag: a FREM model takes the covariates and the effects as jointly normal and reads each covariate effect off their covariance, and a discrete distribution of the effects has no such joint law. Read the covariates in the individual parameters instead, or fit this model with `rtr` |
| residual-error random effect | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous does not support residual-effect random-effect bindings (issue #81 axis 3): it takes a record's variance from the prediction alone, and here a random effect scales it |
| omega read in an expression | `npag` | npag: an expression reads omega[ETA_CL, ETA_CL], omega[ETA_CL, ETA_V], omega[ETA_V, ETA_V] (issue #97), which is estimated; the stage estimates a discrete distribution of the effects and has no Omega to read. Hold the cell, or fit with a marginal optimizer such as `rtr` |
| model-triggered events | `variational` | the `variational` stage moves each posterior along the derivative of the likelihood at its draws, and with model-triggered events that derivative is not the bound's: it leaves out what the bound gains or loses where an event decision changes between draws (docs/model-events.md); evaluate or sample such a plan with `importance-sampling`, `nuts` or `metropolis-gibbs` |
| no random effect | `full-fisher-rao-trust-region` | the full-fisher-rao-trust-region stage (its law is the Gaussian one of the records linearized in the random effects; `rtr` or any other marginal optimizer fits this model) works over the random effects, and the plan declares none: a model with no random effect has one objective, FixedEffectsLikelihood, the likelihood of its records (issue #389) |
| no random effect | `iterative-two-stage` | the iterative-two-stage stage (its E-step averages over the random effects, which are its missing data; `rtr` or any other marginal optimizer fits this model) works over the random effects, and the plan declares none: a model with no random effect has one objective, FixedEffectsLikelihood, the likelihood of its records (issue #389) |
| no random effect | `saem` | the saem stage (its E-step averages over the random effects, which are its missing data; `rtr` or any other marginal optimizer fits this model) works over the random effects, and the plan declares none: a model with no random effect has one objective, FixedEffectsLikelihood, the likelihood of its records (issue #389) |
| no random effect | `importance-em` | the importance-em stage (its E-step averages over the random effects, which are its missing data; `rtr` or any other marginal optimizer fits this model) works over the random effects, and the plan declares none: a model with no random effect has one objective, FixedEffectsLikelihood, the likelihood of its records (issue #389) |
| no random effect | `variational` | the variational stage (its bound is a Gaussian posterior of each subject's random effects; `rtr` or any other marginal optimizer fits this model) works over the random effects, and the plan declares none: a model with no random effect has one objective, FixedEffectsLikelihood, the likelihood of its records (issue #389) |
| no random effect | `npag` | the npag stage (what it estimates is the distribution of the random effects; `rtr` or any other marginal optimizer fits this model) works over the random effects, and the plan declares none: a model with no random effect has one objective, FixedEffectsLikelihood, the likelihood of its records (issue #389) |
| group, occasion and period effects | `npag` | npag: a group-level effect ties a group's subjects together, so the likelihood is the logarithm of an integral, over that effect, of a product of the subjects' mixtures. It is not concave in the support's weights, so neither the interior point's optimum nor the fixed-grid certificate exists; and groups of different sizes share no one support to mix over instead |
| group effects, left-censored records | `npag` | npag: a group-level effect ties a group's subjects together, so the likelihood is the logarithm of an integral, over that effect, of a product of the subjects' mixtures. It is not concave in the support's weights, so neither the interior point's optimum nor the fixed-grid certificate exists; and groups of different sizes share no one support to mix over instead |
| FREM, continuous, left-censored records | `npag` | npag: a FREM model takes the covariates and the effects as jointly normal and reads each covariate effect off their covariance, and a discrete distribution of the effects has no such joint law. Read the covariates in the individual parameters instead, or fit this model with `rtr` |
| population mixture, fitted weights, left-censored records | `full-fisher-rao-trust-region` | fit_first_order_gaussian: the first-order objective has no mixture weight coordinates, and this plan has some (issue #305) |
| population mixture, fitted weights, left-censored records | `npag` | npag: a population mixture's classes are a second discrete mixing distribution over the one the stage estimates, and the likelihood does not tell the two apart: the support itself shows a subpopulation as points of its own. Remove the mixture, or fit it with `rtr` |
| occasion effects, model-triggered events | `saem` | the `saem` stage has no exact step for TRES on a plan with model-triggered events: the likelihood given the random effects jumps where an event decision changes, and the stage's average over draws leaves out the jumps that move with a parameter that is not mu-referenced, which takes exactly one random effect of its own, added on its chart (docs/model-events.md). Hold it, write it with one, or fit with a marginal optimizer |
| occasion effects, model-triggered events | `importance-em` | the `importance-em` stage has no exact step for TRES on a plan with model-triggered events: the likelihood given the random effects jumps where an event decision changes, and the stage's average over draws leaves out the jumps that move with a parameter that is not mu-referenced, which takes exactly one random effect of its own, added on its chart (docs/model-events.md). Hold it, write it with one, or fit with a marginal optimizer |
| occasion effects, model-triggered events | `variational` | the `variational` stage moves each posterior along the derivative of the likelihood at its draws, and with model-triggered events that derivative is not the bound's: it leaves out what the bound gains or loses where an event decision changes between draws (docs/model-events.md); evaluate or sample such a plan with `importance-sampling`, `nuts` or `metropolis-gibbs` |
<!-- refusals:end -->

## What holds the results

| Rows | Evidence |
| --- | --- |
| Occasion, group and combined effects, marginal optimizers and searches | `validation/structured_optimizers`: which reach `rtr`'s objective, and `joint-simultaneous`, which ends at its own point |
| The same, `group-lasso` | `tests/group_lasso_structured.rs`: `rtr`'s fit at a zero penalty |
| Occasion effects, EM stages and importance sampling | `tests/occasion_em_stages.rs`: a normal marginal density written out |
| Occasion effects, `npag` | `tests/nonparametric_occasions.rs`: the mixture's likelihood written out |
| Group and period effects, every stage but `npag` | `tests/group_units.rs`: the group fitter's Laplace value and gradient, exact marginal likelihoods of linear hierarchies, and the structure's own optimum as each EM stage's fixed point |
| FREM, mixtures and an Omega read, posterior samplers | `tests/posterior_layers.rs`: the joint density written out, and the two samplers against each other |
| FREM, mixtures and an Omega read, `variational` | `tests/variational_layers.rs`, `tests/frem_fit.rs` |
| Lumped occasion effects | the same file: equal to the occasion form step by step, and the sampler's target against an RK4 solution |
| Likelihood families and censored records | `tests/draw_m_step_families.rs` (SAEM and importance-sampling EM recover the estimate of a quadrature), `tests/record_family_consumers.rs` (the two-stage, variational, posterior and NPAG stages against each family's density), `validation/likelihood_library` (marginal optimizers) |
| Hidden Markov likelihood | `tests/hidden_markov_em.rs`: evaluation and one two-stage step; recovery by an EM stage is not shown |
| `time_to_event` | `tests/time_to_event_stages.rs` |
| Population mixture | `validation/population_mixture`, `tests/mixture_em_stages.rs` for the EM stages (a sum of normal densities written out), `tests/importance_mixture.rs` for the evaluation |
| FREM | `validation/frem`, `tests/frem_fit.rs`, `tests/frem_categorical_fit.rs`; EM stages, `tests/frem_categorical_em_stages.rs` and `tests/frem_ordinal_em_stages.rs` |
| Model-triggered events | `validation/model_events`, `tests/model_event_stages.rs` |
| Omega read in an expression | `tests/omega_sigma_recovery.rs`; EM stages, `tests/omega_read_em_stages.rs`: the exact optimum of a normal marginal density |

Test files are under `crates/mantra-fit/`.
