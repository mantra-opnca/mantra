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
| occasion effects | runs | runs | runs | runs | runs | runs | runs | refused | refused |
| lumped occasion effects | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| group effects | runs | runs | runs | runs | runs | runs | runs | refused | refused |
| nested group effects | runs | runs | runs | runs | runs | runs | runs | refused | refused |
| group and occasion effects | runs | runs | runs | runs | runs | runs | runs | refused | refused |
| population mixture | runs | runs | runs | runs | runs | runs | runs | runs | refused |
| FREM, continuous | runs | runs | runs | runs | runs | runs | runs | refused | refused |
| FREM, categorical | runs | runs | runs | runs | runs | runs | runs | refused | refused |
| FREM, ordinal | runs | runs | runs | runs | runs | runs | runs | refused | refused |
| residual-error random effect | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| omega read in an expression | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| model-triggered events | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| random effect held at zero | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| no random effect | runs | runs | runs | runs | runs | runs | runs | runs | runs |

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
| occasion effects | runs | runs | runs | refused |
| lumped occasion effects | runs | runs | runs | runs |
| group effects | runs | runs | runs | refused |
| nested group effects | runs | runs | runs | refused |
| group and occasion effects | runs | runs | runs | refused |
| population mixture | runs | runs | runs | runs |
| FREM, continuous | runs | runs | runs | runs |
| FREM, categorical | runs | runs | runs | runs |
| FREM, ordinal | runs | runs | runs | runs |
| residual-error random effect | runs | runs | runs | runs |
| omega read in an expression | runs | runs | runs | runs |
| model-triggered events | runs | runs | runs | runs |
| random effect held at zero | runs | runs | runs | runs |
| no random effect | runs | runs | runs | runs |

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
| process noise | refused | runs | runs | runs | runs | runs | runs | runs | runs |
| geometric distance | refused | runs | runs | runs | runs | runs | runs | runs | runs |
| occasion effects | runs | runs | runs | runs | runs | refused | refused | refused | refused |
| lumped occasion effects | refused | runs | runs | runs | runs | refused | runs | runs | runs |
| group effects | refused | refused | refused | refused | refused | refused | refused | refused | refused |
| nested group effects | refused | refused | refused | refused | refused | refused | refused | refused | refused |
| group and occasion effects | refused | refused | refused | refused | refused | refused | refused | refused | refused |
| population mixture | refused | runs | runs | runs | runs | refused | refused | refused | refused |
| FREM, continuous | refused | runs | runs | runs | runs | refused | refused | refused | refused |
| FREM, categorical | refused | refused | refused | runs | refused | refused | refused | refused | refused |
| FREM, ordinal | refused | refused | refused | runs | refused | refused | refused | refused | refused |
| residual-error random effect | refused | runs | runs | runs | runs | runs | runs | runs | runs |
| omega read in an expression | refused | refused | refused | runs | refused | refused | refused | refused | refused |
| model-triggered events | runs | runs | runs | runs | runs | refused | runs | runs | runs |
| random effect held at zero | runs | runs | runs | runs | runs | runs | runs | runs | runs |
| no random effect | refused | refused | refused | runs | refused | refused | runs | runs | refused |

554 of 660 cells run; the other 106 are refused by name before any step.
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
| process noise | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous does not take a plan with process noise (issue #22, slice 1): its Kalman innovation law is a subject-level one whose records are not independent given the effects; the plan is scored by the conditional objective's value, gradient and Hessian passes and `LaplaceContinuous` over them |
| geometric distance | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous: endpoint DV has a custom likelihood; the first-order law is a normal density of the records, whose mean and variance it reads from the built-in normal family or the log-normal residual, and this likelihood states neither. `rtr` and the other marginal optimizers fit it |
| occasion effects | `joint-simultaneous` | joint-simultaneous fits single-level plans only; this plan is occasion-level: its joint step carries every subject's random effects as a state of the fit, which a structured plan would extend to every occasion's and group's: not built, since the mode searches it would replace are 12% of an occasion fit's iteration at K = 181 (issue #193). The optimizers that fit it: natural-gradient, fisher, euclidean, bfgs, lbfgs, rbfgs, rtr, gage, cma-es, multistart (issue #314) |
| occasion effects | `variational` | fit_variational fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is occasion-level, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| occasion effects | `nuts` | nuts: no prior factor covers pi_log_cholesky_0_0; a sampler has no default density, so every population coordinate needs one (`docs/population-priors.md`) |
| occasion effects | `metropolis-gibbs` | metropolis-gibbs: no prior factor covers pi_log_cholesky_0_0; a sampler has no default density, so every population coordinate needs one (`docs/population-priors.md`) |
| occasion effects | `npag` | fit_support_distribution fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is occasion-level, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| occasion effects | `group-lasso` | group-lasso fits single-level plans only; this plan is occasion-level: its penalized step follows the single-level Laplace objective's gradient over independent subjects under one covariance block (issue #368). The optimizers that fit it: natural-gradient, fisher, euclidean, bfgs, lbfgs, rbfgs, rtr, gage, cma-es, multistart (issue #314) |
| occasion effects | `ess` | ess fits single-level plans only; this plan is occasion-level: the local fits inside its search run on the single-level route only (issue #418). The optimizers that fit it: natural-gradient, fisher, euclidean, bfgs, lbfgs, rbfgs, rtr, gage, cma-es, multistart (issue #314) |
| lumped occasion effects | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous does not support iov_lumped declarations (issue #183): it applies every effect at every record, and a lumped occasion effect acts in its own occasion only |
| lumped occasion effects | `variational` | the variational stage (issue #55): a covariance block shared by `same` writes one coordinate into several effects, and the posteriors' start and the closed form are not derived for it |
| group effects | `joint-simultaneous` | joint-simultaneous fits single-level plans only; this plan is group-level: its joint step carries every subject's random effects as a state of the fit, which a structured plan would extend to every occasion's and group's: not built, since the mode searches it would replace are 12% of an occasion fit's iteration at K = 181 (issue #193). The optimizers that fit it: natural-gradient, fisher, euclidean, bfgs, lbfgs, rbfgs, rtr, gage, cma-es, multistart (issue #314) |
| group effects | `full-fisher-rao-trust-region` | fit_first_order_gaussian fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group-level, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| group effects | `iterative-two-stage` | fit_iterative_two_stage fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group-level, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| group effects | `saem` | fit_saem fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group-level, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| group effects | `importance-sampling` | evaluate_importance_sampling fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group-level, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| group effects | `importance-em` | fit_importance_em fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group-level, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| group effects | `variational` | fit_variational fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group-level, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| group effects | `nuts`, `metropolis-gibbs` | fit_posterior_sampling fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group-level, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| group effects | `npag` | fit_support_distribution fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group-level, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| group effects | `group-lasso` | group-lasso fits single-level plans only; this plan is group-level: its penalized step follows the single-level Laplace objective's gradient over independent subjects under one covariance block (issue #368). The optimizers that fit it: natural-gradient, fisher, euclidean, bfgs, lbfgs, rbfgs, rtr, gage, cma-es, multistart (issue #314) |
| group effects | `ess` | ess fits single-level plans only; this plan is group-level: the local fits inside its search run on the single-level route only (issue #418). The optimizers that fit it: natural-gradient, fisher, euclidean, bfgs, lbfgs, rbfgs, rtr, gage, cma-es, multistart (issue #314) |
| nested group effects | `joint-simultaneous` | joint-simultaneous fits single-level plans only; this plan is group-chain: its joint step carries every subject's random effects as a state of the fit, which a structured plan would extend to every occasion's and group's: not built, since the mode searches it would replace are 12% of an occasion fit's iteration at K = 181 (issue #193). The optimizers that fit it: natural-gradient, fisher, euclidean, bfgs, lbfgs, rbfgs, rtr, gage, cma-es, multistart (issue #314) |
| nested group effects | `full-fisher-rao-trust-region` | fit_first_order_gaussian fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group-chain, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| nested group effects | `iterative-two-stage` | fit_iterative_two_stage fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group-chain, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| nested group effects | `saem` | fit_saem fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group-chain, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| nested group effects | `importance-sampling` | evaluate_importance_sampling fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group-chain, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| nested group effects | `importance-em` | fit_importance_em fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group-chain, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| nested group effects | `variational` | fit_variational fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group-chain, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| nested group effects | `nuts`, `metropolis-gibbs` | fit_posterior_sampling fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group-chain, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| nested group effects | `npag` | fit_support_distribution fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group-chain, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| nested group effects | `group-lasso` | group-lasso fits single-level plans only; this plan is group-chain: its penalized step follows the single-level Laplace objective's gradient over independent subjects under one covariance block (issue #368). The optimizers that fit it: natural-gradient, fisher, euclidean, bfgs, lbfgs, rbfgs, rtr, gage, cma-es, multistart (issue #314) |
| nested group effects | `ess` | ess fits single-level plans only; this plan is group-chain: the local fits inside its search run on the single-level route only (issue #418). The optimizers that fit it: natural-gradient, fisher, euclidean, bfgs, lbfgs, rbfgs, rtr, gage, cma-es, multistart (issue #314) |
| group and occasion effects | `joint-simultaneous` | joint-simultaneous fits single-level plans only; this plan is group- and occasion-level: its joint step carries every subject's random effects as a state of the fit, which a structured plan would extend to every occasion's and group's: not built, since the mode searches it would replace are 12% of an occasion fit's iteration at K = 181 (issue #193). The optimizers that fit it: natural-gradient, fisher, euclidean, bfgs, lbfgs, rbfgs, rtr, gage, cma-es, multistart (issue #314) |
| group and occasion effects | `full-fisher-rao-trust-region` | fit_first_order_gaussian fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group- and occasion-level, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| group and occasion effects | `iterative-two-stage` | fit_iterative_two_stage fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group- and occasion-level, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| group and occasion effects | `saem` | fit_saem fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group- and occasion-level, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| group and occasion effects | `importance-sampling` | evaluate_importance_sampling fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group- and occasion-level, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| group and occasion effects | `importance-em` | fit_importance_em fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group- and occasion-level, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| group and occasion effects | `variational` | fit_variational fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group- and occasion-level, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| group and occasion effects | `nuts`, `metropolis-gibbs` | fit_posterior_sampling fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group- and occasion-level, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| group and occasion effects | `npag` | fit_support_distribution fits single-level plans: its latent state is one vector of effects per subject under one covariance block, with subjects independent; this plan is group- and occasion-level, which mantra_fit::fit_any (`mantra fit`) fits with rtr, its trust-region fitter (issues #52, #81, #185) |
| group and occasion effects | `group-lasso` | group-lasso fits single-level plans only; this plan is group- and occasion-level: its penalized step follows the single-level Laplace objective's gradient over independent subjects under one covariance block (issue #368). The optimizers that fit it: natural-gradient, fisher, euclidean, bfgs, lbfgs, rbfgs, rtr, gage, cma-es, multistart (issue #314) |
| group and occasion effects | `ess` | ess fits single-level plans only; this plan is group- and occasion-level: the local fits inside its search run on the single-level route only (issue #418). The optimizers that fit it: natural-gradient, fisher, euclidean, bfgs, lbfgs, rbfgs, rtr, gage, cma-es, multistart (issue #314) |
| population mixture | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous does not define an information for a population_mixture model (issue #175): a mixture's marginal law is a weighted sum over the classes, and this information is one class's; the observed Laplace Hessian covers the sum |
| population mixture | `variational` | the variational stage (issue #55) does not fit a population_mixture model (issue #175): a subject's class is a second latent variable, so its likelihood is a weighted sum over the classes, and this entry point works on one class's conditional distribution and has no step for the class weights; `rtr` and the other marginal optimizers fit the sum |
| population mixture | `nuts` | nuts does not fit a population_mixture model (issue #175): a subject's class is a second latent variable, so its likelihood is a weighted sum over the classes, and this entry point works on one class's conditional distribution and has no step for the class weights; `rtr` and the other marginal optimizers fit the sum |
| population mixture | `metropolis-gibbs` | metropolis-gibbs does not fit a population_mixture model (issue #175): a subject's class is a second latent variable, so its likelihood is a weighted sum over the classes, and this entry point works on one class's conditional distribution and has no step for the class weights; `rtr` and the other marginal optimizers fit the sum |
| population mixture | `npag` | npag does not fit a population_mixture model (issue #175): a subject's class is a second latent variable, so its likelihood is a weighted sum over the classes, and this entry point works on one class's conditional distribution and has no step for the class weights; `rtr` and the other marginal optimizers fit the sum |
| population mixture | `group-lasso` | the group-lasso optimizer (issue #368) follows one class's Laplace term, and a population mixture's objective is a weighted sum over its classes; `rtr` fits the sum without the penalty |
| FREM, continuous | `joint-simultaneous` | the joint_simultaneous optimizer does not support FREM covariates (issue #212): its joint blocks carry the response effects alone; use rtr (the default) or another single-level optimizer |
| FREM, continuous | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous does not support FREM covariates: it would evaluate the response model without the joint covariate density (issue #212; docs/frem.md lists what does) |
| FREM, continuous | `variational` | the variational stage (issue #55) does not support FREM covariates: it would evaluate the response model without the joint covariate density (issue #212; docs/frem.md lists what does) |
| FREM, continuous | `nuts` | nuts does not support FREM covariates: it would evaluate the response model without the joint covariate density (issue #212; docs/frem.md lists what does) |
| FREM, continuous | `metropolis-gibbs` | metropolis-gibbs does not support FREM covariates: it would evaluate the response model without the joint covariate density (issue #212; docs/frem.md lists what does) |
| FREM, continuous | `npag` | npag does not support FREM covariates: it would evaluate the response model without the joint covariate density (issue #212; docs/frem.md lists what does) |
| FREM, continuous | `group-lasso` | the group-lasso optimizer (issue #368) shrinks covariate coefficients to zero, and a FREM section has none: its covariate effects are covariances of the joint block, read off by conditioning, so removing one is not a coordinate at zero |
| FREM, categorical | `joint-simultaneous` | the joint_simultaneous optimizer does not support FREM covariates (issue #212): its joint blocks carry the response effects alone; use rtr (the default) or another single-level optimizer |
| FREM, categorical | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous does not support FREM covariates: it would evaluate the response model without the joint covariate density (issue #212; docs/frem.md lists what does) |
| FREM, categorical | `iterative-two-stage` | the iterative two-stage stage (issue #307): a FREM model's covariate categories are a mixture whose classes shift the joint mean of the effects and covariates, and the M-step's closed form has one mean for every class; `rtr` fits it |
| FREM, categorical | `saem` | the SAEM reference stage (issue #54): a FREM model's covariate categories are a mixture whose classes shift the joint mean of the effects and covariates, and the M-step's closed form has one mean for every class; `rtr` fits it |
| FREM, categorical | `importance-em` | the importance-sampling EM stage (issue #304): a FREM model's covariate categories are a mixture whose classes shift the joint mean of the effects and covariates, and the M-step's closed form has one mean for every class; `rtr` fits it |
| FREM, categorical | `variational` | the variational stage (issue #55) does not fit a population_mixture model (issue #175): a subject's class is a second latent variable, so its likelihood is a weighted sum over the classes, and this entry point works on one class's conditional distribution and has no step for the class weights; `rtr` and the other marginal optimizers fit the sum |
| FREM, categorical | `nuts` | nuts does not fit a population_mixture model (issue #175): a subject's class is a second latent variable, so its likelihood is a weighted sum over the classes, and this entry point works on one class's conditional distribution and has no step for the class weights; `rtr` and the other marginal optimizers fit the sum |
| FREM, categorical | `metropolis-gibbs` | metropolis-gibbs does not fit a population_mixture model (issue #175): a subject's class is a second latent variable, so its likelihood is a weighted sum over the classes, and this entry point works on one class's conditional distribution and has no step for the class weights; `rtr` and the other marginal optimizers fit the sum |
| FREM, categorical | `npag` | npag does not fit a population_mixture model (issue #175): a subject's class is a second latent variable, so its likelihood is a weighted sum over the classes, and this entry point works on one class's conditional distribution and has no step for the class weights; `rtr` and the other marginal optimizers fit the sum |
| FREM, categorical | `group-lasso` | the group-lasso optimizer (issue #368) shrinks covariate coefficients to zero, and a FREM section has none: its covariate effects are covariances of the joint block, read off by conditioning, so removing one is not a coordinate at zero |
| FREM, ordinal | `joint-simultaneous` | the joint_simultaneous optimizer does not support FREM covariates (issue #212): its joint blocks carry the response effects alone; use rtr (the default) or another single-level optimizer |
| FREM, ordinal | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous does not support FREM covariates: it would evaluate the response model without the joint covariate density (issue #212; docs/frem.md lists what does) |
| FREM, ordinal | `iterative-two-stage` | the iterative two-stage stage (issue #307) covers a FREM plan's continuous baseline covariates under a free joint covariance: an ordinal covariate's latent coordinate is observed as an interval, so its conditional distribution is a truncated Gaussian and the M-step's moments of it have no closed form |
| FREM, ordinal | `saem` | the SAEM reference stage (issue #54) covers a FREM plan's continuous baseline covariates under a free joint covariance: an ordinal covariate's latent coordinate is observed as an interval, so its conditional distribution is a truncated Gaussian and the M-step's moments of it have no closed form |
| FREM, ordinal | `importance-em` | the importance-sampling EM stage (issue #304) covers a FREM plan's continuous baseline covariates under a free joint covariance: an ordinal covariate's latent coordinate is observed as an interval, so its conditional distribution is a truncated Gaussian and the M-step's moments of it have no closed form |
| FREM, ordinal | `variational` | the variational stage (issue #55) does not support FREM covariates: it would evaluate the response model without the joint covariate density (issue #212; docs/frem.md lists what does) |
| FREM, ordinal | `nuts` | nuts does not support FREM covariates: it would evaluate the response model without the joint covariate density (issue #212; docs/frem.md lists what does) |
| FREM, ordinal | `metropolis-gibbs` | metropolis-gibbs does not support FREM covariates: it would evaluate the response model without the joint covariate density (issue #212; docs/frem.md lists what does) |
| FREM, ordinal | `npag` | npag does not support FREM covariates: it would evaluate the response model without the joint covariate density (issue #212; docs/frem.md lists what does) |
| FREM, ordinal | `group-lasso` | the group-lasso optimizer (issue #368) shrinks covariate coefficients to zero, and a FREM section has none: its covariate effects are covariances of the joint block, read off by conditioning, so removing one is not a coordinate at zero |
| residual-error random effect | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous does not support residual-effect random-effect bindings (issue #81 axis 3): it takes a record's variance from the prediction alone, and here a random effect scales it |
| omega read in an expression | `full-fisher-rao-trust-region` | FirstOrderGaussianContinuous does not differentiate through omega/sigma leaves (issue #97): omega[ETA_CL, ETA_CL], omega[ETA_CL, ETA_V], omega[ETA_V, ETA_V] is read by an expression but seeded as a constant here, so its gradient/information would omit d(prediction)/d(omega, sigma). Hold the referenced parameter(s) or evaluate/simulate only |
| omega read in an expression | `iterative-two-stage` | the iterative two-stage stage (issue #307): an expression reads omega[ETA_CL, ETA_CL], omega[ETA_CL, ETA_V], omega[ETA_V, ETA_V] (issue #97), which is estimated; its Omega update is the effects' second moment, which leaves out how the records depend on Omega once the effects are given. Hold the cell, or fit with a marginal optimizer such as `rtr` |
| omega read in an expression | `saem` | the SAEM reference stage (issue #54): an expression reads omega[ETA_CL, ETA_CL], omega[ETA_CL, ETA_V], omega[ETA_V, ETA_V] (issue #97), which is estimated; its Omega update is the effects' second moment, which leaves out how the records depend on Omega once the effects are given. Hold the cell, or fit with a marginal optimizer such as `rtr` |
| omega read in an expression | `importance-em` | the importance-sampling EM stage (issue #304): an expression reads omega[ETA_CL, ETA_CL], omega[ETA_CL, ETA_V], omega[ETA_V, ETA_V] (issue #97), which is estimated; its Omega update is the effects' second moment, which leaves out how the records depend on Omega once the effects are given. Hold the cell, or fit with a marginal optimizer such as `rtr` |
| omega read in an expression | `variational` | the variational stage (issue #55): an expression reads omega[ETA_CL, ETA_CL], omega[ETA_CL, ETA_V], omega[ETA_V, ETA_V] (issue #97), which is estimated; its gradient and its Omega step take the records to depend on Omega through the effects alone. Hold the cell, or fit with a marginal optimizer such as `rtr` |
| omega read in an expression | `nuts` | nuts: an expression reads omega[ETA_CL, ETA_CL], omega[ETA_CL, ETA_V], omega[ETA_V, ETA_V] (issue #97), which is estimated; its gradient and its Omega step take the records to depend on Omega through the effects alone. Hold the cell, or fit with a marginal optimizer such as `rtr` |
| omega read in an expression | `metropolis-gibbs` | metropolis-gibbs: an expression reads omega[ETA_CL, ETA_CL], omega[ETA_CL, ETA_V], omega[ETA_V, ETA_V] (issue #97), which is estimated; its gradient and its Omega step take the records to depend on Omega through the effects alone. Hold the cell, or fit with a marginal optimizer such as `rtr` |
| omega read in an expression | `npag` | npag: an expression reads omega[ETA_CL, ETA_CL], omega[ETA_CL, ETA_V], omega[ETA_V, ETA_V] (issue #97), which is estimated; the stage estimates a discrete distribution of the effects and has no Omega to read. Hold the cell, or fit with a marginal optimizer such as `rtr` |
| model-triggered events | `variational` | the `variational` stage moves each posterior along the derivative of the likelihood at its draws, and with model-triggered events that derivative is not the bound's: it leaves out what the bound gains or loses where an event decision changes between draws (docs/model-events.md); evaluate or sample such a plan with `importance-sampling`, `nuts` or `metropolis-gibbs` |
| no random effect | `full-fisher-rao-trust-region` | the full-fisher-rao-trust-region stage (its law is the Gaussian one of the records linearized in the random effects; `rtr` or any other marginal optimizer fits this model) works over the random effects, and the plan declares none: a model with no random effect has one objective, FixedEffectsLikelihood, the likelihood of its records (issue #389) |
| no random effect | `iterative-two-stage` | the iterative-two-stage stage (its E-step averages over the random effects, which are its missing data; `rtr` or any other marginal optimizer fits this model) works over the random effects, and the plan declares none: a model with no random effect has one objective, FixedEffectsLikelihood, the likelihood of its records (issue #389) |
| no random effect | `saem` | the saem stage (its E-step averages over the random effects, which are its missing data; `rtr` or any other marginal optimizer fits this model) works over the random effects, and the plan declares none: a model with no random effect has one objective, FixedEffectsLikelihood, the likelihood of its records (issue #389) |
| no random effect | `importance-em` | the importance-em stage (its E-step averages over the random effects, which are its missing data; `rtr` or any other marginal optimizer fits this model) works over the random effects, and the plan declares none: a model with no random effect has one objective, FixedEffectsLikelihood, the likelihood of its records (issue #389) |
| no random effect | `variational` | the variational stage (its bound is a Gaussian posterior of each subject's random effects; `rtr` or any other marginal optimizer fits this model) works over the random effects, and the plan declares none: a model with no random effect has one objective, FixedEffectsLikelihood, the likelihood of its records (issue #389) |
| no random effect | `npag` | the npag stage (what it estimates is the distribution of the random effects; `rtr` or any other marginal optimizer fits this model) works over the random effects, and the plan declares none: a model with no random effect has one objective, FixedEffectsLikelihood, the likelihood of its records (issue #389) |
<!-- refusals:end -->

## What holds the results

| Rows | Evidence |
| --- | --- |
| Occasion, group and combined effects, marginal optimizers | `validation/structured_optimizers`: every optimizer that runs reaches `rtr`'s objective |
| Occasion effects, EM stages and importance sampling | `tests/occasion_em_stages.rs`: a normal marginal density written out |
| Lumped occasion effects | the same file: equal to the occasion form step by step, and the sampler's target against an RK4 solution |
| Likelihood families and censored records | `tests/draw_m_step_families.rs` (SAEM and importance-sampling EM recover the estimate of a quadrature), `tests/record_family_consumers.rs` (the two-stage, variational, posterior and NPAG stages against each family's density), `validation/likelihood_library` (marginal optimizers) |
| Hidden Markov likelihood | `tests/hidden_markov_em.rs`: evaluation and one two-stage step; recovery by an EM stage is not shown |
| `time_to_event` | `tests/time_to_event_stages.rs` |
| Population mixture | `validation/population_mixture`, `tests/mixture_em_stages.rs` for the EM stages (a sum of normal densities written out), `tests/importance_mixture.rs` for the evaluation |
| FREM | `validation/frem`, `tests/frem_fit.rs`, `tests/frem_categorical_fit.rs` |
| Model-triggered events | `validation/model_events`, `tests/model_event_stages.rs` |
| Omega read in an expression | `tests/omega_sigma_recovery.rs`; the refusals in `tests/iterative_two_stage.rs` |

Test files are under `crates/mantra-fit/`.
