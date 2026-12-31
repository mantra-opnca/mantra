# Variational EM (issues #55, #177), research

`--optimizer variational --population-objective gaussian-variational-bound
--variational-request RULES.json` (`mantra_fit::fit_variational`, `FitConfig::variational`,
`mantra fit-pipeline`). A research stage: opt-in, never the production estimator, never
authoritative in a pipeline, with no uncertainty of its own.

## The objective

Each subject has a Gaussian posterior `q_i = N(m_i, S_i)` on the latent vector `w`, whose prior is
`N(0, I)` (`eta = B(c) w`, the moving basis every single-level closure uses). The stage minimizes

```text
F(theta, q) = sum_i { E_q[ -ln p(y_i | theta, B(c) w) ] + KL(q_i || N(0, I)) }
```

the negative evidence lower bound, named `GaussianVariationalBound`. Every normalizing constant is
kept, so `F` is an upper bound on the marginal negative log-likelihood, and `F` minus that value is
the summed divergence of the posteriors from the conditional distributions. It is never called a
marginal likelihood, and it is not compared with a `LaplaceContinuous` value: score both points
with one `importance-sampling` evaluation.

Under a population prior ([`population-priors.md`](population-priors.md)) the stage minimizes
`map(GaussianVariationalBound)`: the prior's negative log density is added once, and
`population_prior` holds both parts. The closed-form Omega and mean update does not read the prior,
so it is kept only where it also lowers the sum.

The divergence is exact. The expectation is taken over reparameterized draws, `w = m + A e`.

## Five separate choices

| Choice | Field | Values |
| --- | --- | --- |
| Target | `population_objective` | `gaussian-variational-bound` |
| Posterior family | `family` | `mean_field`; `low_rank` with a `rank`; `structured` (full covariance by its Cholesky factor) |
| Schedule | `schedule` | `joint`; `alternating`; `profiled` |
| Optimizer and geometry | `schedule.optimizer`, `posterior_optimizer`, `population_optimizer` | L-BFGS, Adam, natural gradient |
| Gradient route | runtime policy | `forward`, `network_reverse`, `checkpointed_adjoint` (`--ode-gradient`); reported as `gradient_route`. `--device cuda` takes `checkpointed_adjoint` on an explicit pair (#484), with the same result. The first derivatives are all it reads, so the ODE method is `--generic-ode-solver-first-order` |

- **`joint`** moves the shared parameters and every posterior at once: `lbfgs`, `adam` or
  `natural_gradient_adam`.
- **`alternating`** refreshes every posterior by at most `posterior_steps` steps, then takes
  `population_steps` steps of the shared parameters. With `closed_form` the M-step of
  [`iterative-two-stage.md`](iterative-two-stage.md) first moves Omega and the mu-referenced
  parameters to their conditional optimum. The posteriors move with it, so the law of every
  individual parameter stays as it was. The step is kept only where it lowers the bound.
- **`profiled`** (the default) descends `min_q F(theta, q)`: every trial point's posteriors are
  optimized first, so the gradient is the profile's by the envelope theorem.

`draw_rule: fixed` (the default) uses the same noise at every iteration, in antithetic pairs whose
second moment is the identity exactly. The bound is then a smooth function with a gradient test,
and exact where the observation term is quadratic in `w`. It needs `draws` of at least twice the
noise dimension. `fresh` draws new noise at every iteration and is read only by Adam.

The natural gradient is the exact Fisher step in the posterior's own moving chart (`m + C d`,
`C (I + Y)`), so its stationary points are the ordinary gradient's. It is not defined here for
`low_rank`, which is refused by name.

### One evaluation a step

With fresh draws each Adam step is evaluated twice by default: at the new point on the draws the
step was taken from, which shows that the point can be evaluated, and again on the next iteration's
draws, which gives the next gradient. `step_check: next_draws` (`--variational-step-check
next-draws`, issue #484) leaves the first out, so a run of `N` steps takes `N + 1` evaluations of
the population in place of `2 N`. It is defined for the `joint` schedule with `adam` on `fresh`
draws and no encoder, and any other request that names it is refused by name. The default is
`same_draws`, and its results do not name the setting.

- **The path.** Where every evaluation succeeds the steps are the default's, to the bit.
- **A failed evaluation** is met one iteration later. The step is then checked on the draws it was
  taken from. If it fails there it is halved from the last good point, as by default; if not, the
  new draw set is the one that failed, and it is counted and replaced. Only a step that fails on its
  own draws and succeeds on the next is treated differently: by default it is halved, here it is
  kept.
- **The last step** is evaluated on one more set of draws, so the reported point has always been
  evaluated. Where no halving gives a point that can be, the run stops on `failed_evaluation` at the
  last good one.
- **The trace** reads each new point on draws its step did not see (`on_next_draws`), and so does
  `training_objective`. They are not comparable with a default run's. The closing estimate,
  `objective`, is the same for the same point.

## Amortized posteriors (VAE and EB-VAE)

With `amortization` declared, no subject has posterior parameters of its own: one encoder reads a
subject's records and gives them, and Adam moves the encoder's weights and the shared parameters
together. The objective is named `AmortizedGaussianVariationalBound`. It is the same bound, held
to posteriors one function can give, so it is looser. The run needs the `joint` schedule with
`adam` and `posterior_start: prior`, ends on its budget and is never `converged`.

The encoder is inference machinery and never part of a package. The package is the decoder and
holds the population law:

- **EB-VAE**: Omega and the covariate models (a network included) are estimated.
- **Fixed-prior VAE**: the same package with Omega held (`--held-request`).

| Field | Meaning |
| --- | --- |
| `encoder` | `width`, `hidden`, `heads`, `layers`; the default has about 33,000 weights |
| `observation_input` | `raw`; `typical_ratio`, the value over the subject's prediction at zero random effects, refused by name where that is zero; `typical_difference`, their difference over its root mean square; `typical_standardized`, their difference over the record's own standard deviation there; `population_whitened`, the subject's differences whitened by the first-order marginal law (issue #488) |
| `reads_doses` | whether each dose is a token too |
| `covariates` | numeric baseline covariates the output heads read |
| `initial_sd` | the posterior every subject starts near, in prior standard deviations |
| `adam` | the rate of the encoder's weights |
| `batch_subjects` | subjects per step; the batch's bound is scaled to the population |
| `pretraining_iterations` | steps of the fixed effects alone on the likelihood at zero random effects; the typical predictions are frozen after them |
| `warmup_iterations` | first steps of the encoder, which hold the residual parameters and Omega |
| `gap_steps` | posterior steps per subject that measure `amortization_gap`; zero for none |
| `start` | a trained encoder to go on from, or to read |
| `read_only`, `verification`, `forecast` | a frozen read and what goes with it, below |

**The warm-up matters.** If the variances are free before the encoder has learned to read an
effect, the residual scale takes that effect's variance, Omega gives it up, and the run ends there.
On the linear-Gaussian test model without a warm-up, two of four seeds ended 27 units above the
optimum; with 300 steps one of six did. A run in which some effect's posteriors stay near the prior
says so in `boundary_diagnostics`. Run several seeds.

**New subjects.** `amortized_encoder` in the result holds everything a reading needs. Declare it as
`start` with `read_only: true`, `iterations: 0`, `pretraining_iterations: 0` and `gap_steps: 0`, on the
fitted package, and the result has the new subjects' posteriors and no parameter moves. Any number of subjects can be read, one
included. A run that moves parameters needs at least as many subjects as Omega has coordinates where
Omega has a free covariance; a diagonal one is accepted at any size, since each variance is estimated
from every subject.

**The gap.** `amortization_gap` is what each subject's bound gains when its posterior is searched on
its own from the encoder's, on a matched set of draws. The family's own error is not in it.

### Frozen read (issue #488)

A frozen read is the encoder's pass and nothing else: no bound is evaluated, no posterior is searched
and no parameter moves, so the result has no `objective`. It is made by the same command and request:

```sh
mantra fit fitted.model.json new.events.json --no-uncertainty \
  --population-objective gaussian-variational-bound --optimizer variational \
  --variational-request read.request.json
```

The R package's `mantra_fit` takes the same request by its `variational_request` argument; there is no
flag of its own. `frozen_read` in the result names what the encoder was trained on (`binding`), and lists
a subject that could not be read, with its reason, in `failures`.

- **`verification`** checks each posterior at the fitted package, and names and costs each check.
  `refinement_steps` searches the posterior on from the encoder's and reports what the bound gains.
  `importance_draws` weights draws of the encoder's posterior, widened by `proposal_scale`, by the exact
  joint density. A subject is `qualified` where the effective sample size and the largest weight's share
  are inside the declared limits, and is overconfident where the weighted draws are wider than the
  encoder's posterior by more than `maximum_posterior_sd_ratio`. `escalation` lists the subjects to
  infer individually. Nothing is replaced: the posteriors reported stay the encoder's.
- **What the check can miss.** The weights only see where the draws fall. An encoder much narrower than
  the exact posterior first shows as a low effective sample size or one large weight, and its reported
  ratio is then too small. Read the qualification before the ratio.
- **`forecast`** reads each subject's records up to `prediction_time` alone, pushes draws of that
  posterior through the shared simulator to its later records, and reports the latent and observation
  bands at `level` with their coverage. The later records are never read by the encoder.

`typical_standardized` and `population_whitened` have a fixed scale of one, so they read nothing from the
training set but the frozen typical point. Both refuse a censored record and a record whose law has no
variance; `population_whitened` is defined for the built-in Gaussian families. A feature normalized over
the batch it is read in is no function of one subject, so none is offered.

## What it reports

`objective` is the bound at the reported point on `evaluation_draws` draws no step read, with its
standard error; `training_objective` is the bound on the run's own draws. Each subject's posterior,
its term and that term's error are in `posteriors`, and `iterations` has both gradient norms and
the refused trial points.

`converged` is true only for `stationary`: both gradients below `gradient_tolerance` on fixed
draws. `budget`, `no_decrease` and `failed_evaluation` are not convergence, and an Adam run on
fresh draws always ends on its budget. A trial point where any draw cannot be evaluated is refused
and counted, never averaged without that draw. With `fresh` draws the accepted point is also
evaluated on each iteration's new set, and a set with a draw that cannot be evaluated is counted in
`failed_draw_sets` and replaced whole, up to ten sets, before the run stops on `failed_evaluation`
(at the start, before it is refused). The steps then follow the bound over the draws that can be
evaluated, which a boundary diagnostic says. The closing estimate replaces nothing: where one of its
draws fails, the fit is kept with no `objective`, and `closing_failures` names each subject and how
many of its draws failed. A subject with no conditional Gaussian to start from
starts at the prior and is named in `prior_started_subjects`.

## What a posterior step costs

A posterior's own steps hold the shared parameters, so they need the gradient over the random
effects alone. Where a `generic_ode` is integrated and that pass carries fewer derivative columns
than the joint gradient (`q (q + 3) / 2` for `q` random effects, against `q` plus the fixed effects),
the steps take it, and the joint gradient is evaluated once at the posterior they end on. The choice
is made from the plan and the solver policy, never from a solve. The two agree to the solver's
tolerance, not to their bits. `gradient_route` names the pass that gave the shared parameters'
gradient.

Under the default implicit stepper the steps of a neural ODE are dominated by the solve. For a
non-stiff model declare an explicit pair at every order and the checkpointed adjoint
(`--ode-gradient checkpointed_adjoint`), as `docs/neural-networks.md` ("Choosing a stepper for a
neural ODE") describes.

## What to expect of a schedule

With rich data a subject's posterior is much narrower than the prior, and in `w` its mean moves
whenever a population mean does. At fixed posteriors a population mean can move by about a posterior
standard deviation, as in EM. On the linear-Gaussian test model (12 subjects) `profiled` was
stationary in under 30 iterations and `alternating` with the closed form in 57, while `joint` with
L-BFGS took 903 and `alternating` by gradient alone 1380. All reach the same point.

## Occasion effects

A plan with occasion effects, or with lumped ones (`iov_lumped`), is taken since issue #494. An
occasion plan runs in its single-level form, an effect per occasion with one shared covariance, as
the EM stages run it (`docs/saem.md`), and `single_level_form` in the result says so. The model, the
population coordinates and their names, and a population prior on the occasion covariance are the
package's own; the posteriors name an effect per occasion, and one a subject does not have keeps its
prior. Where effects share a covariance by `same`, `B(c)` is not the plan's lower factor `L`. The
result still gives every posterior on `z = L^-1 eta`. On a linear-Gaussian model with occasion slopes
the structured bound is the exact marginal and both schedules tested reach its maximum
(`crates/mantra-fit/tests/occasion_em_stages.rs`).

A plan with group effects is taken in the same way, a group as one unit with one joint posterior over
its members' effects and its own (`docs/saem.md` "Scope").

## FREM, mixtures and records that read Omega (issue #494)

These plans are taken too. A subject's data at `w` are then more than its records' term:
- on a FREM plan, the density of its observed covariates given `w` is added;
- under a population mixture, the classes are summed out at each draw,
  $-\ln \sum_k \pi_k \exp(-\mathrm{obs}_k(w))$, over the classes the subject can be of. The posterior is
  one Gaussian for the whole subject, not one a class, so the bound is looser where two classes read a
  subject differently. The fitted class weights are coordinates like any other;
- where an expression reads a free `omega` cell, the read's derivative is part of Omega's gradient.

The closed-form Omega step takes Omega to act through the effects' second moment alone, which none of
these plans does. The `alternating` schedule leaves it out there, whatever `closed_form` says, and its
population steps move Omega. That is slower, and with few `posterior_steps` it can move the
population away from an optimum before the posteriors catch up; `profiled` is the better choice.

On a linear-Gaussian model with Gaussian covariates the structured bound is the exact joint marginal
and both schedules reach its maximum (`crates/mantra-fit/tests/frem_fit.rs`). On the other plans the
two schedules are held to one point (`crates/mantra-fit/tests/variational_layers.rs`).

## Refused

A held occasion, period or group covariance, a plan
with no random effect, and uncertainty options. Each is refused by name. So are model-triggered
events: the step follows the derivative of the likelihood at the draws, which leaves out what the
bound gains or loses where an event decision changes between draws.

Discrete, mixed, lagged, hidden-Markov, time-to-event and censored records are taken since issue
#308, and process noise with an exact Kalman law since #494 (`tests/process_noise_stages.rs`). `tests/record_family_consumers.rs` holds the bound just above each family's exact marginal by
quadrature: it is never below it by more than its Monte Carlo error, and within 0.05 nats a subject
of it on fixtures whose posteriors are close to Gaussian.

## Evidence

`validation/neural_inference/` compares the stage with joint and alternating Laplace, importance EM
and the amortized form on a neural ODE with a known truth and on theophylline, every arm scored by
one importance-sampling evaluation: no arm met the predeclared gain rule over joint Laplace, the
bounds matched its held-out score at about ten times its processor time, and the encoder arms'
held-out score depended on their training length.

The same page compares the encoder's inputs, read frozen on new subjects against exact posteriors
(issue #488). The predeclared rule named `population_whitened` and `raw` over `typical_difference` for
new subjects of the training design. No input was calibrated there, and every input failed under other
doses and sampling times and on histories cut at a prediction time. Read a new design only with
`verification`, and infer the subjects it escalates individually.

`crates/mantra-fit/tests/variational.rs`: on a linear-Gaussian model the structured bound's minimum
is the exact maximum-likelihood estimate, its value the exact marginal value and its posteriors the
exact conditional distributions (oracles in `mantra-reference`); the mean-field gap is its closed
form; every schedule reaches one point; the result is the same bits at 1, 2 and 8 threads.

`crates/mantra-fit/tests/amortized_variational.rs`: on the same model the amortized run reaches the
exact optimum, its bound is the exact marginal value plus the measured gap, its posterior means are
the exact ones, and batches give the same bits at any thread count. The encoder's weight gradient
is held to central differences of the network.
