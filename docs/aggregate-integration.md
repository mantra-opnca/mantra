# Aggregate contributions derived from an individual model

Issue #207 (`gen:G3`, research). This page is the decision record: it fixes the estimand, the
artifacts, the named objective, the methods compared, the hierarchy, the derivative contract and
the exclusions before any of them is tuned. The thresholds are preregistered in
`validation/aggregate_integration/protocol.json`.

**Maturity: research.** Nothing here is promoted. The study's outcome, a go or a no-go for
separately scoped capability issues, is recorded in `validation/aggregate_integration/README.md`;
a negative result is a valid one.

## Commands

```sh
mantra aggregate check    MODEL EVENTS --population POP
mantra aggregate moments  MODEL EVENTS --population POP --request REQ --output moments.json
mantra aggregate evaluate MODEL EVENTS --population POP --request REQ --output evaluation.json
mantra aggregate fit      MODEL EVENTS --population POP --request REQ --output fit.json
mantra aggregate simulate MODEL EVENTS --population POP --seed N --output simulated.events.json
```

`MODEL` is an ordinary individual-level package. `EVENTS` holds the individual records of the
subjects whose data are individual, and one subject per arm whose data are reported means, as
`aggregate_observation` records with a declared `n` (#206). `POP` is a
`mantra.population-description/v1alpha1` and `REQ` a `mantra.aggregation-request/v1alpha1`. The
model is never rewritten: no second, Taylor-corrected model exists at any point.

## 1. The question

Given one individual-level model and a declared description of each arm's population, can MANTRA
derive the arm's aggregate contribution, with its numerical error and distributional assumptions
stated, accurately enough that a fit of reported means recovers what the individual model's
parameters are, and at a cost a fit can pay?

## 2. Names

| Name | What it is |
|:---|:---|
| individual model | The compiled plan of `MODEL`. An arm's individuals are exchangeable draws of covariates and subject-level random effects through it. |
| arm | One reported cohort: a subject of `EVENTS` whose records are `aggregate_observation`s, described by one entry of `POP`. |
| population law `P_s` | The declared joint law of an arm's covariates (and, for a window, its observation times). The subject-level random effects' law is the plan's Omega and is never redeclared. |
| reported-scale moments | `m(z, eta, b) = E[Y | z, eta, b]` and `v(z, eta, b) = Var(Y | z, eta, b)` of the observation model, at covariates `z`, subject effects `eta` and shared effects `b`. |
| integrated moments | `mu_s(b) = E_{P_s, eta}[m]` and `V_s(b) = E[v] + Var[m]`, at shared effects `b`. |
| shared effects `b` | The plan's group-level effects on the arm's path: its study's and its own. |
| `AggregateMomentGaussianNestedQuadrature` | The objective of section 5. A Gaussian law of reported means with integrated moments, the shared effects integrated by nested quadrature. Never `LaplaceContinuous`, and never called a marginal likelihood without the word "approximate" and its two approximations named. |
| particles | The nodes or draws a method evaluates the individual model at. They are numerical, never patients: their count is reported apart from `n`, no likelihood is multiplied over them and none is ever written as a record. |

## 3. The estimand

For one arm with shared effects `b` held, its individuals are conditionally independent draws
`(Z_i, eta_i) ~ P_s x N(0, Omega)`, and each reports `Y_i` with moments `m` and `v`. Then

```text
mu_s(b)  = E[m(Z, eta, b)]
V_s(b)   = E[v(Z, eta, b)] + Var[m(Z, eta, b)]
E[Ybar | b] = mu_s(b),      Var[Ybar | b] = V_s(b) / n
```

**The reported scale.** `m` and `v` are moments of the observation, not of the structural
prediction. For the additive, proportional, combined, power and SD-combined normal kinds they are
the prediction and `ResidualError::variance`. For `log_normal` the engine's variance is on the log
scale, so the reported-scale moments are `pred exp(sigma^2/2)` and
`pred^2 exp(sigma^2) (exp(sigma^2) - 1)`; these are written here, in the research crate, and
checked against the oracle. A `custom`, transformed-both-sides, discrete or time-to-event
likelihood has no declared reported-scale mean and is refused by name.

**Sampling.** `sampling: random_population` is the display above. `sampling: fixed_roster`
conditions on the covariates of the `n` individuals actually enrolled, declared as a weighted
empirical population whose weights are counts over `n`: the mean is the same sum, and the
covariate part of `Var[m]` is removed, since the roster is not redrawn:
`Var[Ybar | b, roster] = (1/n) sum_k w_k (E_eta[v_k] + Var_eta[m_k])`. The choice is declared,
never defaulted.

**Repeated summaries.** An arm's records at several times are summaries of the same cohort only
if the description says `repeated: same_cohort`; then the vector `Ybar = (Ybar_1, ..., Ybar_T)`
has

```text
Cov[Ybar_t, Ybar_u | b] = (1/n) ( Cov[m_t, m_u] + [t = u] E[v_t] )
```

with the covariance over `(Z, eta)` taken jointly, one individual carrying its trajectory through
every time. Residuals are independent across records, as the individual model says. Dropout
(a different `n` by record), an unknown overlap and cohorts that overlap partly are refused: a
description that omits `repeated` on an arm with more than one record is an error.

**Hierarchy.** A plan's group tiers are read as they are declared (#81): `study` alone, or
`study > arm` by `parent`. With `phi` every population parameter and `G_s` the arms and individual
subjects of study `s`,

```text
L_s(phi) = int p(b_s) prod_{a in s} [ int p(b_a) N(Ybar_a; mu_a(b_s, b_a), C_a(b_s, b_a))
                                       prod_{i in a, individual} l_i(b_s, b_a) db_a ] db_s
```

The integral over a shared effect is outside the product of everything that shares it, so
`Var(Ybar) = E_b[V/n] + Var_b[mu]`, whose second term does not vanish with `n`, and the
covariance between a study's arms and between its arms and its individuals come from the
integral and are never added by hand. `l_i` is the individual's integral over its own `eta` at
the shared effects held, by a Gauss-Hermite rule of declared order centred at the individual's
conditional mode. A study with no tier in the plan has no outer integral.

**What it is not.** For a summary `S = T(Y_1..Y_n)`, `p(S | phi)` is not the individual density
at `S`, and `log E[p]` is not `E[log p]`. Only the arithmetic mean is scored here; a reported SD,
median, quartile or adjusted mean is #206's contract and is refused with that issue named.

## 4. The population description

`mantra.population-description/v1alpha1` is an analysis-side artifact: never in a model package,
never in the events. One entry per arm:

- `subject`: the arm's subject id in `EVENTS`. Its dose records and record times are the arm's
  fixed design; its group covariates are its study and arm labels.
- `law`: one of
  - `multivariate_normal`: `covariates`, each with a required `scale` (`identity` or `log`; a mean
    and covariance are on that scale and are never reused across scales), `mean`, and
    `covariance` or `covariance_cholesky`;
  - `empirical`: rows of covariate values with weights that sum to one;
  - `mixture`: weighted components, each one of the two above (how two laws with equal first and
    second moments are told apart);
  - `categorical`: cells of declared levels with probabilities, each with a continuous law of its
    own for the remaining covariates. Cells are enumerated, never sampled.
- `provenance`: `known` or `estimated`. An `estimated` law names what it was fitted from; the
  request then says how its parameters are treated (section 7).
- `sampling`: `random_population` or `fixed_roster` (the latter requires `empirical`).
- `repeated`: `same_cohort`, required where the arm has more than one record.
- `window`, optional, per record: observation times with weights, replacing the record's nominal
  time for that record's individuals. A record with no window is at its nominal time, a fixed
  design input with no adjustment. A window is a law of the observation time alone, under the
  arm's one fixed event history; a window that crosses a dose record is refused.

Every covariate the plan reads must be given by the law (or be the arm's group label); units and
bounds are those the event document declares (#60), a law whose support leaves a declared bound
is refused for `empirical` rows and reported as tail mass for a normal law. A covariate the
events declare as a series is refused: marginal laws at separate times do not define a
trajectory law.

## 5. The objective

`AggregateMomentGaussianNestedQuadrature` is, over studies,

```text
-2 ln L(phi) = -2 sum_s ln L_s(phi)
```

with `L_s` as in section 3, where

1. `N(Ybar_a; mu_a, C_a)` is a **central-limit approximation** of the law of the arm's means: the
   two moments are exact under the declared law up to the integration error of section 6, the
   normal shape is not;
2. `l_i` is an **adaptive Gauss-Hermite rule** over an individual subject's own effects
   (`individual_rule.order`, at least three nodes per effect: the gradient of section 7 holds a
   rule's scale, which the one-node Laplace term does not survive);
3. the integrals over shared effects are Gauss-Hermite rules of declared order in the whitened
   coordinates of each tier's covariance, **centred at the mode of the integrand and scaled by
   its curvature there**, at most two effects per tier. A rule centred on the prior is not
   offered as the default: an arm of a few dozen individuals makes the integrand far narrower
   than the prior of the effect it shares, and sixty prior-centred nodes are then wrong in the
   fourth digit of a study's log-likelihood (`mantra-reference`'s `aggregation` tests hold the
   case). `shared_rule: prior_centred` exists for the comparison. Any centre and scale give a
   valid rule, so a mode search that stalls (an integrand that is itself an integral has its own
   evaluation error) places the rule where it stopped; an integrand with no curvature to scale a
   rule by fails its study by name, and the study stays in the denominator. A search starts where
   the last search of the same rule ended, which changes no result's meaning and is the same at
   every thread count, since a study is searched by one worker.

A study with no individual subjects and no tier is the product of its arms' Gaussian terms; data
with no arms at all are refused, since that is a `mantra fit`.

## 6. Methods

Each computes the same `mu`, `C` under the same law, and is named in every report.

| Method | What it does | Claim |
|:---|:---|:---|
| `plug_in` | `m` at the law's mean and `eta = 0`; `C = v/n` there. | Comparator: what `sample_size_scaled` scores. |
| `taylor_first` | Mean as `plug_in`; variance adds `J Sigma J^T`. | Comparator. |
| `taylor_second` | Mean adds `1/2 tr(H Sigma)` over `(z, eta)` jointly with the full covariance, mixed terms included; variance to the same order. | Comparator (Ravva, Karlsson and French 2014). Exact for a quadratic. |
| `analytical` | A structural proof on the typed graph that the composed observable is a polynomial of degree at most two in `(z, eta)`, or the exponential of an affine function of jointly normal `(z, eta)`; then the closed form. | Exact under the law; refused by name where the proof fails. A rule that covers one parameter expression inside nonlinear dynamics does not apply. |
| `gauss_hermite` | A tensor rule over the continuous dimensions, categorical cells and empirical rows summed apart. Error read by doubling the order. | Refused past a declared node budget. |
| `rqmc` | Owen-scrambled Sobol' points through the normal quantile, residual moments analytical at each point. The scramble is fixed through a fit; independent scrambles give the error. | An unbiased moment estimate; not an unbiased log-likelihood. At most 20 continuous dimensions. |
| `control_variate` | The second-order Taylor polynomial integrated in closed form plus the `rqmc` mean of the remainder `m - q`. | An identity where the terms exist; reported with its variance ratio against `rqmc`. |

The integration error is reported with the moments: for `gauss_hermite` the change on doubling
the order, for `rqmc` and `control_variate` the standard deviation over independent scrambles,
which is the error of the one scramble a result uses and not the smaller error of their mean.

## 7. Derivatives

The objective's score is exact for the rule used: the nodes are fixed functions of fixed standard
normal points, so the gradient differentiates the same finite sum.

- **Fixed effects and residual scales**: the engine's joint sensitivities at each particle.
- **Omega**: `eta = B(c) w` with `w` the fixed points (`MovingBasis`), so an Omega coordinate
  moves the particles; no score-function estimator.
- **Group covariances**: the same, through the outer rule's nodes.
- **An estimated law's parameters**: `z = g(mean + L u)`, so they need `dm/dz`. The engine
  carried no derivative in a covariate; `ExecutableModelPlan::with_covariate_coordinates` makes
  chosen time-invariant numeric covariates trailing fixed coordinates, exact at every order the
  kernels already carry. `estimated_law: plug_in` holds the law's parameters at their declared
  values and says so (a declared approximation, not population truth); `estimated_law:
  coordinates` adds them to the fit, informed by the outcome means alone unless the description
  also carries the reported covariate summaries, which are then scored by their own normal
  sampling law under the same `n`.
- **Not differentiated**: a window's times and weights, categorical probabilities and empirical
  weights (declared constants); a law with moving support; a model with nonsmooth nodes in a
  covariate is refused for `taylor_*` and `control_variate` and its gradient in a law parameter
  refused.

The fit steps by `rtr_core` on the objective with every rule over shared and individual effects
re-centred at each point. Its gradient holds each rule's scale and follows its centre: an
integral does not depend on where its rule is placed, so holding a rule is right up to the
derivative of the rule's own error, and the centre's movement is added because that error is not
small where an integrand is sharp and its mode moves by many of its own widths (rich individual
data: holding the centre as well left the gradient wrong by 0.06 at five nodes per effect, and
following it, by 0.003). The centre's derivative is the implicit function's, its cross
derivative read by central differences in the latent variable of the exact gradient. Following
the scale would need the model's third derivatives and is not done; what that costs is measured
at every estimate and reported (`gradient_consistency`: the gradient against central differences
of the re-centred objective). The Hessian model is the gradient's central difference at the
start, updated by symmetric rank-one steps from the accepted points (a differenced Hessian costs
two gradients a coordinate, and a gradient is every integral of the objective); the reported
covariance is the inverse of the gradient's central difference at the estimate: the inverse
observed Hessian of this named objective, never qualified. A stop the trust region does not call converged is converged where
the Newton decrement is within `decrement_tolerance` (default `1e-5` nats), read every six iterations.

The Taylor baselines and the control variate have no exact gradient here (theirs would need the
model's third derivatives): their gradient is the value's central difference, and every report
says which it was (`gradient: exact | central_differences`).

A request may hold coordinates at their starting values (`fit.held`, by the names `aggregate
check` lists). Arm means alone do not separate a subject-level variance from the residual
variance where the model is close to linear in the effect, and such a fit is run with those
variances held and says so: each held coordinate is tagged in the result and has no standard
error.

A covariate the model reads must have a value on every subject (`forbidden` missingness, #60), an
arm's subject included. An arm's own record of a covariate its law gives carries the arm's
reported typical value; the law replaces it, and the plug-in baseline reads it.

## 8. Assessment and gates

`validation/aggregate_integration/protocol.json` holds the numbers. In outline:

- **Accuracy** of each method against the independent oracle on declared cases: affine and
  quadratic, exponential-normal, correlated nonlinear covariates, lognormal variability, two laws
  with equal first and second moments, degenerate laws, the `n -> infinity` floor of a shared
  effect, repeated summaries.
- **Derivatives** against the oracle's, law parameters included.
- **Reproducibility**: bitwise thread invariance; independent scrambles within the reported error.
- **Recovery**: simulation-estimation from an independent generator; full individual data as the
  benchmark, mixed and aggregate-only fits against it and against the comparators; coverage of
  the named metric's intervals; every failed fit in its denominator.
- **Cost**: time and memory by method and budget.

**Decision.** `go` (every gate passes; capability issues are opened for the production path),
`research_only` (the operator is correct but a recovery, coverage or cost limit is not met; the
command stays a research command), or `no_go` (an accuracy or derivative gate fails).

**Outcome (held-out run, `validation/aggregate_integration/README.md`): `research_only`.** Every
accuracy, hierarchy, window and thread gate passed. Seventeen estimation gates did not: fits
stopped at their iteration budget in 12.5% to 25% of replicates in five cells, the 95% intervals
of the baseline covered 0.79 to 0.83 in four, the integrated fit of arm means was no more accurate
than the plug-in where between-subject variability is moderate (and 0.59 of its RMSE in `EMAX`
where it is high), and arm means alone barely inform a covariate coefficient. `mantra aggregate`
stays a research command; nothing reads it from `mantra fit`.

Before a second look (one follow-up issue holds these):

- the fit's cost and convergence: every evaluation nests a study search, an arm search and each
  individual's rule, the gradient's curvature is differenced, and a fit of arm means takes about a
  minute where the plug-in takes five seconds;
- intervals with few studies: the covariance is an inverse curvature at the estimate, and with
  six studies the study tier's variance is itself poorly known;
- a reported dispersion as data beside the mean, which is what would let arm means identify the
  residual scale and the subject-level variances that every fit here holds;
- the `analytical` method's structural proof, which was not built.

## 9. What is not claimed

- No exact inference from insufficient summaries: aggregation loses information and a full-data
  fit is a benchmark, not a target.
- No identification beyond the declared law: a mean and SD of a covariate do not identify
  `E[m(Z)]`; tails, skewness, correlations and interactions are the declaration's.
- No remedy for ecological confounding, unmeasured modifiers, lack of overlap, selection or
  dropout. Accurate integration separates nonlinear averaging error from those; it removes none.
- No NONMEM or FOCEI compatibility, no agreement with multinma beyond the integration of one
  overlapping regression fixture.
- No general symbolic integrator. The prototype's `analytical` method refuses every model by name
  ("no closed form is proved for this model"): the structural proof of the two shapes in section
  6 was not built, and the closed forms are held only by the oracle. It is a follow-up.

## 10. Refused by name

Occasion- and period-level plans, FREM, model events, population mixtures, `iov_lumped`; a
`custom`, transformed, discrete, time-to-event, lagged or hidden-Markov likelihood on an arm's
endpoint; censored aggregate records and any summary but the mean (#206); a series covariate; an
arm with several records and no `repeated`; a window across a dose; a shared tier of more than
two effects; `rqmc` past 20 dimensions; an arm and an individual subject that are the same
participants (declared by `derived_from`, since the summaries and the records would be counted
twice).

## 11. Rejected alternatives

- **Pseudo-individuals.** Fitting the particles as if they were patients multiplies likelihoods
  over numerical points and makes the answer depend on the budget.
- **A second model.** Emitting a Taylor-corrected package would put a numerical policy and a
  population in a model artifact.
- **A score-function gradient** for law parameters: unbiased, but its variance grows with the
  dimension where the reparameterized sum is exact for the rule.
- **A prior-centred outer rule** as the default: see section 5.
