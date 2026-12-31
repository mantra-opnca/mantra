# SAEM, importance sampling and the Louis information (issue #54)

Three opt-in reference pathways for single-level plans:

- the **SAEM reference stage** (`--optimizer saem --population-objective
  stochastic-approximation-em`, `mantra fit-pipeline`), a stochastic-approximation EM whose M-step
  is the shared one of [`iterative-two-stage.md`](iterative-two-stage.md);
- the **importance-sampling evaluation** (`--optimizer importance-sampling --population-objective
  importance-sampling-continuous`), a Monte Carlo estimate of the exact marginal likelihood at a
  point, which moves no parameter and is what follows a SAEM stage in a pipeline;
- the **Louis information** (`mantra information --kind complete_data_louis`, and the opt-in
  uncertainty metric `complete_data_louis_information`), the observed information of the exact
  marginal likelihood by Louis' identity.

None is the production estimator or the production curvature. They exist to audit
`LaplaceContinuous` where a conditional distribution is far from Gaussian: none uses a Laplace
approximation in what it reports. None is exact either. All are Monte Carlo estimates and say so:
every result carries its seed, its chain and draw counts, its diagnostics and its Monte Carlo
error, and none qualifies an uncertainty report. No compatibility with another tool's SAEM,
importance sampling or information matrix is claimed.

## 1. The conditional sampler

`mantra_engine::conditional_sampler`. A chain's state is the whitened vector `z`, `eta = L z` with
`L L^T = Omega`, so the target's negative log density is `obs(L z) + 0.5 z'z`: the observation
term of the conditional objective and an identity prior, never `Omega^-1` (issue #280).

One sweep runs three Metropolis-Hastings kernels in a fixed order, each a declared number of
times:

| kernel | proposal | log acceptance ratio |
|---|---|---|
| `prior_independence` | `z' ~ N(0, I)` | `obs(z) - obs(z')` |
| `random_walk` | `z' = z + s xi`, all coordinates | `obs(z) - obs(z') + 0.5 (z'z - z''z')` |
| `coordinate_walk` | `z'_j = z_j + s_j xi`, one coordinate at a time | the same, in one coordinate |

The scales `s` and `s_j` are in prior standard deviations. They adapt toward a declared acceptance
rate (default 0.4) by a Robbins-Monro step of gain `1/sqrt(n)` on their logarithm, and only while
the caller says so: a chain whose scales still move has no fixed stationary distribution. The SAEM
stage adapts during its declared `adaptation_iterations`; the Louis operator adapts during its
burn-in and freezes the scales for every kept draw.

**Failures.** A proposal whose evaluation fails numerically (a solver failure, a parameter the
model has no prediction at) is not a draw of zero density. It is counted in its kernel's `failed`,
its first message is kept and reported per subject, and the chain stays where it is. A proposal
whose density is zero is an ordinary rejection. A subject whose chain cannot be started, or whose
state has no density after an M-step, is a failed subject by name.

**Reproducibility.** Every draw of a sweep comes from a stream keyed by `(seed, run, iteration,
subject, chain, kernel)` (`KeyedRng`). A chain is a pure function of its key and its starting
state; a subject's chain reads nothing another subject wrote; a scale is moved by its own chain's
history alone. Section 5 states what follows.

## 2. The SAEM stage

`mantra_fit::saem`, entry point `fit_saem`, rules `SaemPolicy` (`FitConfig::saem`,
`--saem-request`). Per iteration `k`, from the model `psi_{k-1}`:

1. **E-step.** Every chain of every subject is swept `sweeps_per_iteration` times at `psi_{k-1}`.
   `initial_sweeps` (none by default) adds sweeps at the start's parameters before the first
   iteration's own, so that the first M-step does not read chains still near their common start.
   nlmixr2 runs its first iteration's kernels 20 times, which is 19 here.
   Each chain's state is one `LatentPoint` of weight `1 / chains`, `covariance: None`.
2. **Stochastic approximation.** The states' moments (`SufficientStatistics::accumulate`) are
   blended into the running statistics, `S_k = (1 - gamma_k) S_{k-1} + gamma_k S(states_k)`
   (`blend`, which first re-expresses the running statistics in the current factor's basis). The
   step size is one during `burn_in_iterations` and `j^-step_exponent` at the `j`-th of
   `accumulation_iterations` (`step_exponent` in `(0.5, 1]`, default 0.7; see "Schedules").
3. **M-step.** The shared closed form on `S_k`: mu-referenced population parameters by GLS, Omega
   through its factor, a population prior's conjugate and penalized updates where one is declared
   (the stage is then a MAP-SAEM). Every other parameter by the shared
   `ConditionalGaussianMomentSurrogate`, which for draws is the Monte Carlo EM objective, taken
   over the **retained** states: each iteration's states carry the weight the same recursion gives
   them, so the surrogate's argument is `Q_k = (1 - gamma_k) Q_{k-1} + gamma_k Q^_k` exactly.
4. **Carrying.** The closed form moves each subject's effects by `z -> z - d_i` so that every
   individual parameter stays where its chain found it. The running statistics take the same
   shift (`SufficientStatistics::shifted`), so do the retained states and the chains, and the
   chains are then re-expressed in the new factor and re-evaluated at the new model.

`retained_iterations` bounds how many iterations the surrogate keeps. The default keeps the whole
averaging phase, which is the stochastic-approximation average with nothing dropped. A smaller
number bounds each M-step's cost (one second-order pass per retained state per surrogate
evaluation) at the price of a noise floor: the surrogate's parameters are then a moving average
over that many iterations. The weight dropped at the cap is in the trace (`dropped_weight`) and the
rest is renormalized.

Where every parameter left to the surrogate is a residual one, the predictions do not move with it.
Each draw's are then taken once, by the value pass, and held with its retained state; an evaluation
of the surrogate differentiates the records alone (`mantra_engine::residual_term`, issue #448) and
solves nothing. This is the usual case of a fully mu-referenced model, and the only affordable one
with many random effects: the second-order pass takes every pair of fixed and random effects.
A plan whose likelihood reads more than the prediction (a state, a clock, a hidden chain, process
noise, a residual scale with its own effect) and any parameter the closed form does not move take
the pass below. The importance-sampling EM and nonparametric stages share both. On an integrated
model the held predictions are the value solve's and not the second-order solve's, so an estimate
moves within the solver's tolerance against the pass below; on a closed form it moves by rounding.
A structural parameter with no random effect is what keeps a model on the pass below, and there the
M-step can be most of the stage's time.

That pass differentiates each record in the coordinates the surrogate moves, and in no other
(`mantra_engine::moved_pass`, issue #480): the latent vector is held, and so is every fixed effect
the closed form has already moved. Each entry is the joint pass's own to the last bit. A `generic_ode`
model that is integrated takes it under the second-order methods `tsit45_jet`, `vern7_jet` and
`rodas4_jet`, whose steps are decided by the state's value; under every other method, the default
`auto` included, the steps depend on which derivatives are carried, and the joint pass over every
fixed and random effect stays. So does it for a hidden chain, process noise, lumped occasions and a
residual parameter read by the structural model.

**A residual scale near zero** (issue #448). Where a scale `s` is one part of a record's variance, as
the proportional part of a combined error is, the surrogate near `s = 0` is `Q_0 + k s^2`. Its
derivatives in the chart's `ln s` vanish with `s^2`, so a gradient test passes there even where a
larger scale fits better, and a scale one iteration's draws had sent to zero never came back. Each
M-step therefore starts by asking the surrogate itself: where both derivatives are negative, zero is
no minimizer, and the scale climbs, never past the minimizer, before the trust region runs. Where
zero is the minimizer the first derivative is positive and the scale stays there. The importance-EM,
two-stage and nonparametric stages share this step; importance EM's `first_order` maximization,
which reads no curvature, does not take it.

For other draws the surrogate reads the observation term's second-order pass alone
(`observation_nll_joint_gradient_hessian`): the fourth-order pass the iterative two-stage stage
needs for its spread term is not taken, which is most of the stage's cost saved (a factor of six
on the linear-Gaussian study).

### Schedules

The defaults are 100 burn-in and 200 averaging iterations, two chains per subject, and a step
exponent of 0.7, not the textbook 1. `validation/saem/README.md` ("Schedules") is the measurement:

- During the burn-in the iterates are those of stochastic EM. They are unbiased (their time
  average is the maximum-likelihood estimate to within its noise) but they wander, by a few tenths
  of a standard error with two chains, and consecutive iterates are strongly correlated where EM
  itself converges slowly (a lag-one autocorrelation near 0.9 on the study's model).
- The averaging phase starts from wherever the burn-in ended. With step `1/k` the offset it
  starts with decays only as `k^-(1 - rate)`; with `k^-0.7` it decays geometrically. At 200
  averaging iterations with two chains the stage is 0.09 standard errors (root mean square, mean
  over twelve seeds) from the quadrature fit at 0.7 against 0.16 at 1, and its worst seed 0.20
  against 0.44.
- More chains shrink the wander: eight chains halve it, and bring the stage to 0.05 to 0.07
  standard errors at any of the three exponents.
- The stage's own test is strict: it almost never reports `stationary` at these budgets, and it
  is right not to.

**Annealing** (`annealing: {"iterations": 225, "factor": 0.95}`, none by default) holds a floor
under the variances early in the burn-in. In its first `iterations` iterations an M-step may not
take a free variance below `factor` times its present value; the row of the Omega factor is scaled
up to the floor, so every correlation stays the M-step's own. A variance that starts too small for
the data, or falls while the population parameters are still far off, otherwise shrinks the
proposals with it and the chains stop exploring. It acts within the burn-in only, so the averaging
phase averages iterates of plain SAEM, and each iteration records how many variances it raised
(`annealed_variances`). A variance no chain has moved yet, whose moment is exactly zero because every
chain starts at the prior mean, takes the floor too, with no correlation; without annealing the
step is refused by name. The rule and the factor are those of nlmixr2's SAEM on a diagonal Omega;
nlmixr2 also holds correlations at zero for the period, which this does not. A held covariance cell
beside it is refused by name.

The stage does not read `FitConfig::max_iterations`: its two phase lengths are its budget. A
burn-in and an averaging phase also run as two `fit-pipeline` stages (the first with
`accumulation_iterations: 0`, the second with `burn_in_iterations: 0`), the second starting from
the first's model and latent seed.

### What it reports

- `iterations`: per iteration its phase, step size, the chart coordinates it started from, what
  every kernel proposed and accepted, the closed form's moves, the surrogate before and after, the
  retained count and dropped weight, the chart-unit change, and a refusal with its named failed
  subjects where there was one.
- `chains`: totals per kernel, the range of adapted scales, and every subject with a failed
  proposal.
- `objective`: the declared evaluator (`LaplaceContinuous`) **once**, at the last iterate, with
  its conditional-Hessian audit, block evaluations and objective decomposition. The stage computes
  no marginal likelihood of its own; the importance-sampling evaluation of section 3 does, as
  the next stage of a pipeline.
  `marginal_evaluation: false` asks for neither this evaluation nor the one at the start, whose
  conditional modes start the chains: the chains then start at the prior mean, `objective` is
  absent, `evaluator` is `none`, and there is no audit, decomposition or `latent_seed`. It is for a
  plan with more variances than subjects, which the marginal evaluation refuses, or with more
  effects than it can afford; an `importance-sampling` stage scores the estimate. A
  population prior is read by the M-step as ever, and with no objective to stand beside is recorded
  as `population_prior_alone`: its declaration and its own terms at the last iterate.
- `latent_seed`: that evaluation's conditional modes, which a following stage starts its searches
  from.
- `stationarity`: the stage's own stop statistic (below).

### Stops

| stop | converged | meaning |
|---|---|---|
| `stationary` | yes | the schedule completed and the stationarity test passed |
| `schedule_complete` | no | the schedule completed; the test was off, undecided or failed |
| `failed_subject_update` | no | a subject's chains could not be started or continued |
| `m_step_failed` | no | the M-step could not be formed |
| `covariance_pivot_floor` | no | the M-step's Omega was at or below the fit's pivot floor |

A completed schedule is a budget, not convergence. The **stationarity test** is the declared one:
over the averaging phase the stage accumulates, with the same step sizes, the complete-data score
and Louis' two terms at each chain state, and at the end reads the Newton decrement
`0.5 g' I^-1 g` of the averaged score in the averaged information against
`stationarity_tolerance` (default `1e-2`, in units of the negative log-likelihood). An information
with no Cholesky factor leaves the test undecided, by name. Under a population prior the test is
not applied (it is defined for the likelihood's score). The statistic is an average over varying
iterates, the stage's own stop reading, never an information matrix of the estimate: section 3's
operator computes that at a fixed point.

The stage is never authoritative in a pipeline; a marginal-integral stage after it is.

### Scope

Plans whose subjects are independent: single-level ones, and since issue #308 ones with occasion
effects, with `iov_lumped` and with a FREM block of continuous or categorical covariates.

- **Occasion effects.** The stage runs on the plan's single-level form
  (`expectation_maximization/occasion_replicas.rs`): with $G$ the most occasions any subject has,
  $G$ copies of the occasion block beside the subject's effects, tied as `same` replicas, each
  read while its own occasion is in force. A subject's absent occasions are complete data with no
  record: they are drawn from their prior and leave the likelihood unchanged. Before any work,
  every subject's records are scored by the occasion evaluator and by this form at latent vectors
  that tell the occasions apart, and a plan the two score differently is refused by name. The
  result's `model` is in the package's own form (Omega and Pi); `single_level_form` says that its
  trace and effects are not. Period effects inside the occasions are carried the same way, a copy for
  each of the most periods of any subject (issue #494); a held Pi or Rho is refused.
- **FREM.** The complete data are the effects and the covariates' coordinates together
  (`expectation_maximization/frem.rs`). A draw of the effects, whose target holds the observed
  covariates' density, is completed by the missing covariates' exact conditional normal law, mean
  and covariance both, and the shared M-step updates the joint covariance and the covariate means.
  Categorical covariates (issue #494) are a mixture over the cells: the chains sample the effects
  with the cell summed out, over the cells the subject's observed categories allow, each with its own
  density of the observed covariates; every state is then a point of each such cell, weighted by its
  probability (`docs/iterative-two-stage.md`, "Categorical FREM covariates"). The stationarity test
  is undecided there, as on any mixture. Ordinal covariates under the latent threshold model (issue
  #494) are seen as intervals of their latent coordinates: a state is completed by those coordinates'
  mean and covariance given the effects and the intervals, a truncated normal law's, and the M-step
  moves the thresholds too (`docs/iterative-two-stage.md`, "Ordinal FREM covariates"). The
  stationarity test is undecided there as well. Refused: `same` replicas and held covariances beside
  covariates.

- **Group effects (issue #494).** The subjects of a group are independent only given its effects, so
  the group is the unit: one subject of the single-level form, whose latent vector holds each member's
  effects, each of its occasions' and each tier's, with every level's covariance shared by `same`
  replicas (`expectation_maximization/group_units.rs`). Each member's records are scored by the
  package's own model at its part of that vector (`mantra_engine::subject_unit`). Before any work the
  form is held to the group evaluator as an occasion plan's is. A group with fewer members, occasions
  or instances than the largest draws the spare effects from their prior. Chains and streams are keyed
  by the group's label, a failed subject fails its group by name, and each level's covariance needs as
  many draws of its effects as it has free coordinates.

A population prior names the package's own effects and blocks on every structure, and an
inverse-Wishart on a level counts each of its copies as a draw. The other structural
refusals are the iterative two-stage stage's, in the same words
(`expectation_maximization::refuse_unsupported_for`): a mixture class with a covariance of its own, residual-effect bindings above the subject
level and scaled charts. An effect held at zero is taken out of the model first (issue #494, `docs/model-ir.md` "Held parameters"). A free `omega` cell read by an expression
(issue #97) is taken since issue #494: the surrogate then moves Omega with every other free
coordinate (`docs/iterative-two-stage.md`, "Omega read in an expression"), and a declared annealing
raises the variances it returns. It is refused beside a FREM block, whose covariate rows the
surrogate does not move.

**Population mixtures** (issue #308). The chains sample the effects' distribution with the class
summed out, so no label switches and no chain is stuck in one. Each state is then a point of every
class, weighted by the class's probability at that state, and the shared M-step takes it from there
(`docs/iterative-two-stage.md`, "Population mixtures"); the class weights are averaged by the same
stochastic approximation as the statistics. The stationarity test is `undecided` on a mixture,
because its complete data are the effects alone, and the stage hands on no latent seed. A device
batch refuses one.

**Model-triggered events** are taken where every free structural parameter is mu-referenced. Given
the random effects, a record's likelihood jumps where an event decision changes, and an average of
its derivative over draws leaves out what a moving jump adds (Fisher's identity needs a likelihood
without one). A mu-referenced parameter moves no jump, because the latent variable is the individual
parameter. Any other structural parameter is refused by name. `tests/model_event_stages.rs` shows
both sides by quadrature.

**Records.** Every reader here takes a subject's whole observation term: the chains' target and the
importance weights its value, the surrogate its second-order joint pass. So a likelihood that has
that term needs nothing of its own, and the stage takes every family:

- built-in and user-defined continuous likelihoods, with left-censored records, and right- and
  interval-censored ones where the likelihood defines their probability (the built-in normal errors
  define the left tail only; the library's `normal` defines all three);
- counts, categories, waiting times, mixed, observed-lag and hidden-Markov likelihoods, and
  `time_to_event` along the solve;
- process noise with an exact Kalman law (issue #494), a term of the subject's whole record sequence
  (`tests/process_noise_stages.rs` holds every stage to the records' joint Gaussian law);
- aggregate records, their own censored values included.

A censored record is scored by its tail probability, never a density. The evidence is recovery of an
exact estimate found by quadrature: `validation/saem/README.md` section 7 (issue #355),
`tests/draw_m_step_families.rs` (issue #308, thirteen families, by SAEM and importance-sampling EM)
and `tests/time_to_event_stages.rs`. A hidden chain has the evaluation's agreement with a quadrature
of its exact marginal and one two-stage iteration (`tests/hidden_markov_em.rs`), not a recovery.
Probed on the hidden-chain studies' stalled data sets, SAEM completed its schedule without passing
its stationarity test (`validation/multimodal_conditionals`, "Other methods at the stalls").

On counts, a walk can reach a clearance where the rate underflows to zero in `f64`, though the true
rate (about `1e-400`) is positive and the record's negative log-likelihood finite. That evaluation
used to fail (`log expression received a non-positive value`), counted and named as a failed
proposal. Since issue #357 the subject's value pass and joint second-order pass are run again over
a carrier with an unbounded binary exponent wherever they fail at such a record, so the logarithm
is exact (`docs/log-space-predictions.md`). This covers `one_compartment_linear` and the
analytical `mammillary_linear` kernel; any other kernel's record is still a counted, named
failure, never a draw.

## 3. The importance-sampling evaluation

`mantra_engine::importance_sampling` (one subject's estimate) and `mantra_fit::importance`
(`evaluate_importance_sampling`, rules `ImportanceSamplingPolicy`, `FitConfig::
importance_sampling`, `--importance-request`). In the whitened coordinates each subject's
marginal likelihood is

```text
L_i = int f(z) dz,      f(z) = exp(-obs(L z)) phi(z)
```

and with `S` draws of a normalized proposal `q_i`, `L_hat_i = (1/S) sum_s f(z_s) / q_i(z_s)`. The
objective is `-sum_i ln L_hat_i`, named `ImportanceSamplingContinuous`, never `LaplaceContinuous`.
It estimates nothing, so it takes any number of subjects: a held-out sample smaller than Omega's
coordinates is scored, where a fit of one is refused.

- **Proposal.** Centred at the subject's conditional mode with the conditional covariance the
  Laplace term's own factor gives (`RuntimePolicy::retain_conditional_covariance`), times a
  declared `proposal_scale`, as a multivariate Student's t (default, four degrees of freedom) or
  a normal. The Laplace evaluation places the proposals and enters nothing else; its value at the
  same point is reported beside the estimate (`laplace_objective`). A subject with no conditional
  covariance (a failed mode search, a conditional Hessian with no factor) has no proposal: it is
  named in `failures`, and no repaired factor stands in.
- **Error and bias.** Each subject's standard error is the delta method's (the weights' standard
  deviation over their mean, over `sqrt(S)`); the objective's is their sum in quadrature. The
  logarithm of an unbiased estimate is biased: `expected_bias` is half the sum of the squared
  standard errors, reported and never subtracted.
- **Zero and failed draws.** A draw whose integrand is exactly zero contributes a zero weight and
  stays in the denominator. A draw whose evaluation fails numerically is not a known zero: it is
  counted, named, stays in the denominator with no weight, and unqualifies the estimate. Nothing
  is renormalized over the draws that succeeded.
- **Qualification.** `qualified` needs every subject to have an estimate, no failed draw, and every
  subject's effective sample size `(sum w)^2 / sum w^2` at least `minimum_effective_sample_size`
  (default 100 of 1000 draws). A large effective sample size does not show that a proposal covers
  the integrand; a small one shows that it does not.
- **No updates.** `population_updates` must be zero: the stage evaluates at the point it is given.
  Population updates from importance draws are the `importance-em` optimizer's (issue #304,
  [`extended-inference.md`](extended-inference.md) section 4), and a nonzero value is refused by
  name.
- **Diagnostics, on request** (issue #304; `diagnostics` in the rules, off by default, so an
  evaluation that does not ask keeps its bytes). An effective sample size cannot show that a
  proposal covers the integrand, so three further reports can be asked for:
  - `pareto_k`: each subject's Pareto `k` of its weights (Zhang and Stephens' estimator with the
    weakly informative adjustment, the tail and threshold `min(1 - 1/log10 S, 0.7)` of Vehtari et
    al. 2024; agreeing with R `posterior` 1.7.0's `pareto_khat` to `1e-12`), with the subjects above
    the threshold, or with no fit, named. It is never used to smooth the weights.
  - `tail_probe`: the estimate repeated with a Student's t proposal of fewer degrees of freedom.
  - `mode_probe`: the estimate repeated with each subject's proposal centred at its weights' own
    mean.

  Each probe runs on its own stream and is reported as the difference from the estimate, with the
  two estimates' errors in quadrature. Subjects whose probe differs by more than four of those
  errors are named. None of the three changes `qualified`; what they should change is decided at
  issue #304's gate GA.
- **A population prior** (issue #202) is read as an added term: the objective is the estimate plus
  the prior's negative log density at the point evaluated, recorded as
  `map(ImportanceSamplingContinuous)` with both parts, so a MAP-EM pipeline can end in an
  evaluation of the same posterior. The stage moves nothing, so the prior has no gradient or
  metric to add here.

In a pipeline the stage starts from its source's model, as any stage does, so `saem` then
`importance-sampling` is the standard pair: an estimate, then the marginal likelihood at it. The
stage is an evaluation, not a fit: it is never converged and never authoritative, and a pipeline
of the two names no authoritative fit. Its scope is wider than the EM stages': it also takes mixture
classes with their own covariances and FREM's categorical and ordinal covariates (one integral per class), a free `omega` read
and model-triggered events on any plan, because it reads values alone. Residual-effect
bindings above the subject level are refused by name; an effect held at zero is taken out of the model first (issue #494). Its records are whatever the observation term scores,
censored and discrete ones included. On left-censored concentrations and on `poisson` counts it
agrees with an independent quadrature of the exact marginal likelihood within its standard error
(issue #355, `validation/saem/README.md` section 7). On the counts a far-tail draw whose rate
underflows to zero in `f64` used to be a failed draw, which unqualified the estimate; since issue
#357 it is scored in log space, and the evaluation there has no failed draw.

On a model with no random effect (issue #494) there is no integral. The evaluation is then
`FixedEffectsLikelihood` itself, read once per subject, with a standard error of zero; the boundary
diagnostics say so, and a request for proposal diagnostics is refused.

## 4. The Louis information

`mantra_information::louis`. Louis' identity writes the observed information of the marginal
negative log-likelihood as

```text
I(theta) = sum_i  E[ d2 Q_i | y_i ]  -  Cov[ d Q_i | y_i ],     Q_i = -ln p(y_i, latent_i | theta)
```

and Fisher's identity writes its gradient as `sum_i E[d Q_i | y_i]`. Both expectations are over
the sampler's draws at a fixed `theta`; the derivatives are the exact joint blocks the closures
read (`subject_whitened_joint_blocks_at`), over the closures' chart `[fixed; residual;
omega_log_cholesky]`. It is an **observed** information at the realized records, of the exact
marginal likelihood, estimated stochastically. Its `InformationMatrix` says so in `expectation`
and `random_effect_treatment`, with the counts and the seed.

On a **FREM plan** with continuous baseline covariates (issue #213, `docs/frem.md`) each subject's
observed covariates are data. The chains sample `p(eta | y, c_O)`: the sampler's observation term
carries the covariate term `-ln p(c_O | z)` of a plan bound to its subject. The derivatives are
the blocks in the basis that moves with Omega's chart (`subject_moving_joint_blocks_at`), which
carry the same term, over `[fixed; residual; omega_log_cholesky; frem]`; the latent vector is the
whitened effects `w`, `eta = B(c) w`, and a centered coordinate shifts it by the factor at the
point. Missing covariates are integrated in closed form, so the result is the observed information
of the joint observed-data likelihood `p(y, c_O)` under each subject's own covariate mask.
`crates/mantra-information/tests/frem_louis.rs` holds it to `mantra-reference`'s exact derivatives
on a linear-Gaussian FREM with complete, partly observed and unobserved covariates, and
`validation/frem_geometry/` uses it. SAEM, the importance-sampling stages and the posterior
samplers run a FREM plan since issue #494 ("FREM" above, and `docs/posterior-sampling.md`).

### Which latent variable

The identity holds for any latent variable in bijection with the random effects. Its two terms
depend on the choice; their difference does not. The choice decides whether the estimate has
digits.

With the effects held fixed, a mu-referenced population parameter acts through every record. The
two terms are then each of the size of the records' information and cancel to the much smaller
marginal information. On the linear-Gaussian fixture 98.5% of the first term is cancelled, and a
Monte Carlo estimate of the difference is noise.

With the individual parameter held fixed instead, `phi = mu + x'beta + eta`, the population
parameter acts through the prior alone and the cancellation is the shrinkage, no more. A
`LatentCentering` declares that change of variable, and the derivatives at fixed `phi` are the
chain rule on the blocks at fixed `eta`:

```text
D_c = d/d theta_c - sum_j K_cj d/d eta_j,     K_cj = d phi_j / d theta_c
```

`expectation_maximization::latent_centering` lists exactly the coordinates the closed-form M-step
moves: a mu-referenced intercept on its own chart (slope one) and each regressed covariate
coefficient (slope its regressor). Every other coordinate keeps its random effect. The result
names the centred coordinates (`centered`), and
`without_the_centering_the_identity_holds_and_its_terms_cancel` measures the difference.

### What it reports

The matrix; the **Monte Carlo standard error of every entry**, read across the chains' own
estimates (so at least two chains; it assumes each chain is long against its autocorrelation time,
and it does not see a mode no chain visited). That error is itself estimated from `chains` values:
an entry's error over its standard error follows a Student's t with `chains - 1` degrees of
freedom (`standard_error_degrees_of_freedom`), so with the default four chains 14% of entries are
more than two standard errors out. The score and its standard error; the first term
alone; per-kernel proposal counts; subjects with failed proposals; the worst split R-hat and the
smallest batch-means effective sample size of a random effect, with the subject and effect they
are at.

A subject whose chains cannot be started, or whose blocks cannot be evaluated at a draw, fails the
evaluation by name: the identity has no term for it, and a sum without it is another population's
information.

The identity holds for any record likelihood, and the operator reads the records through the same
observation term and joint blocks as the closures. On left-censored concentrations and on `poisson`
counts it reproduces the central second differences of an independent quadrature of the exact
marginal likelihood (issue #355, `validation/saem/README.md` section 7).

### As an uncertainty metric

`mantra uncertainty --request` with `"metric_operator": {"complete_data_louis_information":
{...}}` builds the report's covariance on the Louis information at the fit's estimates. The
report's `metric_spectrum` is read with no ridge first, as for every metric. It is **never
qualified**: the spectrum is an estimate's, and a `metric_monte_carlo` diagnostic says so. The
dOFV test and connection-aware draws refuse it by name; SIR and the structured fitters' reports do
not offer it.

## 5. Independent oracles

`mantra-reference`'s `saem.rs`, which draws no random number and calls no production code:

- the textbook SAEM recursion on statistics of the individual parameters
  (`reference_saem_step`), against which production's running moments of the whitened effects
  (re-centred and re-based at every iterate) must give the same `theta_k` and `Omega_k` from the
  same draws;
- the exact observed information and gradient of the linear-Gaussian model's closed-form marginal
  likelihood over the production chart, which Louis' identity must reproduce to Monte Carlo error.

The sampler itself is tested against the exact Gaussian posterior of a linear-Gaussian subject
(`mantra-reference`'s `em.rs`), and the importance-sampling evaluation against the same model's
closed-form marginal likelihood: with the exact posterior as its proposal every weight is the
marginal likelihood, and the estimate is exact to rounding.

## 6. Parallel invariance

Thread and lane counts are runtime policy and move no bit of any result here.

- Every random number is a function of `(seed, run, iteration, subject, chain, kernel)`, never of
  a worker or an order of arrival.
- Subjects fan out through `mantra_exec` only; every population sum (the statistics, the
  surrogate, the score and information averages, Louis' subject terms, the importance-sampling
  objective and its variance) goes through `reduce::Accumulator` in the policy's declared order.
- A failed subject or proposal is decided inside its own subject's task, so the failure path is
  under the same rule.

`crates/mantra-fit/tests/stochastic_parallel_invariance.rs` is the smoke that holds it: the SAEM
stage, the Louis information, the importance-sampling evaluation and a pipeline of SAEM then
importance sampling, each compared byte for byte at 1, 2 and 8 threads, with a failed subject,
failed proposals and failed draws in the fixtures, and each again on left-censored and count
records (issue #355). It takes 0.4 s, runs in `just check`, and
`just stochastic-invariance-smoke` runs it with the binary's own check (`mantra fit --threads 1`
against `--threads 4`): the target a CI job would run on its own once there is one. Seeding the
sampler's streams from the order subjects arrive in fails four of its six tests. The large-scale
benchmark (`validation/large_scale/`) carries a `saem` row and an `importance-sampling` row with
the same bitwise comparison on its cohort.
