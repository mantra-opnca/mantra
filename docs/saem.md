# SAEM and the Louis information (issue #54)

Two opt-in reference pathways for single-level plans, both built on one sampler of each subject's
conditional distribution `p(eta | y, psi)`:

- the **SAEM reference stage** (`--optimizer saem --population-objective
  stochastic-approximation-em`, `mantra fit-pipeline`), a stochastic-approximation EM whose M-step
  is the shared one of [`iterative-two-stage.md`](iterative-two-stage.md);
- the **Louis information** (`mantra information --kind complete_data_louis`, and the opt-in
  uncertainty metric `complete_data_louis_information`), the observed information of the exact
  marginal likelihood by Louis' identity.

Neither is the production estimator or the production curvature. They exist to audit
`LaplaceContinuous` where a conditional distribution is far from Gaussian: neither uses a Laplace
approximation anywhere. Neither is exact either. Both are Monte Carlo estimates and say so: every
result carries its seed, its chain and draw counts, its acceptance rates and its Monte Carlo
error, and neither qualifies an uncertainty report. No compatibility with another tool's SAEM or
its information matrix is claimed.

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

For draws the surrogate reads the observation term's second-order pass alone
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
  no marginal likelihood of its own; an importance-sampling evaluation is issue #304's.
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

Single-level plans with continuous likelihoods. Everything the iterative two-stage stage refuses
is refused here in the same words (`expectation_maximization::refuse_unsupported`): mixtures,
occasion and group effects, `iov_lumped`, FREM, residual-effect bindings, free omega/sigma reads,
observed-lag, discrete, time-to-event, mixed and hidden-Markov likelihoods, censored records,
scaled charts and held-zero effects. A plan with model-triggered events is refused too: the stage
is not verified with them (`mantra_fit::model_events_support`).

## 3. The Louis information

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

### As an uncertainty metric

`mantra uncertainty --request` with `"metric_operator": {"complete_data_louis_information":
{...}}` builds the report's covariance on the Louis information at the fit's estimates. The
report's `metric_spectrum` is read with no ridge first, as for every metric. It is **never
qualified**: the spectrum is an estimate's, and a `metric_monte_carlo` diagnostic says so. The
dOFV test and connection-aware draws refuse it by name; SIR and the structured fitters' reports do
not offer it.

## 4. Independent oracles

`mantra-reference`'s `saem.rs`, which draws no random number and calls no production code:

- the textbook SAEM recursion on statistics of the individual parameters
  (`reference_saem_step`), against which production's running moments of the whitened effects
  (re-centred and re-based at every iterate) must give the same `theta_k` and `Omega_k` from the
  same draws;
- the exact observed information and gradient of the linear-Gaussian model's closed-form marginal
  likelihood over the production chart, which Louis' identity must reproduce to Monte Carlo error.

The sampler itself is tested against the exact Gaussian posterior of a linear-Gaussian subject
(`mantra-reference`'s `em.rs`).

## 5. Parallel invariance

Thread and lane counts are runtime policy and move no bit of any result here.

- Every random number is a function of `(seed, run, iteration, subject, chain, kernel)`, never of
  a worker or an order of arrival.
- Subjects fan out through `mantra_exec` only; every population sum (the statistics, the
  surrogate, the score and information averages, Louis' subject terms) goes through
  `reduce::Accumulator` in the policy's declared order.
- A failed subject or proposal is decided inside its own subject's task, so the failure path is
  under the same rule.

`the_result_is_bitwise_the_same_at_every_thread_count_and_a_function_of_its_seed` compares a whole
stage result, trace included, at 1, 2 and 8 threads; the Louis test does the same for the
operator's whole report.
