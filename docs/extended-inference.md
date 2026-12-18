# Importance-sampling EM, Bayesian sampling and NPAG (issue #304)

Issue #304 scoped three estimator families that MANTRA did not have: Monte Carlo EM with an
importance-sampling E-step, Bayesian sampling of a joint posterior, and nonparametric maximum
likelihood of a discrete mixing distribution. This page is the design decision for all three. It
fixes what each one targets, the measure each density is taken on, what each one accepts and
refuses, the algorithms and their sources, the reproducibility contract, the evidence and the
decisions still open.

**Status.** The owner decided (2026-11-18) to build all three inside issue #304, with evidence,
rather than to file implementation children as the issue's first acceptance criterion asked. The
work runs in four gated stages: this page (gate G0), importance-sampling EM (GA), the Bayesian
sampler (GB) and NPAG (GC). Each gate is a progress comment on #304 and a stop for review. A
decision marked *open* below is taken at the gate named beside it, from evidence.

None of the three is the production estimator, and none is a compatibility claim. NONMEM's `IMP`,
`IMPMAP`, `BAYES` and `NUTS` and Pmetrics' `NPAG` are named as references for what each method is,
never as behaviour MANTRA reproduces (section 2). Every result says which target it estimates and
how, carries its seed and draw counts, and keeps its failures in its denominators.

All three are single-level only in this issue. Structured plans (occasion, group), censored and
discrete records and the rest of the model-type matrix are issue #308's, as they are for SAEM.

## 1. Targets, measures and names

For population parameters $\psi$, data $y_i$ and subject random effects $\eta_i$, the subject
integral every method below works with is the one `LaplaceContinuous` approximates:

$$
L(\psi) = \prod_{i=1}^{N} \int p(y_i \mid \eta, \psi)\, \phi(\eta; 0, \Omega)\, d\eta .
$$

The three families estimate three different things from it, so each has its own name:

| Family | Statistical target | Estimand | Optimizer(s) | Objective name |
|---|---|---|---|---|
| Importance-sampling EM | the exact marginal likelihood $L(\psi)$ | its maximizer $\hat\psi$, by Monte Carlo EM | `importance-em` | `ImportanceSamplingEm` |
| Bayesian sampling | the joint posterior $p(\psi, \eta_{1:N} \mid y) \propto \pi(\psi) \prod_i p(y_i \mid \eta_i, \psi)\,\phi(\eta_i; 0, \Omega)$ | posterior draws and their summaries | `nuts`, `metropolis-gibbs` | `BayesianJointContinuous` |
| NPAG | the nonparametric likelihood $L(G, \lambda) = \prod_i \int p(y_i \mid \eta, \lambda)\, dG(\eta)$ over every distribution $G$ on a declared box | a discrete $\hat G$ and the shared parameters $\hat\lambda$ | `npag` | `DiscreteMixingContinuous` |

- **Importance-sampling EM.** A population point, as SAEM's is. Its one reported objective is the
  evaluation-only importance estimate (`ImportanceSamplingContinuous`, issue #54) at its last
  iterate, on an independent stream. The EM surrogate $Q$, each iterate's adaptive likelihood
  estimate and the final objective are three different numbers, and the result reports them apart.
- **Bayesian sampling.** Draws, never a point estimate. A posterior summary is never reported as an
  MLE or a MAP, and never carries AIC, BIC or a likelihood-ratio reading. It needs a population
  prior (issue #202) on every sampled coordinate. Model evidence and Bayes factors are out of
  scope.
- **NPAG.** A distribution, not a Gaussian. The support lives in the plan's random-effect
  coordinates (owner decision). The package's Omega is declared but not read by the likelihood,
  and the result says so. No Gaussian covariance is derived from $\hat G$: its moments are
  summaries, labelled as summaries.

None of the three is ever *authoritative* in a pipeline (`docs/fit-pipeline.md`). Only a final
marginal-integral stage that meets its own convergence rule is. A posterior sample and a support
distribution are not *converged* in the fit sense: each reports its own diagnostics and its own
qualification.

### The measure of a population prior under sampling

Issue #202 decided that a fitter stepping in a chart adds no Jacobian. A MAP estimate is the mode
of a density, and a mode moves with the measure the density is written on, so the measure is
declared per factor and never defaulted (`docs/population-priors.md` section 2). That decision
stands for every MAP fit.

A sampler targets a *distribution*, not a mode, and a distribution does not depend on the
coordinates it is written in. A factor declared on the natural measure, with density
$\pi(v)$ on the value $v = p(c)$, is the same distribution as the density
$\pi(p(c))\,|p'(c)|$ on the chart coordinate $c$. A sampler stepping in $c$ must therefore use the
latter. This is not "adding a Jacobian because of the chart": it is the factor's own distribution
written where the sampler moves, which is the same distribution the factor declared. A
chart-measure factor is already a density on $c$ and adds nothing. So under sampling the chart
negative log density is

$$
-\log \pi_c(c) = \sum_{\text{factors } f} \Big[ -\log \pi_f\big(v_f(c)\big) - \mathbb{1}[f \text{ natural}] \log \big|\det \partial v_f / \partial c_f\big| \Big],
$$

with each factor's Jacobian computed over that factor's own coordinates:

- **A scalar or multivariate-normal factor on fixed effects or residual parameters.** The Jacobian
  is $\sum_j \log |p_j'(c_j)|$, with gradient $p_j''/p_j'$. Both come from
  `ParameterDomain::coordinate_derivatives`, as #202's chain rule already reads them.
- **An inverse-Wishart over a dense unit on its log-Cholesky chart.** With
  $\Omega = L L^\top$ and $c_{jj} = \log L_{jj}$,
  $\big|\partial \Omega / \partial c\big| = 2^q \prod_{j=1}^{q} L_{jj}^{\,q-j+2}$ (1-indexed), so
  the term is $q \log 2 + \sum_j (q - j + 2)\, c_{jj}$, linear in the chart. A block-diagonal unit
  takes it per block. A `same` replica adds nothing.
- **A natural-measure `flat` on a unit.** The same Omega Jacobian.

Refused by name under sampling:

- A coordinate no factor covers. A sampler has no default density.
- A chart-measure `flat` on a covariance unit's log-Cholesky coordinates. $p(\log \tau) \propto 1$
  is $p(\tau) \propto 1/\tau$, under which a hierarchical posterior is improper (Gelman 2006). A
  chart-measure `flat` on a residual parameter's log coordinate is accepted and reported as
  improper: the residual scale is informed by every observation, not by the number of subjects.
- A `nonnegative` fixed effect or ordering auxiliary on the square chart. The chart is two-to-one
  and its Jacobian vanishes at zero.
- A held cell or held correlation inside a natural-measure unit, until a general
  $\log|\det J|$ with its gradient lands on the held chart (`factor_jets`).

A natural-measure `flat` elsewhere is accepted and reported as improper. Its posterior's propriety
is not verified, and simulation-based calibration (section 8) cannot include it. The MAP
convention of #202 is unchanged, and `docs/population-priors.md` gains a paragraph stating the
difference.

## 2. Terminology: what each reference method is

| Reference | What it is | Closest MANTRA method | What is not shared |
|---|---|---|---|
| NONMEM `METHOD=IMP` | MCEM, proposals from the running conditional mean and variance | `importance-em`, `proposal: moment_adaptation` | NONMEM's proposal scaling (`IACCEPT`), its MAP options, its objective's constants |
| NONMEM `METHOD=IMPMAP` | MCEM, proposals re-centred at each subject's conditional mode every iteration | `importance-em`, `proposal: mode_curvature` | its conditional first-order variance: MANTRA's curvature is the Laplace term's own exact factor, which is not claimed to reproduce it |
| NONMEM `EONLY=1` after SAEM | importance evaluation at a fixed point | `importance-sampling` (issue #54) | as above |
| NONMEM `METHOD=BAYES` | MCMC, Gibbs/Metropolis blocks | `metropolis-gibbs` | NONMEM's block order, priors (`NWPRI`, see #202) and output |
| NONMEM `METHOD=NUTS` | Hamiltonian Monte Carlo, no-U-turn | `nuts` | its implementation; the algorithm reference is Hoffman and Gelman (2014) and Betancourt (2017), as in Stan |
| Pmetrics / LAPKB `NPAG` | NPML by primal-dual interior point and adaptive grid (Yamada et al. 2021) | `npag` | the likelihood itself: Pmetrics evaluates its assay-error polynomial (and $\gamma$) at the observation (Yamada et al. 2021 eq. 9, an approximation the paper says violates maximum likelihood), and `npag` evaluates the package's residual error at the prediction, as the paper's eq. 7 does: a departure from Pmetrics's implementation (section 6, `docs/nonparametric.md`); support in individual-parameter space; Faure initial grid |
| nlmixr2est 7.0.2 `imp`, `impmap` | MCEM, `mapIter = 0` or `1`, mirroring NONMEM's names | `importance-em` | its defaults (`isample = 300`, `df = 0`, automatic scale between `iscaleMin` and `iscaleMax`) |
| nlmixr2est 7.0.2 `npag` | NPML on a Sobol' grid | `npag` | residual parameters by extended least squares at posterior-mean random effects, not by the marginal likelihood (its `residOptimize` documentation) |

The NONMEM descriptions are from the third-party mirror of the author documentation the issue cites
(<https://nmhelp.tingjieguo.com/$estimat>). Any option mapping must be checked against a licensed
guide before it is stated. No NONMEM run is available, so no NONMEM comparison is made.

## 3. Capability and refusals

| Feature | `importance-em` | `nuts` | `metropolis-gibbs` | `npag` |
|---|---|---|---|---|
| Single-level, continuous, uncensored | yes | yes | yes | yes |
| Occasion, group, mixture, FREM, model-triggered events | refused (#308) | refused | refused | refused |
| Left-censored records on a built-in normal error | yes (#355, `validation/saem` section 7) | refused | refused | refused (#308) |
| `poisson` likelihoods | yes (#356, `validation/saem` section 7) | refused | refused | refused (#308) |
| Other censored records; other discrete, mixed, hidden-Markov likelihoods | refused, by name (#355: not shown) | refused | refused | refused (#308) |
| Dense, block-diagonal, held-group Omega; `same` replicas | yes | yes | yes; random walk on Omega where no conjugate draw applies | not read; named |
| Held interior cell or correlation | yes, as the shared M-step (no replica beside it) | refused under a natural-measure unit | same as `nuts` | not read |
| Held-zero effect | refused | refused | refused | refused |
| Omega relation; `omega`/`sigma` leaves reading Omega | refused | refused | refused | refused |
| Covariates | yes (mu-referenced ones by GLS) | yes | yes | yes: each subject's covariates applied at every support point |
| Population prior | optional (MAP-EM, as SAEM and ITS) | required, every coordinate | required, every coordinate | refused |
| Analytical, matrix-exponential, `generic_ode` kernels | yes | yes | yes | yes |

The importance-EM refusals are the shared M-step's, in its words
(`expectation_maximization::refuse_unsupported`). NPAG calls the same function and adds Omega
relations and model events. Every refusal names the optimizer, the feature and the reason.

## 4. Importance-sampling EM

### E-step

At iterate $\psi_k$, each subject's draws come from a proposal $q_i$ in the whitened coordinates
of the current factor ($\eta = L_k z$). The draw-level machinery is the evaluation's
(`mantra_engine::importance_sampling`): a Student's $t$ (default 4 degrees of freedom) or a
normal, with a declared scale. Its core is split so that it returns each draw's $z_s$, log
weight, observation term and status. The evaluation's summary is computed from that core and stays
byte-identical.

The weights are $w_s = f(z_s)/q_i(z_s)$ with $f(z) = e^{-\mathrm{obs}(L_k z)}\phi(z)$. A
conditional expectation is the self-normalized ratio taken over all $S$ draws:

$$
\hat E_i[h] = \frac{\sum_{s=1}^{S} w_s\, h(z_s)}{\sum_{s=1}^{S} w_s}, \qquad \hat L_i = \frac{1}{S}\sum_{s=1}^{S} w_s .
$$

The rule for draws that do not contribute:

- **A draw whose integrand is exactly zero** contributes zero to both sums. That is exact, and the
  draw stays in $S$.
- **A draw whose evaluation fails numerically** has no known weight. It is counted and named, and
  it is carried as zero only by declaration. Such an iterate is unqualified and can never support
  a `stationary` stop.
- **Neither kind becomes a point.** Only draws with positive weight become `LatentPoint`s
  (`covariance: None`, normalized weight $w_s / \sum w$) for the shared M-step, because the
  surrogate re-evaluates every point it holds.
- **A subject with no positive weight or no proposal** is a `SubjectLatentSet::Failed`, kept in
  $N$ under ITS's `FailedSubjectPolicy` (refuse the iteration by default, or carry the previous
  set by declaration).

Nothing is renormalized over the draws that succeeded.

### Proposal policies (declared, no default yet: GA)

| Policy | Centre and covariance at iterate $k$ | Reference |
|---|---|---|
| `mode_curvature` | each subject's conditional mode and the inverse of its conditional Hessian, from a production Laplace evaluation at $\psi_k$ (`RuntimePolicy::retain_conditional_covariance`, as ITS reads them) | IMPMAP |
| `moment_adaptation` | the previous iterate's weighted mean and covariance, re-expressed in the new factor and shifted by the M-step's means (`SufficientStatistics::rebased`/`shifted`); a subject whose effective sample size fell below a declared floor is refreshed from its mode, counted and named | IMP |
| `hybrid { mode_refresh_every }` | `moment_adaptation`, with every subject refreshed from its mode every declared number of iterates | IMP with periodic MAP |

A proposal covariance is never a repaired factor. A subject with no conditional covariance has no
proposal (issue #276).

### M-step

The shared one, unchanged (`docs/iterative-two-stage.md`, "The shared interface"):

- statistics replaced at every iterate, never blended (`accumulate`);
- Omega and the mu-referenced population parameters in closed form (`closed_form_m_step_with_prior`);
- everything else by conditional maximization of $Q$ over the weighted draws (`surrogate::conditional_maximization`).

A population prior makes it MAP-EM, as for SAEM and ITS.

The surrogate's draw branch costs one second-order pass per point. It moves to the lane-batched
pass that the AGQ closure already uses (`lane_passes::observation_nll_joint_gradient_hessians_at`),
which is bit-for-bit the per-point pass. Keyed systematic resampling of the surrogate's points to
a declared count is unbiased given the draws. Whether it ships is decided at GA from measured cost.
The ascent test below always reads every draw.

### Ascent, budget and stops

Monte Carlo EM loses EM's ascent property. MANTRA follows Caffo, Jank and Jones (2005).

**The change in $Q$.** It is estimated at the same draws. With
$d_{is} = \ell_c(\psi_{k+1}; x_{is}) - \ell_c(\psi_k; x_{is})$, the complete-data log-density
change at the latent variable the M-step holds fixed (`LatentCentering`: the individual parameter
where mu-referenced):

$$
\widehat{\Delta Q} = \sum_i R_i, \quad R_i = \sum_s \tilde w_{is}\, d_{is}, \qquad
\widehat{\mathrm{ASE}}^2 = \sum_i \sum_s \tilde w_{is}^2 \,(d_{is} - R_i)^2 ,
$$

with $\tilde w_{is}$ the normalized weights. Per subject this is Caffo, Jank and Jones's equation
(14), the variance of a ratio of two means, rewritten in normalized weights: their
$\hat\sigma^2/m$ equals $\sum_s \tilde w_s^2 (\Lambda_s - R)^2$. Subjects' draws are independent,
so their variances add. It assumes independent draws within an iterate and finite second moments
of the weights, so the Pareto $\hat k$ of each subject's weights (section 4, diagnostics) is
reported beside it. $\widehat{\Delta Q}$ is maximized on the sample it is evaluated on, so it is
biased up. The result says so.

**The rules.**

- **Acceptance** (their expression 12). A step is accepted when the lower bound
  $\widehat{\Delta Q} - z_\alpha \widehat{\mathrm{ASE}}$ is positive. Otherwise the M-step is
  refused, $m/k$ draws per subject are appended ($k = 3$ in their examples) and the E-step and
  M-step are repeated at the same point with the larger sample.
- **Growth appends.** The stream is keyed by iterate and consumed in order, so the first $S$ draws
  are unchanged.
- **The next iterate's starting size** (their equation 15) is
  $m_{t+1,\mathrm{start}} = \max\big[m_{t,\mathrm{start}},\ \hat\sigma^2 (z_\alpha + z_\beta)^2 / \widehat{\Delta Q}^2\big]$,
  with $\hat\sigma^2 = m\,\widehat{\mathrm{ASE}}^2$, where $\beta$ is the type-2 error rate of the
  ascent test.
- **Convergence** (their expression 13). The upper bound
  $\widehat{\Delta Q} + z_\gamma \widehat{\mathrm{ASE}}$ falls below a declared tolerance. The
  paper recommends this over a rule on relative parameter change, because it asks whether the
  likelihood has stopped changing rather than whether the estimates have stopped moving.

The paper's examples use $\alpha = \beta = 0.25$ and $k = 3$. nimble's `buildMCEM`, which
implements the paper, also defaults to $\gamma = 0.05$ and a tolerance of $10^{-3}$. MANTRA's
defaults are decided at GA. A tolerance on $\widehat{\Delta Q}$ is in nats of a population sum,
so its default is stated against the subject count.

The bound is read at every ascent, accepted or not (the paper's rule is on expression 13 alone): a
step whose ascent is not shown and whose upper bound is below the tolerance stops the stage at the
last accepted iterate, since appending draws cannot resolve a change that small.

**Named stops.** `stationary` is the only converged one. The others are `budget` (iterations),
`draw_budget` (the declared largest $S$), `failed_subject_update`, `covariance_pivot_floor` and
`m_step_failed`. SAEM's Newton decrement of the averaged complete-data score is reported at the
last iterate as a diagnostic; it is not the stop rule.

### What is reported

- Every iterate: $Q$ before and after, $\widehat{\Delta Q}$ and its standard error, the draws used
  and appended, per-subject effective sample size, largest normalized weight and $\hat k$,
  zero-weight and failed draws, refreshes, population moves and the chart change.
- The final objective: the evaluation-only estimator (`importance-sampling`) at the last iterate,
  on its own run id, with its standard error and the expected bias of its logarithm.
- A latent seed for a following stage, as SAEM and ITS give.

### Evaluation diagnostics the #54 comment left open

These are added to the evaluation and are opt-in, so existing reports keep their bytes:

- **The Pareto $\hat k$ of each subject's weights** (Vehtari et al. 2024), reported against
  $\min(1 - 1/\log_{10} S,\ 0.7)$. It is never used to smooth weights: PSIS is a different
  estimator and is not adopted.
- **A tail probe**: the estimate repeated under a heavier declared tail.
- **A mode probe**: the estimate repeated with the proposal centred at the weighted mean.

Each probe runs on its own stream, and each is reported as a difference with its standard error.

The evidence adds fixtures designed to fail qualification, and repeated-run coverage of the
reported standard error against 15-node adaptive Gauss-Hermite quadrature. A population prior is
accepted by the evaluation as an added term (`map(ImportanceSamplingContinuous)`), so a MAP-EM
pipeline can end in one.

### Checkpoints

An importance-EM run (and a sampler run, section 5) can be resumed:

- **Granularity.**
  - Importance EM writes its whole driver state after every iterate, accepted or not, and the stop
    with it (`importance_em/fit.rs`, `importance-em/state`). The state holds the model package
    (restored by `ExecutableModelPlan::with_model_values`), every proposal, the next starting
    sample, the trace and the block evaluations. A subject's carried points are stored only under
    `carry_previous`, the one policy that reads them. The run context is not stored: the loop adopts
    no point, so its start is rebuilt as it was.
  - A NUTS chain writes numbered segments (`nuts/<run>/chain-<c>/segment-<k>`). Each segment holds
    the transitions since the last one and the chain's state after them: point, step size, metric,
    dual averaging, the Welford window and the window count (`NutsChain::snapshot`, `resume`). A run
    resumes after the last of the unbroken run of segments it finds.
- **Storage.** A checkpoint is `mantra_jobs::Checkpoint`: a name under `DIR/<hash>/`, written whole
  by `write_file_atomically`.
  - Every float of a stored value is written as its bit pattern and restored from it. `serde_json`'s
    parser returns some floats one unit in the last place off (`1.0715660391465826e-75` is the
    test's case) unless `float_roundtrip` is on, which only a build linking `jsonschema` gets, by
    feature unification.
  - The store moved from `mantra-screening`'s `resume.rs`, whose candidate checkpoints it now also
    makes exact.
- **How a run reaches it.** `mantra_fit::checkpointing::Checkpointing`, installed as task context
  (`mantra_exec::with_context`), so a driver reaches it on every worker with no parameter.
  - It is runtime policy: `--resume DIR` on `fit` and `fit-pipeline`, and `--checkpoint-every N`
    for a sampler (default 100 transitions).
  - The hash covers the model package, the bound population, the held parameters, the
    configuration or pipeline request and the runtime policy without its thread count, so a run
    may resume at another thread count.
  - A fit whose optimizer writes none (`checkpointing::writes_checkpoints`) refuses the flag.
- **Pipelines.** Each stage runs under its own scope of the checkpoints. A finished stage's result
  is stored whole and read back instead of run again, and a stage that checkpoints resumes inside
  itself. A checkpoint that cannot be read or written fails the run by name and is never recorded
  as the stage's outcome.
- **What resuming guarantees.** Every draw is keyed by its iterate or transition, so a resumed run
  is byte-identical to one never interrupted. That holds for its timings aside, at any thread count,
  and is tested for NUTS at every cut (warm-up buffers, slow windows, sampling), for importance EM
  under both failed-subject policies, and on the command line.
  - That a run read checkpoints is said on stderr, never in the result.
  - Whether a job or project attempt injects its own checkpoint directory is left open: no job
    passes one today.

## 5. Bayesian sampling

### Target and state

The sampler's state is the population chart coordinates $c$ (fixed effects, residual parameters,
Omega's log-Cholesky coordinates) and, per subject, the non-centred latent vector
$w_i \sim N(0, I)$ with $\eta_i = B(c)\, w_i$ (`mantra-information`'s `moving_basis.rs`;
$B B^\top = \Omega$, a `same` replica a column block of its own). Because $\eta = Bw$ is a change
of variable with $w$'s density fixed, the latent term has no $\log|\Omega|$:

$$
U(c, w) = \sum_i \Big[ \mathrm{obs}_i\big(\theta(c), B(c) w_i\big) + \tfrac12 w_i^\top w_i \Big] - \log \pi_c(c) + \text{const}.
$$

**The gradient.** A new public `subject_moving_joint_gradient_at`, beside the second-order
`subject_moving_joint_blocks_at`, takes one first-order engine pass
(`observation_nll_joint_gradient`) and pulls it back through $B$. That gives
$g_w = B^\top g_\eta + w$, and the Omega coordinates through each cell's rate and the held cells'
dependent entries. It is tested against `MovingBasis::compose`'s first derivative on every Omega
structure.

**Summation.** Population sums go through `mantra_exec::reduce::Accumulator`.

### Kernels

**`nuts`.** Multinomial no-U-turn sampling with the generalized U-turn criterion (Betancourt 2017),
step size by dual averaging and a windowed diagonal mass matrix (Hoffman and Gelman 2014; Stan's
warm-up). Stan's defaults are the reference for MANTRA's:

- target acceptance 0.8;
- largest tree depth 10;
- dual averaging $\gamma = 0.05$, $t_0 = 10$, $\kappa = 0.75$;
- adaptation windows 75 / 25 / 50;
- a divergence where the energy error exceeds 1000.

A numerically failed gradient ends the trajectory. It is counted apart from divergences, and after
warm-up it unqualifies the run; in warm-up or in the step-size heuristic it is reported and does not
(decided at gate GB: warm-up only chooses the step size and metric, and the kernel keeps the target
at any choice, so a failure there cannot reach a retained draw). A point of zero density is not a
failure: the potential there is infinite and the trajectory ends as a divergence, as in Stan. That
includes a record refused for zero residual variance whose observation lies outside its model there
(decided at GB; `mantra_engine::zero_variance::is_zero_density`, and
[`posterior-sampling.md`](posterior-sampling.md) "The result"). Reported per chain, for the warm-up and the sampling phase apart
(`nuts::ChainSummary`): divergences, failed transitions by reason, depth saturations, the mean
acceptance statistic and depth, the leapfrog steps (each one gradient evaluation, the cost an
effective sample size is read against), and E-BFMI, Betancourt's (2016) estimator
$\sum_{n\ge1}(E_n-E_{n-1})^2 / \sum_n (E_n-\bar E)^2$ over the sampling phase's energies; with the
step size and mass diagonal the warm-up ended with. Below 0.3, E-BFMI is flagged (Stan's practice;
the threshold is not in Betancourt 2016).

The checks between a trajectory's two parts (Stan's `base_nuts` adds them to Betancourt's
generalized criterion, which is stated across the whole trajectory) read the
old trajectory's outer edge on the side being extended: extending forward, the old forward end
becomes the backward part's forward edge. An earlier version read the inner end of the last
subtree instead, so the trajectory built depended on where in it the transition started. That
breaks detailed balance, which a Gaussian target (a linear flow) does not show. On the
linear-Gaussian posterior it put Omega's off-diagonal coordinate 14 Monte Carlo errors from the
exact marginal, with no divergence. `tests/posterior_target.rs` now holds NUTS to that marginal,
through an independent random-walk sampler of it.

Chains run on the execution layer's chain axis (`mantra_exec::Axis::Chain`, `nuts::run_chains`):
each adapts its own step size and metric on its own keyed streams and shares nothing with another,
while each potential fans its subjects out inside the chain's worker. The draws are the same bits
at every thread count (`tests/posterior_target.rs`, `tests/nuts_kernel.rs`).

**`metropolis-gibbs`.** It runs on the centred state $(c, \eta)$, whose target carries
$\tfrac N2 \log|\Omega|$. One sweep, in a fixed order:

1. **Each subject's $\eta_i \mid c$.** These are the existing `ConditionalChain` sweeps
   (prior-independence, random-walk and coordinate-walk kernels), unchanged.
2. **$\Omega \mid \eta$.** The data do not enter. Where the plan reads no Omega cell and has no
   Omega relation, and the prior is an inverse-Wishart over a dense block, this is the exact draw
   $\mathrm{IW}(\nu + N,\ \Psi + \sum_i \eta_i\eta_i^\top)$, per block (#202's Bartlett sampler).
   Otherwise it is a random walk on the unit's chart coordinates against the Gaussian prior term
   and $\pi_c$, with no data evaluation: under a `same` replica, a held cell or any other prior.
3. **Mu-referenced coefficients by the move that holds every individual parameter fixed.** Moving
   them by $\delta$ while $\eta_i \to \eta_i - X_i\delta$ is a shear with unit Jacobian. The
   mu-reference proof says the moved coefficients and effects are read nowhere else, so the
   effects' part of the conditional of $\delta$ is the GLS normal equations' Gaussian. Those
   equations are extracted from the shared M-step (`m_step::MeanRegression`, the M-step's bytes
   unchanged).
   - $\delta$ is proposed from that Gaussian times the prior's local quadratic at the current
     point (its gradient and Hessian on the chart), and accepted on the Metropolis-Hastings ratio
     with the reverse proposal built the same way at the candidate. The shear is a translation,
     so the reverse move is $-\delta$ from the candidate, where the effects' linear term is
     $r - G\delta$. Where the prior is Gaussian on these chart coordinates the ratio is one and the
     step is the exact Gibbs draw. Under any other prior it is still exact, so the draw and the
     fallback of the original plan are one step.
   - A coefficient joins only where moving its mu-reference value by $\delta$ moves its fit chart
     coordinate by exactly $\delta$, checked at the plan's value and a unit either side. Any other
     coefficient walks with step 4.
   - The step re-reads every observation term after the move and refuses it if one changed beyond
     `1e-9` of its size, which checks the mu-reference claim at run time.
4. **Every other coordinate** (non-mu fixed effects, residual parameters): adaptive random-walk
   Metropolis, one coordinate at a time, on value-only evaluations of every subject
   (`observation_nll_at_eta`).

Every random walk adapts its scale toward 0.44 during warm-up only, by the conditional chains' own
Robbins-Monro rule (`conditional_sampler::adapt_scale`). Population draws are keyed
`(seed, run, iteration, "__population__", "chain/<c>/<block>")`, subjects by their `SweepKey`, and a
chain checkpoints in the same segments as a NUTS chain (`checkpointing::Segments`).
`posterior_sampling::gibbs` is the code and `tests/posterior_gibbs.rs` the tests: each block on the
coordinates it is exact for, the same bits at 1, 2 and 8 threads, a resumed run, and (heavy) the
linear-Gaussian posterior against an independent random-walk sampler of its exact population
marginal, under a Student's t prior, every coordinate within four combined Monte Carlo errors.

A numerically failed proposal is a rejection that is counted and named, and after warm-up it
unqualifies the run. Without that, the chain would sample the posterior restricted to where the model
evaluates, silently. In warm-up it is reported and does not unqualify (gate GB, as for NUTS). A
proposal of zero density, including one refused for zero residual variance where the observation lies
outside its model (gate GB), is an ordinary rejection, counted as `zero_density`.

### Chains, warm-up and retention

- **Chains and starts.** Several chains (default 4) start from declared points: the package point
  with its conditional modes, or prior draws, with a declared jitter.
- **Warm-up.** Warm-up draws are identified, kept out of every summary and diagnostic by rule, and
  reported as counts. Adaptation happens only in warm-up, so the retained chain is a fixed Markov
  kernel. A rejected proposal repeats the state, and the retained chain keeps every repeat.
- **What is retained.** Population draws are always retained. Latent draws are retained by
  declaration, off by default (decided at GB: a sampled-subject predictive refuses by name without
  them, and they cost `N q` numbers per draw).

### Diagnostics and qualification

These follow Vehtari et al. (2021), and are written once in `mantra_engine::chain_diagnostics`,
which also receives the existing `split_r_hat` and `batch_means_error`:

- **Rank normalization.** Pooled ranks become $z = \Phi^{-1}\big((r - 3/8)/(S + 1/4)\big)$.
- **R-hat.** The larger of split R-hat on the rank-normalized draws and on the rank-normalized
  $|x - \mathrm{median}|$.
- **Bulk ESS.** Geyer's initial monotone sequence on the multi-chain autocorrelation of the
  rank-normalized draws.
- **Tail ESS.** The smaller of the effective sample sizes of the indicators at the 5% and 95%
  quantiles.
- **MCSE.** Of the mean, the standard deviation and each requested quantile, the last through its
  indicator's ESS. The standard deviation's MCSE is pinned to the definition in R `posterior`
  1.7.0.

A run is qualified when:

- every population coordinate has R-hat at most 1.01 and bulk and tail ESS of at least 100 per
  chain;
- no gradient or proposal failed after warm-up (failures in warm-up and in NUTS's step-size
  heuristic are reported in the boundary diagnostics; a point of zero density is not a failure;
  both decided at GB);
- divergences are within a declared count.

These are Vehtari's recommendations, kept as the defaults at GB. A failed or
unqualified chain stays in the run's counts. Chains are never selected.

### The result

[`posterior-sampling.md`](posterior-sampling.md) is the user's page for the stage as built.

- **Its type.** `StagePayload::PosteriorSample`.
- **What it reports.** Per-coordinate summaries on the chart and on the natural scale, per-chain
  statistics, the counts, and the prior, likelihood and Jacobian parts of the log density at each
  retained draw. Natural summaries are computed from the draws mapped one by one: a mean is never
  the chart mean mapped. A quantile of a one-to-one coordinate agrees with the mapped chart
  quantile up to the interpolation between neighbouring draws.
- **The draws.** An NDJSON artifact (`mantra.posterior-draws/v1alpha1`), its digest in the result.
  A bundle writer moves them out of the result into the artifact; a checkpointed pipeline stage
  keeps them in its stored result, so a resumed pipeline still writes them.
- **The output model.** The stage's starting point. A point summary (each chart coordinate's
  posterior mean or median) enters a following stage only by explicit declaration
  (`output_model`), and is then named as a summary.
- **What refuses it.** The frequentist readers (dOFV, SIR, parameter draws, the score screen,
  `project transfer`) refuse a posterior sample by name.
- **How it relates to other covariances.** `posterior_local` (issue #202) is a local Gaussian at a
  mode and is not a posterior sample. A posterior sample is not a covariance and is not SIR.

**Posterior predictive simulation** (built in B6; `posterior-sampling.md`). `mantra simulate
--posterior-sample` reads a sample's draws under their digest, thinned by a declared rule (every
`K`-th retained draw of each chain), one replicate per draw:

- new subjects: one plan per draw, through the existing replicate-model path
  (`simulate_population_stochastic_with_replicate_models`);
- the sampled subjects: the retained latent draws, as per-replicate supplied effects
  (`simulate_population_stochastic_with_replicate_draws`, the supplied-draws path of issue #326
  with one request per replicate).

## 6. NPAG

### The problem

The support points are random-effect vectors $\eta_k$ in a declared box. A subject's likelihood at
a support point is its observation term with its own covariates applied:
$\Psi_{ik} = e^{-\mathrm{obs}_i(\eta_k;\,\lambda)}$, the package's residual error evaluated at the
prediction. **This departs from Pmetrics's NPAG**, which evaluates the assay-error standard
deviation at the observation (Yamada et al. 2021 eq. 9); Yamada et al.'s own likelihood (eq. 7)
evaluates it at the prediction. For any level-dependent error Pmetrics's $\Psi$ is another
likelihood. Each tool maximizes its own: `validation/nonparametric` scores the supports under
both, and `docs/nonparametric.md` states the difference. For a fixed grid the weights maximize the
concave $\sum_i \log (\Psi p)_i$ over the simplex. NPAG solves the unnormalized form (Yamada et
al. 2021, Appendix A):

$$
\min_{\lambda \ge 0}\ -\sum_{i=1}^{N} \log (\Psi\lambda)_i + \mathbf 1^\top \lambda ,
$$

**Why the unnormalized form gives the simplex solution.** Its KKT conditions are
$\Psi^\top w + y = \mathbf 1$, $w_i (\Psi\lambda)_i = 1$, $\lambda \ge 0$, $y \ge 0$ and
$\lambda_k y_k = 0$. They give $\mathbf 1^\top\lambda = \lambda^\top\Psi^\top w = N$, so the
weights are $p = \lambda/N$. The dual variables $w_i = 1/(\Psi\lambda)_i$ are the subjects'
inverse densities.

**The primal-dual interior point** follows Burke's path-following method as the paper's Appendix A
states it:

- relaxed complementarity $\Lambda y = \mu \mathbf 1$;
- $\mu = \sigma\,\lambda^\top y / K$, with $\sigma = 1$ where $\mu$ has reached the tolerance
  and the complementarity residual has not, and otherwise the largest of $(1-\delta_1)^2$,
  $(1-\delta_2)^2$ and $(\rho-\mu)/(\rho+100\mu)$, capped at 0.3. The paper's formula
  for $\sigma$ (Appendix A.3.2 of the publisher's open-access copy) has unbalanced parentheses and
  an undefined $\tau$ in $|\rho-\mu|/(\rho+100\tau)$; this is the form of LAPKB's implementation,
  which the paper describes (`nonparametric::interior_point`);
- the primal step $\delta_1$ and the dual step $\delta_2$ taken apart, each 0.99995 of the step
  to the boundary, at most 1;
- exit when $\mu$, the residual $\|\mathbf 1 - WZ\mathbf 1\|_\infty$ and the scaled duality gap
  $|\Phi(w) + \Phi(\Psi\lambda)| / (1 + |\Phi(\Psi\lambda)|)$ are all at most $10^{-8}$.

**The Newton system.** Eliminating $\Delta y = -\Psi^\top \Delta w$ and $\Delta\lambda$ leaves an
$N \times N$ system in $\Delta w$:

$$
\big(Z W^{-1} + \Psi\, \Lambda Y^{-1} \Psi^\top\big)\, \Delta w = W^{-1}\mathbf 1 - \mu\, \Psi Y^{-1} \mathbf 1 ,
$$

which is symmetric positive definite. The paper prints the matrix with a minus sign
($H = D_2 - \Psi D_1 \Psi^\top$). The elimination gives a plus, and MANTRA uses the derived form,
with a test that recovers it.

**Cost.** Each iteration costs $O(N^2 K + N^3)$, so the request declares a subject limit (default
at GC). $\Psi$ is scaled by each row's maximum. That shifts the objective by a known constant,
which is reported back on the unscaled scale.

### The certificate

At the solution, the directional derivative of $\log L$ toward a point mass at $\eta$ is

$$
D(\eta) = \sum_i \frac{p(y_i \mid \eta)}{(\Psi p)_i} - N = N \sum_i w_i\, p(y_i \mid \eta) - N .
$$

On the grid $D_k = -N y_k \le 0$. By concavity, $\log L(\hat G_{\mathrm{ML}}) - \log L(\hat G)
\le \max_\eta D(\eta)$ (Lindsay 1983; the paper's section 2.9).

The report keeps three things apart:

- the fixed-grid certificate: duality gap, KKT residuals, and $\max_k D_k$ on the grid;
- probes of $D$ off the grid, which are a lower bound on the supremum and are never called a
  certificate;
- the adaptive search's own stops.

A grid optimum does not certify optimal support locations.

### The adaptive grid (Yamada et al. 2021, Algorithms 1 to 3)

**The paper's defaults, transcribed as MANTRA's starting point:**
- initial width `eps` 0.2;
- the floor on `eps`, $\Delta_e$, $10^{-4}$;
- the cycle-to-cycle log-likelihood tolerance, $\Delta_L$, $10^{-4}$;
- the restart tolerance, $\Delta_F$, $10^{-2}$;
- the minimum normalized distance between points, $\Delta_D$, $10^{-4}$;
- the condensation factor, $\Delta_\lambda$, $10^{-3}$.

**Condense.** Keep the points whose weight exceeds $\Delta_\lambda \max_k \lambda_k$, then
re-solve. The objective change from pruning is reported. The paper condenses by this threshold
alone. A further column-pivoted QR condensation, which removes linearly dependent columns (where
the weights are not unique), is in later LAPKB software but not in the paper; whether to add it
is an *open* decision at GC.

**Expand.** For each kept point and each dimension $d$, add the daughters
$\eta_k \pm \mathrm{eps}\,(b_d - a_d)\, e_d$ that lie in the box and are at least $\Delta_D$ from
every point in the normalized $L^1$ distance $\sum_d |\Delta_d| / (b_d - a_d)$.

**Precision schedule.**
- When a cycle's log-likelihood changes by at most $\Delta_L$ and `eps` exceeds $\Delta_e$, halve
  `eps`.
- When `eps` reaches $\Delta_e$, compare the log-likelihood with the previous such point:
  - within $\Delta_F$, stop (`converged_grid`);
  - otherwise reset `eps` to 0.2 and continue.
- `cycle_budget` is the named budget stop.

**Initial grid.** A prefix of an Owen-scrambled Sobol' sequence (`mantra_engine::sobol`, at most 20
effects) in the declared box, where the paper uses Faure points. Both are low-discrepancy and
nested; the difference is declared. The default size is 2048, decided at GC (the paper's Faure
sizes start at 2129; nlmixr2est's default is $\max(2028, 512q)$; Pmetrics 3.2.6 starts from 100).

**Failures.** A support point whose evaluation fails numerically for any subject is recorded with
its reason and is never weighted or expanded: the global search's failed-candidate rule. A subject
with no finite likelihood at any support point is refused by name.

### Shared parameters

The residual parameters, and the fixed effects that no random effect is mu-referenced to, are
updated between cycles by an exact EM step at fixed support. The posterior weights
$P(k \mid y_i) = p_k \Psi_{ik} / (\Psi p)_i$ become weighted latent points (exact zeros dropped)
for the shared surrogate's conditional maximization, which cannot decrease $L(G, \lambda)$ at
fixed $G$.

The fixed effects a random effect is mu-referenced to are confounded with the support's location,
so they are held at their package values as its reference and named (`plan.mu_reference`). After
the shared parameters settle, a final grid pass runs with them held, so the reported $\hat G$ is
the nonparametric maximum for the reported $\hat\lambda$.

This is not nlmixr2est's residual update, which uses extended least squares at posterior-mean
effects. The paper calls estimating its error-model factor $\gamma$ *semiparametric* and refers it
to Yamada et al. (2014).

### The result, simulation and resampling

**The artifact.** `StagePayload::SupportDistribution`, and the artifact
`mantra.support-distribution/v1alpha1`, carry:

- the support points with stable ids, their coordinates and their weights;
- the box;
- the cycle history with the `eps` schedule;
- the fixed-grid certificate and the off-grid probes;
- each subject's posterior weights;
- the shared parameters;
- moments, labelled as summaries;
- for an effect whose individual parameter does not depend on covariates, the support on the
  natural scale.

**What readers do with it.**
- Omega is untouched. Moments enter a parametric stage only by explicit declaration.
- `mantra simulate` draws a support index on a keyed stream, through the mixture's inverse-CDF
  draw lifted to a shared helper. Any kernel-smoothed version would be a different distribution
  and is not offered.
- Diagnostics, uncertainty and derived-metric readers refuse a support distribution by name.

**Bootstrap.** Subject resampling (`mantra_data::replication`) re-solves the weights on the cached
matrix for a fixed support, or reruns the whole search for the adaptive one. Failed replicates are
counted, and no Gaussian covariance is substituted. Support labels are not expected to agree
between replicates. Fitted densities, the objective and predictive summaries are compared.

NPAG is nonparametric maximum likelihood, not nonparametric Bayesian inference. No geometry on
spaces of distributions is built here: that is the roadmap's X tier ("nonparametric manifolds"),
and no issue is filed for it now.

## 7. Reproducibility and parallel invariance

No result depends on a thread or lane count. Every draw comes from a `KeyedRng`
(`MANTRA_RNG_V1`, ChaCha8, the key hashed by SHA-256), and every result records its seed, its run
id and the RNG algorithm.

| Method | Key (seed, run, replicate, subject, purpose) |
|---|---|
| Importance EM, E-step | `importance-em/v1`, iterate, subject, `importance_sampling/draws`, consumed in order so growth appends |
| Importance EM, final evaluation | the evaluation's `importance-sampling/v1`, 0, subject |
| Importance EM, resampling and probes | own purposes on the same key |
| NUTS | `nuts/v1`, iteration, `__chain__/<c>`, `momentum`, `direction`, `multinomial`, `init` |
| Metropolis-within-Gibbs, subjects | the existing `SweepKey` `(seed, run, iteration, subject, chain, kernel)` |
| Metropolis-within-Gibbs, population | `metropolis-gibbs/v1`, iteration, `__population__`, `chain/<c>/<block>` |
| NPAG initial grid | the Sobol' seed and replicate |
| NPAG bootstrap | `npag/v1`, replicate, `__population__`, `bootstrap/rows` |

- **Parallel regions.** Parallelism is only through `mantra_exec`: a leaf `map(Axis::Subject)`
  per evaluation, and chains on a new `Axis::Chain` under `map_outer`, which gives each chain its
  own workers. Chains share no adaptation state.
- **Reductions.**
  - Every population sum goes through `reduce::Accumulator` in subject order, under the runtime
    policy's numerical mode: potential, gradient, GLS terms, $\widehat{\Delta Q}$ and its variance,
    the NPAG objective.
  - The NPAG Newton matrix's rows are formed on the subject axis, each entry a left fold over the
    points in their order, so no entry depends on a thread count.
  - Statistics over draws are left folds.
- **The byte-for-byte test.** `crates/mantra-fit/tests/stochastic_parallel_invariance.rs` compares
  serialized results at 1, 2 and 8 threads (`just stochastic-invariance-smoke`). Each method adds:
  - a clean run;
  - a seed-sensitivity check;
  - its failure paths: for importance EM a failed subject and failed and appended draws, for NUTS
    a divergence and a failed gradient, for Metropolis-within-Gibbs failed proposals, for NPAG a
    failed support point;
  - a resumed run.
- **The samplers.** Beside the kernel tests (`tests/posterior_target.rs`,
  `tests/posterior_gibbs.rs`), the smoke holds both samplers' stages at 1, 2 and 8 threads. Each
  case asserts that its event happened:
  - a clean run of each, with retained effects, and its seed sensitivity;
  - NUTS divergences and failed gradients, from an intercept near zero under a declared step of
    0.5 with no warm-up;
  - failed Metropolis-within-Gibbs proposals from the same intercept;
  - each stage interrupted inside its chains and resumed at another thread count.

  The binary's stage is held at 1 and 8 threads through `--threads`
  (`tests/posterior_sampling_cli.rs`). A posterior predictive simulation of new and of sampled
  subjects is held at 1, 2 and 8 threads (`tests/posterior_predictive.rs`, in the smoke) and
  through `mantra simulate --threads`: its draws are the simulator's keyed streams by replicate,
  and the draw behind each replicate is chosen by the thinning rule alone.
- **Benchmarks.** `validation/parallel/` and `validation/large_scale/` are re-run with the four
  optimizers: the bitwise 1-against-N objective, the Amdahl consistency check and the scaling
  plots. Every benchmark that enumerates the catalog accounts for them.

## 8. Evidence

Each family gets a `validation/` directory: `importance_em/`, `posterior_sampling/`,
`nonparametric/`. Every layer of every directory carries both visual and tabular evidence: each
numbered claim has a figure and a table, both rendered from the same report (the shared
`dashboard_style.py` palette), and its verify script asserts what the prose states. Smoke evidence
runs every commit; full studies run on demand and are stamped with their revision. Oracles live in
`mantra-reference` or in NumPy/SciPy scripts and share no algorithm with production.

| Layer | Figure | Table |
|---|---|---|
| Importance EM against the exact EM | per-iterate parameter traces, MANTRA over the oracle | largest per-iterate difference per parameter |
| Importance EM recovery | estimates against the quadrature MLE by policy and seed, with intervals | bias, spread and failures per policy, every seed counted |
| Ascent and budget | $\widehat{\Delta Q}$ with its bounds and the draw count by iterate | accepted, repeated and stopped iterates, stop reasons |
| Weight diagnostics and qualification | per-subject $\hat k$ and effective sample size, failing fixtures marked | qualification outcome per fixture, coverage of the reported standard error |
| Posterior against exact references | marginal densities against the references; each mean and SD in combined Monte Carlo errors | posterior means and SDs with their MCSE and the references', each difference in errors |
| NUTS against Metropolis-within-Gibbs | overlaid marginals; bulk ESS per subject pass by fixture | R-hat, bulk and tail ESS, divergences, subject passes and wall time per sampler |
| Simulation-based calibration | rank histograms and ECDF-difference bands per parameter | uniformity statistics, unqualified replicates counted |
| Posterior predictive check | predictive intervals over the observed data | coverage by time bin |
| Chain diagnostics against the oracle | R-hat and ESS, MANTRA against NumPy (and `posterior` on demand) | largest difference per statistic |
| NPAG fixed grid | fitted mixing density against the multiplicative-EM oracle; $D$ over a one-dimensional box | objective, duality gap, KKT residuals and $\max D$ against the oracle |
| NPAG adaptive grid | support points and weights over the true atoms; log-likelihood and `eps` by cycle | atom recovery, support count against $N$, stop reasons |
| NPAG bootstrap | replicate densities and objective spread | failed replicates counted, interval summaries |
| External comparisons (on demand) | MANTRA against nlmixr2est, Stan or Pmetrics on the same axes | each side's settings and every semantic difference |

**Importance-sampling EM**
- Exact per-iterate agreement with `mantra-reference/src/em.rs`'s weighted M-step on the
  linear-Gaussian model when the proposal is the exact posterior.
- Convergence to the exact MLE there.
- Recovery against the 15-node quadrature MLE on two nonlinear fixtures, across seeds and the
  three proposal policies, with every seed in the denominators.
- Poor-proposal and failure fixtures, designed to fail qualification.
- nlmixr2est `imp` and `impmap` on demand, matching only model, data and start.

**Bayesian sampling**
- An analytic Gaussian posterior (`reference_gaussian_update`).
- A random walk on the exact population marginal of a linear-Gaussian posterior (test support),
  and an independent NumPy Gibbs sampler of the same posterior, every block exact (the Student's t
  prior as a gamma scale mixture, a conjugate inverse-Wishart, a slice step on `ln s`). Both are in
  `validation/posterior_sampling/` with NUTS's defect record (fixed in 74fdad37), built ahead of
  B5 as its first slice.
- `nuts` against `metropolis-gibbs` on the same target.
- A funnel target for divergence detection.
- Preregistered simulation-based calibration (Talts et al. 2018; Modrák et al. 2023), with proper
  priors only and unqualified replicates counted (`validation/posterior_sbc/`: datasets drawn from
  the prior in NumPy and SciPy, both samplers through `mantra fit`, Säilynoja et al.'s simultaneous
  ECDF band, and a control under a mis-stated inverse-Wishart convention that must fail).
- A posterior predictive check through the CLI (`validation/posterior_predictive/`, every commit):
  `simulate --posterior-sample` of new and of sampled subjects, `vpc` and `plot vpc`, a control
  whose prior conflicts with the data on Ka that the check flags, and a NumPy oracle of the draw
  selection, every prediction, the effects' and residuals' laws and every VPC statistic.
- The diagnostics against an independent NumPy implementation every commit, and against R
  `posterior` 1.7.0 on demand.
- Stan through cmdstanpy on demand, with a hand-written Stan model of the same density, in its
  own environment (`validation/posterior_stan/`, `just on-demand posterior-stan`): Stan's log
  density at MANTRA's draws against the potential, both samplers' posterior means and standard
  deviations against Stan's in combined Monte Carlo errors on twenty of the calibration study's
  datasets, and the samplers' divergences, step sizes and ESS per gradient side by side.

**NPAG**
- `mantra-reference/src/nonparametric.rs` solves the fixed-grid problem by multiplicative EM
  (Schumitzky 1991), an independent algorithm.
- A SciPy oracle; comparisons are of fitted densities and objective, since weights are not unique
  when columns of $\Psi$ are dependent.
- An independent recomputation of the certificate.
- Atom recovery from independently generated discrete truths.
- A one-dimensional brute-force fine-grid check of $\max D$.
- The support count is at most $N$.
- nlmixr2est `npag` and Pmetrics on demand, with their semantic differences (section 2) recorded
  and support labels not compared.

Built (`validation/nonparametric/`, every commit, and `tests/nonparametric_*.rs`):
- the fixed grid against multiplicative EM in `mantra-reference` (objective and densities);
- in one effect, an independent NumPy likelihood at MANTRA's support, a 4001-point fine-grid NPML by
  multiplicative EM, and `D` of MANTRA's solution at every fine-grid point;
- recovery of two atoms in two effects with the residual scale shared, five datasets;
- a fixed-support bootstrap;
- nlmixr2est `npag` on demand (`just on-demand nonparametric-nlmixr2`), both supports scored by the
  NumPy oracle;
- Pmetrics's NPAG on demand (`just on-demand nonparametric-pmetrics`, its own R library at
  `MANTRA_PMETRICS_LIB`). Its assay error reads the observation (pharmsol computes `sd` from `y` for
  every nonparametric algorithm), so it maximizes another law. Every support is scored under both
  laws, and each tool is held to its own certificate on the law it maximized.

**Runs over an hour** are asked about first, after a timed smoke: the importance-EM seed-by-policy
recovery study, the full simulation-based calibration and the adaptive NPAG bootstrap.

## 9. Decisions

Taken here (G0):

- All three families are built in #304. Single-level only; the rest is #308's.
- The names in section 1.
- The measure rule under sampling, and its refusals (section 1).
- Importance-EM weights, failures and the shared M-step unchanged (section 4).
- Two samplers on one target: NUTS on the non-centred state, Metropolis-within-Gibbs on the centred
  one (section 5).
- NPAG in random-effect coordinates with the paper's algorithm and the derived Newton system.
  Mu-referenced intercepts are held. Shared parameters are updated by an exact EM step
  (section 6).
- The stream keys and checkpoint contract (sections 4 and 7).

Open, decided from evidence at:

- **GA (decided 2026-11-18).** The default proposal policy is `hybrid`, re-centred every five iterates.
  The tolerance is $10^{-3}$ nats. $\alpha = \beta = 0.25$ and $\gamma = 0.05$ are kept. Surrogate
  resampling does not ship. The checkpoint layer moves to workstream B, where the samplers' long
  chains need it, and importance EM takes it from there.
- **GB (decided 2026-11-19).**
  - Vehtari's qualification thresholds are kept.
  - A point of zero density is not a failure, including a record refused for zero residual variance
    whose observation lies outside its model there. `metropolis-gibbs` counts it as a rejection
    (`zero_density`), and `nuts` ends the trajectory there as a divergence. #312's refusal outside
    the samplers is unchanged. In the calibration study 92 of the 120 unqualified
    `metropolis-gibbs` samples were unqualified by these alone. The rule first covered positive
    predictions only; a rerun of 80 replicates showed predictions that round to zero further out
    (24 of 80 in warm-up), and the owner widened it.
  - Neither kernel is a default. `metropolis-gibbs` is documented first where its exact blocks
    apply, `nuts` otherwise.
  - No centred NUTS is built. The divergence reason names `nuts.target_acceptance`.
  - Latent retention stays off by default.
- **GC (decided 2026-11-20).**
  - The paper's thresholds are the defaults.
  - 2048 initial Sobol' points; a limit of 2000 subjects.
  - No QR condensation: the weight threshold alone kept no more points than subjects in every run,
    and the certificate held.
  - No bootstrap unless declared.
  - Pmetrics runs on demand from its own R library.
  - The likelihood difference from Pmetrics is documented as a departure from Pmetrics's
    implementation (section 6), not as an equivalent.

Superseded: the issue's first acceptance item asked for separately bounded implementation issues;
the owner's decision to build here replaces it. A residual found during the work that is not the
same investigation continuing is filed as its own issue.

## References

- Yamada WM, Neely MN, Bartroff J, Bayard DS, Burke JV, van Guilder M, Jelliffe RW, Kryshchenko A,
  Leary R, Tatarinova T, Schumitzky A. An algorithm for nonparametric estimation of a multivariate
  mixing distribution with applications to population pharmacokinetics. *Pharmaceutics*
  2021;13(1):42. <https://doi.org/10.3390/pharmaceutics13010042> (Algorithms 1 to 3, section 2.9,
  Appendix A; open access (CC BY 4.0), <https://www.mdpi.com/1999-4923/13/1/42>).
- Lindsay BG. The geometry of mixture likelihoods: a general theory. *Ann. Statist.* 1983;11:86-94.
- Schumitzky A. Nonparametric EM algorithms for estimating prior distributions. *Appl. Math.
  Comput.* 1991;45:143-157.
- Caffo BS, Jank W, Jones GL. Ascent-based Monte Carlo expectation-maximization. *J. R. Stat. Soc.
  B* 2005;67(2):235-251. <https://doi.org/10.1111/j.1467-9868.2005.00499.x> (sections 2.1 to 2.3,
  expressions 7 and 12 to 15); nimble's `buildMCEM` for its $\gamma$ and tolerance defaults,
  <https://search.r-project.org/CRAN/refmans/nimble/html/buildMCEM.html>.
- Hoffman MD, Gelman A. The No-U-Turn sampler. *J. Mach. Learn. Res.* 2014;15:1593-1623.
  <https://www.jmlr.org/papers/v15/hoffman14a.html>
- Betancourt M. A conceptual introduction to Hamiltonian Monte Carlo. arXiv:1701.02434, 2017.
- Betancourt M. Diagnosing suboptimal cotangent disintegrations in Hamiltonian Monte Carlo.
  arXiv:1604.00695, 2016 (Section 3.1, E-BFMI).
- Stan Reference Manual, *MCMC sampling* and *Transforms*. <https://mc-stan.org/docs/reference-manual/>
- Vehtari A, Gelman A, Simpson D, Carpenter B, Bürkner PC. Rank-normalization, folding, and
  localization: an improved R-hat for assessing convergence of MCMC. *Bayesian Anal.*
  2021;16(2):667-718.
- Vehtari A, Simpson D, Gelman A, Yao Y, Gabry J. Pareto smoothed importance sampling. *J. Mach.
  Learn. Res.* 2024;25(72):1-58.
- Talts S, Betancourt M, Simpson D, Vehtari A, Gelman A. Validating Bayesian inference algorithms
  with simulation-based calibration. arXiv:1804.06788, 2018.
- Modrák M, Moon AH, Kim S, Bürkner P, Huurre N, Faltejsková K, Gelman A, Vehtari A.
  Simulation-based calibration checking for Bayesian computation: the choice of test quantities
  shapes sensitivity. *Bayesian Anal.* 2023.
- Gelman A. Prior distributions for variance parameters in hierarchical models. *Bayesian Anal.*
  2006;1(3):515-534.
- Bauer RJ. NONMEM tutorial part II: estimation methods and advanced examples. *CPT
  Pharmacometrics Syst. Pharmacol.* 2019;8(8):538-556.
  <https://pmc.ncbi.nlm.nih.gov/articles/PMC6709422/>
- NONMEM `$ESTIMATION` help, third-party mirror of the author documentation.
  <https://nmhelp.tingjieguo.com/$estimat>
- nlmixr2est 7.0.2 help for `impmapControl`, `impControl` and `npagControl`, read from the
  installed package on 2026-11-18.
