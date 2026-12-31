# First-order Gaussian recovery (issue #305)

`FirstOrderGaussianContinuous` is a separately named population objective, and
`full-fisher-rao-trust-region` is the bounded recovery fitter that optimizes it. Together they are
a cheap stage that can move fixed effects, residual parameters and Omega from a poor start into a
region where a fresh `LaplaceContinuous` fit converges economically (`docs/fit-pipeline.md`). The
objective is a named approximation: it is not `LaplaceContinuous`, not a lower-order Laplace term,
not FOCE/FOCEI and not "the FIM", and MANTRA makes no compatibility claim for it. Issue #222 made a
first-order fit a final estimate of its named law, with a covariance from the law's own Fisher
information, and added the law linearized at the conditional mode (`docs/lower-laplace.md`); this
page keeps the recovery stage's protocol and evidence.

## The objective

For subject `i`, linearized in the random effects at `eta = 0`,

```text
y_i ~ N(mu_i, V_i),  mu_i = f_i(theta, 0),  V_i = J_i Omega J_i^T + R_i
l_i = 1/2 [n_i ln 2 pi + ln det V_i + r_i^T V_i^-1 r_i],  r_i = y_i - mu_i
```

`R_i` is the records' observation variance `Var(y | mu)` at `eta = 0` for the built-in normal
family (additive, proportional, combined, power, SD-additive combined). It is never the
`1 / fisher_weight` working variance a Laplace search metric uses. A log-normal record is stated on
`ln y`, where `mu = ln f` and `J = (df/deta) / f`. The reported `value` is the density of the
original data, with `ln y` added per such record, as `LaplaceContinuous`'s is. `log_scale_value`
omits that term.

The exact score is

```text
d_a l_i = -d_a mu_i^T V_i^-1 r_i + 1/2 tr(V_i^-1 d_a V_i) - 1/2 r_i^T V_i^-1 d_a V_i V_i^-1 r_i
```

and the metric is the full Fisher information of the same law,
`F_ab = d_a mu^T V^-1 d_b mu + 1/2 tr(V^-1 d_a V V^-1 d_b V)`. These coordinates are the
population closures' `[free fixed; free residual (log chart); omega_log_cholesky]`.

### Occasion-level plans (issue #315)

On a plan with an occasion-level block (and a period-level block under it) the law at zero
linearizes every occasion's `kappa` too. A subject with `K` occasion groups and `M` period groups
has the latent vector `[eta; kappa_0; ...; kappa_{K-1}; rho_0; ...; rho_{M-1}]`, and

```text
V_i = J_i blockdiag(Omega, Pi x K, Rho x M) J_i^T + R_i
```

with `J_i` the records' Jacobian at every latent zero, taken by the occasion-aware second-order
pass (`mantra_engine::occasion_execution::simulate_subject_occasion_aware_with_joint_second_order_sensitivities`),
so drug carried from one occasion into the next puts that occasion's `kappa` into later records'
rows. The prior is read block by block (`linearization::linearized_covariance_blocks`), never as a
dense matrix of the whole latent width, and `d V / d pi_c = sum_g J_g (d Pi / d pi_c) J_g^T`. The
Pi (and Rho) log-Cholesky coordinates follow Omega's, in the closures' theta order. With no
occasion block every sum is the single-level law's arithmetic, bit for bit. A conditional or
prior-moment law and an occasion-level residual binding stay refused by name.

### Group-level plans (issue #494)

A group's effect is read by all its subjects, so the unit of the law is the root group: one Gaussian
vector of every record of the group, whose latent vector holds each member's effects (and its
occasions') and each tier's,

```text
V_g = J_g blockdiag(Omega x members, Pi x occasions, Sigma x instances) J_g^T + R_g
```

The records' jets are each member's own, placed at its effects in the group's vector
(`mantra_engine::subject_unit`, the form `docs/saem.md` "Scope" describes). The score, the Fisher
information and the uncertainty are over the package's own coordinates, and the result's
`single_level_form` says which form ran. A failed subject fails its group. On a linear Gaussian
hierarchy the law is the marginal likelihood, which `crates/mantra-fit/tests/group_units.rs` holds it
to.

Evidence: the occasion law reduces exactly to the single-level law with `omega + pi` when each
subject has one occasion, and its score is the gradient of its value on every block, Pi's included
(`crates/mantra-information/tests/first_order_occasion.rs`); the independent 50-digit oracle
(`validation/first_order_gaussian`) carries two occasion fixtures with carry-over and a
correlated two-effect Pi; `validation/occasion_first_order` holds the recovery-stage evidence.

### Lumped occasions, Omega and sigma reads, FREM and process noise (issue #494)

The law at zero also covers four features of a single-level plan. Each is exact for the first-order
law it states, in the value, the score and the full Fisher information
(`mantra-information/src/first_order_extensions.rs`):

- **Lumped occasion effects** (`iov_lumped`). An occasion's copy of the effect acts in the records
  after its occasion starts, carry-over included, so `J_i` comes from the same occasion-aware pass and
  the prior stays the subject block with its `same` replicas.
- **A free `omega` or `sigma` read in an expression** (#97). The read moves the mean, `J` and `R` as
  well as the prior. It is differentiated as a coordinate of its own and folded onto the coordinate it
  reads, `T' s` and `T' F T`. The `block_diagonal` information is refused by name here: one parameter
  is then in the mean and in the covariance.
- **Continuous baseline covariates of a FREM plan.** The records and the observed covariates'
  coordinates are one Gaussian vector, `N([f; mu], J_+ S J_+' + diag(R, 0))`, with `S` the joint
  covariance of effects and covariates. A missing covariate is left out, which is its marginalization.
  The covariate means and the joint factor's covariate rows are the layout's `frem` block, after
  Omega's.
- **Process noise with an exact Kalman law.** Given `eta = 0` the records have a dense joint covariance
  (`docs/differential-sde.md`), which takes the place of the diagonal `R`, with its derivatives in the
  diffusion and measurement parameters. Beside lumped or occasion effects or an `omega`/`sigma` read
  it is refused by name.

The conditional and prior-moment laws, and the designs that read the first-order information, refuse
all four as before.

Evidence: `crates/mantra-information/tests/first_order_extensions.rs` writes each law out as a dense
normal density, with the oral kernel's superposition or the diffusion's covariance in closed form and
`J` by differences, and holds the value, the score and every Fisher entry to it. It rejects, in turn,
an occasion effect that acts in every record, a read held constant, covariates taken as independent
of the effects, and process noise left out of the covariance.
`crates/mantra-fit/tests/first_order_features.rs` fits four models that are linear in their effects,
where this law and the marginal likelihood are one, and ends at the optimum `rtr` finds for
`LaplaceContinuous`.

Value, score and Fisher come from one differentiated-law assembly:
`mantra-information/src/first_order_gaussian.rs` over `first_order_marginal.rs`'s `subject_law`.
The Fisher is `first_order_fisher_rao_information`'s (issue #49), bit for bit, and nothing
linearizes the model a second time. The experimental `block_diagonal` variant is a named
comparator and never replaces `full` silently.

`mantra evaluate-population --population-objective first-order-gaussian-continuous` writes one
evaluation (`mantra.first-order-evaluation/v1alpha1`). It contains:

- the declaration: name, observation scales, normalization, linearization point, random-effect
  treatment, hierarchy, residual variance, Fisher source and variant, and execution provenance;
- the layout, by block and label;
- record counts (observed, dose, missing, excluded, censored, aggregate);
- each subject's contribution, and every failure.

The law has no endpoint terms: each subject's records are one joint Gaussian whose covariance
couples them across endpoints. A first-order fit's objective decomposition (issue #225,
`docs/objective-decomposition.md`) is therefore `unavailable` by name (`joint_gaussian_law`).

## What it refuses

Before any subject is evaluated, the objective refuses by name every plan whose density has a
term the first-order law does not:

- **Hierarchy:** a population mixture. Occasion- and period-level effects and `iov_lumped` are
  linearized with `eta` (above), and group-level effects with their group's (above); the conditional
  and prior-moment laws refuse them.
- **Likelihoods:** custom likelihoods, which include transform-both-sides, sample-size-scaled,
  mixed, hidden-Markov, library-distribution and aggregate likelihoods (all desugar to custom).
- **Plan features:** residual-effect bindings, observed lags, categorical and ordinal FREM
  covariates (a cell mixture and an interval probability are not Gaussian), process noise with no
  exact Kalman law. The conditional and prior-moment laws also refuse every FREM covariate, free
  omega/sigma read and process noise.

A censored record, in any direction, fails its subject by name with its source rows. Missing and
excluded records contribute nothing and are counted. Dose records shape the predictions and are
counted.

Every subject is evaluated. An evaluation with a failed subject carries no value, score or Fisher,
and every subject stays in `total_subjects`. The refusal suite is
`crates/mantra-information/tests/first_order_gaussian_refusals.rs`.

## The recovery step

At an accepted point `q` with score `g` and applied metric `G`:

```text
p = -G^-1 g,  s = min(1, radius / |p|_G) p,  pred = -(g's + s'Gs/2)
ared = L(q) - L(R_q(s)),  rho = ared / pred
```

This is the minimizer of the model in the ball `|s|_G <= radius`. The model and the ball share
one positive metric, so no general trust-region solver is needed. `R_q` is the chart's own
retraction (`chart::apply_coordinates`). Every covariance moves on its log-Cholesky chart and is
carried by its factor.

A trial is eligible only when all of these hold:

- `pred` is positive and finite;
- its Omega is above `FitConfig::covariance_pivot_floor` (a trial at the floor is refused and
  counted, never clamped);
- its evaluation is complete and finite.

The radius moves by the declared rules (`FisherRaoTrustRegionPolicy`): acceptance ratio, shrink
threshold and factor, grow threshold and factor at the boundary, radius bounds, and an evaluation
budget. Those rules are in every result. The `provisional_v0` preset is the marginal fitters'
historical rule and is labelled uncalibrated (`calibrated: false`). Issue #305's preregistration
calibrates and freezes the rules before any held-out comparison.

The metric is factored unmodified first, in chart units (`metric_spectrum::regularize`).

- Where it does not factor with full rank, it takes the repository's relative chart-unit ridge
  schedule. It never takes an absolute raw-unit ridge.
- A real-domain coordinate that carries exactly no information is refused by name.
- A covariance coordinate the metric does not inform takes the random-effect information
  `(N/2) tr(S S)`. The step records which coordinates did.

Each iteration records:

- the objective and the natural-gradient norm `sqrt(g' G^-1 g)`;
- the unmodified metric's outcome, rank, smallest eigenvalue and condition, and the ridge taken;
- the radius, the step's metric length and the fraction of the full step;
- `pred`, `ared` and `rho`;
- whether the step was accepted, the refusal and its detail;
- the evaluations made.

Every trial is evaluated in full, so an accepted trial's derivatives are the next iteration's.

The episode stops on one of these, and only the first two can be convergence:

- `geometric_gradient`: the natural-gradient norm under `gradient_tolerance`.
- `objective_resolution`: an accepted step whose predicted and actual reductions are both within
  `1e-12 max(1, |L|)`. It is convergence only under `gradient_tolerance x
  plateau_gradient_multiplier`.
- `radius_exhausted`.
- `no_admissible_direction`.
- `iteration_budget_exhausted` or `evaluation_budget_exhausted`.
- `evaluation_failure`: the start could not be evaluated.

A budget-limited point with a complete finite evaluation is reported as `finite_accepted_point`.
It is a seed for a later stage only under an explicit continuation policy, and it is never
convergence.

The result (`FirstOrderFitResult`) has no conditional modes and no conditional-Hessian audit (the
objective has no Laplace blocks; the declaration says so). Since issue #222 it carries the
estimate's uncertainty from the law's own Fisher information (`docs/lower-laplace.md`), over every
coordinate of the law: on an occasion- or period-level plan Pi's and Rho's log-Cholesky coordinates
too, after Omega's, with each Pi and Rho cell summarized on its natural scale (issue #319); `mantra fit`
refuses a marginal fit's uncertainty options (request, draws, dOFV) on it. `--no-uncertainty`, on
`mantra fit` or on `fit-pipeline` for its first-order stages, leaves the section out and records
why in `uncertainty_not_requested` (issue #475); nothing else in the result changes. The other
recovery stages compute no parameter uncertainty, so the flag changes nothing in theirs. It still carries boundary diagnostics: Omega near singular, pivot-floor
refusals, and a variance or residual scale whose coordinate the Fisher does not inform in chart
units, which is collapsed.

Two experimental step controls of the same fitter, `line_search` and `chart_quasi_newton`, are the
ablation's comparators: the natural-gradient direction under the shared Armijo rules, and a BFGS
direction in the chart's raw coordinates. Neither replaces the trust region silently.

## Running it

```sh
mantra fit MODEL EVENTS --optimizer full-fisher-rao-trust-region \
  --population-objective first-order-gaussian-continuous [--first-order-information block-diagonal] \
  [--fisher-rao-request RULES.json] [--bundle DIR]
```

This writes a `mantra.stage-result/v1alpha1` (bundle artifact `fit_stage_result`). Every reader
of a marginal fit (`--fit-result`) refuses a first-order stage result by name. Every other
optimizer refuses the first-order objective, and `full-fisher-rao-trust-region` refuses the
marginal one.

## Evidence

- `validation/first_order_gaussian/`: value, score and Fisher against an independent 50-digit
  sympy/mpmath oracle, with a closed-form and a finite-difference score. It covers every residual
  family, an ill-conditioned Omega and the linear mixed model, and checks mantra's score at the
  oracle's maximum-likelihood point.
- `crates/mantra-fit/tests/first_order_recovery.rs`: the fitter reaches the oracle optimum, its
  trace, budgets, pivot-floor refusals, every refused request, thread invariance, the comparators,
  and the same steps under a change of the data's units (`2^20`, `2^-20`).
- `validation/first_order_recovery/`: the preregistered poor-start ablation. The protocol was frozen
  from a development pilot on 2026-10-27. On the held-out fixtures the recovery step raised
  adverse-start recovery of the final Laplace fit from 39/80 to 65/80 (paired interval excluding
  zero). It missed the frozen ordinary-start non-inferiority margin narrowly, and the p90 total-cost
  ceiling (4.7 against 3). Under the frozen rule the documentation does not recommend the
  FO-then-Laplace preset for poor starts. The stage is opt-in and pipeable either way (a declared
  stage of `mantra fit-pipeline`; it was never a candidate for a default).
