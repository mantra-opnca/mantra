# CLAUDE.md

Guidance for Claude Code sessions working in this repository.

## What MANTRA is

MANTRA (Manifold Analysis and NLME Transport Runtime Architecture) is a
geometry-first population PK/NLME runtime. The organizing idea is a **portable
model package**: one scientific model definition should support simulation,
likelihood evaluation, information analysis, fitting, and language bindings
without being rebuilt per task, and without numerical policy or dataset
bindings leaking into the model itself.

Roadmap G0 is complete at the baseline recorded in `AGENTS.md`; G1 population
geometry and commutability is the active release tier. This is still not a claim
of broad compatibility with NONMEM, FOCEI, or other established modeling
languages. Do not describe MANTRA as NONMEM/FOCEI-compatible; the population
objective is named `LaplaceContinuous` deliberately to avoid that claim. An opt-in
`AdaptiveGaussHermiteContinuous { nodes_per_dimension }` objective (issue #252, `docs/agq.md`) is an
analysis request on `FitConfig`, never part of the model package or runtime policy, and is always named
and declared; `n = 1` resolves to `LaplaceContinuous`. `LaplaceExpectedCurvatureContinuous` (issue #222, `docs/lower-laplace.md`) is a third
marginal approximation: the one-node term at the exact mode with the expected-information
curvature, exact gradient and Hessian through `mantra-information`'s
`expected_curvature_closure.rs`; every site that routes by the approximation matches on
`MarginalApproximation::kind()` exhaustively and every non-Laplace closure is chosen in
`mantra-fit`'s `adaptive_closure.rs` (`NonLaplace`). `FirstOrderGaussianContinuous` (issue #305,
`docs/first-order-recovery.md`) is a separately declared objective (`FitConfig::population_objective`,
never a `MarginalApproximation`): the first-order Gaussian law at `eta = 0` with the observation
variance `Var(y | mu)`, its exact score and full same-law Fisher from one assembly
(`mantra-information`'s `first_order_gaussian.rs`), optimized only by `full-fisher-rao-trust-region`,
whose result is a `mantra.stage-result` (`mantra-fit`'s `stage.rs`); on an occasion-level plan
(issue #315) every kappa is linearized at zero with `eta`, `V = J blockdiag(Omega, Pi x K, Rho x M) J^T
+ R` read block by block (`linearization::linearized_covariance_blocks`), Pi's and Rho's log-Cholesky
coordinates after Omega's, the jets from the occasion-aware pass, and a group level stays refused. Issue #222 (`docs/lower-laplace.md`)
added `FirstOrderConditionalGaussianContinuous`, the same law linearized at each subject's exact
conditional mode and differentiated through it (residual variance at the population prediction),
through the one linearized-law builder (`mantra-information`'s `linearization.rs`, the caller
declaring point and residual term); a fit of either law is a final estimate of that named law, its
covariance the inverse of the same law's Fisher information over every block, Pi's and Rho's
included (`first_order/uncertainty.rs`, #319), the
conditional law's also with its modes and audit, and never an estimate of a marginal objective. `mantra fit-pipeline` (`mantra-fit`'s
`pipeline.rs`, `docs/fit-pipeline.md`) runs ordered stages, each starting from exactly what the shared
estimate transfer (`mantra_model::estimate_transfer`, also behind `project transfer`) writes into the
package; a project runs each stage as an attempt linked by `initialized_from`. Only a final
marginal-integral stage meeting its own convergence rule is authoritative. Issue #315 runs stages on
every latent structure: a marginal stage on a structured plan is its structure's `rtr` fitter
(`StagePayload::StructuredFit`, the tagged `AnyFitResult`, with the stage's own `latent_structure`
settings), the first-order law runs on single-level and occasion-level plans, the iterative
two-stage, conditional and prior-moment stages on single-level plans only, and a stage not defined
for the plan's structure is refused by name before any stage runs (`PipelineRequest::validate_for`).
`validation/occasion_first_order` is the evidence.
`IterativeTwoStageGaussian` (issue #307, `docs/iterative-two-stage.md`; optimizer
`iterative-two-stage`) is a second recovery stage, an EM iteration over the shared run context:
each E-step is a complete production `LaplaceContinuous` evaluation read as a Gaussian at each
subject's mode (`eta_whitened` and `W^-1` from the Laplace term's own factor, kept by the
never-serialized `RuntimePolicy::retain_conditional_covariance`), and the M-step is the shared one
in `mantra-fit`'s `expectation_maximization/` that SAEM (#54) and importance EM (#304) are to call
unchanged: weighted latent points per subject, sufficient statistics through the one reducer,
Omega in closed form through its factor (`L chol(S_w)`; dense, block-diagonal, held and `same`
structures, never a projection), mu-referenced population parameters by GLS in the whitened basis
(`mantra-model`'s `mu_reference.rs`: declared by `bounded_variability` at its desugaring or proved
structurally; a time-invariant covariate's coefficient read by no other parameter is part of the
mu, fixed adjustments are offsets, a time-varying or shared one goes to the surrogate, named), and
the declared `ConditionalGaussianMomentSurrogate` (`Q = sum w [nll_obs + 1/2 tr(C A)]`, exact
derivatives from the joint fourth-order pass) for everything else, by `rtr_core`. Its stops are
named (`fixed_point`, `laplace_resolved`, `laplace_increase`, `budget`, `failed_subject_update`,
...); a failed subject refuses the iteration by default, never leaves `N`. Its result carries a
latent seed that a following stage uses by default (`StageRequest::latent_seed`,
`FitConfig::latent_start`): it only starts the destination's searches. Linear-Gaussian EM/ECM and
complete-data stationarity oracles are in `mantra-reference`'s `em.rs`. `PriorMomentGaussianContinuous` (issue #222, research pilot,
`docs/lower-laplace.md`) is a third Gaussian law of the records beside the two first-order ones
(`GaussianLaw::PriorMoment`, `FitConfig::population_objective`): the records' prior moments under a
fixed closed-form product Gauss-Hermite rule (3 or 5 points per dimension) in the moving basis'
whitened coordinates, its score and Fisher from the same law assembly
(`mantra-information`'s `prior_moment_gaussian.rs`), refused by name outside single-level plans of at
most three effects with an additive residual; it is not promoted, and its preregistered comparison is
`validation/prior_moment_gaussian/`.

`StochasticApproximationEm` (issue #54, `docs/saem.md`; optimizer `saem`, `--saem-request`) is an
opt-in **reference** stage, never the production estimator and never called exact: SAEM whose
E-step is Metropolis-Hastings chains on each subject's conditional distribution (`mantra-engine`'s
`conditional_sampler.rs`: prior-independence, random-walk and coordinate-walk kernels in the
whitened basis, scales adapted only while declared, every draw keyed by `(seed, run, iteration,
subject, chain, kernel)`, a numerically failed proposal counted and named, never a draw) and whose
M-step is the shared one unchanged: `SufficientStatistics::blend` for the stochastic-approximation
average and `shifted` to re-centre it after each M-step, and the surrogate over the retained
iterations' states with their averaging weights (`retained_iterations`; `surrogate::
conditional_maximization` is the step both EM drivers take, and a draw costs it one second-order
pass). Its two phase lengths are its budget (`FitConfig::max_iterations` is not read); a completed
schedule is never convergence, only `stationary` is (the Newton decrement of the averaged
complete-data score in the averaged information within `stationarity_tolerance`); it evaluates the
declared evaluator once, at its last iterate, and is never authoritative in a pipeline. The default
`step_exponent` is 0.7, not the textbook 1: the burn-in's iterates are unbiased but wander with a
lag-one autocorrelation near 0.9 where EM is slow, and a `1/k` step removes the offset it ends at
only polynomially (`validation/saem/README.md`, "Schedules"). Which records it takes is decided for
the M-step over draws, never for the two-stage stage's spread term (issue #355,
`expectation_maximization::Consumer::DrawMStep`): left-censored records on a built-in normal error
(scored by their tail, `-ln Phi`) and `poisson` likelihoods, each recovered against an independent
quadrature of the exact marginal (`validation/saem/README.md` section 7), by SAEM and by
importance-sampling EM alike (issue #356 lifted the latter's `poisson` refusal: a custom likelihood's
record derivatives are taken in `prediction / s` for `s` a power of two, and every jet's logarithm in
its value's binary units, `mantra_model::binary_scale`, so `y / lambda^2` no longer overflows at a
far-tail draw); every other censored or discrete family is refused naming what is not shown. The
**Louis information**
(`InformationKind::CompleteDataLouis`, `mantra-information`'s `louis.rs`; `mantra information
--kind complete_data_louis --louis-request`) is the exact marginal likelihood's observed
information by Louis' identity over the same sampler, with no Laplace approximation: an observed
information, estimated stochastically, with the Monte Carlo error of every entry read across chains
(a Student's t with `chains - 1` degrees of freedom) and the latent variable declared
(`LatentCentering`, read from the M-step's mean design by `expectation_maximization::
latent_centering`: the individual parameter wherever the plan is mu-referenced, since with the
random effect held about 98% of the identity's first term is cancelled and the estimate has no
digits). As an uncertainty metric (`MetricOperator::CompleteDataLouisInformation`) it is never
qualified (`metric_monte_carlo`), and the dOFV test and connection-aware draws refuse it. The
oracles are `mantra-reference`'s `saem.rs`; `validation/saem/` is the evidence.
`ImportanceSamplingContinuous` (issue #54; optimizer `importance-sampling`, `--importance-request`,
`mantra-engine`'s `importance_sampling.rs`, `mantra-fit`'s `importance/`) is the evaluation that
follows a SAEM stage in a pipeline: a Monte Carlo estimate of the exact marginal likelihood at the
point given, each subject's integral sampled from a Student's t or normal proposal at its
conditional mode with the conditional covariance the Laplace term's own factor gives (the Laplace
evaluation places the proposals and enters nothing else). It moves no parameter
(`population_updates` must be zero), is never converged or
authoritative, reports its standard error and its log's expected bias, keeps a zero-weight or
numerically failed draw in the denominator (a failed draw unqualifies it), and is qualified only
on its declared effective-sample-size rule. On request (`diagnostics`, issue #304) it adds each
subject's Pareto `k` (R `posterior`'s `pareto_khat` to `1e-12`, never used to smooth) and a tail
and a mode probe on their own streams; it reads a population prior as an added term.
`ImportanceSamplingEm` (issue #304, `docs/importance-em.md`, `docs/extended-inference.md` section 4;
optimizer `importance-em`, `--importance-em-request`, `mantra-fit`'s `importance_em/`) is Monte Carlo
EM over the same sampler (`ProposalSampler`, whose stream is keyed by iterate and grows by appending,
so a larger sample keeps its prefix) and the shared M-step unchanged: proposals by mode and curvature
(IMPMAP-like), by the previous draws' moments (IMP-like) or a declared hybrid; only draws with a
positive weight become points; each step accepted by Caffo, Jank and Jones's ascent rule (the change
in `Q` at the same draws, its ratio-estimator standard error, appended draws until the lower bound is
positive, the next start sized by their equation 15), `stationary` only on the upper bound below a
declared tolerance at an iterate with no failed draw; its one objective is the evaluation-only
estimate at its last iterate on its own streams, the surrogate and its changes reported apart.
`BayesianJointContinuous` (issue #304, `docs/posterior-sampling.md`, `docs/extended-inference.md`
section 5; optimizers `nuts` and `metropolis-gibbs`, `--sampling-request`, `mantra-fit`'s
`posterior_sampling/`) is the joint posterior of the population parameters and every subject's
random effects under a required population prior (each natural-measure factor with its Jacobian on
the chart), sampled by NUTS on the non-centred state (`eta = B(c) w`) or Metropolis-within-Gibbs on
the centred one (exact inverse-Wishart and mu-shear draws where they exist, walks elsewhere): a
`StagePayload::PosteriorSample`, never converged or authoritative, with chart and natural summaries
(natural ones from the mapped draws), rank-normalized R-hat, bulk and tail ESS and MCSEs
(`mantra_engine::chain_diagnostics`), per-chain statistics, a declared qualification rule (a failed
gradient or proposal after warm-up unqualifies it; one in warm-up or the step-size heuristic is reported,
not unqualifying; a point of zero density, a zero-variance refusal whose observation lies outside its
model included (`mantra_engine::zero_variance::is_zero_density`, gate GB), is a rejection counted as
`zero_density` or a NUTS divergence, never a failure, and #312's refusal elsewhere is unchanged), and its draws as a `mantra.posterior-draws/v1alpha1`
NDJSON artifact under the digest the result records (moved out of the result by a bundle writer). Its
`model` is its start unless `output_model` declares a posterior mean or median, named as a summary;
every reader of a marginal fit refuses it by name. `mantra simulate --posterior-sample` simulates one
replicate per draw a declared thinning rule selects, of new subjects or of the sampled subjects at
their retained effects (`posterior_sampling::posterior_predictive`,
`mantra.posterior-predictive/v1alpha1`, read by `mantra vpc` as a posterior predictive check;
`validation/posterior_predictive` is the evidence; `validation/posterior_sbc` calibrates both samplers by simulation, and `validation/posterior_stan` compares them with Stan on demand). `DiscreteMixingContinuous` (issue #304, `docs/nonparametric.md`, `docs/extended-inference.md` section 6;
optimizer `npag`, `--support-request`, `mantra-fit`'s `nonparametric/`, the matrix in `mantra-engine`'s
`support_likelihood.rs`) is NPAG: a discrete mixing distribution of the random effects on a support in a
declared box (the package's Omega never read; each record scored by the package's residual error at the prediction, a departure from Pmetrics, NPAG's originator, whose assay error is evaluated at the observation, stated as such in `docs/nonparametric.md`), by Burke's primal-dual interior point on each grid
(`interior_point.rs`, the `N x N` system, rows scaled, a certificate on the grid and off-grid probes never
called one) and Yamada et al.'s adaptive grid (`grid.rs`: condense, expand, the `eps` schedule, named stops),
the shared parameters by rounds of the shared surrogate's EM step at fixed support (mu-referenced fixed
effects held as the support's reference); `StagePayload::SupportDistribution`, `mantra.support-distribution/
v1alpha1`, `mantra simulate --support-distribution` (an inverse-CDF point per subject on a keyed stream), a
declared subject bootstrap; multiplicative EM in `mantra-reference`'s `nonparametric.rs` is the oracle.
Every stochastic path here is bitwise
thread-invariant and one smoke holds it (`crates/mantra-fit/tests/stochastic_parallel_invariance.rs`,
`just stochastic-invariance-smoke`: 1, 2 and 8 threads, with a failed subject, failed proposals,
failed and appended draws, NUTS divergences and failed gradients, failed Gibbs proposals and resumed
samplers; and the SAEM and sampler stages through the binary).

The general first-order path (issue #341, `docs/execution-contract.md`,
`validation/first_order_cost/`) changes in cost, never in bits:
- A plan body keeps its data reads, residual parameter ids (`residual_parameter_count()` copies
  nothing) and the one-compartment kernel's individual-parameter tape (`individual_tape.rs`), and a
  value-only update carries them.
- The first-order pass builds no per-record Hessian.
- The posterior sampler's gradient binds each subject's covariates, as every other reader does.
- Inline `ForwardValue` storage was slower than `Vec` and is parked as patches.
- `first_order_allocations` holds a sampler gradient's allocation count.
- Issue #362, still bit for bit: the one-compartment step reads its decay factors from the previous
  step where the interval recurs (`kernel_steps::one_compartment::GapMemo`, inside the rates, so a
  change of rates empties it). The first-order pass runs in lanes of `FirstOrderFixed<N, F64x<L>>`
  (`first_order_lanes.rs`, `with_fixed_first_order_width!` up to 12) for every lane-form kernel.
  It is reached through `lane_passes::observation_nll_joint_gradients` and `..._at`, scored by the
  one `FirstOrderFrame`. The NUTS gradient (`PosteriorSampleResult.lanes`) and the quadrature
  gradient's nodes take it under `--lanes`.

A **population prior** (issue #202, `docs/population-priors.md`) is an analysis request,
`mantra.population-prior/v1alpha1` (`FitConfig::population_prior`, `mantra fit --population-prior`),
never part of a model package: declared factors (`scalar` normal/lognormal/student_t/beta/
inverse_gamma, `multivariate_normal` over a named subset, `inverse_wishart` on one covariance unit,
an explicit improper `flat`), each on a declared measure (`natural` or `chart`, never defaulted; no
Jacobian is added because a fitter steps in a chart). Every catalog optimizer then minimizes the
objective's negative log-likelihood plus the prior's (a MAP estimate, named `map(<objective>)`,
recorded with both parts in `population_prior` on every result): one `ResolvedPopulationPrior`
resolved against the plan once and bound by `(block, offset)` to each fitter's chart or theta order
(`mantra-fit`'s `population_prior/`), added outside every likelihood routine and cache. The
inverse-Wishart has two named readings, `nwpri` (`Psi = df * omega_p`, NONMEM's arithmetic as its
7.5.1 guide's inverse-gamma substitution implies; its matrix is never called a mode) and `mode`
(`Psi = (df + q + 1) M`); no NONMEM comparison was available and no compatibility is claimed. The
iterative two-stage stage is a MAP-EM (conjugate Omega update, penalized GLS). A prior-informed
fit's uncertainty report adds `posterior_local` (likelihood metric plus the prior's exact Hessian),
which qualifies it; draws, dOFV, SIR and the covariate score screen refuse such a fit, and a project
comparison ranks only fits under one prior (`CheckRule::PopulationPrior`). `mantra prior check`,
`prior predictive` and `prior from-fit` (a verified bundle or a project attempt, by digest; marginal
covariance; caller's degrees of freedom; events reuse refused) complete it.
`validation/population_prior/` is the evidence.

**Segmented IOV with inferred breakpoints** (issue #293, `docs/segmented-iov.md`,
`validation/segmented_iov`): a random-effect block at `level: inferred_occasion` (`max_breakpoints`, a
fixed or fitted `count_law`, `location_law: uniform_over_admissible_cut_sets`, `inadmissible_count:
renormalize|error`, never defaulted) is an occasion effect whose boundaries are unknown. Every
admissible cut set among a `mantra.segmentation-request/v1alpha1`'s candidate records is marginalized
exactly as `SegmentedIovMixtureLaplace`: the log-sum-exp of occasion Laplace terms under `ln p_K - ln
N_K - ln sum_A p`. It is never `LaplaceContinuous`. The pieces:

- **Evaluation.** `mantra-engine`'s `segmentation.rs` enumerates the cut sets and gives the prior;
  `mantra-information`'s `segmented_mixture_closure.rs` evaluates the objective, its occasion terms
  through the exact log-determinant closure (`occasion_exact_closure.rs`; `--occasion-logdet exact`
  opt-in for ordinary occasion fits), and `segmentation_report.rs` reports it (`mantra
  inspect-segmentation`).
- **Fitting.** `mantra-fit`'s `segmented_fit.rs` fits by an exact-Hessian trust region (`mantra fit
  --segmentation-request`). A fitted count law that reaches a face of its simplex refits on that face
  by its KKT condition (`segmented_count_face.rs`).
- **Uncertainty and diagnostics.** The uncertainty is the observed Hessian's inverse. A collapsing
  variance is named by the objective's empirical score information in chart units, since the
  objective has no expected information.
- **The comparator.** `SegmentedIovProfileMap` selects each subject's segmentation; its uncertainty is
  refused.
- **Simulation** (`mantra simulate --segmentation-request`) draws each subject's segmentation from
  its prior.
- **The sequential IMM** (`mantra imm`, `mantra-engine`'s `imm.rs`, Bayard and Jelliffe) filters each
  subject over an NPAG stage's support named by digest. Each interval is restarted from the mixed
  amounts as a literal `initial_state` at a `StateStart` and scored by the plan's own observation
  term. It is exact with one point (the restart reproduces the uninterrupted likelihood), and checked
  against `validation/scripts/imm_reference.py`.
- **Stage 3** (continuous cut times, `--ordered-time`, `ordered_time.rs`: each count desugared into a
  single-level model whose occasion effect switches by a `select` on the time clock at
  order-statistic cut times) is a research evaluator only. Gate G3 declined it: its Laplace term over
  the cut times errs by up to 1.28 nats against the exact integral (RQ5).

A **held interior covariance cell** (issue #209, `docs/model-ir.md` "Held parameters",
`mantra_model::held::HeldTarget::CovarianceCell`) holds one `Cov(a, b)` at its declared number while both
variances are fit: a slice of the covariance cone, not an index exclusion, so its chart
(`mantra-manifolds`' `CholeskyPattern::with_held_cells`, `factor_jets.rs`) drops the one coordinate of
`L_ij` and solves it, `L_ij = (c - sum_{k<j} L_ik L_jk) / L_jj`, a bijection onto the whole slice (always
positive definite, no branch); the value and its exact first and second derivatives are one primitive read
by the natural Jacobian/Hessian, the moving basis (a dependent entry of `B`) and the EM M-step (a Newton
solve of the constrained maximizer, `held_cell.rs`). The matrix carries `c` to the bit; `HeldFixed` is
tagged on the cell alone. A held **correlation** (issue #325, `HeldTarget::CorrelationCell`) is the same
chart family where the pair's second effect is its group's first (`L_ij = t sqrt(sum_{l != j} L_il^2)`,
`t = rho / sqrt(1 - rho^2)`; at a later column no global chart exists, a quadratic with a negative
discriminant, so the plan is reordered to put the shared effect first, and a correlation beside a covariance cell in its own row is refused by name, the two being held together in different rows), its cell tagged `held_correlation`
with a standard error. An inverse-Wishart over a unit containing a held cell is the same density read on the
slice (`inverse_wishart.rs`, the factor jets), a held cell works on a mixture and a FREM plan, the PharmPy
adapter maps it to `Parameter(fix=True)`, and `same`/relation/group neighbours are refused by name. The occasion
fitter reads a held request (issue #325, free-coordinate closures: `OmegaPrecomputedDerivatives::for_pi`/`for_rho`,
the engine tensor's held residuals dropped, a fully held block a zero-dimension point), and its uncertainty report
tags every held entry as the single-level report does (`OmegaCellClassifier`, `place_omega` and the Pi tier are
shared with it), as do the group, group-chain and group-with-occasion fitters (the engine's observation tensor
holds every residual and `restrict_to_free_residuals` drops the held rows), a structured pipeline stage's header
naming what it held, and a group tier's own `Sigma_group` holds a group, a cell or a correlation as Pi does
(`HeldParameters::group`, `group_free_coordinate_entries(tier)`, `OmegaPrecomputedDerivatives::for_group`, the
report's `CovarianceTier` over `group_covariance_tier`); an occasion- or period-level (Pi, Rho) cell or
correlation is the Omega cell's chart on a dense block (`free_pi_pattern`/`free_rho_pattern`,
`pi_free_coordinate_entries`, the tiers' report through `CovarianceTier`); a held correlation beside a
later column is held with the plan compiled in the order that puts the pair's shared effect first
(`HeldParameters::reorders`; the fitted model lists the effects as the fit ran them). `validation/parameter_holding/` (Comparisons 4 and 5) is
the evidence.

**Parameter relations** (issue #98, `docs/model-ir.md` "Parameter relations",
`mantra-model`'s `parameter_relations.rs`) are part of a model package: `same`, `factor` and the
orderings `lt`/`le`/`gt`/`ge`, each naming dependents, same-length sources and (every kind but `same`)
an auxiliary, an ordinary stored parameter that is the one coordinate the relation adds (a vector of
dependents shares it; `positive` for a strict ordering, `nonnegative` on the square chart for `le`/`ge`,
which reaches equality). Stored values that do not satisfy a relation are refused by name, and every
coordinate mutator, transfer and design world completes the relations from what it wrote. A theta
relation is lowered at compile time (every `fixed` read of a dependent rewritten, the dependents out
of `fixed_parameter_ids`). A sigma relation is not lowered: the dependent keeps its residual slot but
owns no coordinate, the auxiliary is a residual coordinate after the endpoints' slots, and every
engine site folds what it computed on the slot onto source and auxiliary (`ResidualFold`), the
higher-order passes composing duals; residual scales relate by ratio only. An Omega relation
(`block`, `form: variance|sd`) is a scaled replica: the latent dependent sub-block a `same` replica of
the source, every read `sqrt(s) eta'`, evaluations listing `latent_effects`, and the auxiliary
informed on the fixed-effect metric as a covariance coordinate. Reports tag a dependent `derived`
(or `tied_to`) with its chained Jacobian row. The occasion and group fitters refuse sigma relations (they read held parameters, issue #325). `validation/parameter_relations/` is the evidence.

**Bayesian covariate search** (issue #379, research, `docs/bayesian-covariate-search.md`,
`validation/covariates_bayesian/`): a grouped regularized horseshoe and a Bayesian group LASSO as one
shared density (`mantra-fit`'s `population_prior/shrinkage.rs`: `ShrinkagePrior`, scale mixture
`beta_k = z_k s_g(a) / u_k`, every scale's law a declared `ScaleDistribution`, never defaulted).
- As population-prior factors (`regularized_horseshoe`, `bayesian_group_lasso`) they are
  **hierarchical**: only `nuts` and `metropolis-gibbs` read one, and every reader that reports a
  point refuses it by name (`population_prior::refuse_hierarchical`).
- The sampled state gains the hyperparameters (`[c; w; a]`); a draw's `population` stays chart
  coordinates and its `auxiliary` lists them, both skipped when empty so no existing artifact moves.
  The Gibbs sampler's hyper step draws exactly where the law is conjugate and walks elsewhere.
- `mantra held-out-density` (`posterior_sampling/held_out.rs`): held-out subjects' log predictive
  density by importance sampling at each subject's mode, `PosteriorPredictiveHeldOutDensity` over a
  sample's draws or `PlugInHeldOutDensity` at a fit, one estimator for both.
- PostRe: `projpred`'s `reference: {kind: shrinkage, prior}` (`ShrinkagePotential`; the older
  `horseshoe` arm is kept to the bit), `postre export` (a structure's package, prior and held
  request with a provenance record; structure and starts only, never a recycled posterior as a
  prior) and `postre decide` (a declared interval rule and contrast probabilities from draws, a
  selection decision apart from the posterior).
- `postre export` needs no bank (the fit and the request suffice) and writes the variances'
  priors `flat`; with few subjects replace them by proper factors, or a large variance stands in
  for the covariates (Stan agrees on that posterior: `just on-demand covariates-bayesian-stan`).
  Neither route is promoted.

**The group LASSO as a catalog optimizer** (issue #368, `docs/group-lasso.md`): `mantra fit
--optimizer group-lasso --group-lasso-request FILE` (`FitConfig::group_lasso`,
`group_lasso/catalog.rs`) is proximal Newton on `LaplaceContinuous` plus the penalty, single-level
plans only, converged on the proximal condition. Its result is a `FitResult` with a `group_lasso`
record (`lasso(<objective>)`, likelihood and penalty apart, each group's norm and KKT residual).
`FitResult::penalized()` names it and every marginal-fit reader refuses it through
`group_lasso::refuse_penalized` (uncertainty, SIR, the score screen's null, PostRe's banks,
information criteria; `CheckRule::GroupLasso` in a project comparison); the default uncertainty
step records `uncertainty_unavailable`. It refuses a population prior, model events, a mixture and
a FREM plan. A catalog loop on a model with no real-domain coefficient skips it by
`OptimizerKind::is_penalized`.

## Scientific constraints

The authoritative, tool-agnostic list of invariants lives in [`AGENTS.md`](AGENTS.md)
— read it before touching model, engine, information, fit, or geometry code.
In short: quantities like "the FIM" must always state their expectation/chart/
random-effect treatment; missing/censored/excluded/dose/observed are distinct
record states that are never silently merged or dropped; model, data binding,
analysis request, and runtime policy are separate artifacts; lossy model
translation is an explicit error unless the caller opts in; estimator and
simulation failures stay in denominators and reports rather than being
filtered out; and production and reference code paths may share types but must
never share the scientific algorithm being checked. Every fitter audits its
Laplace blocks at the point it reports (issue #271, `conditional_hessian_audit`
on every fit result): a subject or group whose conditional Hessian is nearly
singular against its prior is named, with the objective's own name, in the
result, its boundary diagnostics and on stderr, and a block that could not be
audited is named too. The threshold (`conditional_hessian_flag_below`, default
0.3) is an analysis request on `FitConfig`; the stop on such a block
(`StoppingPolicy::conditional_hessian_stop_below`) is opt-in.
`validation/laplace_curvature/README.md` is the evidence. A record whose residual variance is zero (a
proportional or power error at a zero prediction: before the first dose, inside a lag) has no density
and is refused by name on every path that scores or weights it (issue #312,
`ResidualError::scorable_variance`: zero or non-finite, never a floor; a tiny positive variance is scored;
`mantra-engine`'s `zero_variance.rs`), naming every such row; the declared way out is the analysis
request `--exclude-zero-variance-records`, whose set is decided once at the package's start (every
random effect at zero), recorded as `zero_variance_exclusion` in the output, bundle and stage result,
and re-applied by a reader of the fit; a record reaching zero variance later is still refused
(`docs/likelihood-library.md`). No evaluation reads a Laplace term from a shifted
factor (issue #276): a block whose conditional Hessian has no Cholesky factor where its mode search ended has no
Laplace term, and its evaluation fails by name (`mantra_engine`'s `no_laplace_term`, the single-level
`NonPositiveDefiniteHessian` rule on every occasion treatment and the three group searches;
`ModeLinearAlgebra::curvature_terms` returns the matrix's own factor or `None`). A mode search's steps may be
damped, which is a search device and reaches no result. A structured fit started on such a block fails and
names it; a trial that lands on one is refused with the block in the trace, and the composed treatment falls
back from a block search that has no term. What a fit can still use short of an exact evaluation, it reports:
the occasion, group, group-occasion and group-chain fitters collect what every evaluation they use says of
its blocks, refused trials included (`mantra-fit`'s `block_evaluations.rs`, one collector owned by the fit's
problem and one `report`), and a fit in which a block's mode search stopped short, or a closure eliminated its
latent vector through a shifted factor (rounding, as in the single-level closures), carries `block_evaluations`
and a line of boundary diagnostics for each, worded as the single-level fitters word theirs; a fit with
neither is byte-identical. A search capped by the fit's own declared treatment (the occasion fitter's
inexact-inner closure) is not counted as stopped short. Section 11 of the same README is the evidence.
Every other reader of a Laplace evaluation says the same (issue #283), through one record, collector
and wording, `mantra-information`'s `block_evaluations.rs` (`BlockReader` names the reader; the
fitters keep a wrapper in `mantra-fit`): the uncertainty fields' `laplace_evaluation_at` returns the
value with each block's search, so the draw reports and SIR name the blocks per draw or candidate,
count them in the dOFV summary (`unconverged_draws`) and are not qualified while there is one; an
exploration keeps, per coordinates, the evaluations that stopped short (`BlockMemo`) and marks each
point and its anchor; a geometry report names the blocks among its diagnostics and marks each
probe branch; a Monte Carlo score information carries its replicates' record, which a fit's or
uncertainty report's Monte Carlo metric repeats. A reader of the objective alone records only the
searches behind it, never an elimination's shift. Where every search converged, every output is
byte-identical. Section 12 of the same README is the evidence. A Laplace block's random effects are
handled in the basis `x = L z` where the block's prior covariance `L L^T` is the identity (issue
#280): the same formulas on quantities contracted with `L`, never through `Omega^-1`, which lost
the Omega-coordinate gradient as `1/lambda_min^2` and gave a search that starts where the
observation term is not convex a damping the size of `Omega^-1`'s entries. That covers every
conditional-mode search and the Laplace log-determinant read at its mode (single-level, the
occasion-aware treatments, group, group-occasion, group-chain;
`crates/mantra-engine/src/prior_whitening.rs`), the closures' elimination of the latent vector
(`mantra-information`'s `whitened_eta.rs` for the conditional-objective closure and the AGQ one,
`latent_elimination.rs` for the occasion and group ones), the AGQ grid and its
closure, the conditional-Hessian audit, and the joint-simultaneous optimizer, whose joint blocks
are assembled and whose step is solved there under either control (its Levenberg-Marquardt
damping is `lambda L^T L`, which is `lambda I` on eta). That is the joint step's default,
*centered* state, `eta` itself; issue #282 added the *non-centered* one, `w` with `eta = B(c) w`,
as an analysis request on `FitConfig` (`latent_coordinates`, `--latent-coordinates non-centered`;
every other optimizer refuses a non-default value by name, and the result's `optimizer` names it).
Carried as `w` the effects move with Omega and no block grows as a pivot collapses: at Tier 4's
singular-Omega optimum it meets the gradient tolerance in about half the centered trust region's
iterations (78 against 146; at issue #282 the centered one stalled outright, on the old mammillary
kernel's last bits, which issue #50's arrowhead decomposition removed), and takes up to about three
times the iterations where Omega is well inside the cone, which is why it is not the default. Either
state stops on the merit's gradient over `(theta, w)`, computed under the centered state by the
chain rule through `eta = B(c) w`: the gradient with respect to `eta` at fixed `eta` is that one
over a pivot, and a fit to a collapsing variance never met a test in those units. The
per-subject safeguard's cap and ceiling stay lengths in eta.
`validation/joint_simultaneous_step/README.md` section 3c is the evidence. Whitening is a change of basis, not of meaning: a search stops on, and reports, the
gradient with respect to the latent vector itself, so `eta_tolerance` means what it meant. A
search's own coordinates are the whitened ones rescaled, `x = L C u` with `C_jj = min(1, 1/|L e_j|)`
(`PriorWhitening::for_search`): identical where every prior standard deviation is at most one, and
the latent vector's own scale along a loose direction, where whitening alone inflates the curvature
by the variance and a damped search gives up. A seed `2^26` or more of those coordinates' units from
the prior mean is no start (`prior_whitening::WARM_START_REACH`, issue #278): from there
`x_0 + L (z - z_0)` holds the mode only as the rounding of the cancelled seed, right in latent units
and garbage in the prior's, and the search begins at the prior mean. A
Newton step of a mode search that the objective can neither confirm nor refuse (predicted decrease
and observed change both within `1e-12 * max(1, |objective|)`, `mantra_engine::step_is_undecidable`)
is taken as a noise step, never backtracked to nothing; a damped or radius-shortened step never is. Still
in the eta basis: a factor of `H` a caller supplies itself
(`conditional_mode_eta_theta_directional_sensitivity_with_precomputed_cholesky`). The single-level
Laplace closures (dense, adjoint, matrix-free, per-class; issue #278) eliminate in the basis that
moves with Omega's chart instead, `eta = B(c) w` with `B(c) B(c)^T = Omega(c)` at every `c`
(`mantra-information`'s `moving_basis.rs`): the prior is `0.5 w'w` with no parameter, Omega enters
through the point the observation term is evaluated at, and an Omega coordinate is one more
coordinate of that term's joint derivative (`MovingBasis::compose`, the chain rule through
`(c, w) -> B(c) w`; a `same` replica is rows of `B` in columns of its own). Held at `L`, the
prior's second derivative in the strict-lower coordinate of a collapsing row is `z_j^2/pivot^2`
and the implicit correction cancels all but an order-one remainder: the Hessian was lost from a
pivot of `1e-8`. The closures that still hold the factor (AGQ, occasion, group, the
conditional-objective closure, the joint-simultaneous blocks under the centered state) have right gradients to a pivot of
`1e-12` and second-order blocks to between `1e-5` and `1e-7`; `validation/omega_conditioning` is
the table. A closure takes a mode in the coordinates its search left it in
(`SubjectEvaluation::eta_whitened`), never as `L^-1 eta`, which returns a coordinate of order the
pivot to `eps |eta| / pivot`. A covariance is carried by its factor (issue #278): the grammar may
declare a block by `covariance_cholesky`, the plan holds one factor per prior block
(`mantra-model`'s `prior_factors.rs`), a chart move hands its factor to the plan
(`mantra_manifolds::CovarianceChart`), and a fitter refuses a trial at or below
`FitConfig::covariance_pivot_floor` (default `1e-14` of the variance, `--covariance-pivot-floor`,
`0` for none) by name; `validation/positive_definiteness/README.md` is the evidence. A metric block is replaced by the empirical scores only where they inform a
coordinate the expected information does not (issue #272), and an Omega coordinate neither informs
takes the random-effect information `(N/2) tr(S S)`, not the ridge; `validation/omega_conditioning/`
and `validation/population_mixture/README.md` are the evidence. Whether a matrix is positive definite
does not depend on its units (issue #278): `mantra_model::cholesky` tests each pivot against its own
diagonal entry (`CHOLESKY_RELATIVE_PIVOT_FLOOR`, `1e-14`; the factor of an accepted matrix is unchanged),
and an `Ok` is "numerically positive definite", never a rank decision (about one rank-deficient sample
covariance in ten passes at any threshold near rounding) nor a promise of digits (the smallest pivot is
good to `eps` over its share of its diagonal entry). The damping a factorization falls back to is one
schedule (`mantra_model::factor_with_damping_floor`, dense and arrow) with its margin in the matrix's
own unit (one for a whitened Hessian, `diagonal_unit` for a matrix in raw units), and covariance cells
agree within `1e-12 * sqrt(v_i v_j)`.
The same holds for what a fitter compares a metric entry with (issue #278, third stage): every chart
coordinate has a unit (`mantra-fit`'s `chart_units.rs`: one for a logged or logit coordinate, the
row effect's prior standard deviation for a strict-lower log-Cholesky coordinate, none for a
`real`-domain fixed effect on the identity chart), the metric ridge's floor and the uninformed-
coordinate rule are applied to `s_i^2 a_ii`, and a real-domain coordinate the metric carries exactly
no information on is refused by name, never lifted by an absolute ridge. `Rtr`, `Rbfgs`,
`NaturalGradient` and `Fisher` then give the same fit with a real coefficient written in units from
`2^-30` to `2^30` and with the random effects in units down to `2^-30`; `Bfgs` and `Lbfgs` step in
the chart's raw coordinates and depend on its units by construction. The random effects' own units
are bounded above by the engine's convention, kept as issue #280 decided it: `eta_tolerance` and a
mode search's steps are in the effects' units, so in units thousands of times larger than the
effects the objective drifts, then modes stop converging and are counted, then the evaluation fails
by name. A variance or a residual scale is reported as collapsed where a fit's metric finds its
coordinate uninformed in chart units (the single-level fitters' Omega and residual blocks, the
occasion fitter's Omega, Pi, Rho and residual blocks, whose uninformed covariance coordinates take
the information their effects would carry if observed; a fitter that assembles no such block on its way reads its expected-information blocks once, at the point it reports, by the same rule), never by a threshold on its number; the
model-only boundary diagnostics are ratios.
An expected-information uncertainty metric's fixed block carries the random effects' variance
(issue #330): every structured fitter's report (occasion, group, group chain, group with occasion)
and the single-level `ExpectedBlockProductInformation` operator read `dmu^T V^-1 dmu` at each unit's
joint conditional mode through the same factor of `V` as the variance blocks
(`fixed_linearized_marginal`, `mantra-information`'s
`variance_component_and_mean_information_contribution`; the reduced, block-diagonal Fisher
information), never `J^T R^-1 J` at latent = 0, which is conditional on the effects and reported
`CL` up to fifteen times too precise; the fit's own metric (`FixedEffectMetric`) keeps that block.
The occasion report covers a period-level block too (Rho one more covariance tier, where it
refused one before). `validation/group_uncertainty`, `validation/iov_uncertainty` and
`validation/model_events/structured` are the evidence.
A covariance is never quietly the ridge's (issue #106): every uncertainty provider factors its metric
first with no ridge and reports it before any ridge (`metric_spectrum`, `mantra-fit`'s
`metric_spectrum.rs`: eigenvalues in chart units, inertia at the null cutoff `1e-10` of the largest
eigenvalue, the repository's existing null convention, the ridge taken and an outcome). Only a metric
that factors with full numerical rank gives a qualified report and takes no ridge; any other takes the
ridge schedule, whether or not it factors as it is (issue #297: a null's eigenvalue is rounding, so its
covariance is the ridge's, never rounding's), and still gives its covariance, named by a `metric_*`
diagnostic, unqualified. An
observed Hessian's directions are classified by a reference, never by its own eigenvalues (issue #297):
the same operator with modes solved `1e-5` of `eta_tolerance` tighter, at the stationary point Newton
steps over its informed directions reach, each only where its predicted decrease is within the
objective's own evaluation error, never a descent the fit stopped short of
(`metric_spectrum::stationary_reference`, recorded as `accuracy`). The mode tolerance and the fit's leftover gradient (through a null curved in the chart)
each put S1's exact null near `6e-10` of the largest eigenvalue, of a sign that differed between macOS
and Windows; a direction the reference resolves while the metric is no closer to it than it is to zero
is `indeterminate` and unqualifies the report.
`validation/uncertainty_failure/README.md` is the evidence: F from oral data only (an exact null; SIR's
dOFV test passes along it, the metric outcome is what unqualifies it), a converged fit at a symmetry
saddle (observed Hessian indefinite), an absent variance, a nearly singular conditional Hessian.
A fit is never lost to its uncertainty (issue #323): where the default uncertainty step of `mantra fit`
or `fit-pipeline` ends in a named error, the fit is kept with `uncertainty_unavailable` naming it
(`fit::record_parameter_uncertainty`, `record_uncertainty_for`; never qualified), exit 0, a `partial`
bundle with the failure counted and an `uncertainty_unavailable` progress count; a request the step
would refuse alone is refused before the fit (`check_uncertainty_request_before_fit`).
A line search refuses a step that is too long by its sufficient-decrease test, and the default
`StoppingPolicy::armijo_c1` is `1e-2` (`DEFAULT_ARMIJO_C1`; `--armijo-c1`), where it was the
textbook `1e-4`: at `1e-4` the full natural-gradient step from a misspecified start multiplied a
variance by more than `1e15`, delivered a sliver of the predicted decrease, was accepted, and stranded
`Rbfgs` and `Fisher` where the information matrix is numerically singular (the test
`a_step_that_delivers_a_sliver_of_the_predicted_decrease_is_refused` holds both thresholds).
`validation/positive_definiteness/README.md` is the evidence. A quasi-Newton state with no curvature
pair steps along the gradient scaled to at most one chart unit, `-g / max(|g|, 1)`, as `euclidean`
does, and dense BFGS's first pair scales its identity, `H0 = (s'y / y'y) I` (Nocedal and Wright
6.20; L-BFGS already did) (issue #331, `bfgs::QuasiNewton`, every `bfgs`/`lbfgs` fit): from the
unscaled `-g`, 245 chart units long on a group-level `generic_ode` plan with events, a halved trial
31 units out was solved, not refused, and did not return in 7 minutes.
A fit's convergence test reads the gradient, so it stops at a saddle (`validation/uncertainty_failure`
S3). The opt-in saddle audit (issue #286, `docs/saddle-audit.md`; `FitConfig::saddle_audit`,
`--saddle-policy audit|escape`, off by default and byte-identical when off) reads every converged
exit of a single-level `LaplaceContinuous` fit: the exact observed pullback Hessian `K` against a
metric `G = L L^T` (`unit_reference`, the default, the chart's own units with a declared scale where
a chart has none; or `information`, unridged, inconclusive by name when singular), through
`L^-1 K L^-T`, classified against the uncertainty reports' stationary reference (#297). Under
`escape` reliable negative curvature at a stationary point is followed by a bounded eigenstep accepted
on a decrease the objective resolves, and the optimizer resumes from it with fresh state in the same
run and the one iteration budget (`episode.rs`: every single-level loop is an episode). A clear audit
is never a minimum certificate; negative curvature left when the resets run out un-converges an
`escape` fit by name. `validation/saddle_reset` is the evidence.
Every evaluation and every fit decomposes its objective (issue #225, `docs/objective-decomposition.md`,
`mantra-engine`'s `objective_decomposition.rs`, `mantra-fit`'s `objective_trace.rs`): each endpoint's
conditional data NLL **at the joint mode** (never called its marginal likelihood) and the shared terms named
at their level (the prior by subject, occasion, period and group tier, a group prior once per group; the
Laplace, quadrature or expected-curvature correction; FREM's covariate term; a mixture's exact
`-ln w_k + ln P(k|y)`; a population prior), never apportioned. The endpoint terms are recorded by the
production carriers beside each record's addition (`EndpointTerms`), the parts reconcile to the objective
within a declared rounding bound (`reconciliation`), the population sums take the objective's own reduction,
and a fit records every point it adopts (`set_point`/`adopt`/`restore`, a structured `commit`) with the change
between consecutive ones. First-order Gaussian laws report it unavailable by name. `mantra objective-decomposition`
prints the tables and compares two runs only on the same data, endpoints aligned by fingerprint.
`validation/multi_endpoint_likelihood_contributions/` is the evidence (FeRx on demand).
A population search tests no gradient (issue #306, `docs/global-start.md`). The opt-in `gage` (a
real-coded GA with the owner's population-management operators) and `cma-es` (Hansen's tutorial,
IPOP, Hansen 2011 injection) optimizers, and `multistart` (local fits from the package start and
scrambled Sobol' points, every start scored cold first), take a search request (`FitConfig::global_search`,
`mantra fit --search-request`; every other optimizer refuses one by name and they refuse to run
without one) and rank candidates over a declared box of chart coordinates, in chart units, by the
fit's own `marginal_approximation`, every candidate evaluated cold. A candidate that cannot be
scored is failed, ranks last, stays in its generation's denominator by reason and never breeds; a
search is `converged` only on a declared stop test (`objective_flat`, `sigma_collapsed`), never on
its budget, and says it applied no stationarity test; a declared polish fits the inventory's basin
representatives afresh (any local optimizer, `joint-simultaneous` included) and the result is that
fit, an `alternative_optimum` only where another basin's fit agrees and lies elsewhere (multistart
fits its best-scored starts, never a failed one, and its declared `same_optimum_radius` decides
one optimum or two). Every draw is
keyed per `(seed, run, restart, generation, operator, index)`, results are bitwise thread-invariant,
and an independent NumPy oracle replays every update. `validation/global_start` is the evidence.
A **causal exposure-response analysis** (issue #281, `docs/causal-er.md`, `mantra-causal-er`, `mantra
causal-er`) is a `mantra.causal-er-request/v1alpha1` beside a popPK package, its single-level fit and the
events: the average causal exposure-response curve (ACERC) under constant static exposure histories by the
discrete-time parametric g-formula, never a claim of continuous-time causal validity, and identified only
under the request's declared assumptions (exchangeability, positivity, consistency/NMVT, measurement
error, censoring, model correctness), which are provenance, never verified. Interval exposure is the
time-weighted average of the endpoint prediction at each subject's conditional mode
(`derived_metrics::endpoint_window_integral`, now public). The mediator transitions and the discrete-time
hazard are nuisance models of the analysis, declared in the request and never in a package (a package needs
a kernel and random effects): a typed `Expression` predictor over row features (`exposure`,
`exposure_lag1`, mediators and `_lag1`, interval features, baselines; a node whitelist, every other leaf
refused by name; a transition reading its own interval's exposure refused) with a family that is the
distribution library's `bernoulli` on the logit link or one of the normal-family error kinds
(`TbsErrorModel::{variance_expression, negative_log_density_expression}`), fit by `rtr_core` in the expected
information with `FitConfig::default()`'s tolerances, reporting `spectrum_without_ridge` and model-based and
subject-clustered sandwich covariances (no ridge). The g-computation draws mediator histories with
`KeyedRng` streams that omit the level (common random numbers), accumulates `1 - prod (1 - q)`
analytically, and reports the Monte Carlo error apart from the statistical uncertainty (a subject
bootstrap, stratified, that refits the popPK model through `fit_with_optimizer` or keeps the imputed
exposures, resampling through `mantra_data::replication::{bootstrap_indices, resample_subjects}`, which a
project's bootstrap view also uses). Positivity is a support count tied to the simulated mediator strata per
level and interval; every failure stays in its stage's denominator; the report is thread-invariant.
`validation/causal_er/` is the evidence (the paper's two scenarios from an independent NumPy process, its
eight comparators, an independent g-formula, gfoRmula on demand, the research gates and the coverage study).

**Model-integrated-evidence bioequivalence** (issue #237, `docs/mie-bioequivalence.md`,
`mantra-evidence`'s `mie_be`, `mantra mie-be`): one observed 2x2 crossover analysed from its prespecified
`LaplaceContinuous` fit and a qualified `mantra_fit::UncertaintyEnsemble` (the provider-neutral draw-to-plan
view of any structure's uncertainty report or a SIR report; uniform weights, the provider's metadata carried
and never read). Roles (formulation and period numeric series, a sequence covariate, the effects and the
absorption parameters they may reach) are declared and statically traced; per draw, each virtual subject's
paired residual-free test/reference counterfactual metrics (derived metrics' `evaluate_subject_metrics` at a
supplied latent, occasion plans included; model Cmax, AUC over a window, the certified `integral_to_infinity`
of a linear kernel) on keyed streams (`typical` or `population` target, `iov_pairing` zero/shared/independent,
never defaulted), the geometric mean of paired ratios, then the empirical interval across draws with
order-statistic Monte Carlo intervals and the all-primary rule (pass/fail/indeterminate; a failed draw stays
in its denominator). Prerequisites it added: a `dose_values` source may read a series covariate at the dose's
time, SIR runs on occasion fits and over held parameters, and completes `same` replicas, relation dependents
and held correlations from each candidate's coordinates (#353). The study design is `mantra-design`'s `mie_be`
(`mantra design-mie-be`): candidates simulated under declared truths, every study fitted and analysed by the
same kernel per uncertainty arm (each study's provider and kernel seeds derived from the design seed and its
replicate, `mie_be::replicate_seed`; reused seeds once gave every study the same SIR Monte Carlo error), type-I error and power with Clopper-Pearson intervals (unconditional, or with the unqualified studies declared out of the denominator, `gates.unqualified_studies`; SIR's own failed-evaluation allowance is its request's, default 1%, or `failed_evaluations: excluded`), a named
pre-fit identifiability screen, declared gates and a selection, resumable from an NDJSON checkpoint. No NCA
equivalence, posterior or regulatory claim. `validation/mie_bioequivalence/` is the evidence.

**Aggregate contributions derived from an individual model** (issue #207, research,
`docs/aggregate-integration.md`, `mantra-aggregation`, `mantra aggregate`): an arm's reported means
are scored through the individual model integrated over a declared population law, never by a
separate aggregate model.
- A `mantra.population-description/v1alpha1` beside the events gives each arm (an
  `aggregate_observation` subject, #206) its covariate law (multivariate normal on declared scales,
  empirical, mixture, categorical; `known` or `estimated`), sampling and windows; it and the
  `mantra.aggregation-request/v1alpha1` are analysis requests, never in a package.
- The moments are `mu = E[m]` and `V = E[v] + Var[m]`, by `plug_in`, Taylor, `gauss_hermite`,
  `rqmc` or `control_variate` (the last three audited by doubling or by scrambles; `analytical`
  refuses every model). Covariates are differentiated as trailing fixed coordinates of the plan
  (`ExecutableModelPlan::with_covariate_coordinates`).
- The objective is `AggregateMomentGaussianNestedQuadrature`: a central-limit Gaussian law of each
  arm's means, adaptive Gauss-Hermite rules (three nodes or more) over each individual's effects and
  over the study and arm tiers of the plan's group chain, individual records of the same study
  inside the same integral. It is never `LaplaceContinuous` and never called a marginal likelihood.
- Its gradient holds each rule's scale and follows its centre; a fit's estimate is the zero of that
  gradient, stopped on the Newton decrement, its covariance the inverse of the gradient's central
  difference, never qualified. `fit.held` holds coordinates by name.
- Results are bitwise thread-invariant; a failed study stays in the denominator.
  `validation/aggregate_integration/` holds the preregistered protocol and the evidence.

**Sparse-library proposals for empirical effect functions** (issue #227, research,
`docs/effect-discovery.md`, `mantra-effect-discovery`, `mantra propose-effect`) are SINDy-style
sparse symbolic regression, never called SINDy: no dynamics are identified.
- `sample` turns a fitted teacher (a network, a spline, a hand-written expansion) into typed samples
  (`mantra.effect-samples/v1alpha1`): declared inputs and the target slot's value on its chart at
  each subject's baseline, at design points, or at each selected event from the state before it. A
  row is a value or a named state. An event-scoped target evaluated after its own event is refused
  as `circular_evaluation_context`. A cross-fitted teacher is ordinary fits on each fold's training
  events (`propose-effect folds`), whose jackknife spread is each row's `teacher_sd`.
- `propose` reads samples and a request alone (the library has no default): the path of each solver
  (`stlsq`, `lasso` through `mantra_fit::group_lasso`), a declared complexity rule
  (`teacher_discrepancy`, the smallest support within the teacher's own uncertainty; `one_se` and
  `bic`, which take the teacher as exact), the same selection on bootstrap resamples of the units,
  equivalence classes by column correlation, and unpenalized coefficients on the surrogate
  `SparseLibraryLeastSquares`, which is never a population objective.
- `lower` writes a proposal into the target slot by authoring operations under the compile gate
  (round trip through `expression_text` or refused), removes what only the old expression read (a
  network and its weights, an unread driver, orphaned parameters), writes a typed input's reference
  and scale as held parameters in its unit (the grammar has no literal with a unit), and refuses a
  term with no value at a sampled context.
- `refit` estimates lowered proposals and declared comparators (teacher, null, conventional forms)
  as `LaplaceContinuous` by `rtr` with held-out scores over subject folds; a result is `exploratory`
  unless the proposal read a discovery split, and no chi-square claim is attached to a selection.
- `mantra-reference`'s `effect_discovery.rs` is the oracle;
  `validation/sindy_effect_functions/` holds the preregistered protocol and the evidence.

**Calibrated discrimination of one prespecified model pair** (issue #238, research,
`docs/model-discrimination.md`, `mantra-discrimination`, `mantra discriminate`) is a decision by
simulation and refitting, never a test read off one fit.
- A `mantra.model-discrimination-request/v1alpha1` beside two packages and the events freezes each
  model's fit and starts, one statistic oriented so that larger favours B (`likelihood_ratio` with a
  declared restricted side, never inferred; `log_score_difference` over the partition join's units
  and its Vuong form; AIC/BIC and weighted endpoint utility as named policies, never tests) and a
  three-state rule (`prefer_a`, `prefer_b`, `indeterminate`) with `never`/`fixed`/`nominal`/
  `empirical` thresholds. "Type-I error" and "power" are said only of a declared null or
  alternative scenario.
- `study` simulates and refits on keyed streams (calibration apart from evaluation), every failed
  simulation, fit or statistic in the unconditional denominator; its checkpoint holds fits, never
  decisions, and refuses another request's fit settings. Results are bitwise thread-invariant.
- A group-level pair's independent unit is the group; resampling subjects is refused by name.
- `mapped` (one large fit pair, resampled unit terms) and `parametric` (a noncentral chi-square by
  an estimated or a local noncentrality, `delta' I_eff delta` from the reduced first-order
  Fisher-Rao information; likelihood ratio only) are accelerators; `geometry` reports predicted-law
  separations and the tested direction. The frozen study gave outcome `b`: the study is the
  analysis, the two parametric estimates are planning aids for a regular nested pair (low at 12
  subjects, wrong on a boundary), mapped power and every geometry diagnostic missed their gates,
  and no design search was built. `validation/model_discrimination/` is the evidence.

A **tuning sweep** (issue #176, `docs/tuning.md`, `mantra-tuning`, `mantra project tune`) runs
declared modeling and analysis choices inside a project.
- A `mantra.tuning-request/v1alpha1` pins the base revision, view and `fit` analysis by id and
  digest. Its typed axes come from a closed target list, each classed scientific, search or
  numerical accuracy: `model` operations, `fit.*` settings written into each candidate's stage
  request with the base's fit flags folded in, and fingerprinted `runtime.*` flags. It also pins
  the cross-axis exclusions, a scoring protocol, a frozen selection rule, a stopping rule, a
  budget and a seed.
- The plan enumerates tuples in canonical order and resolves each in memory to a candidate keyed
  by its analysis fingerprint (`register::resolve_analysis`, nothing written), a duplicate, or an
  infeasible tuple named in the fitter's own words. `--dry-run` prints it; otherwise it is frozen
  as a `tinv:` inventory before any trial runs.
- Each trial is an ordinary project attempt carrying a job `activity` link. It runs as a `full`
  fit, then per held-out fold a `train` fit and a `score` evaluation (`evaluate-population
  --bundle`, under one declared law, at estimates transferred from the training fit).
- A detached driver runs up to N chains, starting them in canonical order. Its stopping rule reads
  only the completed canonical prefix; candidates past the stop point are never compared. Its
  cancellation cascades through the job directory's `children` ledger.
- Gates read the comparison's own loader. Objective, AIC and BIC (`information_criteria`, `k` the
  named estimated coordinates) rank only where every eligible pair is commensurable, and never in
  an accuracy/cost study.
- The selection is recorded as a comparison and a decision, and the `tun:` report carries a
  scientific outcome digest that is equal across fresh, resumed and differently concurrent
  executions.
- A resume refuses another engine, a changed input or an unavailable payload by name. A rerun is a
  new attempt linked by `rerun_of`. `tune-export` writes a new standalone bundle with the report
  and inventory as artifacts. `validation/tuning/` is the evidence.

## The grammar boundary

The portable model boundary is `mantra.model-package/v1alpha5`, documented in
[`docs/model-ir.md`](docs/model-ir.md) and [`docs/architecture.md`](docs/architecture.md).
It is a typed JSON graph, not embedded source code or a textual DSL:

- It names fixed parameters and their domains, random effects and covariance
  order, individual-parameter expressions, structural components, endpoints,
  and likelihoods. The expression registry includes arithmetic, elementary and
  special functions, documented nonsmooth conventions, component-local
  state references for `generic_ode`, and the `omega`/`sigma` leaves (#97) that
  read a covariance cell or a residual parameter in an explicit `form`
  (variance vs SD, never defaulted) and are differentiated exactly on the plain
  single-level Laplace chain, and the scalar-output `linear_algebra` node (#68: `solve`, `det`,
  `inverse_entry`, `quad_form` over an `n x n` matrix of expressions, `omega` cells included); `docs/model-ir.md` is the exact inventory.
- Compilation resolves the graph into an `ExecutableModelPlan`. Every
  production algorithm (simulation, `LaplaceContinuous`, information, fitting,
  geometry, CLI, R bindings, and adapters) consumes that plan — never
  hard-coded CL/V/Ka-style fields or a source graph directly.
- Executable component kinds include the analytical one-compartment and
  mammillary kernels, Michaelis–Menten and zero-order elimination, transit
  absorption, linear matrix-exponential systems, and general possibly nonlinear
  `generic_ode` systems. All use the declared coordinate/sensitivity contract;
  production and reference implementations remain algorithmically independent.
  An authored component and its execution backend are separate (#92): a
  `mammillary_linear` with more than three peripherals compiles to a
  matrix-exponential backend (`CompiledMammillaryLinear::backend`, chosen from the
  peripheral count alone, never from a numerical failure; depots never count), the
  plan reports it as a notice (`ExecutableModelPlan::compilation_notices`, code
  `inferred_matrix_exponential_backend`; `inspect-model`, stderr once per command,
  run-bundle `model.compilation_notices`), and the kernel reads it only in
  `mammillary::Disposition::propagator`. The shared Padé [6/6] primitive scales to
  Higham's `θ_6 = 0.5415` (#284; it was `1.87`), and the closed-form convolutions take
  their series within `|x| <= 0.5` (`kernel_steps::PHI_SERIES_BAND`, #285), where the
  direct quotient's `k`-th derivative loses `eps / x^k`. The spectral kernel's eigenvalue of
  smallest magnitude is Vieta's product with the determinant formed from the parameters
  (`mammillary::polish_smallest_root_by_vieta`; found under #50, where a two-compartment fit on
  one-compartment data walked `Q` to `1e13` and the closed form's elimination eigenvalue had no
  digits left), and since the same issue's external comparison the whole decomposition comes from the
  arrowhead structure (`mammillary::arrowhead_decomposition`: a cancellation-free characteristic
  polynomial, roots bracketed by the peripheral rates, closed-form eigenvector projectors), where the
  cubic closed form gave a three-compartment fit at `Q2 = 1.8e8` an objective 1.29 nats too low.
  `validation/mammillary/README.md` is the evidence. A `generic_ode` compilation proves affine in its state (`y' = A y + b`, `A` and
  `b` constant between events; a structural rewrite, never a sample —
  `crates/mantra-model/src/affine_state.rs`, #139) executes on the same matrix-exponential loop
  (`matrix_exponential::simulate_linear_system`, `generic_ode_exponential.rs`), notice
  `proved_affine_matrix_exponential_backend`; occasion/period/lumped plans stay on the integrator,
  `--generic-ode-backend integrator` (`GenericOdeSolverPolicy::backend`) forces it, and the
  checkpointed adjoint and directional primitives refuse the exponential by name.
  `validation/generic_ode_affine/README.md` is the evidence.
- The executable subset is exactly one structural component with one or more
  continuous endpoints (#46, staged). Endpoints are conditionally independent
  given the random effects, own disjoint residual parameters, and each
  observation record names its endpoint. The compiler rejects multiple
  components rather than dropping nodes or executing only the first. Every
  production path — simulation, the conditional objective and its derivatives,
  diagnostics, information, fit, geometry, occasion/IOV execution, the
  checkpointed adjoint and the PharmPy adapter — selects a record's error model
  with `plan.endpoint_residual(prediction.endpoint)` and indexes residual
  coordinates through the endpoint's `residual_range`; nothing reads "the" error
  model of a multi-endpoint plan. Per-endpoint metric weighting is an open
  decision gate (`validation/multi_endpoint/README.md`), not implemented.
- The route of a dose is a property of the *event* (`dose` carries `administration: iv |
  extravascular`), not of the model (#259). Every route-bearing component can declare the *set* of
  routes it accepts — `one_compartment_linear`/`transit_absorption_linear`/`matrix_exponential`
  `routes`, `mammillary_linear`/`generic_ode` `dosing: {mode: "routes"}` — each with its own handler
  and route-scoped `dose_values` (no precedence against a model-level block); the legacy single-route
  declarations stay valid with their historical, deliberately asymmetric acceptance. Acceptance is
  decided in one place, the compiled `RouteTable` (`crates/mantra-model/src/routes.rs`,
  `RouteTable::admit`; the engine's `dose_route.rs` adapts event/action to a `DoseShape`), never by a
  per-kernel comparison; an undeclared route or shape is an explicit error, never a coercion. A
  `generic_ode` carries one constant inflow per compartment through every integrator, derivative order
  and the checkpointed adjoint. The legacy transit declarations absorb an intravenous bolus through the
  transit history (a documented conflation, kept); a transit route set routes IV straight into central
  with a closed-form bolus/infusion response. `validation/multi_route/README.md` is the evidence.
  A `mammillary_linear` dose may also be split (#171): `dosing: {mode: "complex"}` (or a route set's
  `extravascular: {kind: "complex"}`) shares each instantaneous dose between depots and a closed-form
  submodel, the fractions summing to one at every dose (refused by name otherwise); a depot may declare a
  `release` (its share enters over a duration after a lag, the window edges carrying their derivatives);
  and the Savic transit submodel runs in this kernel on the analytical backend only (refused on the
  matrix exponential, under occasions, and across a series-covariate breakpoint).
  `validation/mammillary/README.md` ("Complex administration") is the evidence.
- Continuous built-in likelihoods, censored contributions, convenience
  discrete/TTE likelihoods, the `distribution` library (31 Stan-named and survival families,
  `docs/likelihood-library.md`, issue #82), and typed custom likelihood
  expressions are supported within their documented contracts. The `mixed_likelihood` kind (#82, stage 5)
  covers value inflation, hurdles and finite mixtures such as CUB; its Fisher weight is evaluated exactly at
  run time (`ExpectedInformationSupport::Enumerated`), so expected-information consumers and the default
  `Rtr` optimizer work on it, and a censored record on a mixture is an explicit error. The
  `observed_lag_likelihood` kind (#82, stage 6) and the `lag`/`has_lag`/`dt` expression leaves condition a
  record on the previous observed value of its subject and endpoint, under a strict rule (the immediately
  preceding record must be an observation, else the record takes the explicit `initial` branch); the lag is
  data, its expected information is conditional on the realised lag. The `hidden_markov_likelihood` kind
  (#82, stage 7) puts a latent Markov chain behind an endpoint: states emit library `distribution`s or
  `mixed_likelihood`s (with the `shifted` binding `link^-1(prediction + shift)`), initial and transition
  probabilities are relative logits, and the subject likelihood is a forward-algorithm marginal evaluated at
  subject level (`mantra-engine/src/hidden_markov.rs`), not a sum of per-record terms; it has no per-record
  Fisher weight (`ExpectedInformationSupport::MonteCarloScore`), so the fitters' metric is a Monte Carlo score
  outer product, and the block-eliminated occasion carrier, diagnostics and censored records are explicit
  errors. Issue #188 extends the built-in normal family with `power_normal` (`sigma = sigma_prop *
  |pred|^power`) and `combined_sd_normal` (SD-additive `sigma = sigma_add + sigma_prop*|pred|`, vs.
  `combined_normal`'s variance-additive form) as native `ResidualError` variants, and adds
  `transform_both_sides` (dTBS): the residual is `g(y) - g(pred)` on a fitted transform's scale (`box_cox`,
  `tukey_gh` or `heavy_tail_t_dist`, reusing the eta-transform library's formulas but as forward maps applied
  directly to the observation/prediction, not as a reuse of `RandomEffectTransform` itself — see
  `docs/likelihood-library.md`), with any of the five built-in normal-family kinds as the error structure
  evaluated on the transformed prediction; it desugars into a `custom` likelihood at compile time
  (`desugar_transform_both_sides_likelihoods`), so it needs no new derivative code. `sample_size_scaled`
  (MBMA) scales any of the five normal-family kinds' variance by `n` (`V_eff = V(pred)/n`),
  with Fisher weight `I(pred) + (n-1)/V(pred)` — not the naive `n * I(pred)`, wrong for every kind but
  `additive_normal` — reusing the same desugaring pattern. Issue #206 makes `n` **event-declared**:
  a record that summarizes an underlying sample is the distinct `aggregate_observation` event kind
  and `PredictionRecordState::Aggregate` state, carrying declared `summary_statistics` (typed against
  the event document, reusing #60's declared-values substrate) that likelihood expressions read
  through the `summary`/`has_summary` data leaves, on exactly the `lag`/`has_lag` contract. The
  model may only *name* a statistic; `NBinding::Constant` is withdrawn because a literal `n` in the
  model package is dataset-bound data in the model artifact. Aggregate-ness and censoring are
  orthogonal (the variant carries its own limits, for a reported summary below a reporting limit).
  An aggregate record and a per-observation likelihood are an explicit error in both directions.
  The `aggregate_likelihood` kind scores what one such record reports as a list of **terms** —
  each an ordinary likelihood with its `observation` leaf rebound to one reported quantity, summed.
  Because every term reads every statistic, that sum is a declared chain-rule factorization, not an
  independence assumption, and a single `custom` term is the general one-expression form.
  `mbma_truncated_summary` is the named composite for the motivating case (a reported mean scored
  against truncated moments jointly with the censored count); it *lowers to* a term list, requires
  `additive_normal`, and scores the mean and count only — a reported dispersion needs the non-zero
  `Cov(Ybar, S^2)` truncation induces and is not derived. `mbma_order_statistic_summary` scores a
  reported median and IQR through their exact joint order-statistic density on the decided
  continuous-rank convention `r = p(n+1)`, whose Dirichlet parameters sum to `n+1` so the
  interpolation is a *proper* density (it integrates to one, and equals the discrete density where
  the ranks are integers); it accepts any normal-family error but declares `MonteCarloScore`.
  Both are backed by parameter recovery through the default `Rtr` from independently generated
  underlying samples — the primary evidence — with the naive alternatives as controls (ignoring
  censoring inflates the estimated per-observation SD by +181% on data the composite recovers from).
  A reported dispersion is a further *term* beside the mean rather than a second endpoint, since
  endpoints own disjoint residual parameters (#46); that factorization is what sidesteps the
  `Cov(Ybar, S^2)` truncation induces. A committed scipy/Monte-Carlo grid bounds the truncated
  composite's central-limit approximation of `Ybar | m`: because the two moments it states are exact,
  it is a moment-matched quasi-likelihood whose score is unbiased at the truth, so the approximation
  costs **no consistency** at any `k` — only the information equality, leaving a model-based standard
  error optimistic by up to 1.37x at `k = 2` under 90% censoring and by under 5% from `k >= 20`.
  An aggregate term may carry a `when` **guard** — a data-only expression, typically `has_summary` —
  contributing only where it is positive, and the named composites may themselves be **terms**
  (lowering into the outer list rather than nesting). Together those let **one endpoint score a
  meta-analysis whose trials reported different summaries**, which two endpoints cannot do because
  they own disjoint residual parameters (#46); a record no guard matches contributes `-ln 0` rather
  than zero, since a log-likelihood of zero is a probability of one.
  `validation/mbma/README.md`
  carries the stage table, the derivations, the recovery table, the worked indirect-response
  biomarker meta-analysis and the research questions. Every compiled
  likelihood carries a typed `LikelihoodFamily` and declares its
  `ExpectedInformationSupport`; simulation and reports dispatch on the tag,
  never on a name string. Arbitrary user callbacks are not supported.
- `bounded_variability` (#109) declares that an individual parameter's etas/kappas act additively on
  its population parameter's chart (`additive`, `exponential`, `inverse_logit`, `reflected_exponential`
  — a required `form` matching the domain, never defaulted; `less_than` is the upper-only domain). It
  desugars to an ordinary expression at compile time, so the effects stay real and Gaussian.
- `v1alpha1`, `v1alpha2`, `v1alpha3`, and `v1alpha4` are supported **read-only
  migration inputs**. Loading them must preserve semantics and source records;
  new output is always v1alpha5. One narrow, explicitly-called-out exception: a v1alpha2/
  v1alpha3 `mammillary_linear` component using the old `administration`/
  `depots`/`absorption` field trio does not migrate (issue #101 restructured
  that shape rather than extending it) and must be re-authored.
- Model composition (#34) is a separate document, `mantra.model-composition/v1alpha1`,
  that `mantra compose` flattens into one ordinary single-`generic_ode` package plus a
  record (`crates/mantra-model/src/composition/`, `docs/model-composition.md`). A child
  is reached only through its declared `interface` ports; an analytical child is first
  lowered to the `generic_ode` it solves, keeping its state names and route table; the
  composite Omega is block-diagonal by child (`RandomEffectBlock.structure`). The package
  compiler still rejects several structural components in one package: composition never
  executes two kernels side by side. Every unit a composition names is read by the UCUM
  engine and compared by dimension and scale, never by spelling: a link from an output with no
  unit is refused, a link's scale must be the conversion its unit states (`1000 ug/mg`), an
  integral is its source's unit times a time, one `generic_ode` has one time axis, and an input
  port is checked against the unit the events declare for its covariate.
  `validation/model_composition/` is the evidence. Issue #317 made `v1alpha2` (`v1alpha1` still read,
  its cumulative `integral` with its old meaning and hash; `v1alpha2` refuses one): a `processed` node is
  one `mantra metrics` metric (`mantra_model::metric_contract`, shared) of a child's output over a
  declared finite window (literal, anchored on a #303 anchor, the interval to the next anchor, a
  certified regimen cycle; `select: last` re-cuts it at every anchor, the most recent closed one held), available after the window closes or as a `reference` regimen solved for the
  source's states alone from the state start (dependency cycles refused). Flattened it is a
  `processed_values` entry of the v1alpha5 package (`processed_values.rs`, read by `processed`/
  `has_processed`, unguarded early reads refused), evaluated inside each subject's solve
  (`mantra-engine`'s `processed.rs`): integrals by hidden quadrature compartments, every other metric by
  the report path's reducer (`trajectory::reduce_metric`) over branch solves, located instants carried
  exactly through the flow (`tangent.rs`); a window edge cut at a dose whose lag the model supplies
  is resolved when the solve reaches the dose and read at the state flowed by its moving offset
  (`switch_jumps::flow`), and nondifferentiable cases, overlapping rolling windows and a moving
  edge on a record are refused by name. Section 6 of the same evidence.
- Authoring is a command surface over the file, never a second model object (#59,
  `docs/model-authoring.md`): `mantra model` (and `mantra_model_*()` in R, which pipe) applies
  `mantra-authoring`'s typed operation vocabulary — the one `mantra project transform` records —
  to a package under `Gate::Load` (the result must load against the grammar; whether it compiles
  is reported, never a refusal, so a model is built step by step), rewrites the file and prints the
  diff. An expression is given as text (`CL * (WT / 70) ^ 0.75 * exp(ETA_CL)`), bare names resolved
  by the model's declarations and every other node a call with the grammar's own field names; it is
  parsed at the command boundary into the typed graph and never stored, and `show` prints the graph
  back, round trip exact over every fixture. A component kind's slots come from the grammar's schema
  (`kinds`, the refusal naming every field, `--scaffold`), `new --template` starts from a compiling
  package, and `rename` classifies every string position or refuses by name.
  Issue #336 (same doc) adds five behaviours, none a second language and none a new operation:
  a **draft status** on every edit report, `check`, `show --format json` and `mantra model status`
  (`status.rs`: `loadable`/`compiles`/`ready` apart, `ready` exactly the compiler's answer; every
  missing declaration with its path, found value, finite alternatives and a repair command, read
  from the id positions `rename` classifies and held to find nothing missing in any committed
  model that compiles; the compiler's refusal a finding of its own, placed at the declaration its
  sentence names, never hidden behind what is missing); an edit that applies still exits 0, and
  `--require compiles` refuses a non-compiling result, writes nothing and exits 1 (under the load
  gate, so the edit that completes a draft passes); `--summary` is stderr only (`Frontend::note`).
  **`model explain`** (`explain.rs`) reads fields, types, enumerations and nested definitions from
  the grammar's schema and reference classes from `rename`'s table; `explain/notes.json` holds
  what the grammar cannot (a residual parameter's scale, one compiling example per component and
  likelihood kind) and tests hold it to the grammar. **Macros** (`macros.rs`: `add-structural`,
  `add-effect --sd`, `set-covariance --correlation`, `add-endpoint --new-residual`) expand to
  existing operations, reported as those with a `macro` record of what was resolved; mapping and
  variance-or-SD are stated or refused, never assumed. **Batches**: `--to-batch FILE` appends a
  leaf's operations, `--preview` traces each operation's effect on the status
  (`trace_operations`), and `--expect-digest` holds a commit to a preview's `result_digest`.
  **`model review`** (`review.rs`, `mantra.model-review/v1alpha1`) restates what a model means
  (each effect's entry recognized by structure or `other`, every variance labelled with its SD,
  residual scales, routes and dose sources from the model map, every covariate
  `requires_binding` unless `--events` shows otherwise; `--evaluate` runs the binary's own
  `simulate` and counts record states apart): an audit aid, never a proof. The issue's moderated
  user study was not run (owner's decision); `validation/model_authoring` holds the scripted
  evidence (the oral model in 6 edits after `new` against 14).
  `show --view map` (#223, research prototype, `docs/model-map.md`, `mantra-authoring`'s
  `model_map.rs`) prints the compiled plan as an N2 matrix (row source -> column target) with a
  relation ledger, `mantra.model-map/v1alpha2`: presentation data, never in a package or its hash;
  a `generic_ode` gives state dependencies and never an inferred flow, an absorption history an
  input relation and never nodes. Issue #334 added, from the same `ModelMap`: `--profile dependency`
  (a second matrix of parameters, effects and covariates by the nodes and relations that read them,
  `via` individual parameters; a network call is followed through its lowered definitions as one
  step `network:<id>.<output>`, and gives the state dependencies it reads), `--format tables` (`mantra.model-map-tables/v1alpha2`, flat rows),
  tiles of whole columns in compiled order, dose modifiers as nodes (each dose quantity a route
  reads, model- or record-supplied, a `dose_modifier` node `M` with its expression, reads and
  provenance and a `modify` relation `M` into each route's input node, one node per distinct
  quantity; `modifiers.rs`, shared by the projection and the migration), events, clocks and
  processed values as annotations (never relations), and `mantra plot model-map`, a plot-spec
  figure drawn by `mantra-plot-render` (fixed colour slots; `modify` shares the fifth with
  `removal`). `v1alpha1` maps and tables are read-only migration inputs (`model_map::read`, schemas
  kept; a document that does not say which quantity reads what is refused by name), read by `mantra
  plot model-map`; `validation/model_map` is the evidence.
- A `frem` section (#212, `docs/frem.md`) declares baseline covariates modelled jointly with the
  response effects: one Gaussian coordinate per covariate (a fixed `identity`/`log` transform with
  a declared reference and unit) as a trailing row of the single subject block, and a
  `covariate_mean`-role parameter as its mean. Compilation splits the block (the plan's Omega is the
  response block, `plan.frem()` the joint factor's covariate rows), and each subject's observed
  covariates are a Gaussian term `z_O | w` in the response effects' whitened coordinates, added
  where the prior is (`EtaSearchBasis`, the closures after `compose`, a cell-less chart coordinate
  of the moving basis): the Laplace value is then the joint observed-data likelihood `p(y, c_O)`
  with missing covariates marginalized, never imputed, and no small-residual construction. A
  command not taught the joint objective refuses a FREM model by name (`mantra-cli`'s
  `FREM_COMMANDS`); `validation/frem/README.md` is the evidence. Stage 2 adds **trajectories**
  (`frem.trajectories`, `mantra-model`'s `frem_trajectory.rs`): a covariate measured with error
  over time is a `generic_ode` state with its own random effects. Its `covariate_measurement`
  records (`measured_covariates` in the event document; a CSV measurement column emits one per
  row) are lowered to observations of the trajectory's endpoint, keeping their rows, and
  `LaplaceContinuous` integrates the response and trajectory effects together. A record is named
  by its row **and** endpoint (`mantra_engine::is_record_at`), since one CSV row can carry a
  response and a measurement. The trajectory declares its structural pathway
  (`structural_parameters`) and its covariance pathway (`associated_effects`, exactly the free
  Omega cells). A fit of one declaring both first checks they are identifiable apart
  (`mantra-information`'s `pathway_overlap.rs`: the efficient Laplace expected score information
  over the two pathways at the starting point), refuses an exact null by name and records the
  check in `FitResult::pathway_overlap`. Feedback, a dose into the trajectory, a measured
  covariate read as data and a response reading a trajectory effect are compile errors. `mantra
  frem predict` conditions on the records up to a cutoff (prospective: later ones kept, excluded,
  predicted, never read) or on all of them (retrospective), by the Laplace posterior with
  optional parameter draws. `validation/frem/longitudinal/` is the evidence (the weight/paracetamol
  example after Krzyzanski et al. 2019, built as a composition, with baseline, interpolation and
  frozen plug-in controls). A trajectory may instead be a **curve** (#216,
  `docs/covariate-trajectories.md`): `frem.trajectories[].curve` names an individual parameter that
  is an explicit function of a clock, observed through an output port that is exactly it (the
  response reading the curve does not inherit its effects; `TrajectorySource`), and `effects` may
  be empty while a parameter it reads is estimated (all held is refused in `with_held_parameters`);
  `mantra model add-trajectory` writes the named forms (linear, exponential, logistic, emax, rcs in
  time) from ordinary ops. `mantra identifiability`'s `laplace_expected_score_information` operator
  covers every coordinate pre-fit (unit diagonal, Monte Carlo error grouped by template subject;
  `--held-request` holds what the fit holds), and every report carries the pathway-overlap check.
  `validation/covariate_trajectories/` is the evidence. Categorical baseline covariates (#302, `frem.categorical`) take the
  **general location model**: relative-logit cell probabilities (a saturated cell table over several
  categoricals, additive level shifts plus declared `interactions`), and a shared within-cell Omega
  whose mean the level shifts. The cells compile to a synthetic `population_mixture` (reference cell
  last, so its ALR coordinates are the logits) whose per-class loops run over each subject's
  admissible cells only (`mantra_engine::frem::admissible_classes`: one when observed, the mixture when
  missing). The response-effect shift is a change of variable, every read of a shifted effect rewritten
  to `eta' + delta` after the transforms desugar (`frem_categorical::rewrite_response_shifts`), so no
  basis changes and a reported mode is `eta'`. An ordinal covariate may take the **latent threshold
  model** instead: a trailing latent row (mean 0, factor diagonal 1) cut at thresholds, its interval
  probability on the subject term (`frem_ordinal.rs`: Genz's BVND on duals, closed-form derivatives in
  f64; three or more refused), where Laplace is no longer exact. A cell table's metric is the
  complete-data information over the cells (`mantra-fit`'s `frem_cells.rs`); sparse cells are refused
  by `minimum_cell_subjects`, never pooled. `validation/frem/categorical/` is the evidence. Issue #213
  (research, `validation/frem_geometry/`, a `protocol.json` frozen from a development pilot whose
  digest the held-out runner and the renderer check) keeps a fitted baseline FREM's **association**
  (`A(S) = I(eta; z_S)` in nats, its increment `A(T | S)`, the canonical correlations; never Fisher
  information, a causal effect or a test) apart from the **experiment's information** (the exact
  marginal `p(y, c_O)` under a fixed, parameter-independent mask). `mantra-reference`'s
  `frem_geometry.rs` is the oracle (sweep, elimination determinants, inertia bisection, dense
  second-order `Jet2`, linear-Gaussian closed forms with Louis' identity over effects and missing
  covariates, a tensor Gauss-Hermite marginal whose error is read by doubling the nodes), and
  `crates/mantra-frem/examples/frem_geometry.rs` the research prototype. The frozen rule gave
  `no_go` for an association section in `frem report` (one interval over-covered) and `not_needed`
  for an information beyond the observed Laplace Hessian; `frem report` is unchanged. Production
  changes: the Louis information covers continuous baseline FREM plans (the conditional sampler's
  target carries a bound plan's covariate term; `louis.rs`'s `HeldEffects` takes the moving-basis
  blocks to fixed effects, since with `w` held an Omega coordinate acts through every record and
  its entries have no digits; a categorical cell table, an ordinal covariate and a `same` replica
  are refused by name; its default four chains of 500 draws under-report their own error), and
  `frem construct` starts from each pair's own correlation only where the pairwise covariance from
  every available value is not positive definite.
- A model reads time only by naming a **clock** (#303, `docs/model-ir.md` "Clocks"): the literal
  signed event time `{"op": "time", "unit": U}`, anchored `time_since`/`time_until` (a typed
  anchor, `select`, `side`), `nominal_time`, `regimen_cycle_time`, `phase` and `calendar` (the
  binding's timestamps, zone and fold rule, converted by exact instant arithmetic before any float).
  Every clock's `unit` is mandatory and must equal the events' time unit in scale (refused by name,
  never converted at run time); a read where an anchored clock has no anchor is refused per subject
  unless guarded by its own `has_time_anchor`, never 0. Each clock is a synthetic `fixed` slot
  (`scale * (a * time + b * offset)`; `mantra-model`'s and `mantra-engine`'s `clocks.rs`) resolved
  per subject from the canonical events, never from a kernel stream, solver segment or adjoint
  chunk, and every solve stops where its offset changes. A time-reading `generic_ode` stays on the
  integrator (`NotAffineReason::TimeCoefficient`), skips run batching and estimates its first step
  inside the solve (`keep_first_probe_inside`); closed-form kernels refuse a clock by name. Events
  may declare a signed `timeline` and a per-subject `state_start` (a negative time is refused
  without them; the initial state is evaluated there and at each reset). A `select` comparing a
  clock with a parameter in `generic_ode` dynamics is a moving switch instant, exact at every
  derivative order by flow composition, optionally under the model's declared `smoothing {width,
  unit}`; it is refused for a subject where it falls on a dose or reset, and in pointwise contexts.
  `inspect-model` lists `reads.time` and `reads.clocks`. `validation/clocks/` is the evidence, and
  the #212 worked example reads postnatal age from a `BIRTH` marker under the paper's rates.
- Model-triggered events (#194, `docs/model-events.md`): `scientific_model.model_events` rules
  (`mantra-model`'s `model_events.rs`; an optional field, so a package without one keeps its bytes and
  semantic hash) emit instantaneous doses, resets and solver stops at times the model computes: a trigger
  (`state_start`, a #303 record anchor with `first`/`index`/`each`, or an event of an *earlier* rule) plus
  a delay (literal or individual parameter) per event, a `repeat` series expanded at compile time, and a
  readable `model_event_reached(rule, ordinal)` leaf lowered to the #303 anchored moving switch of that
  event. The generated schedule is a pure function of plan, canonical events and parameters
  (`mantra-engine`'s `model_events.rs`, `resolve_schedule`), its total order `(time, priority, rule
  position, ordinal, firing)`, and each applied event is a stop and an exact jump in the `generic_ode`
  loops through `switch_jumps::Jumps` (every derivative order; an event at its own `reached` switch
  crosses with it). Refused by name: any tie with a supplied record, two rules at one time and priority,
  a non-positive delay, an instant that moves differently from another at the same time, a closed-form
  kernel the lowering cannot write (a closed-form kernel with rules otherwise compiles as the `generic_ode` it
  solves, notice `lowered_for_model_events`; native execution is #332), `iov_lumped`, an event applied after its root occasion left a truncated
  derivative window (`switch_jumps::Frame` moves the rest), transit dosing,
  every command but `simulate`, `evaluate-population`,
  `fit`, `fit-pipeline`, `uncertainty` and `model-events` (every optimizer, approximation and population objective on a
  single-level plan, `rtr`, `bfgs` and `lbfgs` on every structure and `rbfgs` on group and group-chain plans
  (issue #331; the occasion fitter's `natural-gradient` creeps with events and is refused), each verified in
  `validation/model_events/objectives` and `structured`: one table of exhaustive matches,
  `mantra_fit::model_events_support`, read by every fit entry point, issue #326; the conditional first-order result
  names subjects whose decisions differ between mode and eta = 0). Model
  `dose_values` (a moving lag; a `record` trigger on its administration fires at that moving instant),
  `lag_spread` and `processed_values` run beside rules (issue #326): a generated stop at a model-placed
  administration or a spread corner is refused when the solve reaches it, and a processed read on a
  moving jump carries the jump's instant (`processed::Snapshot::instant`; this also fixed #317's reads on
  a model-lagged dose's jump); a threshold, delay or event value reading a processed value stays refused.
  Rule memory and guards (issue #326): `model_event_registers` (piecewise constant, no derivative) changed by a
  `set` event, read through the `register` leaf by guards, event and `set` values and dose values only; a rule's
  `guard` (DNF over `gt`/`ge`/`eq`) reads literals, parameters, registers and `assessed` (an endpoint's
  prediction from the state as the trigger leaves it), decided in time order by the decision pass
  (`model_events_detect::decide_subject`, one value-only solve per crossing and per guard instant), and refused by
  name where a margin within the runtime policy's `guard_margin` (default 1e-6, `--guard-margin`) would flip it; a `set` or breakpoint may sit at its trigger's
  instant (the total order gains the trigger record's place). A generated dose value may read the state with a
  declared `state_read` (`at_trigger`, captured where the solve applies the trigger; `before_application`, read
  inside the jump at its moving instant), exact at every order. On a group-level plan the decisions are made on
  each member's flow; on an occasion- or period-level plan the rounds solve the occasion-aware loop, a step read
  under the effects in force where it starts and a chain rooted at a crossing reading those at its instant
  (`model_events::ChainRoot`), and a held dose is a bioavailability of 0 (amounts stay positive, #99).
  `mantra simulate --guard-reads measured` reads the prediction with a residual draw (shared with the record at
  that instant, every record then drawn on its own stream), `--supplied-draws` (`mantra.simulation-draws/v1alpha1`)
  fixes random effects and residual draws; the report records each subject's events and guard decisions. A
  `generic_ode` model whose `dose_values` source an infusion's duration or rate takes it through the dose input
  slots (`has_dose_inputs`, ends moving exactly). `validation/model_events` compares mrgsolve's dynamic-dosing
  platelet example hour by hour (`just on-demand model-events-platelet`; the GPL files are fetched, never committed).
  A `threshold` trigger (stage 4) fires where a
  function of the amounts crosses a number in a direction (hysteresis): located inside the value-only
  solve on every accepted step's dense output (`model_events_detect.rs`, issue #326: sign changes by
  Illinois, turning points by golden section, one solve per crossing), its timing derivatives found
  exactly at every order when the solve reaches it (`Sides::locate`, a chord iteration in the carrier's
  algebra); a tangential crossing, a jump across the threshold and a turning point within `1e-8` of it
  are refused. A fit with thresholds or guards (single level, `rtr`) decides each evaluation's events on its own
  trajectory: decisions add no derivative term, the objective jumps where one changes, a trial in a refusal band is
  a refused trial, and the result's `model_events` states the smallest transversality and decisive guard margin at
  the estimates (`model_event_summary`). `mantra model-events` writes `mantra.model-event-trace/v1alpha1`. The independent
  oracle is `mantra-reference`'s `model_events.rs`; `validation/model_events/` is the evidence. No
  NONMEM/FOCEI compatibility is claimed from MTIME-like behavior.
- Declared unit definitions (#240, `docs/unit-definitions.md`): `mantra.unit-definitions/v1alpha1`
  (`mantra_types::unit_definitions`) declares substances, molar masses and potency equivalences. Under
  it an annotation naming a declared substance is part of the unit, as two base dimensions per
  substance (its mass, its amount), so `mg{morphine}` never adds to `mg{hydromorphone}` or to an
  untagged `mg`, and a molar mass never applies to another substance; every other annotation keeps
  UCUM's meaning and is listed as ignored. A conversion that crosses one is declared and verified,
  never inserted: a binding profile names the definitions by digest (`bind-data --unit-definitions`)
  and writes its factor, the bound events embed them, a package that converts embeds them
  (`scientific_model.unit_definitions`, in the semantic hash) and reads a factor only through the
  `conversion_factor` leaf (typed `to/from` on the desugared model, then lowered to a literal before
  anything else compiles: definitions are fixed constants, an estimated potency is an ordinary
  parameter in a substance-ratio unit), the model/data boundary reads both sides under the two merged,
  a composition link may declare a `conversion`, and FREM rescales by the UCUM ratio only.
  `validation/units/README.md` ("Declared definitions") is the evidence.
- State-dependent dosing follow-ups (#197, `validation/state_dependent_dosing/README.md`): a dose belongs to
  the (occasion, period) pair of its nominal record (`occasions::DoseContexts`), and a model-sourced lag, rate
  or duration is carried at its moving instant under occasion/period effects and `iov_lumped` on every kernel,
  the loop switching back to the dose's own pair there as for a recorded lag (`generic_ode`:
  `Jumps::for_occasions`, `cross_due_into`); a truncated occasion scope refuses a moving instant by name. A
  `generic_ode`'s recorded infusion of a model-sourced amount or F is an input level of the right-hand side
  (`has_dose_input_levels`; an unset input slot reads as zero); its JVP and checkpointed adjoint resolve every
  dose (`simulate_subject_ode_scheduled_directional`; `resolve_adjoint_doses`, `AdjointDoseCotangents`). A
  mammillary `transit` submodel takes model `amount`/`lag`; every other absorption submodel's slots stay its
  own (decided). A closed-form component observed through an output port, or whose custom likelihood reads a
  `state` leaf, compiles as the `generic_ode` it solves (notice `lowered_for_outputs`). A state read in a
  likelihood travels on `Prediction::state` (`RecordState`: serialized amounts, never-serialized
  `CarriedState` duals), every derivative site evaluates the record's NLL in its own algebra
  (`mantra-engine`'s `state_likelihood.rs`), and its expected information is the Monte Carlo score metric.
- Declarative feed-forward networks (#56, `docs/neural-networks.md`, `mantra-model`'s `networks.rs`):
  `scientific_model.networks` declares inputs (unit and an explicit `(x - center) / scale`), dense
  layers (`identity`/`tanh`/`expit`/`softplus`; `relu`, `dropout` and `batch_norm` refused by name;
  row-major `width * fan_in` weights, optional bias, identity skips) and outputs (`identity` or
  `positive`, then `offset + scale * h` in a declared unit); a slot is a structural, real-domain,
  dimensionless parameter (one id in two slots is sharing) or a constant (frozen); a seeded Glorot
  recipe is recorded with the digest of its draw. `{"op": "network", ...}` reads one named output.
  Compilation lowers each distinct call first into synthetic `__network::` definitions of ordinary
  scalar ops (`ExecutableModelPlan::networks` keeps the structure), so every evaluator and
  derivative order is exact with no network-specific code; `mantra-reference`'s `networks.rs`
  (plain loops and hand-written backpropagation) is the oracle. A call reading the state is legal
  only in `generic_ode` derivatives; its definitions are dynamics-scoped (never event-scoped, read
  through by the affine proof). `mantra model add-network` (`add_network`) writes the weights
  `<ID>_L<l>_W<j>_<k>`/`_B<j>` drawn by the recipe; `fixtures/neural_covariate` and
  `fixtures/neural_hybrid_ode` are the runnable examples (`validation/scripts/neural_network_examples.py`).
  The scalable fitting route for moderate networks is #103 (`network_reverse` for a call read once
  per subject, `network_forward` in the dynamics; the tested envelope and what is not claimed are
  `docs/neural-networks.md`, "The supported envelope"); a fit's parameter uncertainty is
  conditional on the weights held at their estimates by default (`network_weights`, never
  qualified), and the full fourth-order closure is refused by name past
  `FULL_CLOSURE_SUBJECT_BYTES_LIMIT`. A `network_roughness` population-prior factor
  (`docs/population-priors.md` section 15, `population_prior/roughness.rs`) penalizes an output's
  integrated squared curvature along declared input lines with exact derivatives through the
  network sweeps (`transform_curvature`); no normalizer, improper without its `weight_sd`; it
  steadied no learned curve in `validation/neural_roughness`, so no `tau` is recommended.
- Lua model-structure macros (#19) and arbitrary user-supplied code remain explicit
  unsupported cases. Do not add partial shortcuts: implement the full capability and
  derivative contract or preserve the rejection.

## Repo map

```text
crates/
  mantra-types        shared primitive types, error types
  mantra-exec         the execution layer (#17): the only crate that depends on rayon (`just check`
                       enforces it). `scope` runs a parallel region under a thread request (a nested
                       region inherits the enclosing pool); `map`/`try_map` run a leaf axis in index
                       order (`try_map` reports the lowest failing index); `map_outer` runs an outer
                       axis of tasks that fan out in turn (replicates, draws, points, candidates) on
                       independent workers. Thread counts are runtime policy and never change a result.
                       `reduce::Accumulator` is the one function a population's contributions are summed
                       through, in the order the policy's numerical mode declares (`strict`: left fold;
                       opt-in `relaxed`: fixed pairwise tree, last bits differ, named in the result), and
                       `backend` is the typed batch boundary a device backend would implement
                       (`docs/execution-contract.md`). `progress` is the live-status observer (#76), a
                       task context: a finalized `FitIteration` reports through `run_context::stamped`,
                       `map_outer` counts its tasks and silences what they report, and a few long serial
                       or flattened loops tick a `Counter`; nothing reads it back, so no result moves.
                       `recording` counts one run's work (#174): a `Recording` (and the engine's
                       `telemetry::Recorder`, `record`) is task context, so it reaches every worker the
                       run fans out to and nothing else; there is no process-global counting switch,
                       and no test takes a process-wide lock (`check_execution_layer.py`)
  mantra-model        v1alpha5 grammar, compiler, ExecutableModelPlan, canonical hashing
  mantra-authoring    model authoring (#59): the one typed operation vocabulary (`TransformOperation`,
                       moved from mantra-project), `apply_operations` under a `Gate` (`Compile` for a
                       project revision, `Load` for a file edit, which reports whether the result
                       compiles instead of refusing it), the structural diff and RFC 6902
  mantra-data          canonical event/data types built on mantra-types
  mantra-engine        analytical/matrix/ODE kernels, likelihood, modes, simulation, diagnostics;
                       `derived_metrics` (#64, #255; docs/derived-metrics.md): request v1alpha2 (v1alpha1
                       read losslessly), declared series, typed outputs (indicator, count, censored event
                       time, series, episodes), exact tails, EBE sources; `validation/derived_events`
  mantra-reference     independent scientific oracles; shares contracts, not algorithms
  mantra-manifolds     parameter charts, retractions, transports, manifold primitives
  mantra-information   declared dense/Monte Carlo/matrix-free information operators
  mantra-geometry      spectra, rank, contribution, boundary and curvature reports
  mantra-identifiability  pre-/post-fit identifiability (#61): null/weak/informed directions of a
                       *named* information operator, point audit, bounded alternative-solution
                       probe; never an unqualified "identifiable"
  mantra-explore       parameter-space surface exploration (#65, docs/surface-exploration.md): slices and
                       nuisance profiles over a declared, named evaluand (`mantra explore`), and local
                       parametric sensitivity (`mantra explore-sensitivity`)
  mantra-design        decision analysis (#66): choose dose/interval/banded policy against criteria;
                       decisions bind into event scenarios, never into model parameters
                       and experimental design (#45, #49, `sampling`, docs/experimental-design.md): a
                       separate artifact from decisions. Declared population information (default: the
                       exact Laplace expected information by Monte Carlo on draws common to every
                       candidate, a draw whose conditional mode is near a fold (#271's audit) failing; or
                       `mantra-information`'s reusable FO Fisher-Rao law, `first_order_marginal.rs`),
                       D/A/c/Ds/compound criteria with chart and nuisance treatments, Bayesian/robust
                       worlds, windows/spacing/fixed/optional samples and budgets as product charts on
                       `rtr_core`, groups and allocation (relaxed, rounded, exchanged), PopED/PFIM
                       certificates and simulation-estimation; `validation/design_*` is the evidence
  mantra-frem          the FREM workflow (#212, docs/frem.md): `construct` (a base model and declared
                       baseline covariates to a FREM package through the authoring vocabulary, with a
                       record of what the data held), `report` (conditional coefficients, remaining
                       variability and contrasts per covariate subset, delta-method and draw
                       uncertainty; #380: `--bundle`, and opt-in `retain_draws`, each quantity at every
                       draw as `mantra.frem-contrast-draws/v1alpha1` NDJSON named by digest with failed
                       draws kept as lines, and `joint_covariance`); `mantra frem construct|report|simulate`
  mantra-fit           Euclidean, Fisher, natural-gradient and Riemannian optimizers;
                       uncertainty simulation. One catalog, run context, line search,
                       trust-region controller, coordinate layout and uncertainty pipeline
                       (docs/extending-optimizers.md, docs/extending-parameter-blocks.md).
                       One fit for every latent structure (#185, `any_fit.rs`): `mantra fit` routes
                       a plan by `mantra_engine::latent_structure` to its structure's fitter
                       (occasion, group, group chain, group+occasion), stepped by an optimizer the
                       structure lists (#314: `rtr`; bfgs/lbfgs on all four; rbfgs on group and
                       chain; natural-gradient on occasion, `structured_line_search.rs`; the three
                       population searches, `global_search/structured.rs`; every other refused by
                       name with its measured reason, `validation/structured_optimizers`); each
                       result keeps its own type
                       behind a `latent_structure` tag (`AnyFitResult`) that every reader routes by
  mantra-interop       rebinding plus atomic, hash-verified run bundles
  mantra-jobs          the job contract (#189, docs/job-contract.md): the three records of a job directory, the
                       state as a function of the files present, the bounded progress tail, the jobs root rule,
                       and (#289) the directory operations (`directory.rs`: create, list, resolve, cancel,
                       reconcile, the `job-status` report). The supervisor is `mantra-cli`'s `jobs_cli.rs`: a
                       hidden `supervise-job` arm started detached by `mantra job submit` and `mantra project
                       submit`, which inject nothing scientific; `mantra job list|status|attach|cancel|reconcile`
                       read and request, and `validation/jobs/` holds the byte-identity evidence;
                       `job submit --dry-run` prints `mantra.request-preview/v1alpha1` (the fit arm's own
                       pre-fit resolution, `mantra-cli`'s `preview.rs`) and creates nothing
  mantra-sites         remote execution (#189 Stage 4, docs/remote-execution.md), reached from the CLI only (a
                       test holds it): `mantra.execution-profile/v1alpha1` (transport argv, staging, the site's
                       `mantra`, manager templates and status table, or none; no secret is a field), optional
                       sandboxed Lua 5.4 hooks by digest (`hooks.rs`: no io/os/require/load, instruction and
                       memory limits), and the lifecycle (`lifecycle.rs`: `site check`, `job submit --profile`,
                       `sync`, `cancel`, `retrieve`, `reconcile`). A remote job is the same job directory plus
                       `remote.json` and `remote-status.jsonl`; any answer to a submission that is not an
                       acknowledgement (an elastic site's refusal included) is checked by asking the manager
                       for the job by its name, never by its wording and never by resubmitting, and the site's
                       word is never an outcome before the exit record is back.
                       `validation/remote_execution/` (a fault-injecting fake manager every commit; Slurm in
                       Docker over ssh on demand, `just on-demand remote-slurm`)
  mantra-project       modeling projects (#274, docs/project-contract.md): content-addressed manifests, the
                       derivation vocabulary, the `afp1` fingerprint, the run record, the step directory, and (#288)
                       the local store (`store.rs`: objects by fsync+rename made read-only, manifests written once,
                       refs under a compare-and-swap on `lock`), registration, bundle ingestion/materialization and
                       the registrar (`register.rs`), the copy harness (`steps.rs`), and (#290) comparisons and
                       decisions over exact attempts (`comparison.rs`: nine eligibility checks recorded as the values
                       they compared, a ranking and an uncertainty verdict, failed and indeterminate candidates kept
                       in the counts, subject terms with failed subjects in the denominator; #316: a group-level
                       fit's units as terms, the factor partition holding where one fit's partition refines the
                       other's, group differences over the join of the partitions; `decision.rs`: a frozen
                       universe, exclusions, rationale, nothing removed), the run table (`run_table.rs`) and the
                       archive with `withheld` and `external` as the fourth and fifth payload states (`archive.rs`);
                       `validation/project/fixtures/store` is a committed project with one comparison and decision;
                       and (#274's worked example) recorded transforms (`transform.rs`, typed operations or a named
                       RFC 6902 patch, compiled before anything is written), compositions and imports (`authoring.rs`),
                       warm starts by declared transfer (`transfer.rs`), data corrections with the staleness report
                       (`correction.rs`) and the lineage listing (`lineage.rs`); `validation/project_example` runs the
                       issue's nine workflows as one project under `just validation`, R driving the seventh;
                       and garbage collection by reachability (`gc.rs`, `mantra project gc`): run outputs only,
                       refs/comparisons/decisions/leases as roots, a `collected` payload state, `gc.lock`;
                       and (#87) theme records, plotsets and figures (`figures.rs`: `thm:`/`pls:`/`fig:`, a
                       figure's id covering all but its exports, lifecycle forward only by supersession,
                       plotsets and figures as gc roots; #380: a plot's named `checks` read as
                       `{"summary_of": NAME}`, and `omitted` plots with their reasons, both skipped when empty
                       so recorded ids do not move); the rendering, verification and resolution are
                       `mantra-cli`'s `figure_cli.rs` (`mantra project render-plotset`, `verify-figure`, ...,
                       docs/plotting.md section 6; `validation/plotsets`); `starter-plotset --kind
                       fit-diagnostics|covariate-frem|covariate-search` (#380) writes a plotset from the
                       project's runs and lists what the inputs cannot supply in `omitted`, never silently
                       (`validation/covariate_plotset`, `tests/covariate_plotset_cli.rs`)
  mantra-plot-spec     `mantra.plot-spec/v1alpha2` (#87, docs/plotting.md): tables with record identity, layers
                       (geometry, mapping, role, recorded stat, interval definition with its qualification),
                       scales, facets, notes, provenance, versioned extensions refused by name; v1alpha1 a
                       read-only migration input and the per-panel flat view the terminal draws; themes
                       (`mantra.plot-theme/v1alpha1`, resolved by JSON merge patches) and the rendering record.
                       Depends on no model, engine, builder or renderer crate (a test holds it)
  mantra-plot          the builders (#189, #87): typed artifacts in, figures out, every record state its own
                       layer, nothing dropped silently; recorded statistics (`stat.rs`: histogram, KDE with
                       declared bandwidth/boundary, ECDF, box, QQ, seeded jitter; quantiles are
                       `mantra_types::quantile`, Hyndman–Fan 1-9), the catalog from general geometries
                       (`distribution.rs`), forest/correlation/spectrum of an uncertainty report with its
                       qualification on every interval, and the capability traits + `ExtensionDrawer`
                       extension fixtures (`source.rs`, `tests/extension.rs`); typed vector layers (#363,
                       `vectors.rs`: `VectorLayerSource`, every row's state kept, id-only selection, `raise`
                       through `mantra_model::cholesky` restricted-then-raised or projected; `vector_sources.rs`:
                       an exploration's differentials (a tensor grid's `grid_differential` drawn over its own
                       surface by `plot slice --vectors`, joined by point id), a geometry report's tangents,
                       steps and eigenaxes; `mantra plot vectors`, `validation/vectors`); surfaces (#361, `surface.rs`:
                       `SurfaceGridSource` with typed sample states, a hole never filled; `surface_sources.rs`:
                       an exploration's tensor grid, a decision report's declared grid; `mantra plot surface`,
                       `validation/surfaces`); covariate analyses (#380, docs/plotting.md "Covariate
                       analyses"): `covariate_effects.rs` (FREM, PostRe full-model and selection contrasts as
                       one row type; series by method and estimand, a shared row only where covariate, value,
                       reference and scale agree; forest, ridgeline of retained draws, both combined, profile;
                       an interval never implies a distribution), `covariate_search.rs` (path and candidates
                       of a search, stepwise search or screen in fixed status order; LASSO and projection
                       paths), `covariate_correlation.rs` (observed covariates, a FREM joint block),
                       `vpc::vpc_pair_figure` (two summaries of one check as a stratum by model grid, refused
                       unless request, events, endpoint and strata agree); `mantra plot covariate-effects|
                       frem-variability|covariate-search|covariate-correlation`, `plot vpc --against`
  mantra-predictive-check  predictive checks (#87, docs/vpc.md): `mantra vpc` reads a fit, the observed events and
                       a simulation of the fitted model (`simulate --fit`, model hash checked, grid records left
                       out) and summarizes each replicate first, then across replicates: binned (edges, equal count,
                       distinct x) or binless (kernel-weighted quantiles; additive quantile regression by `microlp`
                       with quantreg's penalty), prediction and reference correction, censoring alike on both sides,
                       every denominator kept, an optional declared record selection (`selection.rs`: time window,
                       dose number, baseline covariates; read from the design only, left-out records counted by
                       reason; never on observed values), strata in the request's order (breaks, declared
                       `levels`, then as met) with an opt-in `missing: stratum` last (#380; default refuse); a discrete endpoint by category proportions (`categorical.rs`; binned, or binless by
                       kernel proportions or a symmetric penalized multinomial logit, `multinomial_spline.rs`), an
                       event time by Kaplan-Meier curves (`survival.rs`), state endpoints refused by name; derived metrics
                       (`derived.rs`: series and metrics in the derived-metric vocabulary, computed per subject on observed
                       and simulated visits by `sampled_profile::metrics_on_visits`, the planned design's own visits on the
                       simulated side, a terminal event ending follow-up) as a series VPC, cumulative incidence (Kaplan-Meier
                       or Aalen-Johansen, `incidence.rs`), responder shares or quantiles over subjects; `statistic: at_least`
                       for ordinal responders.
                       `validation/vpc`: NumPy/HiGHS and pure-Python oracles every commit, R `vpc` and
                       `quantreg::rqss`, and the logit against `mgcv::gam`, on demand. `mantra nca-check`
                       (`nca.rs`, docs/nca-check.md): one declared NCA recipe on every observed profile and the same
                       profile in each replicate, below-limit rule applied once before any provider, each metric from
                       MANTRA's sampled reducers (`derived_metrics::sampled_profile`) or opnca run as a bounded
                       subprocess (`opnca.rs`); `validation/nca_check`: a NumPy oracle every commit, opnca and PKNCA
                       on demand
  mantra-plot-render   SVG written by MANTRA and the same SVG rasterized to PNG by resvg with the bundled DejaVu
                       Sans (#87): one drawing path, byte-reproducible, provenance in `<metadata>`, footer and
                       watermark (a lifecycle state's mark from the theme), a project figure's id in the SVG
                       metadata and a PNG `tEXt` chunk; `mantra plot`; plotters measured, not used
                       (`validation/plotting`); a 3-D scene (#361, `surface.rs`): the declared display map
                       and camera, clipping to the box in 3-D, the height-field painter's order (exact,
                       no depth buffer), the underside shaded (`two_sided_v1`), axes on the box's outline,
                       `--view top-down`, a frame drawn alone (`--frame`, `mantra plot frames`); vector and
                       point layers lifted onto a surface (`lift.rs`: pieces cut at grid lines, diagonals
                       and triangle planes, painted beside their triangles, hiding read from later
                       triangles' coverage; `plot surface --vectors`); and the
                       self-contained HTML page (`html.rs`, `viewer/`): poster SVG, top-down view, summary,
                       data and CSV, and MANTRA's own viewer painting the scene model's triangles by the
                       same rules (`--format html`; browser tests on demand)
  mantra-tuning        tuning sweeps (#176, docs/tuning.md): the request and its closed target list
                       (`request.rs`, `targets.rs`), the in-memory plan and the freeze (`plan.rs`),
                       scoring through the comparison's own loader (`scoring.rs`), the pure selection
                       rule and stopping test (`selection.rs`) and the report with its comparison,
                       decision and outcome digest (`report.rs`); the driver is `mantra-cli`'s
                       `tuning_cli.rs`, the manifests `mantra-project`'s `tuning.rs`
  mantra-screening     population-aware model screening (#50, docs/model-screening.md, maturity
                       `research_fixture`): a typed request over a shipped mechanism catalog (`catalog/v1.json`),
                       canonical candidate enumeration through the authoring operations and composition
                       (`candidates.rs`, deduplicated by semantic hash, every derivation kept, `dry_run`), the
                       evidence stages (`stages/`: feasibility, local and population geometry, fit, uncertainty,
                       held-out and in-sample predictive checks, stability arms), the local Fisher-Rao quadratic
                       separation of predicted laws (`separation.rs`), the pure policy, whose rules are levers the
                       request declares (`PolicySpec`, resolved into `PolicyLevers`: separation law, class
                       blocking, nested parsimony over the catalog's `nests_in` (`nesting.rs`), separated
                       extensions, uninformed extensions reading the separation, stability arm rule, and the
                       declared quantities `nested_extension_band` and `extension_equivalence`), each switch filled
                       where undeclared by an optional named preset `v1`..`v6` (the configurations the
                       campaign evaluated in turn, once versions), every decision recording the preset and
                       every lever; and its two baselines
                       (`policy.rs`), checkpoints (`resume.rs`) and project recording (`project.rs`);
                       `mantra screen-models`, the one command whose fit settings live in the request;
                       and (#85) covariate screening by a score test at a fitted null (`covariate_score/`,
                       `mantra screen-covariates`, docs/covariate-screening.md): candidate terms written by
                       `add_covariate_term` with coefficients at zero (a `bounded_variability` parameter's on
                       its chart, #299), scored at a null of any shape (single level under Laplace or AGQ,
                       mixture, occasion, group; `score_shapes.rs`, #300) against a declared information
                       (default the Laplace expected score outer product, adjoint path; a virtual subject the
                       audit flags kept and counted, unqualified past a 1% share of the information, #366)
                       by `mantra-information`'s `score_test.rs` (efficient score, Schur complement from
                       `efficient_information.rs`, robust statistic, chi-square from `mantra_model::chi_square`),
                       refused/failed/unqualified candidates counted, a declared gate over the family, spline
                       attribution, opt-in post-selection confirmation fits; an opt-in `gate.reference: weighted_chi_square` (#195,
                       `mantra-information`'s `score_calibration.rs`, the law in `mantra_model::weighted_chi_square`:
                       the information statistic against `sum rho_j Z_j^2`, `rho` the eigenvalues of `I_eff^-1/2 V I_eff^-1/2`
                       on the one nuisance projection, a scale fix and never a score-bias fix; default chi-square, evidence
                       `validation/critical_values`: no clear gain from about 50 subjects, partial below it); `validation/covariate_score_screening`;
                       and the shared covariate structure search (#318, #365, `covariate_search/`,
                       docs/covariate-search.md): the candidate dictionary and missing-covariate rule, the
                       `StructureFitter` contract (fit a structure on a named objective; conditional samples),
                       the stepwise, SCM+, COSSAC-like and SAMBA-like drivers with their statistics; a PostRe
                       bank is one backend of them. The conventional COSSAC, SAMBA and covSAMBA (#365,
                       `mantra search-covariates`, `request.rs`) are the same drivers with the published
                       settings on exact fits: the locations a plan proves (`axes.rs`), each subject's
                       conditional distribution sampled by the engine's chains at each fit, keyed and
                       thread-invariant, a failed proposal counted and never a draw (`conditional.rs`), and
                       two declared estimators, `LaplaceContinuous` refits (`direct.rs`) or SAEM fits scored
                       by the importance-sampling evaluation (`saem_backend.rs`, each change with its Monte
                       Carlo error). No agreement with Monolix is claimed; covSAMBA has no published
                       description and is read as SAMBA's covariate step alone, said in every report;
                       `mantra-reference`'s `covariate_search.rs` is the statistics' oracle
  mantra-causal-er     `mantra causal-er` (#281, docs/causal-er.md): the average causal exposure-response curve by the
                       discrete-time parametric g-formula: request/report (`request.rs`, `report.rs`), the
                       person-interval table (`table.rs`), interval exposure from the fitted plan (`exposure.rs`),
                       nuisance models (`nuisance/`: whitelisted expression predictors, library likelihoods,
                       `rtr_core` fits), Monte Carlo with common random numbers (`gcomp.rs`), positivity
                       (`positivity.rs`) and the bootstrap (`run.rs`); `mantra-reference`'s `causal_er.rs` is the
                       exact nested Gauss-Hermite oracle
  mantra-postre        likelihood-surface covariate identification (#318, docs/postre.md; the draw bank with
                       stepwise/SCM+, its full model and FREM promoted 2026-12-01, the rest research): the request
                       (`request.rs`) and the subject-surface bank (`bank.rs`: each subject's Laplace NLL at design
                       points of a qualified fit's population locations (mu-referenced, or a parameter with no random
                       effect proved a fixed location), any number of axes (Sobol' to 20, Latin hypercube
                       beyond), Omega/Sigma held, seeded
                       from the fit's modes, every row a value or a named failure, append-only augmentation,
                       `check_bank` from the file alone), the subject surfaces (`surface.rs`: shared radial with
                       full quadratic trend and a local-quadratic comparator, leave-one-scramble-out tuning,
                       analytic jets, the support certificate; `mantra-reference`'s `postre.rs` is the
                       saddle-point oracle), the dictionary in the score screen's vocabulary (`candidates.rs`; a missing value
                       refused, imputed at the reference or marginalized FREM-like over EM-fitted conditional
                       Gauss-Hermite nodes, `missing.rs`),
                       the recycled and exact frozen-nuisance objectives (`objective.rs`), the reference arms
                       (`reference.rs`: Gaussian MAP by `rtr_core`, grouped regularized horseshoe by the NUTS
                       `Potential`), drawwise projection and selection (`projection.rs`, `select.rs`; adequacy
                       by the paired held-out difference from the fold-refitted reference), the other methods
                       on the bank with no model refit (`methods.rs`: recycled stepwise, recycled group LASSO
                       by proximal Newton with cross-validated penalty) and the exact refits (`refit.rs`);
                       `mantra postre bank|check|surface|select|stepwise|lasso|refit`; never
                       `LaplaceContinuous`
                       (`SurfaceRecycledLaplaceContinuous`, `FrozenNuisanceLaplaceContinuous`)
                       and the draw bank (`individual.rs`, design `importance_draws`,
                       `ImportanceRecycledMarginalContinuous`): each subject's individual parameters drawn
                       once at the base mode with their exact observation terms, reweighted at any locations,
                       Omega and covariate map; a fit that leaves a subject's support is followed or redrawn
                       (`follow.rs`: `follow_fit`, `with_redraws`, stalled tails). On it: draw stepwise and
                       draw SCM+, draw LASSO (opt-in NPAG-style adaptive penalty grid), draw AALASSO and
                       ALASSO (`aalasso.rs`, PsN's procedure, methods of their own), draw COSSAC-like and
                       SAMBA-like (`postre search`), projection predictive selection (`projpred.rs`,
                       `postre projpred`: Gaussian, ARD, cross-validated Gaussian or horseshoe reference,
                       closed-form KL projection of the individual parameters' law, size by subject folds),
                       the full model as an effect-size estimator
                       (`full_model.rs`, `postre full-model`, FFEM) and FREM (`frem_bank.rs`, `postre frem`,
                       `ImportanceRecycledFremJointContinuous`, through `mantra_frem::coefficients`); and the
                       exact backend (`exact.rs`, `--exact`): the same LASSO, AALASSO and stepwise code on
                       `LaplaceContinuous`; `validation/postre/many` (effect sizes, selection, run time);
                       and (#377, research, docs/effect-discovery.md section 14) `library_search.rs`,
                       `mantra postre library`: #227's library searched on the draw bank's recycled
                       objective with no teacher (`one_se` over subject folds or `bic`), its report read
                       by `propose-effect lower|refit` through `ProposalView`; `research_only`, not
                       promoted (`validation/library_on_bank/`)
  mantra-evidence      evidence analyses on fitted models (#237, docs/mie-bioequivalence.md): `mie_be`, model-
                       integrated-evidence bioequivalence of a 2x2 crossover, `mantra mie-be`: request/report,
                       role and effect-reach validation (`roles.rs`), paired counterfactual scenarios
                       (`counterfactual.rs`), the kernel over a `mantra_fit::UncertaintyEnsemble` (`kernel.rs`:
                       per draw, paired residual-free metrics per virtual subject on keyed streams, the GMR) and the
                       decision (`decision.rs`: empirical interval, order-statistic Monte Carlo intervals, the
                       all-primary rule); `mantra-reference`'s `mie_be.rs` is the closed-form oracle
  mantra-effect-discovery  sparse-library proposals for empirical effect functions (#227, research,
                       docs/effect-discovery.md): typed samples of a fitted teacher (`samples.rs`,
                       `sample.rs`: a continuous slot at subjects and design points, an event-scoped
                       slot through the engine's output traces, cross-fitting from supplied fold fits),
                       the library with its equivalence classes and typed expressions (`library.rs`),
                       the solvers and the unpenalized fit (`solve.rs`), the complexity rules and
                       bootstrap of the units (`select.rs`), the proposal document (`proposal.rs`),
                       lowering by authoring operations (`lower.rs`) and the refit with comparators
                       and held-out folds (`refit.rs`); `mantra propose-effect
                       folds|sample|propose|lower|refit`
  mantra-aggregation   aggregate contributions derived from an individual model (#207, research,
                       docs/aggregate-integration.md, `mantra aggregate check|moments|evaluate|fit|simulate`):
                       the population description and request (`request.rs`), their resolution against
                       plan and events (`population.rs`), the coordinates (`coordinates.rs`), each arm's
                       integrated moments by method (`particles.rs`, `individual.rs`, `moments.rs`), the
                       nested objective (`objective.rs`), its fit (`fit.rs`) and reports (`report.rs`);
                       `mantra-reference`'s `aggregation.rs` is the oracle
  mantra-discrimination  calibrated discrimination of one prespecified model pair (#238, research,
                       docs/model-discrimination.md, `mantra discriminate`): the
                       request (`request.rs`: frozen fits and starts per model, statistic, three-state
                       rule with `never`/`fixed`/`nominal`/`empirical` thresholds, scenarios, designs),
                       one dataset's two fits and statistic (`dataset.rs`, `statistic.rs`: likelihood
                       ratio with a declared restricted side, log-score difference over the
                       partition join's units and its Vuong form, AIC/BIC policies, endpoint evidence
                       at each joint mode), the rule (`decision.rs`), the simulate-and-refit study on
                       keyed streams with common random numbers and a fingerprinted checkpoint
                       (`study.rs`) and the report (`report.rs`: every failure in the denominator);
                       the accelerators (`mapped.rs`, `parametric.rs`) and the diagnostics
                       (`geometry.rs`), `mantra discriminate mapped|parametric|geometry`;
                       `mantra-reference`'s `discrimination.rs` is the closed-form oracle
  mantra-benchmark     `mantra benchmark-fit` (#86, docs/benchmark-fit.md): a short strong-scaling probe of a
                       declared fit. It times each attempted outer iteration of the production fit driver
                       (`mantra_exec::progress::Observer::attempt_started` and the finalized-iteration report;
                       `AttemptTimer`) per thread count through `AnyFitConfig::resolve`/`fit_resolved`, on bound
                       events or one frozen synthetic cohort (`mantra_data::replication`, the production
                       simulator under a generating copy, a seeded chart-coordinate start perturbation) after an
                       unridged local identifiability check at the truth; only `num_threads` varies, refusals
                       are by name before timing, a failed slot keeps its place with nulls, never zeros, and the
                       summary is a first-iteration planning estimate, never a total-fit-time prediction
  mantra-api           assembles the supported library surface
  mantra-cli           the `mantra` binary and generated schema surface; a lib+bin whose library holds the
                       clap parser and every command arm, writing through a `Frontend` (issue #43), so
                       a binding runs the binary's own commands (`run_args`, `command_spec`). Live status
                       (#76, `src/progress/`, `docs/cli-output.md`) is resolved once per invocation from
                       whether stdout carries the result and which streams are terminals (`Frontend::
                       streams`; R renders the `mantra.progress-event/v1alpha1` lines it gets through
                       `Frontend::progress_host` with cli); off a terminal the default is silent.
                       `mantra project` (#288, `src/project_cli.rs`) is a command group whose leaves the spec
                       names `project init` etc.; `Ctx::write_bundle` is the one bundle-writing site and, under the
                       hidden `--record-run PROJECT --attempt ID` a submission injects, publishes the run as a
                       record into the project instead of a directory; `runtime_policy_of` resolves a
                       bundle-writing command's policy from its flags without running it
  mantra-tui           the `mantra-ui` executable `mantra ui` execs (#189, docs/tui.md); depends on mantra-cli's
                       library, never the reverse (a test holds it). Every command, typed or a key, goes
                       through `App::dispatch` (its refusal on the status line, the journal `report` reads);
                       the selection is kept by identity across a re-read or a move (`after_selection`); a
                       comparison names its pair apart from the selected run; `model` shows the listing and
                       the #223 map and edits a model file as a draft by running the CLI's own `mantra model`
                       leaf in process on a working copy (`draft.rs`), the file written only by `model save`;
                       `bind` previews a binding in memory; a command on a pair or run opens the request page
                       (the dry-run preview, defaults named) and `submit` runs it as a job or project step
                       (a one-off job may run `--profile` at a site); `model revise|commit` and `fit revision` make project
                       revisions; `@text` asks a configured agent (`--agent`, JSON over stdio) whose proposals
                       run only when accepted. `validation/tui/` holds the walkthroughs, the cold-user defect
                       tables and the terminal matrix (`just tui-terminal`)
  support              shared test source included by tests (`evidence_provenance.rs`,
                       `indefinite_start.rs`), not a crate
adapters/pharmpy/    git submodule (private repo mantra-pharmpy) — bounded, certificate-producing
                       PharmPy model-object adapter (`just adapter-check` / `just check-pharmpy`)
bindings/r/          git submodule (private repo mantra-r) — native extendr R package; one function per
                       CLI subcommand, generated from `command_spec()` (`tools/generate-commands.R`),
                       running the command in process (`validation/r_cli_parity/` is the evidence)
publication/         git submodule (private repo mantra-pub) — manuscript scaffold
schemas/             generated Draft 2020-12 JSON schemas + README
fixtures/            small canonical model/event inputs (legacy and current schema versions)
examples/            the curated model example library (#236, `examples/README.md`): one directory per
                       example under `models/` (package, synthetic events, `example.toml` metadata and
                       declared workflows, `expected/` summaries), indexed by `models/catalog.toml`; the
                       harness `tools/examples.py` (stdlib + jsonschema, runs the release binary, never
                       imports validation code) behind `just examples-check|examples-full|examples-refresh`.
                       A regression check of the examples, never validation evidence
validation/          checked-in machine-readable validation evidence, layered by
                      scientific invariant (see Testing philosophy below)
```

Dependency direction is acyclic. `mantra-types` is the primitive base (`mantra-exec` sits directly
on it and is used by every crate that runs work in parallel; `mantra-reference` never depends on it);
`mantra-model`, `mantra-data`, and the algorithmically independent
`mantra-reference` establish the scientific contracts; engine/manifold/
information/fit/geometry/interop crates build on those layers; `mantra-api`
assembles the public library and `mantra-cli` is the executable edge.

## Dev workflow

```sh
just check           # per-change gate: cargo fmt --all -- --check, cargo clippy --workspace --all-targets -- -D warnings,
                      # cargo test --workspace. 6.5 min after an engine change (measured); keep it cheaper than `just validation`
just schemas          # regenerate type-derived JSON schemas under schemas/
just schemas-check    # meta-validate schemas, detect checked-in drift, validate fixtures
just validation       # regenerate validation/ fixtures, reports, fits, and diagnostic plots; ~16 min warm (270
                      # commands as a dependency graph, `validation/dag.json`, six at a time; `--serial` ~41 min),
                      # then a gate that fails on any change a rerun makes to the committed evidence; the
                      # project example in it needs the R package installed at this commit (`just check-r`)
just on-demand RECIPE # run an on-demand study on a clean committed tree and stamp what it wrote
                      # (`validation/scripts/run_on_demand.py`; `--stale N` reruns the studies N commits behind)
just render           # re-render every README table from its reports (`just check-renders` checks them)
just coverage         # per-crate line/region/function coverage and its ratchet (issue #174; slow, not in check)
just examples-check   # the model example library's quick, offline regression tier (#236; not in check)
```

Try the CLI directly:

```sh
cargo run -p mantra-cli -- inspect-model fixtures/one_compartment_oral.model.json
cargo run -p mantra-cli -- simulate fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json
cargo run -p mantra-cli -- evaluate-population fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json
cargo run -p mantra-cli -- diagnostics fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json
cargo run -p mantra-cli -- information fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json
cargo run -p mantra-cli -- geometry fixtures/one_compartment_oral.model.json fixtures/one_compartment_oral.events.json
cargo run -p mantra-cli -- fit validation/basic/fixtures/simple_initial.model.json validation/basic/fixtures/simple_population.events.json
```

Before considering any change to `mantra-model`, `mantra-engine`,
`mantra-information`, `mantra-fit`, `mantra-geometry`, or the schemas done, run
`just check` and, if the change touches the model grammar, wire format, or
fixtures, `just schemas-check` and `just validation` too. `just check` is only a check: like `just validation`
it stays a quick tier, so heavy tests and long runs belong in their own recipe, never in `check`. Recovery/uncertainty tests over ~10 s in a debug build are `#[ignore = "heavy: run with just check-heavy"]` and run by `just check-heavy` (the `heavy` profile, issue #313: opt-level 3 without LTO or `codegen-units = 1`; 21 min of tests after a build of 8 min cold and about 1 min after an engine change); run it before closing work on the paths it covers. Any other ignored test is `#[ignore = "on demand: run with just <recipe>"]`, named `on_demand_*` and skipped by `check-heavy`; `validation/scripts/check_test_rules.py` (in `just check`) enforces it, and that no doc comment holds a doctest (`check` runs `--lib --bins --tests`).
A change to a CLI subcommand or flag reaches R through `just check-r` (the R gate; no CI, #13): it
installs `bindings/r`, fails when `R/commands.R` was not regenerated from the CLI parser, and runs the
package tests, which compare every R function's report and bundle with the binary's. A subcommand the
spec marks `interactive` (`ui`) gets no R function and no parity case; a `project` command that writes a
store (#288) has an R function but no parity case, since it records an occurrence id and a time, and the
package's `test-project.R` is where R and the CLI are held to the same project.
`just check` also runs the code-harmonization census (`validation/scripts/code_harmonization_census.py
--check`, issue #339, `docs/code-harmonization-g3.md`). It fails on a wildcard arm over a catalog enum
(`AnyFitResult`, `StagePayload`, `OptimizerKind`, `LatentStructure`, `PredictionRecordState`,
`InformationKind`, ...) that `validation/code_harmonization/classification.json` does not allowlist with
a reason; on an objective name written as a literal outside its owning constant; on a schema identifier
held by two constants; on a crate missing from the repo map above; and on a validation script's
optimizer list that names something the catalog does not. Its tests hold the hand-kept lists (the TUI
command list in `docs/tui.md`, the docs' marginal-approximation optimizer rows, `FREM_COMMANDS`) to their
sources. Each numerical primitive has one owner; reuse it rather than writing another:
- `mantra_model::cholesky`, with its relative pivot, decides positive definiteness, and
  `mantra_engine::prior_whitening::inverse_from_cholesky` inverts.
- `mantra_model::eigen` is the Jacobi eigensolver; `mantra-manifolds` re-exports it.
- `mantra_engine::dense` serves nalgebra callers.
- `mantra_model::gauss_hermite` builds every Gauss-Hermite rule.
- `mantra_types::quantile` gives quantiles (Type 7 by default).
- `mantra_types::math::log_sum_exp`, `mantra_model::special::erf` and
  `mantra_engine::diagnostics::refined_standard_normal_quantile` cover their functions.
- `mantra_data::replication` provides bootstrap indices.

The deliberate copies are listed in the report's intentional-duplication table (issue #348).
If `just check` suddenly takes many minutes with high system CPU, look at `target/` first
(`find target/debug -type f | wc -l`; healthy is ~10k files, not millions) and `cargo clean --profile dev`.

There is currently **no CI** — `.github/` doesn't exist yet (tracked in issue
#13, "Configure private-repository CI and submodule integration checks"). All
gating happens locally via `just check` / `just schemas-check` / `just
validation`; don't assume a check ran unless you ran it yourself.

## Issue and roadmap hygiene

This is a large, multi-year project tracked against the G0–G3/X roadmap tiers
in `AGENTS.md`/`docs/fim_riemannian_nlme_engine_scientific_development_spec.md`
§6. Keeping GitHub issues and the "MANTRA Development" project
(`gh project view 4 --owner jprybylski`) organized is part of the work, not a
side task. G0 is complete at the baseline recorded in `AGENTS.md`; G1 is the
active tier:

- Every issue carries exactly one generation label (`gen:G0`, `gen:G1`,
  `gen:G2`, `gen:G3`, `gen:X`, or `roadmap:unscheduled`) and one type label
  (`type:capability`, `type:validation`, `type:infra`, `type:research`,
  `type:docs`). New issues get added to project #4 with matching Generation/
  Work Type field values — don't leave a filed issue off the project.
- A defect that invalidates a delivered G0 scientific contract or its completion
  evidence is `gen:G0`, and G0 must not be called complete while that issue is
  open. Ordinary extensions and hardening belong to the earliest release tier
  they block; do not use `gen:G0` merely because code originated in G0.
- **Side-discovery protocol.** When a session turns up a tangential bug, open
  question, or scope gap worth tracking on its own — not just noted in a
  commit message — file it as a real GitHub issue in the moment rather than
  letting it evaporate into conversation history or a stray code comment.
  Best-guess its generation/type labels from the roadmap doc; if genuinely
  unsure, apply `needs-triage` instead of guessing, add it to the project
  anyway, and say so explicitly in the session's summary to the user so it
  gets resolved later rather than sitting mislabeled.
- Don't silently reclassify an existing issue's generation label without
  leaving a trace (issue comment or commit message noting why) — the roadmap
  doc is the authority, not a single session's guess, and a bare label change
  is easy to lose track of.

## Testing philosophy

From [`validation/README.md`](validation/README.md): validation is a shipped
artifact, not an afterthought. Tests must fail under the plausible wrong
implementation they target — a finite/no-panic assertion is not sufficient
evidence for a scientific kernel. Validation evidence is layered by scientific
invariant. It covers model grammar/migration, analytical/matrix/ODE execution,
events, derivatives, likelihood and information, population/Laplace behavior,
simulation, diagnostics, manifolds/optimizers, scaling/reproducibility, run
bundles, and interop/commutability. It lives under `validation/`; `just validation`
regenerates the part that reruns on every commit, and the rest is on demand.

- **Evidence tiers (issue #273):** a study with a smoke and a full mode writes smoke output only to
  smoke-marked files (`reports/<stem>_smoke.json`, `assets/<stem>-smoke.<ext>`, `README.smoke.md`), so
  `just validation` can never replace on-demand full evidence; `README.md` and the unmarked names belong
  to the full tier. Name outputs through `validation/scripts/evidence_tier.py`, never by hand;
  `check_evidence_tiers.py` (in `just check` and at the end of `just validation`) enforces it.
- **On-demand evidence (issue #279):** nothing reruns an on-demand study when the code under it moves,
  so its report is stamped with the revision it ran at (`head`, `working_tree_dirty`;
  `validation/scripts/evidence_provenance.py`, `crates/support/evidence_provenance.rs`): commit the
  code, run the study on the clean tree, then commit the report. A superseded run a page still reads is
  kept under its own name (`reports/<stem>_<revision>.json`), never overwritten. A study's README tables
  are rendered from its report by a script with a `--check` that `just validation` runs, and its verify
  script asserts what the prose states, so a rerun cannot leave the page describing an older run.
  `just evidence-age` lists every on-demand report by how many source commits it is behind; the
  every-commit set is `validation/every_commit_reports.txt`, written by `just validation` itself.
  `validation/README.md` ("On-demand evidence and its revision") is the rule. `just on-demand RECIPE`
  (`run_on_demand.py`) runs a recipe on a clean tree, stamps the reports it wrote in
  `validation/provenance.json` and maps them to the recipe in `validation/recipes.json`, so `--stale N`
  can rerun what `evidence-age` shows behind.
- **The drift gate (issue #174):** `just validation` runs the studies as a dependency graph and ends in
  `compare_validation_reports.py --gate`, which fails on any change the rerun made to the committed
  evidence (timing and machine fields, rounding-floor numbers, SVG ids and dates, and the thread a run was
  given are put back; anything else is named and left, and a study with anything moved in substance is
  kept whole, its noise included, so its pages match its reports; issue #321). Every study of a run is
  stamped with the tree the run started from (`MANTRA_EVIDENCE_PROVENANCE`, set by `run_validation.py`),
  git is asked with `--no-optional-locks`, and a held index lock fails the gate by name. A change it shows is committed (`just render`
  after it), or its cause is fixed. The pinned environment (`SOURCE_DATE_EPOCH`, one BLAS thread,
  `validation/matplotlibrc`) is in the justfile: run a producer by hand under it, or its output is not what
  the gate compares against Python is part of that environment: every recipe's `python3`
  is `.venv`, which the justfile syncs with `uv sync --frozen` from `pyproject.toml` and `uv.lock` (Python
  3.12, the numpy/scipy/matplotlib versions the evidence was made with) and puts first on PATH, so a new
  interpreter on the machine changes nothing. Run a script by hand as `uv run python3 ...`; a version bump
  is its own change, followed by `just validation`.
- **Coverage (issue #174):** every crate holds at least 90% of its lines (`validation/coverage/`,
  `just coverage`, `coverage_ratchet.py`); raise a floor with `--update`, never lower one silently.
  `just check` fails on a crate with no floor (`--check-crates`, issue #324), and `just coverage` is
  run before closing work that adds a crate or a large module: most of #87's VPC, NCA and plot code
  landed reached only by `just validation`, and floors went stale across 21 crates unnoticed.
- **Parallel & Large-Scale Optimizer Benchmarks:** Whenever optimizer efficiencies
  are found or additional optimizers/preconditioners are added to `mantra-fit`,
  update `validation/parallel/` and `validation/large_scale/`: re-benchmark step
  times, confirm bitwise numerical invariance between single-core and multi-threaded
  runs ($\Delta \mathcal{L} \equiv 0.0$), verify Amdahl scaling consistency
  (`python3 validation/scripts/verify_parallel_scaling.py`), and regenerate the
  vector scaling plots (`python3 validation/scripts/plot_parallel_scaling.py`).

## Conventions

- `adapters/pharmpy`, `bindings/r`, and `publication` are git submodules pointing
  at private repos (`mantra-pharmpy`, `mantra-r`, `mantra-pub`) over
  keyring-compatible HTTPS. Don't assume their contents are checked out or up to
  date without checking; changes to those repos happen in their own working trees,
  not by editing files under the submodule path expecting them to propagate.
- Commit messages are short, imperative-mood subjects with no body padding
  (e.g. `Introduce executable v1alpha2 model grammar`); follow that style.
- Don't add unsupported-feature shortcuts (partial Lua execution, arbitrary
  callbacks without derivative contracts, silently dropping another structural
  component or endpoint, etc.) — an explicit rejection is correct where the
  grammar document says a feature is unsupported.
- Rust toolchain is pinned via `rust-toolchain.toml` (1.98.0); workspace crate
  versions and shared dependencies are centralized in the root `Cargo.toml`.
