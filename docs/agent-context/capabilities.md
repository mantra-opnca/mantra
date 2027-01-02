# Capabilities in detail

The long form of a section of [`CLAUDE.md`](../../CLAUDE.md), which holds the short one. Read this
before changing the code it describes; when a capability is added, record it here and add one line
to `CLAUDE.md`.

MANTRA (Manifold Analysis and NLME Transport Runtime Architecture) is a
geometry-first population PK/NLME runtime. The organizing idea is a **portable
model package**: one scientific model definition should support simulation,
likelihood evaluation, information analysis, fitting, and language bindings
without being rebuilt per task, and without numerical policy or dataset
bindings leaking into the model itself.

A request names a coordinate by what the model declares (issues #507 to #511, `mantra-model`'s
`chart_coordinate.rs`): `{"kind": "parameter", "id": "CL"}`, `{"kind": "variance", "effect":
"ETA_CL"}`, `covariance`, `covariance_factor`, `mixture_weight`, with every number on a stated scale
(`natural`, `natural_offset`, `chart`, `chart_offset`). Trust-region boxes, population searches, QSP
calibrations, explorations, designs, identifiability, PostRe and the `mantra plot` coordinate flags
all read it, and none reads a label such as `log_CL`: an old document opens, and its label is refused
where it is resolved, with the target to write instead. A `natural` range on a covariance is taken
only where it is exactly one coordinate's. `mantra model coordinates` lists a model's coordinates and
previews a request's limits by the fitter's own resolver. A report keeps its label as display text
beside the typed target. Never add a reader of a label, or a test of an id's prefix or suffix: the
census in `just check` fails on one.

Roadmap G0 is complete at the baseline recorded in `AGENTS.md`; G1 population
geometry and commutability is the active release tier. This is still not a claim
of broad compatibility with NONMEM, FOCEI, or other established modeling
languages. Do not describe MANTRA as NONMEM/FOCEI-compatible; the population
objective is named `LaplaceContinuous` deliberately to avoid that claim. An opt-in
`AdaptiveGaussHermiteContinuous { nodes_per_dimension }` objective (issue #252, `docs/agq.md`) is an
analysis request on `FitConfig`, never part of the model package or runtime policy, and is always named
and declared; `n = 1` resolves to `LaplaceContinuous` under the default grid anchor. Its grid anchor
(`GridAnchor`, `--agq-anchor`, #403, `docs/agq.md` "The grid anchor") is the conditional Hessian by default;
`prior_floored` raises every prior-whitened eigenvalue below one to one (`PriorFlooredAnchor` in
`mantra-model`'s `quadrature.rs`, exact first and second differentials through the eigenvector
rotation), is the default grid bit for bit wherever none is below one, and is a separate declared
objective, never the default. A rule's outer weights are read from the orthonormal polynomials where the
Golub-Welsch eigenvector has no digits for them (#419, `mantra_model::gauss_hermite`), since the grid
multiplies each by `exp(x^2)`; rules of up to 23 nodes are unchanged. `mantra laplace-adequacy
--agq-nodes N --information` (#53, `docs/agq.md` "Laplace adequacy", `mantra-geometry`'s
`laplace_information.rs`; `--fit` reads it at a fit's estimates, as `simulate --fit` does) compares the observed Hessian of `LaplaceContinuous` with the `N`-node grid's,
itself checked against `2N` nodes, through the eigenvalues of one relative to the other: an observed
information at the realized records, with named outcomes, never an expected information and never a
qualification of a fit. `mantra evaluate-point` (#248, `docs/architecture.md` "Evaluation at a
point") reports `LaplaceContinuous` at a declared point, with each subject's exact eta score and
Hessian and the population's exact gradient and observed Hessian in the chart the caller names
(`natural` or `fit`, never defaulted); it moves no parameter. Where Laplace's information can stand for the exact one, by regime, is the
recorded study `validation/laplace_information` (`mantra-reference`'s `marginal_information.rs` is its
oracle): expected information within 10% except where the effects outnumber what the records pin down;
observed information at a fit failing in one data set in ten at 30% or more below the limit; and the
fitter's expected metric counting a censored record as reported, which unqualifies a report built on it. `LaplaceExpectedCurvatureContinuous` (issue #222, `docs/lower-laplace.md`) is a third
marginal approximation: the one-node term at the exact mode with the expected-information
curvature, exact gradient and Hessian through `mantra-information`'s
`expected_curvature_closure.rs`; every site that routes by the approximation matches on
`MarginalApproximation::kind()` exhaustively and every non-Laplace closure is chosen in
`mantra-fit`'s `adaptive_closure.rs` (`NonLaplace`). On a plan with no random effect (issue #389,
`docs/model-ir.md` "Models with no random effect") every approximation resolves to
`FixedEffectsLikelihood`, the likelihood of the records with no integral: every marginal optimizer
and uncertainty report takes it under that name. `nuts`, `metropolis-gibbs` and the importance
evaluation run on it (#494: the population coordinates' posterior, and the exact likelihood); every
other stage refuses it by name with why its method has no meaning there
(`stage.rs`, `no_meaning_without_random_effects`). `FirstOrderGaussianContinuous` (issue #305,
`docs/first-order-recovery.md`) is a separately declared objective (`FitConfig::population_objective`,
never a `MarginalApproximation`): the first-order Gaussian law at `eta = 0` with the observation
variance `Var(y | mu)`, its exact score and full same-law Fisher from one assembly
(`mantra-information`'s `first_order_gaussian.rs`), optimized only by `full-fisher-rao-trust-region`,
whose result is a `mantra.stage-result` (`mantra-fit`'s `stage.rs`); on an occasion-level plan
(issue #315) every kappa is linearized at zero with `eta`, `V = J blockdiag(Omega, Pi x K, Rho x M) J^T
+ R` read block by block (`linearization::linearized_covariance_blocks`), Pi's and Rho's log-Cholesky
coordinates after Omega's, the jets from the occasion-aware pass; on a group-level plan (issue #494)
the root group is the unit of the law, its members' jets placed by `mantra_engine::subject_unit`.
Issue #494 (`mantra-information`'s `first_order_extensions.rs`) gave the law at zero lumped occasion
effects, free `omega`/`sigma` reads (a read is its own coordinate, folded `T' F T`), continuous FREM
covariates (records of the joint law, a `frem` layout block after Omega's) and process noise with an
exact Kalman law (a dense `R`); the conditional and prior-moment laws and the designs refuse all four.
Issue #222 (`docs/lower-laplace.md`)
added `FirstOrderConditionalGaussianContinuous`, the same law linearized at each subject's exact
conditional mode and differentiated through it (residual variance at the population prediction),
through the one linearized-law builder (`mantra-information`'s `linearization.rs`, the caller
declaring point and residual term); a fit of either law is a final estimate of that named law, its
covariance the inverse of the same law's Fisher information over every block, Pi's and Rho's
included (`first_order/uncertainty.rs`, #319; `--no-uncertainty` leaves it out and records
`uncertainty_not_requested`, #475), the
conditional law's also with its modes and audit, and never an estimate of a marginal objective. `mantra fit-pipeline` (`mantra-fit`'s
`pipeline.rs`, `docs/fit-pipeline.md`) runs ordered stages, each starting from exactly what the shared
estimate transfer (`mantra_model::estimate_transfer`, also behind `project transfer`) writes into the
package; a project runs each stage as an attempt linked by `initialized_from`. Only a final
marginal-integral stage meeting its own convergence rule is authoritative. Issue #315 runs stages on
every latent structure: a marginal stage on a structured plan is its structure's `rtr` fitter
(`StagePayload::StructuredFit`, the tagged `AnyFitResult`, with the stage's own `latent_structure`
settings), every other stage runs a structured plan in its single-level form (issue #494), a
group-level plan's subjects its root groups; the conditional and prior-moment laws are single-level
and `npag` has no meaning over groups, refused by name before any stage runs
(`PipelineRequest::validate_for`). A population prior names the package's own blocks there too
(`RunPopulationPrior::of`, `FitRunContext::start_of`), and a posterior predictive simulation draws a
group's effects once and simulates each member at them (`subject_unit::simulated_members`).
`joint-simultaneous` (`joint_structured.rs`) steps the same form of an occasion- or group-level plan,
and a FREM plan in its non-centered state; its fixed point there is its own, near the marginal optimum.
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
derivatives from the joint fourth-order pass) for everything else, by `rtr_core`. A population
mixture (issue #308, all three EM stages; `expectation_maximization/classes.rs`) gives points of
every class weighted by `P(k | y_i)`, one regression unit per subject and class
(`MuDesign::of_plan`, `mu_reference::by_mixture_class`: a typical value one class alone reads is
mu-referenced within it) and class weights at the mean posterior probability; a class with its own
covariance is refused. FREM's categorical cells are such classes (issue #494): only a subject's
admissible ones have points, each lifted about its own cell's covariate means, and the level shifts
are columns of the same regression (`MuDesign::shifts`, `mu_reference::within_frem_cells`); a class
is found in an evaluation by its id, never by its place, because an evaluation lists the admissible
ones alone. `tests/frem_categorical_em_stages.rs` holds the step to a dense EM step. An ordinal covariate
(issue #494) enters by its latent coordinate's truncated moments (`frem.rs`'s `SubjectLift`), and the
M-step moves the latent mean and scale freely and then restores their definition, which moves the
thresholds (`restore_latent_scales`; a third gap by `move_thresholds`); the two-stage stage's fixed
point is then near the exact optimum, not at it (`tests/frem_ordinal_em_stages.rs`). Its stops are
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
pass, or, where residual parameters alone are left to it, one value pass for the whole M-step:
`mantra_engine::residual_term`, issue #448; the second-order pass carries only the fixed effects the
surrogate moves, `mantra_engine::moved_pass`, #480: same bits, and the joint pass where the solver's
steps read the derivatives). An EM iteration writes its values into the plan
without recompiling wherever `values_reach_three_fields` (#462, `at_written_values`, which every free
chart setter takes; same bits, `validation/saem_time/`). That step first moves a residual scale out of zero where
the surrogate falls and is concave in its logarithm (`ConditionalSurrogate::leave_zero`, #448): both
derivatives vanish there with the scale's square, so no gradient test sees it. Without a marginal
evaluation a population prior still acts and is recorded as `population_prior_alone`.
`marginal_evaluation: false` skips the marginal
evaluations at the start and the last iterate, so the stage reports no objective. A declared
`annealing` (none by default, `saem/annealing.rs`) keeps a free variance from falling below a share
of its value per iteration in the first iterations of the burn-in, one no chain has moved included
(`ClosedFormUpdate::unmoved`). Declared `initial_sweeps` (none by default) move the chains at the
start's parameters before the first M-step. Its two phase lengths are its budget (`FitConfig::max_iterations` is not read); a completed
schedule is never convergence, only `stationary` is (the Newton decrement of the averaged
complete-data score in the averaged information within `stationarity_tolerance`); it evaluates the
declared evaluator once, at its last iterate, and is never authoritative in a pipeline. The default
`step_exponent` is 0.7, not the textbook 1: the burn-in's iterates are unbiased but wander with a
lag-one autocorrelation near 0.9 where EM is slow, and a `1/k` step removes the offset it ends at
only polynomially (`validation/saem/README.md`, "Schedules"). It takes every
record family (issues #355, #308), process noise with an exact Kalman law since #494
(`tests/process_noise_stages.rs`): each stage reads a subject's whole observation
term, so a censored record is its tail probability (`-ln Phi`), refused only where the likelihood
defines none, and a hidden chain its forward marginal. `tests/draw_m_step_families.rs` recovers
thirteen families against quadrature by SAEM and importance-sampling EM, and
`tests/record_family_consumers.rs` holds the two-stage, variational, posterior and NPAG stages to
each family's written-out density. A custom likelihood's record derivatives are taken in
`prediction / s` for `s` a power of two, and every jet's logarithm in its value's binary units
(`mantra_model::binary_scale`, #356). Model-triggered events are taken where every free structural
parameter is mu-referenced: any other moves a jump of the likelihood, whose boundary term an average
over draws leaves out; value-only stages take events on any plan and `variational` refuses them. A
free `omega` read is taken by the three EM stages since #494 (`expectation_maximization/omega_read.rs`,
`tests/omega_read_em_stages.rs`): the closed form's second moments are not the maximizer there, so the
surrogate moves Omega's chart beside every other free coordinate, the effects' own term and the prior
included, and `ClosedFormUpdate::omega_moments` says so. Refused beside FREM and under importance EM's
`first_order` maximization. Issue #308 gave the EM stages and the
importance evaluation two structures: a FREM block of continuous covariates
(`expectation_maximization/frem.rs`, moments over the effects and covariates together) and occasion
effects (`occasion_replicas.rs`: the plan's single-level form, one `same` copy of the occasion block
per occasion, refused unless it scores every subject as the occasion evaluator does; `model` is
returned in the package's form, and `single_level_form` names the form the trace is in). The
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
`GaussianVariationalBound` (issues #55, #177, research, `docs/variational.md`; optimizer
`variational`, `--variational-request`, `mantra-fit`'s `variational/`) is the negative evidence lower
bound under one Gaussian posterior per subject on the moving basis's `w`, normalizing constants kept,
its divergence exact and its expectation over reparameterized draws. Target, posterior family,
schedule, optimizer and gradient route are five separate declarations; the route
(`mantra_information::subject_gradient`: forward, network reverse or checkpointed adjoint, first order
only) is runtime policy and is reported. Only `stationary` on fixed, moment-matched draws is
converged; a trial point where any draw fails is refused and counted, never averaged without it, and a
set of fresh draws that fails at the accepted point is counted and replaced whole (`failed_draw_sets`). A
closing draw that fails is replaced by nothing: the fit is kept with no bound and `closing_failures` names
the subjects. The
natural gradient is the exact Fisher step in the posterior's own chart, so its zeros are the ordinary
gradient's. FREM plans, population mixtures and plans whose records read Omega run (#494): the classes
are summed out at each draw, and the closed-form Omega step is left out there (`has_closed_form`). The
bound is never ranked against a Laplace value: one importance evaluation scores both. A
population prior is added once, to `map(GaussianVariationalBound)`. `VariationalPolicy::step_check` =
`next_draws` (#484, `--variational-step-check`, off by default) evaluates each joint-Adam step once, on the
next iteration's fresh draws: the default's path to the bit while no evaluation fails, a failed one checked
and halved on the step's own draws one iteration later, its trace marked `on_next_draws` and never compared
with a default one; every other configuration refuses it by name.
With `VariationalPolicy::amortization` one attention encoder (`variational/encoder.rs`, its own reverse
tape in `encoder_tape.rs`; inference machinery, never in a package) gives every posterior from the
subject's records and the target is `AmortizedGaussianVariationalBound`: joint Adam only, optional keyed
batches, a pretraining of the fixed effects alone, a warm-up that holds every variance (without it a run
can lose an effect for good; such an effect is named), the encoder's inputs read at frozen reference
coordinates, `amortization_gap` measured on draws of its own, and a trained encoder readable by `start`.
Omega estimated is the EB-VAE, Omega held the fixed-prior VAE. A **frozen read** (#488, `read_only`,
`variational/read.rs`) is the encoder's pass alone and has no objective; `verification` (a refinement and an
importance evaluation, neither replacing a posterior) and `forecast` (later records, never read by the
encoder) are declared with it, and the encoder's `EncoderBinding` names what it was trained on. Inputs
`typical_standardized` and `population_whitened` have a fixed unit scale; a batch-normalized one is not
offered, since it is no function of one subject.
`variational/global_field/` (#337, research, library only, `docs/gp-flow-geometry.md`) is a separate bound,
`FiniteFeatureGpOdeELBO`: one correction of the dynamics shared by the population, `q(w) prod_i q_i(xi_i | w)`,
the field's divergence paid once and its draws one per population, never per subject; `GaussianCoefficientOdeELBO`
where the coefficients are a spline's or a network's. No reader of a fit takes its result.
Alternating updates of network weights and the other coordinates (issue #177,
`FitConfig::block_schedule`, `--block-schedule`, `mantra-fit`'s `block_schedule.rs`) are a declared
schedule of `bfgs`/`lbfgs` on the unchanged marginal objective, converged on the joint gradient;
importance EM's `conditional_maximization: first_order` descends the unchanged surrogate by
gradients alone (`expectation_maximization/first_order_maximization.rs`).
`BayesianJointContinuous` (issue #304, `docs/posterior-sampling.md`, `docs/extended-inference.md`
section 5; optimizers `nuts` and `metropolis-gibbs`, `--sampling-request`, `mantra-fit`'s
`posterior_sampling/`) is the joint posterior of the population parameters and every subject's
random effects under a required population prior (each natural-measure factor with its Jacobian on
the chart), sampled by NUTS on the non-centred state (`eta = B(c) w`) or Metropolis-within-Gibbs on
the centred one (exact inverse-Wishart and mu-shear draws where they exist, walks elsewhere, a
residual parameter's on predictions held from the state's last evaluation, #480, the same bits): a
`StagePayload::PosteriorSample`, never converged or authoritative, with chart and natural summaries
(natural ones from the mapped draws), rank-normalized R-hat, bulk and tail ESS and MCSEs
(`mantra_engine::chain_diagnostics`), per-chain statistics, a declared qualification rule (a failed
gradient or proposal after warm-up unqualifies it; one in warm-up or the step-size heuristic is reported,
not unqualifying; a point of zero density, a zero-variance refusal whose observation lies outside its
model included (`mantra_engine::zero_variance::is_zero_density`, gate GB), is a rejection counted as
`zero_density` or a NUTS divergence, never a failure, and #312's refusal elsewhere is unchanged), and its draws as a `mantra.posterior-draws/v1alpha1`
NDJSON artifact under the digest the result records (moved out of the result by a bundle writer). Its
`model` is its start unless `output_model` declares a posterior mean or median, named as a summary;
every reader of a marginal fit refuses it by name. An occasion plan is sampled in its single-level
form (#494, `PosteriorTarget::named_by` over `OccasionReplicas`) with the population coordinates, prior
and summaries the package's own and the effects named by occasion. FREM plans, mixtures (the class summed
out, never sampled) and Omega reads run through `mantra-information`'s `subject_gradient.rs`, the one
first-order joint pass that adds a FREM subject's covariate density, a mixture's classes and the fold of
an Omega read; it is what `variational` reads too. The prior factors for their coordinates are
`dirichlet`, `ordered_normal`, `latent_loadings` and an inverse-Wishart over a FREM block's joint unit
(`docs/population-priors.md` section 19). `mantra simulate --posterior-sample` simulates one
replicate per draw a declared thinning rule selects, of new subjects or of the sampled subjects at
their retained effects (`posterior_sampling::posterior_predictive`,
`mantra.posterior-predictive/v1alpha1`, read by `mantra vpc` as a posterior predictive check;
`validation/posterior_predictive` is the evidence; `validation/posterior_sbc` calibrates both samplers by simulation, and `validation/posterior_stan` compares them with Stan on demand). `DiscreteMixingContinuous` (issue #304, `docs/nonparametric.md`, `docs/extended-inference.md` section 6;
optimizer `npag`, `--support-request`, `mantra-fit`'s `nonparametric/`, the matrix in `mantra-engine`'s
`support_likelihood.rs`) is NPAG: a discrete mixing distribution of the random effects (on an occasion-level
plan the subject-level ones, with each occasion's integrated under `N(0, Pi)` by a declared quadrature and `Pi`
a shared parameter, #494: `nonparametric/occasions.rs`, `mantra-engine`'s `occasion_integral.rs`) on a support in a
declared box (the package's Omega never read; each record scored by the package's residual error at the prediction, as Yamada et al. 2021 write the likelihood; a departure from Pmetrics's implementation, whose assay error is evaluated at the observation, stated as such in `docs/nonparametric.md`), by Burke's primal-dual interior point on each grid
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
- Issue #425 (research, `validation/kernel_program/`), still bit for bit: a **kernel program**
  (`mantra-engine`'s `kernel_program.rs`: `ValueProgram`, `FirstOrderProgram`,
  `SecondOrderProgram`, `SubjectValue`) holds one subject's lowered columns and record rows once
  and runs the lane step at one lane on a fixed-width carrier, scoring each read-out as it is made
  through `FirstOrderFrame::begin` / `SecondOrderJoint::begin` (the per-subject functions score
  through the same row-at-a-time source). It covers the four stepped closed-form kernels and `matrix_exponential` (seeded from the plan's
  leaves), on the heap carriers past the widest fixed width; any
  other plan or stream is a named `ProgramRefusal`, and a point a program does not complete goes
  through the per-subject function and is counted (`Pass::in_program`). Importance-sampling draws,
  quadrature nodes and the conditional sampler's sweeps evaluate through `SubjectValue`; the
  posterior sampler's gradient runs each subject's `FirstOrderProgram`, kept across states
  (`subject_moving_joint_gradient_in_program`; a subject program holds nothing read from a
  parameter value, and must not come to). The value path's one-compartment
  individual parameters run on the slot tape too (`IndividualTape::evaluate_values`).
- Issue #425, generated code: the one-compartment step recorded as a scalar program
  (`mantra_model::lanes::recorded`, `kernel_program::step_program`), staged so its exponentials
  run once per interval (`staging`), and run by a `ProgramBackend` (`compiled`: the interpreter,
  or Cranelift in the optional crate `mantra-kernel-jit`) under `with_compiled_steps`. Same bits
  on every package; slower than the fused program at first and second order, so nothing
  dispatches to it there. The fourth- and third-order steps, which the fused program does not
  reach, run compiled (`higher_order_steps`, recorded and compiled on a background thread, keyed
  by shape). `mantra-kernel-jit` is fenced out of `mantra-api`, `mantra-cli`'s library and the R
  package (`check_optional_backends.py`); the `mantra` binary links it by its default feature
  and installs it at start, so a user runs compiled code wherever it holds the bits without
  asking (`MANTRA_KERNEL_JIT=off|stats`). Do not add a dispatch to compiled steps without a
  measurement that it is not slower for the operation.
- Issue #425, `generic_ode`: every tape records as a scalar program from its own walk
  (`ExecutableModelPlan::ode_tape_record`; functions with no instruction as host calls, every
  decision a guard but a `min`, `max`, `relu` or a `select` of arithmetic arms, which records both
  arms, #448), and work run in a `kernel_program::tape_program::TapePrograms` takes its
  solves' tape evaluations from a program, or from the walk where no guard holds: same bits on
  every package, on one worker and four. Compiled tapes are faster in every solve that
  evaluates one; the interpreted program is slower at first order. A `TapePrograms` is task
  context, never a process-wide switch; the `mantra` binary runs every command in one, the
  supported library never. Second-order solves record on `RecordedSecondOrderTapeJet`; the
  third- and fourth-order closures' tapes are `higher_order_tapes` (`RecordedHigherOrderTapeJet`,
  compiled on a background thread, on every stepper that carries them, `rodas4_jet` included). A
  tape with trigonometry is left to the walk by name. At third and fourth order a tape with
  network calls is recorded over representative weights and compiled as loops over the others
  (`tape_loops.rs`, `lanes/looped.rs`); the program follows the walk its solve takes, the fused
  step on theta-linear carriers and the call's operations elsewhere, and a change to
  `network_fusion.rs` or `networks.rs` changes both through the one generic source
  (`a_looped_program_is_the_solves_walk_to_the_bit`). A new tape operation needs its recorded
  rule on each recorded carrier and its case in
  `every_tape_operation_recorded_is_the_walk_to_the_bit`.
- Issues #425 and #88, `--device cuda` (research, `docs/execution-contract.md` "On a CUDA device"):
  a run's batches of `generic_ode` solves on an NVIDIA device, off by default, the output
  the same bytes or the item solved by the engine and counted. It takes `tsit45_jet` or `vern7_jet`,
  never `bdf`. `ode_batch::batched` is the one entry for values and `batched_of_order` for
  second-order solves of at most 12 coordinates (#480: SAEM's scores and M-step, the Louis
  information's blocks): a workload asks only
  whether a back end is installed, to take the batched route, and no result depends on the answer.
  `contracted_adjoint::batch::gradients` is the entry for gradients by the checkpointed adjoint
  (#484: the variational bound's and its encoder's, `PopulationPoint::gradients_together`), whose
  route the run must declare; `nuts` reads the same route for a plan with random effects (#480,
  `PosteriorTarget::adjoint_terms`), on the threads or with its chains' subjects sent together
  (`subject_gradient::SharedGradients`: batches form by arrival, and no number depends on them).
  `ode_batch::batched_terms` (#480, `ode_batch/terms.rs`) is the entry for work whose items are
  observation terms of a plan that may be a closed form: a closed form's terms are
  the back end's whole (`value_batch`; every closed-form kernel but transit absorption, #504, each
  the engine's step recorded, `kernel_program/stepped.rs`, the matrix exponential an arm per
  path), each set of records held to the engine's bits by its first
  item, and its derivative passes stay on the threads by name. `ode_batch::batched_predictions`
  is the same for `simulate`'s records (a declared time grid's stay the engine's, counted). A
  caller of `batched` keeps
  refusing a closed form, so a workload takes closed forms only by asking through these entries.
  A `LaplaceContinuous` fit by `lbfgs`, `bfgs`, `rbfgs` or `rtr` under the declared contracted
  adjoint runs its mode searches and its gradient's passes there (#480,
  `contracted_adjoint::batch::effects`, resets swept; `dispatch.rs` refuses the forward gradient
  by name), the same bytes; a metric and `rtr`'s Hessian stay on the threads, and
  `natural-gradient`, `fisher` and `euclidean` hand over their mode searches alone. `mie-be` takes none (#505).
  A generation of a population search is one batch where its objective evaluates together
  (`SearchObjective::evaluate_together`: the QSP residual cost, #480, and a single-level plan's
  `LaplaceContinuous`, #485); any other objective refuses a back end by name, and every search
  without one scores a candidate at a time. `mantra_engine::evaluate_populations_together`
  (`mode_search.rs`) is the entry for the mode searches of many points and subjects, a pass at a
  time and bit for bit: SIR's candidates and a surface bank's points use it too. Where it is faster is measured, not assumed
  (`validation/accelerator_g3/`); nothing turns it on by itself.
- Issue #425, mode searches and sensitivities: every pass of a conditional-mode search
  (`SubjectModeSensitivities`) and every first-order sensitivity read
  (`kernel_program::simulate_subject_with_sensitivities`) run through subject programs where the
  plan has one, the per-subject function otherwise, bit for bit.

The **factored joint pass** (issue #434, `docs/execution-contract.md` "The factored joint pass",
`mantra-engine`'s `factored_joint.rs`) is a declared runtime realization of the Laplace closure's
third- and fourth-order joint derivative, not a cost change that holds bits:
`ExecutionPolicy::joint_pass = factored` (`--joint-pass factored`) runs the kernel over its
individual values as coordinates of their own, scores the records over them and the residual
parameters, and takes the sum into the joint coordinate once per subject by Faà di Bruno's formula
(`HigherOrderDual::compose_through`). The value is the direct pass's bits, the derivatives agree to
rounding (held per entry by `the_factored_pass_is_the_direct_pass_derivative_on_every_admitted_kernel`),
a fit under it names it in `execution` and is thread-invariant. `mantra fit` defaults to
`--joint-pass auto` (issue #476, `mantra-fit`'s `joint_pass.rs`): factored where the plan is covered
and the fit reads a joint pass, direct elsewhere, decided once from the plan and the request;
`direct` keeps the bytes a fit had before, and is still the library type's default. It covers the one-compartment, mammillary, Michaelis-Menten and zero-order kernels,
and a `generic_ode` through its factored dynamics (`mantra-model`'s `factored_dynamics.rs`: the
model with each individual parameter the dynamics read as a leaf, compiled once per body) on the
matrix exponential or under a higher-order method whose steps read the state alone: `tsit45_jet`
(issue #434, `mantra-engine`'s `tsit45_jet.rs`, the explicit Tsitouras 5(4) method on the physical
jets, every order one value to the bit), `vern7_jet` (issue #437, Verner's 7(6) pair on the same
drive, `explicit_flat.rs`, also under the declared `--generic-ode-backend affine_split`, which
solves a feed-forward affine block in closed form; `docs/model-ir.md`) or `rodas4_jet`; every other integrator method is
refused, its augmented solve's error norm reads every derivative slot so its steps follow the carrier;
every plan whose records read the joint coordinate another way is refused by name before the fit
(`factored_joint::refusal`), never sent to the direct pass, where `factored` is named. Under `--lanes` it runs each subject in
turn. Under it the implicit-adjoint gradient never composes the third-order jet: it contracts the
Laplace term in the individual values (`mantra-information`'s `factored_adjoint.rs`, the direct
adjoint gradient to rounding), and the `auto` gradient backend picks that gradient for `bfgs`,
`lbfgs` and `rbfgs` on every covered kernel (owner's decision, 2026-12-17). Do not make the pass a
default or a fallback without the owner's decision on the `validation/laplace_fit_cost/`
measurements.

The **contracted adjoint** (issue #455, `docs/execution-contract.md` "The contracted adjoint
gradient", `mantra-engine`'s and `mantra-information`'s `contracted_adjoint.rs`, `mantra-model`'s
`tape_contracted.rs`) is a declared runtime realization of the single-level `LaplaceContinuous`
gradient: `ExecutionPolicy::ode_gradient = contracted_adjoint` (`--ode-gradient contracted_adjoint`).
One forward solve on the random effects' second-order jets and one backward sweep of its accepted
steps per subject, the inverse Hessian held as the contraction's weight, so the integrated system does
not grow with the structural parameters. It is the forward gradient on the same stepper
(`tsit45_jet` or `vern7_jet`) to rounding, thread-invariant, read by `bfgs`, `lbfgs`, `rbfgs` (#480)
and `rtr`, the conventional step included, named in
`execution` and `gradient_realization`, and refused by name outside its envelope
(`contracted_adjoint::refusal`). The pass takes any number of random effects (issue
#502): a copy with stack jets is compiled for 1 to 8, 12 and 16 (`contracted_adjoint::compiled_for`), every other
width runs the one copy sized as it starts (`mantra-model`'s `SweepWidth`, `AnyWidth`), the same bits where both exist,
and `validation/contracted_adjoint_width/` holds what each costs. Declared initial states and state assignments are in it (#480): their
expressions are walked and swept back at the start and at each reset, by `initial_state`'s own
instants and rules; an equilibrated start is refused. The default stays `forward`, byte-identical. Its two rules: the
gradient's weight is never differentiated (`the_inverse_hessian_is_a_held_weight`), and a step decision
reads the state's value alone, or the sweep is not the transpose of the solve. The **observed Hessian**
is the same sweep on dual numbers (`mantra-information`'s `contracted_curvature.rs`,
`PopulationContractedCurvature`): there the weight, the mode and the implicit vector all carry their
tangents, so the log-determinant's own curvature is in it. It is the dense closure's matrix on the same
stepper to rounding, one pass per coordinate and no larger system per weight. `rtr` steps on it, formed
by default and by its products alone under `--laplace-gradient-backend implicit-adjoint` (#58), and
`network_weights: included` reads it, where the fit declares the realization; a report conditional on
the weights, the default, reads the closure as before. `validation/contracted_adjoint/` and
`validation/contracted_curvature/` are the predeclared comparisons and their decisions. Do not make it a default or a fallback without the owner's
decision.

The explicit jet steppers have a **lane loop** (issue #437, groundwork for a device back end):
`ode::simulate_subject_ode_forward_second_order_lanes` runs one subject at several points, each
point a lane of `explicit_flat::drive_lanes` with its own step size and acceptance, the rounds
evaluating every lane's right-hand side at one point. Each lane is its own scalar loop's result
bit for bit, its failures included (`crates/mantra-engine/tests/ode_lanes.rs`). It is reached
under `--lanes` by the second-order node passes of a quadrature closure
(`lane_passes::joint_gradient_hessians_at`) for an integrated `generic_ode` under `vern7_jet`, or
`tsit45_jet` where its recorded program runs; a plan or record outside its subset (model events,
processed values, series covariates, moved doses, transit) runs each point on its own. On the CPU
it takes the time of the points one by one (0.94x to 1.02x; lane use 0.88 to 0.98 on
`mm_oral_ode` and `warfarin_ode_laplace`): a speedup waits for a compiled lane program. The
first-order node passes do not reach it.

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
covariance; caller's degrees of freedom; events reuse refused) complete it. Issue #383 adds:
- `posterior_local.information_share`;
- a likelihood metric that factors at no ridge leaves `posterior_local` standing, with
  `likelihood_metric_unfactored`;
- `mantra prior policy` (`population_prior/policy.rs`, `mantra.prior-policy/v1alpha1`: retain,
  weaken, release as the marginal, proper weak target, skeptical deviation, hold as a held request,
  recenter);
- `structural_redundancies`;
- prior-aware design (`analysis_prior`: `Q = I_L + P_A`, MAP replicates, posterior decisions,
  fixed-design posterior studies by a declared `nuts` or `metropolis-gibbs`);
- `map_objective_difference` in discrimination.

Section 18 of `docs/population-priors.md` is the provider compatibility matrix.
`validation/population_prior/` and `validation/bayesian_design/` are the evidence.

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
- **Uncertainty and diagnostics.** The uncertainty is the observed Hessian's inverse, for a fitted
  count law too (#458). A collapsing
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

A random effect **held at zero** is fitted without it (issue #494, `docs/model-ir.md` "Held
parameters"): `mantra_model::held_zero_form::HeldZeroForm` writes and compiles the model in which
every read of it is the literal zero, and `mantra-fit`'s `held_zero_form.rs` is the one step that
hands a stage that plan and writes its result back with the zero row and zero effects, naming the
form (`held_zero_form` on the result, `random_effects_held_at_zero` in an uncertainty report). A new
stage with a latent vector calls `HeldAtZero::of_stage` after `bind_for_fit`; a new effect-indexed
field of a request or result is mapped there. The population searches and the first-order fit keep
the engine's mask. An effect the model ties to something else is refused by name, never
approximated by a small variance.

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
`group_lasso/catalog.rs`) is proximal Newton on `LaplaceContinuous` plus the penalty, converged on
the proximal condition, on every latent structure and on mixtures (#494,
`group_lasso/structured.rs`: the structured fitters' own problems, with their reopening of a
collapsed variance). Its result is the structure's own with a `group_lasso` record (`lasso(<objective>)`, likelihood and penalty apart, each group's norm and KKT residual).
`FitResult::penalized()` names it and every marginal-fit reader refuses it through
`group_lasso::refuse_penalized` (uncertainty, SIR, the score screen's null, PostRe's banks,
information criteria; `CheckRule::GroupLasso` in a project comparison); the default uncertainty
step records `uncertainty_unavailable`. It refuses a population prior, a segmented
plan and a penalty on a FREM covariate's own distribution (its level shifts are penalized as
coefficients). A catalog loop on a model with no real-domain coefficient skips it by
`OptimizerKind::is_penalized`.

**Document authoring** (issue #384, `docs/document-authoring.md`, `mantra-document`, `mantra
document`): one catalog over every generated schema (`mantra-cli`'s `document_catalog.rs`, which
`mantra schema` writes from) gives each contract a role, an authoring route (`generic`,
`specialized` for the model package, `read_only` for every report and record, or `refused` with the
keyword the builder does not support), its legacy versions, the command arguments that read it and
the context roles its owner checks it against. `document show` explains a contract or a file and
writes nothing; `document check` reports five layers (lossless parse and schema, the owner's typed
reader, the owner's standalone checks, the owner's checks against supplied artifacts, and
execution, always `not_run`), every adapter in `document_adapters.rs` calling the owner's own check
and copying no algorithm. A draft (`mantra.document-draft/v1alpha1`) is a sidecar; typed operations
at RFC 6901 pointers apply whole or not at all, write a value of the kind named only, never default
(a required constant is the one value written unasked), never overwrite a container and never prune
on a branch switch without `--discard`; `export` writes only through the parse/typed/standalone gate
(and any context given), atomically, the source's own bytes for an unchanged open. Guided entry
(`guided.rs`, `document prompt`, `build --interactive`) turns plain answers into the same operations
and is refused off a terminal. A path argument of every command is a catalog consumer or named
`not_a_document` (a test holds both directions); an argument that takes a document as text is one
too (#468: `transform-operations`, read by `project transform --op` and `model apply --op`, checked
against `--context model=PATH` in memory). R (`bindings/r/R/document.R`) writes R values as
typed operations (`mantra_document_fill`, `mantra_null`, `mantra_integer`, `mantra_array`,
`mantra_choice`; `NA` and an inexact whole double refused by name), applied through `document
apply`; a `mantra_document` passed where a command reads a document is exported through the gate
first. A field that holds a double gets a whole number as a double (`720.0`), as its owner writes it,
so R and the CLI write the same bytes. `validation/document_authoring/` rebuilds ten committed
documents (a binding, the four VPC families, a figure, a theme, a plotset, an MIE-BE request) by a
walk that reads only `document show`, holds each export to its target and its consumer, and the R
build to the CLI's bytes, and holds the coverage matrix; `crates/mantra-document/tests/
registered_type.rs` registers a type the builder has never seen. No moderated usability study was
run, by owner decision; the scripted transcripts are the evidence.

**Programmed networks** (issue #447, research, `docs/neural-networks.md` "Programmed networks",
`mantra model apply-network`, `mantra propose-effect replay`): a network whose weights are stated.

- **The edit.** `mantra-authoring`'s `network_edit.rs`: a `mantra.network-edit/v1alpha1` holds an
  ordinary `NetworkDeclaration` and its call sites, against one base digest. It is atomic and
  compiles or is refused. No second network representation, and never a fabricated recipe digest.
- **Constant slots.** A plan with no network weight takes the routes of a plan without networks
  (`has_network_weights`); `crates/mantra-fit/tests/constant_network.rs` holds it to the function
  written out at every derivative order.
- **The replay.** `mantra-effect-discovery`'s `replay.rs`: a scripted list of edits under a trial
  budget, fitted as `LaplaceContinuous` on training subjects and chosen by `PlugInHeldOutDensity`
  on visible ones. Every attempt is journaled and counted, a candidate with a failed subject has no
  score, and hidden subjects are read once after the choice. A script may grow between
  `--visible-only` runs (never change what was spent); the journal is sealed before the hidden read
  and then takes nothing. With nothing to estimate it is the fully specified control. Bitwise
  thread-invariant.
- **Evidence.** `validation/iwsp/` (`just on-demand iwsp-tracks`, recorded agents' proposals, no
  model call): three tracks, ten cells, ten fresh cohorts each. Track C supported, A and B partly:
  the chosen networks beat the parent wherever it was wrong in a way they can hold, kept the baseline
  in the null cells, and were not better than a fixed list of eight motifs. The hub's component view
  and typed proposals live in the agents submodule. Agents were isolated by instruction, never by a
  sandbox.

**Method credits** (issue #427, `docs/references/README.md`, `mantra-cli`'s `attribution.rs`,
`mantra references [METHOD|KEY] [--format text|json|bibtex|markdown]`). Two checked-in records:
`docs/references/bibliography.json` (`mantra.bibliography/v1alpha1`: each work's metadata from its
Crossref or publisher record, the text that was read, `verified` or `pending` with the reason) and
`docs/references/methods.json` (`mantra.method-attribution/v1alpha1`: each method's MANTRA name,
the commands, flags and request fields that run it, how MANTRA's version departs from the cited
works, and its credits, each with a role, the claim, a locator and a short quote; the
method-selecting flags; the commands and values that credit nothing, with the reason). The binary
and `run_args` answer help through `attribution::cli_command()`, which adds each command's verified
credits to its `--help` (a pointer under `-h`), and parse every other invocation with the plain
parser, since building the credited one took 12 ms of each run's startup (#437); `mantra commands` lists them per command
(`credits`), from which R writes `@references`; `mantra references --format markdown` renders the
README, pending list included. A credit is shown only when both its claim and its work are
`verified`: a claim is verified only against a text that was read (open access, a preprint, a
readable book page, official software documentation or a PDF the owner supplied), never a
snippet or memory. `tests/attribution.rs` holds the two files consistent, every command and every
value of each method-selecting flag (`--optimizer`, `--population-objective`, `--eta-optimizer`,
...) credited or excluded, each surface's help carrying its credits and the README its rendering.
`mantra commands` (issue #430, `mantra.command-spec/v1alpha1`) prints `command_spec()`, the
parser's own listing that the R package generates its functions from. `build` (commit, tree state,
features; `mantra-cli/build.rs`, `unknown` without git) and `surface`, a digest of the commands and
arguments alone, say which binary it is, as `mantra --version --verbose` does (#465,
`build_identity.rs`); no result, bundle or hash reads them.

**QSP calibration across a protocol's experiments** (issue #329, slices 1 to 4 and part of 5,
`docs/qsp.md`, `docs/qsp-vpop.md`, `mantra-qsp`, `mantra qsp
compile|simulate|fit|profile|cohort|vpop|sensitivity`). Three analysis documents
sit beside a package with no random effect. A protocol (`mantra.qsp-protocol/v1alpha1`) declares
conditions, experiments with a calibration or validation split, interventions and outputs. A
measurement set (`mantra.qsp-measurements/v1alpha1`) carries every record state. A calibration
request (`mantra.qsp-calibration-request/v1alpha1`) declares the objective, held parameters,
dependence, optimizer and search.

- **Compile path.** The three documents compile to one ordinary event document: one subject per
  experiment and replicate, conditions as declared covariates, loaded through the ordinary loader.
  There is no override table and no grammar change.
- **Two objectives, each named.**
  - `DeterministicMechanisticLikelihood` runs the existing `FixedEffectsLikelihood` fit unchanged
    on the compiled pair, bit for bit, inside a QSP envelope. A known per-record measurement SD
    is a declared record value the package's likelihood reads (`record_value`). Row weights it
    does not read, and record values nothing reads, are named in the compile report's `not_read`.
  - `WeightedResidualCost` is new code (`wrc.rs`). It takes declared weights with three meanings,
    is never called a log likelihood, and refuses censored records. Its trust region steps in the
    fitters' chart-unit ridge and decides trials on a value-only solve (`rtr_core`'s
    `trial_value`). It stops on a declared `predicted_decrease_tolerance` where the request gives
    one (half the squared metric gradient norm below it), else on the trust region's own `1e-8`
    norm test, which a noisy solve cannot meet; every polish records its reason and last norm.
    The request (or a polish) may instead name a catalog line-search optimizer (`fisher`,
    `natural-gradient`, `rbfgs`, `bfgs`, `lbfgs`, `euclidean`), run on the cost by `mantra-fit`'s
    `objective_line_search.rs` through the structured fitters' own line-search core, under the
    same declared stop test; `rtr` is unchanged and the default.
- **Results.** Every marginal-fit reader refuses a QSP result by name
  (`deterministic_calibration.rs`). A failed calibration experiment leaves the total undefined and
  is named; failures are never summed away.
- **Ledger and searches.** The ledger regroups #225's terms by experiment and endpoint. Multistart
  and the other population searches score candidates by a value-only solve.
- **Profiles.** Profiles score the declared objective as the explorer's `supplied_objective`,
  under its own name. A Wilks set is read only on a likelihood scale, and the likelihood's
  residual SDs are profiled with the rest.
- **Local rank** comes from the identifiability classifier on the observed Hessian or on `J'WJ`.
- **Fitted view** (`qsp simulate --fit`, `plot qsp-fit`). Validation experiments are labelled
  held-out protocol predictions. Bands are drawn only under a declared measurement law.
- **Evidence.**
  - `validation/qsp_calibration/`: a scipy oracle of the demonstrator for objectives, recovery,
    the profile and bands.
  - `just on-demand qsp-fujita`: the PEtab Fujita_SciSignal2010 benchmark, fetched at a pinned
    commit, never committed. Its objective matches AMICI's recorded log likelihood, and its
    multistart's reach is recorded as it came out.
- **Slice 3, built (2026-12-19).**
  - **Reactions** in the grammar (`docs/model-ir.md` "Reactions", `mantra-model`'s
    `reactions.rs`): a `generic_ode` component's declared reactions, the derivatives proved equal
    to `N v` by a structural normal form (never a sample), conserved moieties by exact rational
    elimination, reaction fluxes in the output trace, flows in the model map, and the authoring
    operations `add-reaction`, `remove-reaction` and `derive-derivatives`. The derivatives stay
    mandatory; the compiler never writes them.
  - **State assignments** (`docs/model-ir.md` "State assignments"): a `generic_ode` component's
    named assignments of states to expressions, applied by a `reset` event that names one (a
    medium change, a PEtab period start), with derivatives through the expression; the closed-form
    kernels refuse it by name. Authoring: `add-assignment`, `remove-assignment`.
  - **Equilibrated initial states** (`docs/qsp.md`): `integrate`, a declared pre-run with a
    certificate of the scaled residual; or a root, `newton` (or `auto`, adding pseudo-transient
    continuation), solved by the engine on the state start record with conserved totals in place
    of dependent rows and implicit derivatives at every order. A `pre_condition` finds the root
    under another declared condition. The certificate classifies the root (`stable`, `marginal`,
    `unstable`, `nonphysical`) from the free spectrum and says multiplicity is not checked. A
    failed certificate is reported, never dropped.
  - **Trajectories** (`qsp simulate --states --fluxes`): states and declared reaction fluxes in the
    trace.
  - **SBML import** (`docs/exchange.md`, `mantra-exchange`, `mantra exchange sbml-import`): the
    Level 3 Core subset (and Level 2 Versions 3 to 5) into one `generic_ode` component with its reactions
    declared, a translation certificate, every construct outside the subset refused by name and
    every loss accepted only by `--allow-lossy`; `--observe` declares each endpoint.
  - **SBML export** (`mantra exchange sbml-export`): one `generic_ode` component as SBML L3V2. The
    SBML Test Suite study (`validation/sbml_exchange/`, on demand) imports every time-course case
    against its expected results and round-trips every passing case.
  - **PEtab v2 import** (`mantra exchange petab-import`): conditions, periods (pre-equilibration
    and state assignments), observables, measurements and the parameter table into a package,
    protocol, measurement set and calibration request with a certificate; v1 refused by name
    (`validation/petab_exchange/`, Fujita through PEtab).
  - **COMBINE/OMEX export** (`mantra exchange omex-export`): the SBML, SED-ML L1V5 time-course and
    steady-state tasks with truthful KiSAO terms, read back by an independent reader
    (`validation/omex_exchange/`).
  - **Evidence:** `validation/qsp_dynamics/` (a scipy reference over the acceptance list).
- **Slice 4, built (2026-12-20; `docs/qsp-vpop.md`).** A virtual patient is a point over the
  package's population parameters, applied as the plan's fixed coordinates, never a random-effect
  draw; no grammar change.
  - `qsp cohort` (`mantra.qsp-cohort-request/v1alpha1`): declared axes and measures, constraints and
    plausibility rules on declared outputs, candidates keyed per index, every candidate in a
    digested NDJSON ledger with its status.
  - `qsp vpop` (`mantra.qsp-vpop-request/v1alpha1`): prevalence weights minimizing a target
    discrepancy plus `lambda KL(w || uniform)` by the exact dual Newton, its duality gap reported;
    a target no weighting reaches refused, a weighting under the declared ESS floor named
    `degenerate`, held-out targets reported and never fitted.
  - `qsp simulate --vpop`: each VP under a new protocol by its candidate index, weighted summaries
    (`weighted_inverse_cdf`), paired contrasts and derived metrics by VP; the estimand is named
    `prevalence_weighted_virtual_population`, never a posterior predictive.
  - `qsp sensitivity`: a protocol output or derived metric as the explorer's `supplied_quantity`,
    with Morris (trajectory or radial) or Sobol' designs over the chart box.
  - `mantra design --vpop VPOP --ledger LEDGER` (#452, `docs/decision-analysis.md`): a VPop as a
    decision request's population layer, named by digest in `virtual_population`. Each VP is
    applied as fixed coordinates with no latent effect and keyed by its candidate index in every
    candidate. Every criterion and decision gradient is weighted as `E_w[loss(metric_i)]`, and a
    median goes through `weighted_inverse_cdf`. Failed and not-ok VPs keep their weight
    (`denominators.weights`). Refused by name: a degenerate VPop, random effects, any
    `parameter_treatment` but `conditional_point_estimate`, `observed_outcome`, and `separable`
    and `ordered_band_dp`.
  - Not built: VPop weights on `ParameterDraws` (that axis is epistemic). The context-of-use
    report moved to #328.
  - **Evidence:** `validation/qsp_vpop/` (on demand, a closed form and an independent primal
    solve).
- **Slice 5, built in part.**
  - **Objective adjoint** (`docs/execution-contract.md` "The checkpointed adjoint gradient",
    `--ode-gradient checkpointed_adjoint`, `mantra-information::checkpointed_adjoint`): a declared
    runtime realization of a fixed-effects fit's gradient, one backward solve per subject, the same
    derivative to the solver's tolerance. Read by `bfgs` and `lbfgs`, and by a search polished by
    them; refused by name by every other optimizer, by a plan with random effects, by any
    first-order solver but `bdf`, `tsit45_jet` and `vern7_jet`, and by `WeightedResidualCost`. On the two
    explicit steppers (#55) it is `ExplicitAdjoint`, the contracted adjoint's sweep with no direction:
    the forward gradient on the same steps to rounding, for that pass's envelope only. On `bdf` it carries equilibrated starts, assignments, a moved
    timeline, declared outputs and step series covariates, and (#451) model-triggered events and
    moving switches (the forward passes' own jump, transposed, with a block of tangents for an
    instant a later jump reads), clocks, reads of `time` and smooth covariates on the subject's
    own timeline. From 64 coordinates on (`REVERSE_SWEEP_MIN_COORDINATES`, #55) the parameters'
    product is one reverse sweep of the tape (`mantra-model`'s `tape_reverse.rs`), the same product
    to rounding; below it the probes and their bits stay. Refused by name: an `at_trigger` read of a supplied record's state, deferred
    model-placed doses with events, and `dose_values` with events, clocks or time reads.
  - **Sparse Jacobian/LU** (`docs/execution-contract.md` "The sparse linear solver",
    `--generic-ode-linear-solver dense|sparse|auto`): a declared runtime policy for the implicit
    value-only and first-order solves and the checkpointed adjoint, dense by default (bits kept);
    `sparse` is the same solve to the tolerance; `auto` decides from the compiled structural pattern
    (`CompiledOdeComponent::jacobian_nonzeros`) against thresholds fixed before any timing.
  - **Structural identifiability** (`docs/structural-identifiability.md`,
    `mantra structural-identifiability`, `mantra-identifiability::structural`): Sedoglavic's
    probabilistic local test, the rank of the observed outputs' Taylor coefficients over the prime
    field `2^61 - 1` at random points, each coefficient's derivatives exact as duals. Full column
    rank is certain; a deficiency carries the Schwartz-Zippel bound it reports. Only rational
    dynamics are evaluated: a non-rational node that depends on an unknown or the state is refused
    by name, and a known one is folded by the model's evaluator and embedded exactly. The report is
    never merged with #61's numeric rank. Evidence: `validation/structural_identifiability/` (on
    demand, a SymPy Lie-derivative oracle and the literature's answers).
  - **Surrogate screening and ABC-SMC** (research, `docs/qsp-sbi.md`): `mantra qsp
    surrogate-cohort` screens a cohort's candidates by Gaussian-process surrogates of the rules'
    margins, trained on a directly simulated pilot; a screened candidate is never simulated and
    never accepted, and the hold-out measures the screen's false reject and false accept rates.
    `mantra qsp abc` calibrates one patient by Beaumont et al.'s population Monte Carlo ABC; its
    particles sample `ApproximateBayesianComputationPosterior` at the final tolerance, never the
    posterior given the data and never prevalence weights. Both keyed per candidate or
    particle and thread-invariant. Evidence: `validation/qsp_sbi/` (on demand: simulation-based
    calibration under uniform-ball noise, a grid quadrature, the screen against the plain
    cohort). A grid quadrature replaced the planned NUTS reference: the ABC target is an
    indicator, which NUTS cannot sample.

  - **Posterior and Pareto calibration** (#450, `docs/qsp.md`): `mantra qsp posterior` samples
    `DeterministicMechanisticPosterior` by `nuts` on `PosteriorTarget` at latent dimension zero
    (`mantra-fit`'s `sample_fixed_effects_posterior`), under a required prior; a transition that met
    an experiment with no value is counted and unqualifies. It is never a population's posterior.
    `mantra qsp pareto` holds `WeightedResidualCost` objectives that partition the scored records
    apart, over a declared box, by `mantra-fit`'s `pareto.rs` (#350); the archive is neither a
    posterior nor a confidence region, and the summed cost's optimum is held to the same dominance
    rule. The likelihood is not offered as an objective there (`docs/qsp.md` says why).

**Physiologically based pharmacokinetics** (issue #342, slices 0 to 2, `docs/pbpk.md`,
`mantra-pbpk`, `mantra pbpk compile|audit|trial|population|calibrate|credibility`). Eight typed
documents (system, compound, model, protocol, population, analysis request, credibility plan and
report; `mantra.pbpk-*/v1alpha1`, one `const` each) compile to an **ordinary**
`mantra.model-package/v1alpha5` with one `generic_ode` component: every flow, transfer, clearance
and sink a signed `reactions` entry, the derivatives written from them (`N v` by construction),
every sink an explicit state, every quantity a UCUM `{value, unit}` converted into the model's
declared units with a dimension mismatch refused by name, and a `TranslationCertificate` with a
construct map in `extensions.pbpk`, outside the semantic hash. No grammar change, no PBPK runtime:
the engine, `mantra-qsp` and the derived metrics do the work.

- **Slice 0**: a flow-limited adult IV model, the well-stirred liver (hepatic blood clearance
  `Q fu_b CLint / (Q + fu_b CLint)`, held against the closed form), non-eliminating organs,
  the flow, volume, unit, reaction and mass-ledger audits (`pbpk audit`).
- **Slice 1**: whole-body and declared-subset templates (a subset must close the circulation
  with a `rest_of_body` organ), perfusion- and permeability-limited tissues (`PS -> infinity`
  reduces to the perfusion-limited organ with `Kp' = BP f + Kp (1 - f)`; no default `PS` exists),
  supplied or **named** predicted partitions (`poulin_theil`, `rodgers_rowland`; never a house
  method), blood/plasma binding, metabolites by molar-mass stoichiometry, a single depot or the
  compartmental absorption and transit model, glomerular filtration and saturable secretion to an
  explicit urine sink, IVIVE from microsomes or hepatocytes with the assay basis and provenance in
  the construct map, exposure metrics by `mantra_engine::derived_metrics`, and calibration **only**
  as `mantra qsp fit` on the compiled package (`DeterministicMechanisticLikelihood` or
  `WeightedResidualCost`, unchanged; the result a `mantra.qsp-fit-result/v1alpha1`).
- **Slice 2**: virtual populations by `mantra qsp cohort` unchanged (keyed per candidate;
  requested, accepted, rejected and failed counts; every candidate a ledger row), DDI by
  reversible inhibition, mechanism-based inactivation and induction on an enzyme turnover, the
  perpetrator compiled as its own package and handed to the victim as a step series covariate at
  a declared step (one-directional), virtual trials with exposure ratios paired per subject
  (geometric mean and quantiles over the rows that evaluated; a failed subject-arm named, never
  dropped; the report digest the same at any thread count), and credibility plans whose reports
  keep verification, validation and context of use apart and always end with
  `NOT_AN_ENDORSEMENT`: no "validated", "qualified" or platform-parity claim anywhere. Slices 3
  (special populations), 4 (exchange) and 5 (performance, coupled compounds) are follow-up issues.

**Nondominated dosing archives** (issue #350, `docs/decision-analysis.md`, `mantra design` with
`strategy.kind: pareto_optimize`): declared objectives held apart over continuous decisions, each
discrete assignment a branch. `mantra-fit`'s `pareto.rs` minimizes one objective under a schedule of
caps on the others by an augmented Lagrangian around the unchanged `rtr_core`; only a solution that
meets its first-order test enters, and every member is then scored as an ordinary candidate. The
archive approximates the front and certifies nothing about it; a choice from it, and what fresh draws
make of it, are reported apart. `mantra plot decision` draws it. `mantra-reference`'s `pareto.rs`
(NSGA-II, a dominance sweep, the hypervolume) is the oracle; `validation/decision_multiobjective/`
is the evidence.

**Model Master File evidence assembly** (issue #328, G4, `docs/mmf.md`, `mantra-mmf`,
`mantra mmf check|build|verify`): a request (context of use, pinned model, data, objective and engine
version), an evidence plan that pins the request and declares every criterion before the results, an
assessment that pins the plan, and an export manifest. It computes no scientific quantity: it reads
what verified run bundles, project attempts and JSON reports state.
- An outcome is `met`, `not_met`, `indeterminate` or `not_run`. A criterion is met only when its value
  was read, satisfies its rule and no finding stands that the plan did not accept in advance. A new
  finding code decides in `FindingCode::acceptable` whether a plan may accept it: never where the
  evidence is absent or about another subject.
- What an artifact is about comes from its bytes: model hash, events digest, objective, engine
  version. An evidence class is checked against that, so a software report cannot answer for a model.
  A simulation or a predictive check inherits the findings of the fit it names by digest.
- A new count or audit in a fit result that qualifies its numbers needs a finding here, or a packet
  would pass over it.
- `assess` is a pure function of bytes and reads no clock or path; the report and orientation are pure
  functions of the result. `verify` therefore computes both again. A change to any of them changes
  packets built by the same version, so it needs a new engine version before packets are exchanged.
- Only population PK/NLME is built; the other profiles are refused by name. No output says that
  anything is approved or accepted, and there is no overall verdict.

**Model reduction by manifold boundaries** (issue #445, `docs/model-reduction.md`,
`mantra-qsp`'s `reduction/`, `mantra reduce trace|limit`): Transtrum and Qiu's MBAM over a
deterministic model's declared QoIs, through a QSP protocol (a PK/PD model's regimens are its
experiments).
- The metric is `prediction_gauss_newton_pullback`, `J'J` of the QoIs scaled by fixed positive
  scales in the plan's fixed chart; a likelihood claim only where that Gaussian law is declared.
- The weakest right singular vector of the scaled Jacobian (an SVD, never the normal equations) is
  followed both ways along the embedded geodesic `J'J v' = -J' D^2 r[v, v]`, with `D^2 r[v, v]`
  from the exact joint second-order pass, by `mantra-manifolds`'s adaptive Dormand-Prince path
  (`second_order_path.rs`, held to `integrate_geodesic`'s Levi-Civita path).
- Every branch ends with a named outcome (`boundary_candidate`, `no_boundary_within_budget`,
  `parameter_box_hit`, `rank_deficient_anchor`, `unresolved_direction`,
  `solver_or_derivative_failure`, `refinement_disagreement`). A candidate needs the declared rule
  (decline, separation, plateau, loading stability) and must survive a trace at tighter tolerances.
- A limit is declared by the caller against the trace's digest: a zero-propagating rewrite through
  the authoring operations, or a supplied package with monomial parameter maps and an object map.
- The child is checked (compiles, one combination fewer, protected endpoints, the protocol), the
  parent's approach sequence must converge to it, it is calibrated by the existing
  `WeightedResidualCost` fit to the parent's anchor predictions (never observations), and it is
  gated on validation-split QoIs. Validity, approach, calibration and gates are reported apart; only
  an accepted child is written. Random effects and mixtures are refused by name. Evidence:
  `validation/model_reduction/`.

**Model reduction of a population law, phase 1** (issue #446, research, `docs/nlme-model-reduction.md`,
`mantra-qsp`'s `reduction/population/`, library calls only): #445's tracer over the law of a new
subject's records under `FirstOrderGaussianContinuous` on declared, weighted design templates.
- The metric is the `Full` expected information of that law, as the Gram matrix of whitened mean
  and covariance tangents (`first_order_whitened_tangents`); rank is read from their singular values,
  never from the matrix. It is not the information of the nonlinear marginal law.
- The field is not a pullback of an embedding, so the acceleration comes from the lowered geodesic
  equation by a central stencil in chart units at two steps (`mantra-manifolds`'s
  `tangent_geodesic.rs`), refused where its error is above a declared tolerance. Every way a branch
  stops has its own `BranchStop`; nothing is ridged and no operator is exchanged to finish one.
- A limit substitutes parameters, drops an effect (marginalization) or merges one into the effect it
  follows. The log-Cholesky pivot of a second effect is its SD given the first: a branch on which it
  vanishes supports a merge, and a drop there is refused by name.
- The child is compiled normally and calibrated by the forward divergence between the two laws;
  gates on held-out templates come after it is frozen, and a missing template is a failed row.
- `PriorMomentGaussianContinuous` at the anchor is a separately named comparator, which reports a
  false null of the linearization. A first-order gate can accept a child the marginal law refuses:
  the `eta^2` case in `validation/nlme_model_reduction/`. No geodesic of the marginal law exists
  (phase 2), and no command, schema or R function.

**The conventional trust region, a declared step for `rtr`** (issue #413,
`docs/conventional-trust-region.md`): `FitConfig::trust_region_step` (`mantra fit
--trust-region-step conventional --trust-region-bounds FILE`; a QSP request's `trust_region_step`)
replaces `rtr`'s Riemannian step, for one fit, with Coleman and Li's interior trust region over a
declared box of chart coordinates in chart units, with fides 0.8.2's acceptance and radius rules
(`conventional_trust_region.rs`). The default, `riemannian`, serializes to nothing, and every fit
under it is unchanged bit for bit.
- **Where.** The population fitters' trust region (`trust_region.rs`) on single-level, occasion,
  group, group-chain and group-with-occasion plans, each resolving the box against its plan's
  chart and carrying it to the order it steps (`plan_chart_geometry`); `rtr_core` for
  `WeightedResidualCost`. Three switch points only: the step, its acceptance and radius, and the
  stop measure (the scaled metric gradient norm, which vanishes at an optimum on a side).
- **Refused by name.** Every other optimizer; a matrix-free Hessian too expensive to form whole;
  the experimental intrinsic Hessian; a segmented plan; a mixture's fitted class weights; a start
  not strictly inside the box; `rtr_core`'s internal callers keep `rtr`'s step.
- **Reported.** The optimizer is named `<optimizer>[trust_region=conventional]`. A coordinate
  within `1e-3` of its unit from a side is `estimate_at_declared_bound` (a boundary diagnostic,
  so the uncertainty is not qualified; under the cost, `wrc.declared_bounds` and no covariance).
- **Evidence.** `validation/conventional_trust_region/oracle.py` (an independent NumPy replay of
  every iteration), `crates/mantra-fit/tests/conventional_trust_region_fit.rs` (rtr's optimum on
  every structure, a binding side, 1/2/8 threads), the QSP tests and the Fujita start-29 check,
  which reached fides's 380.41 only with `--generic-ode-sensitivity-error-control excluded`
  (#414).

**Causal exposure-response** (issues #281 and #338, `docs/causal-er.md`, `mantra-causal-er`, `mantra
causal-er`): a `mantra.causal-er-request/v1alpha1` beside a popPK package, its single-level fit and the
events, estimating the average causal exposure-response curve (ACERC) and declared contrasts, identified
only under the request's declared assumptions (provenance, never verified). The default estimator is the
discrete-time parametric g-formula (`parametric_g_formula`): interval exposure at each subject's conditional
mode, declared mediator transitions and a discrete-time hazard fit as nuisance models of the analysis
(never in a package), Monte Carlo over mediator histories with common random numbers, and a subject
bootstrap apart from the Monte Carlo error. #338 added, each declared in the request and named in the report
(`report.estimator`, `identifying_functional.name`), and refused by name where an estimator does not take
it: dynamic regimes (`interventions.kind` `dynamic_exposure_rule` or `dynamic_dose_rule`: rules on a
declared mediator read after the interval's draw; a dose rule replaces the grid's doses per draw and
integrates the fitted plan so carryover is kept; arms are regime ids); competing events
(`competing_events.treatment: cause_specific`: a second series with its own hazard, a declared
within-interval `order` and a declared `total_effect` or `controlled_direct_effect`; survival is never
`1 - risk`, `competing_cumulative_incidence` reported); informative censoring (`censoring.treatment:
informative_modelled`: a logistic dropout model giving stabilized IPC weights through `NuisanceRow.weight`,
the report stating their estimation error is not in the sandwich, and `dropout_sensitivity`, a tipping-point
range over declared log-odds shifts, never a point); the doubly robust estimators `LongitudinalAipw` and
`LongitudinalTmle` (`estimator.kind`) over a regular estimand only (`binned` levels or `shift` modified
treatment policies; a constant level of a continuous exposure refused as irregular), with a normal exposure
density, quasi-binomial iterated outcome regressions, density ratios held at `propensity_floor`, TMLE's
weighted logit intercept per interval, an influence-curve interval beside the bootstrap, keyed cross-fitting
and no Monte Carlo, never called g-formula estimates; and the joint-model route (`joint_model`: PK, biomarker
and a `time_to_event` endpoint of one package fitted by an existing objective, the estimates transferred by
id into a declared intervention package reading an exposure covariate, random effects drawn from the fitted
covariance per subject and draw on keyed streams, the hazard integrated along the solve; estimator
`JointModelGFormula`, a `continuous_time` statement with declared assumptions including a non-informative
visit process). Every path is keyed per draw and bitwise thread-invariant; every failure stays in its
denominator. `mantra-reference`'s `causal_er.rs` holds the exact nested-quadrature oracles;
`validation/causal_er/` (the paper's scenarios, comparators, independent g-formula, gfoRmula, gates,
coverage) and `validation/causal_er/followups/` (each follow-up against interventional truth with its oracle
and a wrong implementation; lmtp on demand; the continuous-time joint process's weak-PK and grid-refinement
arms) are the evidence.

**Event processes and the entry law** (issue #401, `docs/model-ir.md` "Event processes",
`validation/tte_processes/`): delayed entry, risk gaps, recurrence, assessments and competing causes of a
`time_to_event` endpoint.
- **The law.** A delayed entry is scored only under a declared `EntryLaw`
  (`mantra-engine`'s `time_to_event::declare_entry_law`), an analysis request (`FitConfig::entry_law`,
  `--entry-law`). The engine refuses a subject scored without one, so a command not taught the law refuses the
  plan rather than defaulting.
- **The objective.** `survival_selected(<objective>)` (`mantra-fit`'s `entry_selection.rs`) is the scored
  objective less the marginal one of the same subjects event-free at entry. The second is a derived population
  through the same closure, its modes always searched cold. It is never named as the scored objective, and a
  reader of terms takes each subject's share from `entry_law.selection.subjects`.
- **The metric.** `rtr`'s metric reads the same subjects as entrants: it steers steps and is never an
  uncertainty. The uncertainty is the observed Hessian of the whole objective, and every other provider
  refuses.
- **Simulation.** One path simulator draws every process (`time_to_event.rs`); the origin law is rejection
  sampling under a stated limit.
- **Checks.** `mantra vpc` with `mantra.event-process-vpc-request/v1alpha1`: Kaplan-Meier, Aalen-Johansen,
  mean cumulative count or Turnbull bounds, no event time imputed.

**Information for discrete, count and event-time data** (issue #57, `docs/likelihood-library.md`
"Information for discrete, count and event-time data", `validation/discrete_geometry/`).
- `EventTimeExpectedInformationAtEtaZero` (`mantra-information`'s `event_time_information.rs`, over the
  engine's `time_to_event::event_design`): the exact expected information of an event time given the
  random effects, by adaptive Gauss-Legendre along the solve; also read by the geometry and
  identifiability reports. Refused by name for the gap clock and the origin law.
- `worded` (`mantra-information`'s `lib.rs`) is the one place an operator's description is put in terms
  a discrete endpoint has, with what conditioning leaves out; a design report calls it too.
- The study compares each operator with the exact marginal information of twelve designs whose outcomes
  can be listed. Its classes are issue #53's (1.1 and 1.5) and were fixed before the run.
- The verdict: the Laplace score outer product holds everywhere, conditional kinds overstate, the
  Laplace Hessian fails on rare events while its report is still qualified, quadrature repairs it, and
  the metric's curvature predicts nothing its standard errors do not. No curvature diagnostic was built.

**Composite item scores** (issue #422, `docs/composite-scores.md`, `mantra score`): a
`mantra.score-definition/v1alpha1` (`mantra_model::score_definition`) is an analysis artifact beside
the model, never an endpoint and never in the model hash. It is a closed, typed DAG over item
endpoints (category maps `identity`, `reverse` or `table`; nodes `sum`, `product`, `piecewise`,
`constant`), with a declared support that compilation proves or refuses, a `same_time` assessment
rule, and incompleteness `non_evaluable` by default or a named `prorate`. Every result names the
score's id and `score_digest`.
- **Scoring.** `mantra score` writes `mantra.composite-score-report/v1alpha1`: each assessment's
  status and every item's record state. A simulation's realised scores come from the categories it
  drew, with no new draw, so item streams are unchanged. A non-evaluable assessment is counted,
  never dropped.
- **The law.** `mantra_engine::composite_score`: an affine score's exact law by lattice
  convolution; any other score by bounded joint enumeration, or a declared keyed Monte Carlo
  estimate named `monte_carlo_score_law`; past the limit it is refused. The plug-in `g(E[s])` and
  `1[E[T] >= c]` are never computed. Derivatives of the mean and tail are exact (forward AD of each
  item's likelihood); a pathwise derivative of a realised score is not offered.
  `ordered_logistic` declares its exact mean, so IPRED and PRED read its expectation.
- **Readers.** A composite `target` in `mantra.derived-metric-request/v1alpha3` (older versions
  refuse it); `scores` in `mantra.derived-metric-vpc-request/v1alpha2` (the drawn score, never an
  expected band); a decision `MetricRef`, with `E[L(T)]` kept apart from `L(E[T])` and no
  decision gradient. A responder probability is the exact law of the realised change.
- **Evidence.** `mantra-reference`'s `composite_score.rs` (hand enumeration),
  `validation/composite_scores/`, `examples/models/irt-adas-cog-reduced`.

**Shortest-distance residuals and their likelihood** (issue #501, research,
`docs/geometric-residuals.md`, `mantra geometric-residuals`, `validation/geometric_residuals/`): how
near a record is to the whole predicted curve in the time and response plane, with the exchange rate
between the axes declared.

- **Residuals.** `mantra.geometric-residual-request/v1alpha1` names one endpoint, the geometry (its
  likelihood's own or declared here) and the random effects (`zero` or each subject's conditional
  mode). Each record gets its nearest point, distance, scaled vector and search gap, the ordinary
  vertical residual beside them, and with a dispersion its law: density, moments, probability.
- **Minimum-distance fit.** `minimum_distance_fit` moves the listed structural parameters of one
  deterministic curve per subject. Its objective is a loss under its own name, and every reader of a
  marginal fit refuses the report.
- **Likelihood.** The `geometric_distance` kind normalizes the same distance over responses at the
  recorded time. `LaplaceContinuous`, adaptive quadrature and the fixed-effects likelihood fit it with
  exact derivatives to fourth order; its expected information is the Monte Carlo score's.
- **Evidence.** An independent NumPy oracle every commit, with three wrong laws that must miss the
  optimum, and a predeclared recovery study on demand. No default changes and no superiority over a
  conventional residual error is claimed.

**A diagnostics report for every model** (issue #512, `validation/diagnostics/README.md` section 7,
`mantra-engine`'s `diagnostics/`, `mantra diagnostics`): one statistic a model does not define takes
only itself out of `mantra.diagnostics-report/v1alpha2`.

- **What is unavailable** is read from the compiled plan before anything is computed
  (`diagnostics/availability.rs`), never from an error. `unavailable_sections` names each quantity,
  its endpoint, the reason and a command that supplies it where one exists. A new likelihood or
  structure is placed there, and never by a refusal of the whole report.
- **Three states stay apart**: a quantity the model does not define (named), a subject whose
  evaluation failed (`evaluation_failures`, in the denominator, under `--capture-failures`), and
  invalid input or a failure of the report's own arithmetic (an error).
- **An explicit request still fails**: `--npde-replicates` where no record can have an NPDE,
  `--enable-shash` where the effects have no single estimate, a request file for a tier the model
  has not.
- **Sections in place of residuals**, each the output of the function its own command calls:
  `hidden_chains` (`decode`), `geometric_distance` (`geometric-residuals`), `innovations` (the Kalman
  filter), `mixture` (`classify`, and one report per class weighted by posterior probability; no
  subject is assigned to its likeliest class), `frem` (the prior given the recorded covariates).
  A `time_to_event` record has no residual (a time less a hazard); the report points to `mantra vpc`.
  An ordinary endpoint beside either keeps its residuals, at the joint mode.
- **Units**: residuals are whitened over what is independent, a subject or a whole group, in member
  order (`units.rs`); nested group tiers have a shrinkage report per tier, beside an occasion block too.
- **Nested groups beside occasions** (#512, `validation/nested_random_effects/README.md`): a top-level
  group is one Laplace block whose hub holds the effects of every group inside it, laid out by
  `mantra-engine`'s `UnitHub` (`group_membership.rs`). Every reader of `group_occasion_*` places a
  member's group effects through it and never by `0..group_dimension`, which is right for one tier only.
  The structure keeps the name `group_occasion` at any depth, so test for an occasion block before
  counting tiers. A forest is refused. The modes document of `evaluate-population` has one writer for every depth
  (`split_unit_mode`), which `outputs` and `metrics` read.
- **Information kinds** (`mantra-information`'s `kind_support.rs`): a kind a model has no value of is
  refused before any solve, with the kinds that have one. The default is never changed for the
  caller. An average over simulated subjects, and Louis' identity where a free parameter has no
  random effect of its own, are refused where a model-triggered event's time moves: the density
  jumps where the event crosses a record. The observed Hessian and the score outer product of the
  fixed effects read a held parameter and a relation between residual parameters: the block is the
  leading one of the Laplace closure's free coordinates.
- **Modes of nested group tiers**: `evaluate-population` writes each outermost group's modes with
  `nested_groups`, every group inside it once, and each member's own groups
  (`group_occasion_population.rs`, `GroupModes::group_effects_of` the one reader).
- **FREM models drawn by name** (`docs/frem.md`): `simulate --experiment` and a metric request's
  `frem_experiment` are required of a FREM model and refused of any other, never defaulted
  (`mantra-engine`'s `frem::experiment_for`). One draw serves `simulate`, `frem simulate` and
  `metrics` (`frem::draw_subject`); a read at given effects is in the subject's recorded cell
  (`frem::recorded_cell`).
- **Model events under a mixture** (`docs/model-events.md`): each class has its own schedule.
  `model_events::trace_population_by_class` takes a subject's effects class by class; never trace a
  mixture's plan before a class is bound.
- **Derived metrics at every level** (`docs/derived-metrics.md`): occasion, period, lumped and group
  effects, `typical` with each at zero, drawn on keyed streams (a group's by its label, so its
  members share it), given, or read from an evaluation or an occasion fit. One scenario keeps the
  subject's own occasion numbering (`trajectory::scenario_of`), and the record that brings another
  occasion's effects in is a discontinuity. A probe is no record: it reads under the effects in
  force (`occasions.rs`) and, on its `before` side, ahead of a covariate that changes at its time
  (`covariates::changes_due_by`). `outputs`' `cumulative_integral` takes the same path. A structured uncertainty
  report gives the parameter draws (`parameter_draws_from_any_uncertainty_report`).
  A model with event rules is read by `metrics`, `outputs`, `explore` and `explore-sensitivity`: rules
  run to the last record or read, every read of a metric carries the same last time
  (`KernelSampler::horizon`), and the instants its solve resolved are cuts
  (`generated_instants`); `validate_model_events` refuses what has no value, each with its reason.
- **The matrix**: `validation/diagnostics_capabilities/` runs nine commands on every kind of model
  and holds the reasons (`crates/mantra-cli/tests/diagnostics_capabilities.rs`,
  `just check-heavy`). Add a row with a new structure or likelihood.

**Models as text** (issue #503, `docs/model-text.md`, `docs/model-text-extensions.md`, `mantra dsl`): a `.mantra`
document says one model, and beside it what to hold, a population prior, recipes, builds, fit settings and events.

- **A source, never a second model.** `dsl build` gives an ordinary package and separate request documents, and
  `dsl fit` runs the `mantra fit` command the build prints. Nothing in a package says it came from text. An export
  is read back to the same canonical digest or refused by path.
- **Chosen by name.** A build is the one `--build` names, then `Default build`, then `base`. One named set of
  settings holds over the common section, and a flag typed on the command line holds over both. Nothing is chosen by
  order, and every value is listed with where it came from.
- **Recipes run only in a build that names them**, through the function the command of that name runs (`Construct
  FREM`, `Add lumped occasion variability`, `Create network`, `Expand model`). `check`, `fmt`, `export` and
  `restore` run none, and events a recipe reads are recorded apart from events a fit reads.
- **Extensions** (`Use DSL extension`) write core rows that the ordinary reader then reads. Three are bundled. A
  project's own run only as locked and only under `--trust-project`.
- **Back from a run.** `dsl export --bundle` gives a document only where its fit would have the run's configuration
  and policy, and refuses by name what the bundle lacks. `dsl restore` gives the kept document byte for byte. The
  document itself goes into a bundle only under `--keep-source`, since it may have builds that were not made.
- **In a project** (`mantra-project`'s `built.rs`, `mantra project add-build`, `record-attempt`): a revision for the
  model as written and for each recipe's result, none for the other builds. Names, comments, threads and places are
  no identity. Descent from an edited model is the caller's word (`--revises`), and `project stale` lists models made
  from data that were corrected.
- **What a document cannot say** is listed with the reason in `docs/model-text-coverage.md`, generated from the
  command catalog, the document catalog and the authoring operations (`mantra-cli`'s `dsl_coverage.rs`). A new
  input contract, operation or command fails its test until it is classified there; a new flag of `mantra fit`
  needs a row in `mantra-model-text`'s `settings.rs`.
- **Figures** (#516): a document whose first heading is `Plot` is a `mantra.plot-spec/v1alpha2` figure and never a
  model (`mantra-model-text`'s `plot/`). `mantra-plot-spec`'s own validation judges it, and each finding is placed at
  its row. No statistic, interval level or qualification is computed or inferred. A fit is read from its verified
  bundle through a closed list of tables (`plot/reports.rs`), values unchanged.
- **Figures after a fit** (#516, `After fit plot` and `After fit plotset` in a `Build`, `mantra-cli`'s
  `dsl_after_fit.rs`): checked before the fit, drawn after it into `RUN-figures`, never into the sealed bundle and
  never part of a package, a build's directory or the fit's output. `this fit` is the run this command made, never
  the latest. A failed fit's earlier bundle is never taken for its own. Every outcome, failed and skipped ones
  included, is in `mantra.post-fit-figures/v1alpha1`. `mantra dsl figures` draws again and fits nothing.
- **Evidence**: `validation/model_text/` on every validation run. No usability claim is made.

**Virtual population events** (issue #470, `docs/virtual-population-events.md`,
`mantra generate-events`, `mantra-engine`'s `virtual_population.rs`): a
`mantra.virtual-population-request/v1alpha1` (arms with dosing and sampling, covariates by law, by
level, resampled, fixed, by arm or evenly spread, with a correlation of normal scores) becomes an
ordinary event document and a report. Each draw has its own `KeyedRng` stream `(seed, subject,
covariate)`, so nothing else in the request moves it; the code draws serially and has no thread
path. A law is redrawn until within the declared bounds, never clamped, and the count refused is
reported; a subject's correlated covariates are redrawn together. `resampled` covariates come from
one source subject whole. Samples are missing observations, unless the request declares a
`placeholder_value` for `design-sampling`, which refuses them; the report counts those. With `--model` the
request is held to every covariate read (type and unit), each dose's route and each endpoint;
`document check --context model=` runs the same `validate_against`. Time-varying covariates are
outside the contract. `project add-data --request --report` records both (`generated_from`), after
holding the report's request hash and events fingerprint to the files.

**Differential-equation classes beyond the ODE** (issue #22,
`docs/differential-equation-classes.md`, the capability matrix; evidence of the spikes in
`validation/differential_classes/`). Four first production slices, each on the model's one
`generic_ode` and each refusing the others beside it: a component that declares algebraic variables
and reads a delayed state, or declares `process_noise` beside either, is refused at compile by name.
NONMEM comparators were not run (owner decision); every slice is held to an independent oracle in
`mantra-reference`.

- **Index-one DAEs** (slice 1, `docs/differential-dae.md`, `mantra-model`'s `algebraic.rs`):
  `generic_ode.algebraic`, run by nested elimination (owner ruling: route a).
  - Every integrator and order runs the reduced ODE: `bdf`, `tsit45`, `esdirk34`, `rodas4`,
    `auto`; the jets `tsit45_jet`, `vern7_jet` and `rodas4_jet` at value, first and second order;
    third and fourth order; directional sensitivities.
  - Branch continuity (owner ruling: elimination plus step rejection). Newton contraction from
    the root at the last accepted solution, and a bounded jump. A failure is a non-finite rate,
    which `DomainRollback` (verified from the start for these plans) rejects and shrinks. The
    solve is refused by name only at the step floor.
  - Pivot floor: declared runtime policy, `--algebraic-pivot-floor`, default `1e-6`.
  - SBML `algebraicRule` imports as constraints.
  - The checkpointed adjoint and the affine split are refused by name.
  - Evidence: `crates/mantra-engine/tests/dae_index1.rs` against `mantra-reference::dae`.
- **Spatial fields** (slice 1, `docs/differential-pde.md`, `mantra-model`'s `spatial_fields.rs`).
  A package may declare one 1D reaction-diffusion field with a declared mesh and a sensor table;
  compilation lowers it to cell-centred finite volumes in a `generic_ode`, so every objective and
  stage runs on it unchanged (a linear field runs on the matrix exponential). The mesh is part of
  the package, and the spatial error it leaves is reported, never controlled: `mantra
  spatial-refinement` solves the typical subject at N, 2N and 4N cells and reports per record the
  bound `|u_N - u_4N| * 16/15`, the observed order and the ratio of the bound to the record's
  residual SD against a declared fraction (default 0.1). It never changes the package. Second order
  in space is verified against the Fourier series, a manufactured Michaelis-Menten solution and the
  Robin steady state (`mantra_reference::pde`); conservation to rounding under zero flux. The
  checkpointed adjoint, model events, doses into the field and every path that reads an endpoint
  without a record refuse a field by name. Evidence: `crates/mantra-engine/tests/spatial_fields.rs`.
- **Delay differential equations, constant lags** (slice 1, `docs/differential-dde.md`,
  `crates/mantra-engine/src/ode/delay_driver.rs`): a `generic_ode` derivative may read
  `x_j(t - tau)` with `tau` a literal or a population parameter, and every state so read declares
  its history. The method-of-steps driver solves it on `bdf` or `tsit45` at value and first order:
  a quintic Hermite store of accepted steps (right-hand side re-evaluated at each node and midpoint,
  the corrector's solution, trimmed behind the lookback), stops no further apart than the shortest
  lag, a restart at every propagated discontinuity to depth 5 and at every state change, the first
  step after a restart floored at 1e-3 of the last full step. First order carries the sensitivities
  in one augmented solve; a parameter lag adds `-x'(t - tau) d tau/dp` to each delayed read and the
  jump correction `(f^- - f^+) d tau/dp` at the first generation of each jump of the state, one lag
  at a time. The owner's first candidate, a cubic store with a step cap, was measured and not kept.
  Second order and above (slice 2, `delay_driver/carried.rs`) carry the delayed read as its Taylor
  series in the lag's movement, `sum_k (-delta)^k / k! x^(k)(t - tau_0)`, with time jets `x^(k)`
  computed from the dynamics at every node and midpoint (never by differentiating the store),
  stopped at the highest power the carrier's shape keeps; a discontinuity a parameter moves is
  corrected by a flow forward on the left dynamics and back on the right. So `mantra fit` fits a
  DDE: `LaplaceContinuous` with random effects and `FixedEffectsLikelihood` without, at the default
  `rtr` (its exact implicit-function Hessian reads the fourth-order pass), bitwise at 1 and 8
  threads.
  - **Refused by name.** Steppers other than `bdf`/`tsit45` (`auto` is accepted from second order
    up); `affine_split`; the sparse linear solver;
    `sensitivity_error_control = excluded`; the checkpointed adjoint; directional solves; decision
    sensitivities; occasion-aware (IOV) passes; window integrals; model-event crossings and
    time-to-event records; an equilibrated start; a record within `KINK_BAND = 1e-9` (relative to
    `max(1, |t|)`) of a breakpoint a parameter lag moves, at first order only; a covariate series,
    clock switch or deferred dose that changes the dynamics partway through a subject; and from
    second order up, two discontinuities meeting with a parameter moving them differently, a dose
    or reset on a moving breakpoint, a smooth covariate series in the dynamics and the occasion
    drive; the moving-kink record refusal holds at every order at which the kink's derivative jumps.
  - **Evidence.** `ode/delay_driver/carried/tests.rs` (the closed form through fourth order,
    central differences of the first-order gradient, the Laplace gradient against differences) and
    `ode/delay_driver/tests.rs` (closed form and RK4 oracles of
    `mantra-reference::dde`, first order against central differences with and without jumps
    through the lag, the cubic and quintic stores measured, the store's bound) and
    `crates/mantra-fit/tests/delay_differential_fit.rs` (`FixedEffectsLikelihood` at first order,
    assembled from production parts, recovers the lag by `lbfgs`; 1/2/8 threads bitwise; the
    default fits with and without a random effect, the former a heavy recovery test); numbers in
    `validation/differential_classes/slices/dde_handoff.md`.
- **Stochastic differential equations** (slice 1, `docs/differential-sde.md`, `mantra-engine`'s
  `sde_kalman.rs` and `sde_simulation.rs`). A `generic_ode` may declare `process_noise`.
  Simulation is Euler-Maruyama on a grid declared in runtime policy (`RuntimePolicy::sde_grid`,
  `mantra simulate --sde-step H [--sde-refinement L]`) over per-driver virtual Brownian trees keyed
  `(seed, replicate, subject, driver, cell)`; inserting an observation-only record leaves the path
  unchanged; a subject whose diffusion is zero is given the deterministic prediction and named in
  the provenance (`zero_diffusion`). Scoring is the exact Kalman innovation law
  (`kalman_innovation`) for linear plans with constant diffusion; everything else is refused by
  name (no EKF, no particle filter). Each record's objective-decomposition term is its
  one-step-ahead innovation density (`sde_kalman::innovations`) and its residual the standardized
  innovation, which `mantra diagnostics` reports; readers that need records independent given eta (the first-order laws, the factored joint pass, first-order lanes, the expected-curvature closure)
  refuse by name. Exact expected information has two routes, the sensitivity filter (default) and
  the joint covariance (declared, `--sde-information-route joint-covariance`); tests hold them
  equal. Every single-level fit of such a plan reports `process_noise_confounding`: the
  correlations between process-noise and measurement-noise parameters from the exact information
  of the records at the fitted modes, and that information's spectrum and condition number. The
  law declares `ExactSubjectLaw` expected-information support: every per-record reader refuses it by
  name, and the fitters' metric (`rtr`) and the expected block-product uncertainty read the law's
  exact information (`mantra-information`'s `kalman_information.rs`: the conditional fixed block,
  and the linearized marginal `V = S + J Omega J'` at each mode for the Omega, residual and
  uncertainty blocks), with no simulation. Evidence:
  `crates/mantra-engine/tests/sde_kalman.rs`, `crates/mantra-fit/tests/sde_kalman_fit.rs`;
  `just stochastic-invariance-smoke` holds the paths at 1, 2 and 8 threads, under an inserted
  record and through the binary.
