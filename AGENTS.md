# MANTRA scientific constraints

See [CLAUDE.md](CLAUDE.md) for Claude Code-specific workflow (dev commands, repo
map, testing philosophy). This file is the tool-agnostic list of invariants.

- Never call a quantity simply "the FIM" when its expectation, chart, random-effect
  treatment, or approximation is not declared.
- Missing, censored, excluded, dose, and observed records are distinct states.
- Per-subject values, including covariates, are explicit typed representations,
  not an implicit "value of some column at event time" read carried forward
  from a tabular fitting dataset; time-invariant values are declared once, and
  time-varying values require an explicit function, event series, or
  declared-imputation time×value mapping.
- Missingness and out-of-boundedness are declared explicitly for any value
  that can take them, never inferred from how source data happens to be coded.
- Ambiguous simultaneous events are errors; no source record is silently dropped.
- The production and reference paths may share types, but not scientific algorithms.
- Model, data binding, analysis request, and runtime policy remain separate artifacts.
- Lossy model translation is rejected unless a caller explicitly opts in.
- Estimator failures and failed simulation replicates remain in denominators and reports.
- Do not claim NONMEM/FOCEI compatibility; the initial objective is `LaplaceContinuous`.
- A population objective is always reported under its own name: `LaplaceContinuous`, `AdaptiveGaussHermiteContinuous` with its node count and grid declaration (issue #252), or `LaplaceExpectedCurvatureContinuous` (issue #222, `docs/lower-laplace.md`: the one-node term at the exact mode with the expected-information curvature, never another tool's FOCE-I). An AGQ or expected-curvature value, gradient or curvature is never called Laplace, and a consumer either uses the declared objective consistently or rejects it by name. Every site that routes by the approximation matches on `MarginalApproximation::kind()` exhaustively, and every non-Laplace closure is chosen in one place (`mantra-fit`'s `adaptive_closure.rs`).
- `FirstOrderGaussianContinuous` (issue #305, `docs/first-order-recovery.md`) is a separately declared population objective (`FitConfig::population_objective`, never a `MarginalApproximation`): the first-order Gaussian marginal law at `eta = 0` with the observation variance `Var(y | mu)` (never the `1 / fisher_weight` working variance), its exact score and its full same-law Fisher information from one differentiated-law assembly. `FirstOrderConditionalGaussianContinuous` (issue #222, `docs/lower-laplace.md`) is the same law linearized at each subject's exact conditional mode, its mean and covariance differentiated through the mode, with the residual variance at the population prediction; both are built by the one linearized-law builder (`mantra-information`'s `linearization.rs`), whose caller declares the point and the residual term. Only `full-fisher-rao-trust-region` optimizes either, and its result (`mantra.stage-result`) is a final estimate of that named law with its covariance from the same law's Fisher information (ridge-0-first, #106), the conditional law also with its modes and their audit (#271); it is never an estimate of a marginal objective, and a reader of a marginal fit refuses it by name. A stage hands over only what the shared estimate transfer (`mantra_model::estimate_transfer`) writes into the package, and only a final marginal-integral stage meeting its own convergence rule is an authoritative fit (`docs/fit-pipeline.md`).
- Every fitter audits its Laplace blocks at the point it reports (issue #271): a block whose conditional Hessian is nearly singular against its Gaussian prior (smallest eigenvalue of the prior-whitened Hessian under the fit's `conditional_hessian_flag_below`, default 0.3), or not positive definite, is named in the result's `conditional_hessian_audit`, in its boundary diagnostics and on stderr, under the objective's own name; a block that could not be audited is named too, never skipped. The threshold changes what is reported, never the fit.
- No evaluation reads a Laplace term from a shifted factor (issue #276). A block whose conditional Hessian has no Cholesky factor where its mode search ended has no Laplace term: its evaluation fails by name and stays in its caller's denominator, on every carrier as on the single-level one (`NonPositiveDefiniteHessian`); a fit started on such a block fails and names it, and a trial that lands on one is refused with the block in the trace. A mode search's own step damping is a search device and is not a result. A structured fit that used an evaluation in which a block's mode search stopped short, or a closure eliminated its latent vector through a shifted factor, names the block in the result's `block_evaluations` and in its boundary diagnostics, with the count of block evaluations it is out of. So does every other reader of a Laplace evaluation (issue #283), through the one record and wording in `mantra-information`'s `block_evaluations.rs`: the draw-based uncertainty reports and SIR name the blocks at each draw or candidate, count the draws in the dOFV summary and are not qualified while there is one; an exploration marks each point and its anchor and counts them; a geometry report names the blocks among its diagnostics and marks each probe branch; a Monte Carlo score information carries the record of its replicates, which a fit or uncertainty report built on it repeats. A reader of the objective alone records only the searches behind it. Where every search converged, every output is byte-identical.
- A metric block's source is declared and reported, and a replacement must repair something (issues #272, #280): the empirical score outer product stands in for an expected-information block only where it informs a coordinate the expectation does not; an Omega coordinate that neither informs (a variance going to zero) takes the information the random effects themselves would carry if observed, never a bare ridge; every such assembly is counted in the fit result's boundary diagnostics.
- Linear algebra over the random-effect index of a Laplace block is done in the basis where the block's prior covariance is the identity (issue #280): the conditional-mode search and the damping it falls back to, the Laplace log-determinant, a closure's elimination of the latent vector, the adaptive Gauss-Hermite grid. No `Omega^-1` or derivative of it is formed and then differenced. It is a change of basis, never of meaning: a search stops on, and reports, the gradient with respect to the latent vector itself, so a tolerance means what it says. A consumer that still works in the eta basis is named as such where it is used, not assumed accurate near a singular covariance. The single-level Laplace closures (dense, adjoint, matrix-free, per-class) go one step further and eliminate in the basis that moves with Omega's chart, `eta = B(c) w` with `B(c) B(c)^T = Omega(c)` at every `c` and not only at the current point (issue #278, `mantra-information`'s `moving_basis.rs`): the prior is `0.5 w'w` with no parameter, and an Omega coordinate is one more coordinate of the observation term's joint derivative. With the factor held where it is, the prior's own second derivative in the strict-lower coordinate of a collapsing row is of order `1/pivot^2` and the implicit correction takes all but an order-one remainder of it away, which no arrangement of the two computes. A closure that still holds the factor (adaptive Gauss-Hermite, occasion, group, the conditional-objective closure, the joint-simultaneous blocks under that optimizer's default centered state) is named with the pivot its second-order blocks hold to (`validation/omega_conditioning`); do not add another. The joint-simultaneous optimizer carries the random effects as a state of the fit, in one of two declared parameterizations (issue #282, `FitConfig::latent_coordinates`): `eta` itself (centered, the default) or `w` with `eta = B(c) w` (non-centered, for an optimum at or near a singular covariance). Whichever it carries, it stops on the gradient over `(theta, w)`; a gradient with respect to `eta` at fixed `eta` is unbounded at a collapsing pivot while that pivot is a variable of the step, and is not a convergence test there. A conditional mode is handed on in the coordinates its search left it in (`SubjectEvaluation::eta_whitened`) and never whitened again from the latent vector, which cannot hold a coordinate of order the pivot.
- A verdict on a matrix does not depend on the units it is written in (issue #278). `mantra_model::cholesky` tests each pivot against its own diagonal entry (`CHOLESKY_RELATIVE_PIVOT_FLOOR`), and an `Ok` means numerically positive definite, never full rank: a rank decision is made from the matrix's construction or with a stricter floor of the caller's own, and is named. The damping a factorization falls back to (`factor_with_damping_floor`, the one schedule) and the tolerance within which two covariance cells agree are fractions of the matrix, in its own unit. Do not add an absolute constant to, or compare one against, a matrix in raw units. A fit may therefore reach a variance of any size, and what is computed there must hold in the prior's own units: a conditional-mode search seeded `2^26` or more prior standard deviations from the prior mean starts at the prior mean (`WARM_START_REACH`), because from the seed the mode is only the rounding of the cancelled seed. A covariance is carried by its Cholesky factor, not recovered from its matrix: the grammar may declare a block by one (`covariance_cholesky`), the plan holds one per prior block and everything that whitens a random effect reads it (`mantra-model`'s `prior_factors.rs`), and a move on a log-Cholesky chart hands its factor to the plan (`CovarianceChart`). A factor recovered from `L L^T` has lost a pivot to `eps` over that pivot's share of its diagonal entry. Nothing then stops a fit following a variance to zero, so a fitter refuses a trial at or below `FitConfig::covariance_pivot_floor` (default `1e-14` of the variance, `0` for none), by name, and counts the refusals in its boundary diagnostics: a declared analysis request, never a wall met by accident. The same holds for what a fitter compares a metric entry with (issue #278, third stage): every chart coordinate has a unit (`mantra-fit`'s `chart_units.rs`: one for a logged or logit coordinate, the row effect's prior standard deviation for a strict-lower log-Cholesky coordinate, none for a `real`-domain fixed effect on the identity chart), the metric ridge's floor and the uninformed-coordinate rule are applied to `s_i^2 a_ii`, and a real-domain coordinate the metric carries exactly no information on is refused by name, never lifted by an absolute ridge. `Rtr`, `Rbfgs`, `NaturalGradient` and `Fisher` then give the same fit with a real coefficient written in units from `2^-30` to `2^30` and with the random effects in units down to `2^-30`; `Bfgs` and `Lbfgs` step in the chart's raw coordinates and depend on its units by construction. The random effects' own units are bounded above by the engine's convention, kept as issue #280 decided it: `eta_tolerance` and a mode search's steps are in the effects' units, so in units thousands of times larger than the effects the objective drifts, then modes stop converging and are counted, then the evaluation fails by name. A variance or a residual scale is reported as collapsed where a fit's metric finds its coordinate uninformed in chart units (the single-level fitters' Omega and residual blocks, the occasion fitter's Omega, Pi, Rho and residual blocks, whose uninformed covariance coordinates take the information their effects would carry if observed; a fitter that assembles no such block on its way reads its expected-information blocks once, at the point it reports, by the same rule), never by a threshold on its number; the model-only boundary diagnostics are ratios. A line search refuses a step that is too long by its sufficient-decrease test, and the default `StoppingPolicy::armijo_c1` is `1e-2` (`DEFAULT_ARMIJO_C1`; `--armijo-c1`), where it was the textbook `1e-4`: at `1e-4` the full natural-gradient step from a misspecified start multiplied a variance by `e^44`, delivered `0.03%` of the predicted decrease, was accepted, and stranded `Rbfgs` and `Fisher` where the information matrix is numerically singular. `validation/positive_definiteness/README.md` is the evidence.
- A covariance is never quietly the ridge's (issue #106). Every uncertainty provider factors its selected metric first with no ridge and reports the metric before any ridge (`metric_spectrum`: eigenvalues in chart units, inertia at the null cutoff `1e-10` of the largest eigenvalue, the ridge that made it factor, and an outcome). Only a metric that factors with full numerical rank gives a qualified report and takes no ridge; a rank-deficient, indefinite or indeterminate metric takes the ridge schedule whether or not it factors as it is (issue #297: a null's eigenvalue is rounding, so its covariance is the ridge's, never rounding's), still gives its covariance, named by a `metric_*` diagnostic, and the report is not qualified. Only a not-positive-definite factorization is retried at a larger ridge. An observed Hessian's directions are classified by a reference, not by its own eigenvalues (issue #297): the same operator with its modes solved `1e-5` of `eta_tolerance` tighter, at the stationary point Newton steps over its informed directions reach from the fitted point, each step taken only where its predicted decrease is within the objective's own evaluation error, so never a descent the fit stopped short of (`metric_spectrum::stationary_reference`), because the mode tolerance and the fit's leftover gradient each put an exact null near `6e-10` of the largest eigenvalue, above the cutoff and of a sign that differs by platform. A direction the reference resolves while the metric is no closer to it than it is to zero is `indeterminate` and unqualifies the report; an expected information has no reference. `validation/uncertainty_failure/README.md` is the evidence.
- A gradient-based convergence test cannot tell a saddle from a minimum (issue #286). The opt-in saddle audit (`FitConfig::saddle_audit`, off by default and byte-identical when off; `docs/saddle-audit.md`) reads every converged exit of a single-level `LaplaceContinuous` fit with the exact observed pullback Hessian against a metric (unit-reference unless `information` is declared; an information metric that is singular makes the audit inconclusive by name, never ridged or switched), classifies it against the uncertainty reports' stationary reference (#297), and under `escape` takes a bounded eigenstep accepted only on a decrease the objective resolves, resuming the optimizer in the same run and the one iteration budget. Every audit and trial is reported; a clear audit is never a minimum certificate; an unsupported fitter or objective refuses the request by name. `validation/saddle_reset` is the evidence.
- A population search tests no gradient (issue #306). The opt-in `gage`, `cma-es` and `multistart` optimizers (`FitConfig::global_search`, `mantra fit --search-request`; `docs/global-start.md`) rank candidates over a declared box of chart coordinates by the fit's own objective, every candidate evaluated cold. A candidate that cannot be scored (a stopped-short mode search, a failed subject, the covariance pivot floor, a non-finite value) is a failed candidate: it ranks below every finite one, stays in its generation's denominator with its reason, never enters a parent pool, archive or centroid, and is never given a value. An unpolished search is `converged` only when it ended on a declared stop test (`objective_flat`, `sigma_collapsed`), never on its budget, and says it applied no stationarity test; with a declared polish the result is a fresh local fit from a basin representative and its convergence is that fit's. Multistart's local fits are its polish, from its best-scored starts (a failed start is never fitted), and it declares no stop test. Every draw is keyed per operator and results are bitwise thread-invariant. `validation/global_start` is the evidence.
- A population prior is an analysis request, never a model default (issue #202, `docs/population-priors.md`). Each factor declares its reference measure (`natural` or `chart`); a fitter stepping in a chart adds no Jacobian. The objective a prior-informed fit minimizes is reported as `map(<objective>)` with its likelihood and prior parts, never as the likelihood. A prior is added once per fit, outside every likelihood routine and cache, and every fitter reads the same resolved prior. A prior on a held parameter or a `same` replica, two factors on one coordinate, an inverse-Wishart on part of a covariance unit, a singular covariance, an untagged covariance/precision and an improper inverse-Wishart are refused by name; fixing is the held request, never a tiny SD. Uncertainty under a prior is `posterior_local` beside the likelihood's, never one relabelled as the other, and frequentist calibration (draws, dOFV, SIR, score tests) is refused for it. A prior made from a fit reads a qualified uncertainty artifact by digest under a declared mapping, takes the marginal covariance, never infers an inverse-Wishart's degrees of freedom, and refuses data it was made from.
- The model grammar (`mantra.model-package/v1alpha5`) is the executable contract;
  production algorithms consume compiled `ExecutableModelPlan`s, not source graphs
  or hard-coded fields directly.
- In Markdown, write display mathematics in `$$` blocks and inline mathematics with
  `$...$`; do not use `\[` / `\]`, which the repository's renderer does not support.

## Roadmap tiers

The roadmap is tiered G0 → G1 → G2 → G3/X, defined in section 6.1 of
[`docs/fim_riemannian_nlme_engine_scientific_development_spec.md`](docs/fim_riemannian_nlme_engine_scientific_development_spec.md):

- **G0** — portable geometric numerical kernel: model package, data bindings,
  simulation, sensitivities, likelihood, information operators, manifold
  primitives, analytical fixtures.
- **G1** — population geometry and commutability release: transparent
  Laplace/FOCE-style objective, multiple continuous endpoints (#46, reclassified
  from G3 by the project owner), first bidirectional adapter, expected/observed
  information, natural-gradient/Riemannian optimization, eigenspectrum/
  curvature/initialization analyses, CLI/R parity, calibration bundle.
- **G2** — design and screening release: ordered-time/group design, robust/
  Bayesian design criteria, compositional model-space evidence, population-aware
  IIV/IOV proposals, simulation verification, established-tool comparisons.
- **G3** — broader hierarchical geometry: BLQ/IOV information,
  importance-based metric audits, stochastic/Louis information.
- **X** — exploratory research (variational geometry, neural components,
  discrete/TTE geometry, nonparametric manifolds, accelerator backends), never
  presented as G1/G2/G3 evidence.

Every issue is expected to carry one `gen:G0`/`gen:G1`/`gen:G2`/`gen:G3`/
`gen:X` label, or `roadmap:unscheduled` for work explicitly outside this tier
scheme (see this file's closing paragraph). See `CLAUDE.md`'s "Issue and
roadmap hygiene" section for the Claude-Code-session mechanics of keeping this
current.

## G0 completion and maintenance

**Roadmap G0 is complete.** Its authoritative definition remains the G0 tier in
section 6 of
[`docs/fim_riemannian_nlme_engine_scientific_development_spec.md`](docs/fim_riemannian_nlme_engine_scientific_development_spec.md),
not any narrower vertical-slice description. The completion baseline is commit
`93df5f5` (2026-09-08): all 40 issues carrying `gen:G0` were closed, and the
production contracts are backed by independent reference or analytical oracles,
adversarial tests, machine-readable validation artifacts, and user-facing
documentation. The evidence index is [`validation/README.md`](validation/README.md);
the schema inventory is [`schemas/README.md`](schemas/README.md).

The completed baseline includes the compiled v1alpha3 model/data/event boundary;
analytical, matrix-exponential, and arbitrary-ODE execution; exact derivative and
Laplace closure; reproducible stochastic simulation; declared likelihood and
information operators; manifold primitives and optimizer comparators; portable
run bundles; and bounded, certificate-producing PharmPy commutability. Detailed
algorithm and fixture history belongs in the linked architecture and validation
documents rather than in this instruction file.

G0 completion does not imply G1 completion, broad model-language parity, or
NONMEM/FOCEI compatibility. G1 is now the active release tier. A later defect that
invalidates a G0 scientific contract or its completion evidence must be filed or
reopened as `gen:G0`; while such an issue is open, G0 must not be described as
complete. Ordinary extensions and hardening belong to the earliest roadmap tier
whose release they block.

Do not replace a validated derivative or reference path with an unchecked path.
Whenever optimizer efficiencies are discovered or optimizers/preconditioners are
added to `mantra-fit`, update `validation/optimizer_scaling/`,
`validation/parallel/`, and `validation/large_scale/`: re-benchmark execution and
memory, verify the declared objective and parameter-recovery criteria, re-check
bitwise invariance across thread counts, confirm the documented Amdahl threshold,
and regenerate the affected validation assets.

How a result is computed is runtime policy and never part of a model package
(issue #17, `docs/execution-contract.md`). Thread counts and lane counts must not
change a bit of any result. The `strict` numerical mode is the default and sums
in canonical index order; the opt-in `relaxed` mode sums the population objective
and its exact derivatives over subjects as a fixed pairwise tree, is named in the
result it produces, and is held to a declared tolerance against `strict`. A new
sum over a population's units goes through `mantra_exec::reduce::Accumulator`
with the policy's order, or is listed in that document as a left fold in both
modes; a restructured execution path is checked with
`just execution-invariance <rev>`.

Automated repository gates remain issue #13 (`gen:G2`), not a G0 exit criterion;
until they land, record local `just check`, `just schemas-check`, and
`just validation` execution without implying CI ran. Lua model-structure macros
(#19) remain `roadmap:unscheduled`; DDE/PDE/SDE research (#22) is `gen:X`; and
SAEM/Louis information (#54) is `gen:G3`. A closed issue, open issue title, or
finite/no-panic test alone is never scientific completion evidence.
