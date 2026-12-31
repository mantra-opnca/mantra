# Scientific constraints in detail

The long form of a section of [`CLAUDE.md`](../../CLAUDE.md), which holds the short one. Read this
before changing the code it describes; when a capability is added, record it here and add one line
to `CLAUDE.md`.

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
`validation/laplace_curvature/README.md` is the evidence. On an adaptive-quadrature
fit such a block's grid is scaled by that Hessian unless the request declares the
`prior_floored` grid anchor (#403, `docs/agq.md`, "The grid anchor"); the anchor is
part of the objective's declaration, never chosen from a numerical failure. The reported point of a single-level
fit keeps each subject's lower mode (issue #392, `mantra-fit`'s `two_start.rs`): the closing
evaluation searches every mode from its warm start and from the prior mean and keeps the lower
joint objective; a subject whose two searches end apart is named in the audit's
`start_dependent_modes` and its boundary line, whichever won. Where the kept modes lower the
objective, an episode fitter adopts them and resumes with the budget left, at most three times,
named in a `lower_mode_resume` line (#385, `episode::resume_from_lower_modes`); with none left,
and in every other fitter, the fit is `converged = false` with the subjects named. A cold search
of a subject in a plan with a hidden chain also starts one, two and three prior SDs either way
along each whitened axis and keeps the resolvably lowest converged joint objective (#386, #404,
`mantra-engine`'s `evaluate_subject_detailed_inner`, `HIDDEN_CHAIN_START_RADII`): a chain reads a
subject's records in either state, and from the prior mean a local search can stop at the reading
one shift away; at the shared-chain study's stalls the lower mode lay two to three SDs out
(`validation/multimodal_conditionals`). Searches within `1e-6 * max(1,
|value|)` of each other are one mode and keep the warm search (byte-identical); `rtr`'s fresh
re-evaluation (#34) takes the fresh search instead, except where the warm mode is resolvably
lower, and measures the resolution from the fresh evaluation. Every fitter compares its blocks
so (#400): a population mixture each class of each subject (named with its `class`, each class's
warm start re-seeded at the kept mode), the occasion, group-family and segmented fitters each of
their blocks; a structured fitter whose kept modes lower its objective resumes as the episode
fitters do (`structured_two_start.rs`). `rtr`'s fresh re-evaluation reaches the structured
fitters' trust regions over the same blocks (#408): each takes its fresh mode except where its warm
one is resolvably lower, the returned fresh objective measures the resolution, the secant estimate
of the log-determinant curvature is not updated (there is no step), and an evaluation or refresh
that fails leaves the problem as it was.
A record whose residual variance is zero (a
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
agree within `1e-12 * sqrt(v_i v_j)`. A mode search's damping ceiling is `1e12` of the curvature it damps
(`damping_ceiling`): as a fixed number it ended a search two steps from a concave seed wherever the
curvature was past it, as at a trough predicted near zero under a proportional error (found under #476).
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
That metric weights a censored record as a reported value, so over censored records its covariance is too
small (standard errors about half the exact ones at 60% below the limit, issue #53's
`validation/laplace_information`): every report built on it, which is every structured fit's and the
single-level `ExpectedBlockProductInformation` operator's, names the count
(`censored_records_counted_as_reported`, `uncertainty_pipeline::censored_records_finding`) and is not
qualified. The single-level default, the observed Hessian, reads the censored likelihood itself, and SIR
weights by it. Declaring the limits (issue #51, `docs/observation-limits.md`; `observation_limits` on every
tier's request, `mantra-fit`'s `observation_limits.rs` over `mantra-information`'s `declared_limits.rs`)
replaces the metric by the expected information of the reported records: each record of a limited
endpoint is a slot simulated as a value or as the event below the limit, and each block's joint reported
history is scored by the `LaplaceContinuous` closure, in eight batches whose spread is the Monte Carlo
error. The finding is lifted only there, and the report is then unqualified for a failed block, a mode
search that stopped short, an error above the declared tolerance, or a mean score that moves an estimate
materially (`largest_score_shift`: under censoring the Laplace score can be biased, and its outer product is
then not an information). A Monte Carlo metric with no limits
declared simulates only the records that were censored against a limit, so it is unqualified too
(`censoring_limits_undeclared`). A limit is never inferred from the rows, never converted, and refused
where a record contradicts it. In a sampling design a sample's `lloq` is read by
`laplace_expected_under_declared_limits` and its quadrature form
`adaptive_gauss_hermite_expected_under_declared_limits` alone; every other search operator refuses it.
The occasion report covers a period-level block too (Rho one more covariance tier, where it
refused one before). `validation/group_uncertainty`, `validation/iov_uncertainty` and
`validation/model_events/structured` are the evidence.
Over discrete and event-time records (issue #57, `validation/discrete_geometry`) a qualified report is
only as good as its objective: with rare events the `LaplaceContinuous` value is itself off, and its
Hessian, however well conditioned, gives intervals that miss the truth. No test of that Hessian sees
it, so say "fit by quadrature" and never add a claim of adequacy to a Laplace report there. An
approximation's error can also put curvature on an exact null (one categorical record a subject and a
variance); more nodes show it. A conditional information of such records is never called what the data
inform.
A covariance is never quietly the ridge's (issue #106): every uncertainty provider factors its metric
first with no ridge and reports it before any ridge (`metric_spectrum`, `mantra-fit`'s
`metric_spectrum.rs`: eigenvalues in chart units, inertia at the null cutoff `1e-10` of the largest
eigenvalue, the repository's existing null convention, the ridge taken and an outcome). Only a metric
that factors with full numerical rank gives a qualified report and takes no ridge; any other takes the
ridge schedule, whether or not it factors as it is (issue #297: a null's eigenvalue is rounding, so its
covariance is the ridge's, never rounding's), and still gives its covariance, named by a `metric_*`
diagnostic, unqualified. A fit's own metric is a preconditioner, so how it was built (a Monte
Carlo score outer product, an empirical block standing in for an expected one, a damped block, an
`Auto` fixed-effect switch) is the result's `fit_metric_provenance` and never unqualifies a report
whose own metric qualifies; only what a fit says of the point it reports (`boundary_diagnostics`:
stopped-short or failed modes, a covariance boundary, an uninformed coordinate, the
conditional-Hessian audit) does (issue #390). A fitter that assembles no metric reads its Omega
and residual blocks at the fitted point by the same empirical repair, so a survival family's shape
is not called collapsed under `bfgs`. An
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
A pass too large for memory is one of those named errors (#476): the closure's estimate counts a
`generic_ode`'s tape and its solver's matrices (`reject_oversized_closure`, an order of magnitude),
and a second-order implicit solve refuses a dense Newton matrix above 2 GiB
(`SECOND_ORDER_MATRIX_BYTES_LIMIT`), which grows with the fourth power of the coordinates; an explicit
method or a jet stepper factors none and is never refused. Both are
fixed numbers, never read from the machine. Run a model size nobody has measured alone and under a
memory cap (`validation/scripts/capped_run.py`).
Nor is a fit lost to a step it kept (issues #270, #502): a line-search fit whose derivatives cannot
be computed at a point its search accepted ends there with the step kept and the reason in its
boundary diagnostics, and where that point's closing evaluation fails too (a block with no Laplace
term once its search starts at its own end) it ends at the point before the step, with both reasons,
never converged (`FitRunContext::stop_at_accepted_point`, `lower_modes`).
A single-level fit with fewer subjects than Omega has free log-Cholesky coordinates is refused before
its first evaluation (`mantra-fit`'s `validate_population_size`; a proper inverse-Wishart prior on
every Omega coordinate lifts it, and so do the stages `asks_population_size` names). The declared way
on is an analysis request (issue #502, `FitConfig::allow_fewer_subjects_than_omega_coordinates`,
`--allow-fewer-subjects-than-omega-coordinates`): it removes that refusal and nothing else, the default
is byte-identical, and a fit that needed it carries a `fewer_subjects_than_omega_coordinates` line in
its boundary diagnostics, so its uncertainty is never qualified. The covariance pivot floor still
bounds the search. It is never set from a numerical failure, and a neural ODE with many random effects
on a few subjects (issue #500) is what it is for.
A plan with no estimated coordinate (every parameter held, as a simple hypothesis is; issue #382,
`mantra-fit`'s `no_estimated_coordinate.rs`, `estimated_coordinate_names` the one count, which
`information_criteria` reads too) is one evaluation under every marginal optimizer, single-level
and structured alike: converged at iteration 0 with no step and no metric, the line in
`fit_metric_provenance`, and `uncertainty_not_applicable` in place of a report. The default
uncertainty step is not run and is no failure (the bundle is `success`); an explicit request,
draws or dOFV is refused before the fit, and `estimate_parameter_uncertainty` refuses the fit by
name. A population search and the group LASSO refuse it by their own names, a segmented plan by
name, and every stage that steps or samples coordinates (all but the marginal fit and the
importance evaluation) before any work.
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
one optimum or two). The experimental `ess` (issue #418, Egea et al.'s enhanced scatter search as
pyscat implements it) recombines a reference set in biased hyper-rectangles and runs local fits
inside the search, each end point scored cold like any candidate; it ends on its budget, is always
polished and is never a default (catalog status `experimental`); on an occasion- or group-level
plan its local fits are that structure's own fitter's (#494). Its opt-in `cooperation` (issue #453, `global_search/cooperative.rs`) runs several `ess`
workers with declared distinct settings that exchange their best solutions and may take each
other's settings by saCeSS's rules (Penas et al. 2017), but at synchronization points fixed by
iteration count, never by arrival order; it is never called saCeSS, and a request without it is
byte-identical. Every draw is
keyed per `(seed, run, restart, generation, operator, index)`, results are bitwise thread-invariant,
and an independent NumPy oracle replays every update. `validation/global_start` is the evidence.
A trust-region step other than `rtr`'s own is declared, never chosen from a numerical failure
(issue #413, `docs/conventional-trust-region.md`): `FitConfig::trust_region_step = conventional`
takes Coleman and Li's interior step over a declared box of chart coordinates, in chart units, and
is named in the result's optimizer (`[trust_region=conventional]`); the default is `rtr`'s step,
byte-identical. A start outside the box is refused, never clipped. The step stops on the scaled
metric gradient norm, which vanishes at an optimum on a side, so a converged fit may sit at one:
an estimate within `1e-3` of its unit from a declared side is named `estimate_at_declared_bound`
and its uncertainty is not qualified, because the box, not the data, holds it. A matrix-free
Hessian too expensive to form whole, the intrinsic Hessian, a segmented plan and a mixture's
fitted class weights refuse it by name. `crates/mantra-fit/tests/conventional_trust_region_fit.rs`
and `validation/conventional_trust_region/oracle.py` are the evidence.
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
distribution library's `bernoulli` on the logit link, one of the normal-family error kinds
(`TbsErrorModel::{variance_expression, negative_log_density_expression}`) or the expression-built
`quasi_binomial_logit` (fractional responses, issue #338), fit by `rtr_core` in the expected
information with `FitConfig::default()`'s tolerances, reporting `spectrum_without_ridge` and model-based and
subject-clustered sandwich covariances (no ridge). The g-computation draws mediator histories with
`KeyedRng` streams that omit the level (common random numbers), accumulates `1 - prod (1 - q)`
analytically, and reports the Monte Carlo error apart from the statistical uncertainty (a subject
bootstrap, stratified, that refits the popPK model through `fit_with_optimizer` or keeps the imputed
exposures, resampling through `mantra_data::replication::{bootstrap_indices, resample_subjects}`, which a
project's bootstrap view also uses). Positivity is a support count tied to the simulated mediator strata per
level and interval; every failure stays in its stage's denominator; the report is thread-invariant.
Issue #338's follow-ups (`docs/agent-context/capabilities.md`, "Causal exposure-response") keep the rules:
every estimator is declared (`estimator.kind`) and named in the report, a result of one is never called an
estimate of another (the doubly robust estimators are never g-formula estimates, and the joint route's
`JointModelGFormula` is simulation from a fitted joint model, not a discrete-time fit), survival under a
competing event is what neither cause has taken and never `1 - risk`, censoring weights are estimated and
held with the report saying their error is not in the sandwich, the dropout tipping point is a range and
never a point claim, a constant level of a continuous exposure under a doubly robust estimator is refused as
an irregular estimand, and every new stochastic path (dynamic rules, dose-rule plan integrals, cross-fitting
folds, the joint route's latent draws) is keyed per draw and bitwise thread-invariant.
`validation/causal_er/` is the evidence (the paper's two scenarios from an independent NumPy process, its
eight comparators, an independent g-formula, gfoRmula on demand, the research gates and the coverage study);
`validation/causal_er/followups/` the follow-ups' (each arm against interventional truth with its
independent oracle and a wrong implementation beside it, lmtp on demand, and a continuous-time joint process
with a weak-PK arm and a grid-refinement arm).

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
and held correlations from each candidate's coordinates (#353). SIR's mode searches start cold;
`mode_search_start: fitted_modes` (#480) starts them at the fit's modes: a declared option, absent from every
document under the default, whose result can differ where a subject has several modes. The study design is `mantra-design`'s `mie_be`
(`mantra design-mie-be`): candidates simulated under declared truths, every study fitted and analysed by the
same kernel per uncertainty arm (each study's provider and kernel seeds derived from the design seed and its
replicate, `mie_be::replicate_seed`; reused seeds once gave every study the same SIR Monte Carlo error), type-I error and power with Clopper-Pearson intervals (unconditional, or with the unqualified studies declared out of the denominator, `gates.unqualified_studies`; SIR's own failed-evaluation allowance is its request's, default 1%, or `failed_evaluations: excluded`), a named
pre-fit identifiability screen, declared gates and a selection, resumable from an NDJSON checkpoint. No NCA
equivalence, posterior or regulatory claim. `validation/mie_bioequivalence/` is the evidence.

**Model averaging** (issue #322, `docs/model-averaging.md`, `mantra-averaging`, `mantra
average-models`) answers one target with every model of a frozen set.
- `fixed`, `aic_relative` and `bootstrap_selection` weights are three procedures. No weight or
  selection frequency is called a posterior model probability, and an interval at given weights is
  said to be conditional on them. Bootstrap selection refuses recorded parameter uncertainty, which
  its refits already carry.
- AIC weights need one named objective, one likelihood treatment and the same records: each fit's
  objective is evaluated again on the command's events, and one that does not come back is refused.
- Each model runs its own plan with its own effects. The models' distributions are mixed; no
  parameter, quantile, interval or decision is averaged.
- A candidate with weight and no result leaves the average `incomplete`. Renormalizing the
  survivors is a declared exploratory result, never qualified, its decision indeterminate.
- Draws and replicates are keyed by candidate, draw and virtual subject; results are bitwise
  thread-invariant.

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
  `bic`, which take the teacher as exact; and #378's opt-in `teacher_discrepancy_at_design`, which
  also scores each support, still fitted on the subjects alone, at design points inside the fitted
  ranges and reports the two scores apart), the same selection on bootstrap resamples of the units,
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

**Shortest-distance analyses** (issue #501, research, `docs/geometric-residuals.md`,
`mantra-geometric-residuals`, `mantra geometric-residuals`) are two estimands kept apart.
- The minimum-distance curve minimizes a sum of squared scaled distances. It is a loss with its own
  name, never a likelihood: no standard error, AIC, BIC, likelihood ratio or random effect, and every
  reader of a marginal fit refuses it.
- The `geometric_distance` likelihood divides by `Z(t)`, integrated over responses at the recorded
  time with a new nearest point at each. Dropping `Z`, using a tangent, or holding the foot are
  different laws, and each must fail the evidence.
- The foot is a diagnostic, never an imputed time, and no record's time changes. `T`, `S` and the
  interval are declared before the data are read and never estimated from them.
- A tie keeps its value and has no derivative; an unresolved search or curve is a named failure.
- Beside a tie the log density is sharply concave the wrong way in the random effects, so a
  `LaplaceContinuous` fit on a steep curve can follow one subject's nearly singular Hessian. The audit
  names it; quadrature on the prior-floored grid has no such dip, but the recorded study found it no
  more likely to converge there. Report such a fit as unconverged; never damp the block or drop it.
- A mode under this law is searched to `1e-8` (`geometric::mode_tolerance`), and no other plan's is.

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
