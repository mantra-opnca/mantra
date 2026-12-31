# Identifiability assessment (issue #61)

`mantra identifiability MODEL EVENTS --request REQUEST [--fit-report FIT] [--held-request HELD] [--threads N] [--output F]`
asks what a declared, **named** local information operator can say about a model and an event
design. It is a G1 research deliverable: it classifies, attributes and probes; it does not own an
information algorithm, and it never emits an unqualified "identifiable".

| artifact | schema |
|---|---|
| request | `mantra.identifiability-request/v1alpha2` |
| report | `mantra.identifiability-report/v1alpha1` |

The library entry points are `mantra_identifiability::assess` (pre-fit, or a fitted plan without a
start) and `assess_post_fit` (fitted plan plus the package's own starting plan). Both consume a
compiled `ExecutableModelPlan`; the CLI compiles it (`compile_checked`, or
`mantra_fit::compile_fitted_plan` for `--fit-report`). The request is separate from the model, the
event document and `RuntimePolicy`. `--held-request` takes the same held-parameter request a fit
does and holds it in the assessed plan (issue #216), so the operator's coordinates are the ones the
fit estimates: a reference value held by convention is not reported as a null of the design. In R it is `mantra_identifiability(model, events, request =,
fit_report =)`, which runs this command in process (issue #43); a fit result from `mantra_fit()`
can be passed as `fit_report` directly.

## Claims

| Report state | What MANTRA claims |
|---|---|
| `locally_unidentifiable_under_design` | The operator has a resolved null subspace at every tested point (a single tested point counts) for this model and design. The report gives null *combinations*, not a list of unidentifiable names. |
| `weakly_informed_under_design` | A direction is above the null cutoff but below the weak cutoff, or the null/weak classification is unstable over the point audit (for example, rank loss at one special point only). |
| `locally_identified_at_tested_points` | Full numerical rank at every tested point under the declared operator and chart. **Not** global uniqueness, structural identifiability or finite-sample precision. |
| `candidate_global_ambiguity` | The bounded probe found a verified, materially separated alternative whose predictions are equivalent at the design. Numerical evidence, not a proof that all alternatives were found. |
| `indeterminate` | Failed subjects, a Monte Carlo interval that straddles a cutoff, an unsupported or approximated treatment, non-minimal curvature of an observed Hessian, a probe that could not run, or an evaluation error. |

"Structurally identifiable" is reserved for a method with a continuous noise-free input/output
theorem. That question has its own command, `mantra structural-identifiability`
([`structural-identifiability.md`](structural-identifiability.md)), whose report is separate from
this one; nothing here states it. Rank is invariant under a smooth non-singular reparameterization;
eigenvalues, condition numbers, loadings and the weak cutoff are chart- and scale-dependent and are
reported in the declared chart.

## Operators

Every request names its operator; nothing is defaulted.

| `operator.kind` | Information kind | Notes |
|---|---|---|
| `eta_zero_expected_fim` | `IndividualExpectedFimAtEtaZero` | Fixed-effect expected FIM at eta = 0 (eta-only plans). Additive per record, so endpoint/record-state/subject/time-window attribution is exact. |
| `event_time_expected_information` | `EventTimeExpectedInformationAtEtaZero` | The expected information of a `time_to_event` endpoint's event time given eta = 0 (issue #57): an integral over when the event comes, so a subject still event-free at the end of follow-up is part of the expectation, not a censored record. Refused for the gap clock and the origin entry law. |
| `latent_zero_expected_fim` | `FixedEffectExpectedFimAtLatentZero` | The occasion/group-aware analogue. |
| `monte_carlo_expected_fim` | `MonteCarloExpectedFim` | Stochastic; `samples`, `seed` and the interval rule are declared and reported. |
| `laplace_expected_score_information` | `LaplaceExpectedScoreInformation` | Pre-fit, over every free coordinate together (issue #216): `sum_s (1/R) sum_r s s^T`, `s` the exact `laplace_nll` score of `virtual_subjects` virtual subjects simulated per template subject under `seed`, scaled to unit diagonal (a coordinate with no information is a zero row, so a null). It sees a null that mixes a variance component with a residual parameter or a fixed effect, which the separately named blocks cannot (a random intercept and slope measured at two times: `validation/covariate_trajectories`). Each direction's interval is `interval_half_width_se` delta-method standard errors, grouped by template subject; a virtual subject that fails, or whose conditional Hessian is below `conditional_hessian_flag_below` (default `0`, none), makes the point `indeterminate`, and fewer virtual subjects than coordinates is incomplete. Not additive per record, so no attribution. |
| `omega_expected_information`, `residual_expected_information` | the log-Cholesky / log-positive blocks | Separately named blocks, never one unlabeled matrix. Neither sees a null that mixes its block with another. |
| `laplace_observed_hessian` | `PopulationLaplaceNllObservedHessian` | Post-fit. `block` is `full_theta` (every free coordinate) or `fixed_effect_block` (a principal submatrix, **not** the Schur-complement marginal information). |
| `adaptive_gauss_hermite_observed_hessian` | `PopulationAgqNllObservedHessian` | Post-fit (issue #252). The exact observed Hessian of the adaptive Gauss-Hermite objective the request's `marginal_approximation` declares; `block` as for `laplace_observed_hessian`. The directional probes then slice that objective, and an adaptive fit result may anchor only a request that declares its node count. Not positive semidefinite by construction. |
| `conditional_gauss_newton`, `score_outer_product` | the corresponding kinds | Post-fit alternatives keep their own names. `score_outer_product` sums the subjects' Laplace scores and is rejected under an adaptive declaration. |

Thresholds resolve as `tau = max(absolute, relative x lambda_max)` for `null` and for `weak`
(defaults `1e-10` and `1e-4` relative). They are calibration choices, and the resolved absolute
cutoffs are echoed in each point's spectrum. For a positive-semidefinite operator a materially
negative eigenvalue is a numerical failure; for an observed Hessian it means the point is not a
local minimum along that direction, and the direction is left unclassified, never rounded into the
null. A Monte Carlo eigenvalue is classified only when its delta-method interval lies wholly on one
side of every cutoff.

Whatever the operator, a model with a FREM trajectory that declares both a structural and a
covariance pathway gets the check a fit runs before it starts (`docs/frem.md`, "The overlap
check") at the anchor point, in the report's `pathway_overlap`; a null there makes the report
`locally_unidentifiable_under_design` with the diagnostic `trajectory_pathways_not_separable`.

## Events and treatments

Pre-fit mode reads the event document as a **design**: dose/reset/series/covariate events drive
execution, observation times and endpoints select readouts, realized values are never read, and
missing and excluded records contribute exactly zero information but are counted per state. A
censored record is refused (`indeterminate`) unless the request says
`censoring: treat_as_observed_design_approximation`. An endpoint whose likelihood has no Fisher
weight (`monte_carlo_score`, `exact_subject_law` or `unsupported`) makes the closed-form operator
`unsupported`; a plain custom likelihood with no `fisher_weight` is flagged rather than silently
weighted 1.

## Point audit and the alternative-solution probe

`evaluation_points` may list the anchor, explicit coordinate overrides and a seeded Sobol'
ensemble inside a chart box. Subspaces are compared across points by **principal angles** (not
eigenvector signs): a class is `persistent`, `point_specific` or `unstable`.

`ambiguity_probe` compares eta-zero predictions at the supplied design: from seeded Sobol' starts at
least `min_separation` from the anchor it minimizes the RMS standardized discrepancy
(declared residual SD at the reference prediction), clusters converged points, re-evaluates each
cluster on a dense time grid the search never saw, and checks the straight chart segment back to the
anchor, so a **discrete** alternative (flip-flop) is told apart from a **continuous null valley**
(`connected_continuum`, already a local rank deficiency). Starts that are too close, collapse back
to the reference, stall elsewhere or fail are all counted. `inner_solver` picks the minimizer each start runs: `bfgs` (default) or `levenberg_marquardt`
(damped Gauss-Newton on the standardized residual vector). The report records every drawn start with
its outcome, final RMS, final gradient and stall reason; a start that stops outside the equivalence
region at a stationary point (gradient below `1e-6 max(1, D^2)`) is `stationary_non_equivalent`, a
local minimum of the discrepancy, and is not counted as non-converged. Coordinate with #65: it reuses its
`ScrambledSobol` and `minimize`, and is not a general parameter-space scanner.

## Post-fit

With `mode: post_fit` and `--fit-report`, the fitted plan is `compile_fitted_plan` (held
parameters, covariates and occasion rules re-applied) and the report adds a `post_fit` section:
the displacement of every fixed effect from the package's start; boundary runs (a declared factor
on a log-like chart, or a margin of a bounded interval) **flagged only when** the displacement's
squared fraction in the null/weak subspace reaches a declared threshold (bound contact alone is not
proof); the expected design at the start and at the fitted values beside the fitted-point operator
(disagreement is information, not an implementation error); endpoint attribution from the expected
information at the fitted point projected onto the fixed-effect shadow of the fitted subspaces (the
observed Hessian has no additive per-record decomposition of its own); and an optional directional
objective probe, a *slice* at the fitted values of everything else, not a profile. A local Hessian
never claims to exclude global ambiguity.

`random_effect_flags` (any mode) names a random effect that acts, per the model's own
individual-parameter expressions, on a fixed effect that lies mostly in the null/weak subspace: its
variance is then not identified separately from that location (the #249 ridge).

## Limits

* The probe and the post-fit operators support eta-only plans; occasion/group plans support only
  `latent_zero_expected_fim`, which honours held fixed effects, subject covariates and the caller's
  `generic_ode` solver policy. The occasion engine binds each subject's own covariates itself, so a
  covariate-reading occasion, group + occasion or group-chain plan is scored per member at both the
  latent-zero and the conditional-mode screen (issue #262).
* The probe is a bounded multi-start search. Its recall is measured on two models with a
  closed-form partner (`validation/identifiability_design/README.md`), not guaranteed; some starts
  stall in long curved valleys under either inner solver and are reported with their reason.
* The fitted-point attribution is expected-design attribution, stated as such in the report.
* The directional probe is a slice; use `mantra explore` for profiles.

Evidence: [`validation/identifiability_design/`](../validation/identifiability_design/README.md).
