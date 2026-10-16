# Geometry fixtures

Expected information declares its log-positive chart, eta-zero expectation point,
and lack of random-effect marginalization. Property tests cover symmetry, positive
definiteness on informative designs, log-Cholesky round trips, and SPD-preserving
retractions.

The checked-in `oral_geometry_report.json` adds a deterministic eigenspectrum,
numerical and entropy effective rank, condition numbers, parameter loadings, and
additive subject/source-record contributions. Every canonical record remains in
the report: action and missing records have explicit zero direct contributions.

Weak-direction evidence includes both a fixed `0.1` radius in the declared
log-positive chart and a unit-information-distance probe with a `0.5` chart-radius
cap. Each plus/minus branch reports eta-zero prediction changes and the realized
`LaplaceContinuous` objective change; these are not presented as the expected
information operator itself.

Each probe also carries a `quadratic_check` (issue #47): the declared metric's own prediction
`1/2 eps^2 lambda`, the symmetric mean `(d+ + d-)/2` of the two realized changes (which cancels the
first-order term exactly) and its ratio to the prediction, plus whether the declared information is the
curvature of the scored objective at all. Only for an observed-Hessian kind is a ratio near 1 expected;
for an expected-information, Gauss-Newton or score kind it measures how far that metric is from the
objective's own curvature. An opt-in `profile_probes` request re-optimizes every other coordinate along
each weak direction (see `validation/weak_direction_probes/`).

The fixture contains one censored record. Its sampling time is retained under the
explicit uncensored continuous-outcome design approximation, its LLOQ is ignored,
and the report status is therefore `warning` (see the table below). This is not an LLOQ-aware expected
information calculation.

## The other four declared operators

Four more `oral.geometry-request.*.json` fixtures run the same oral model and
event fixture through the remaining `InformationKind` variants, each producing
its own `oral_geometry_report.*.json` with distinct `expectation` and
`random_effect_treatment` declarations (AGENTS.md invariant 1 — no report ever
just says "the FIM"):

- `conditional-gauss-newton`: the same Fisher-weighted-Jacobian construction as
  the eta=0 kind, but at each subject's own conditional mode. Also emits the
  `censoring_ignored_design_approximation` diagnostic, since it shares the
  eta=0 kind's Fisher-weight approximation to the censored likelihood.
- `population-observed-hessian`: the finite-difference Hessian of the
  population `LaplaceContinuous` objective. Unlike the two weighted-Jacobian
  kinds, it differentiates the *true* censored (BLQ/M3) likelihood, so the
  censoring diagnostic correctly does not fire for it (see the table below).
- `subject-score-outer-product`: the outer-product-of-gradients (OPG/sandwich)
  estimator, Σ_subject score·scoreᵀ. The fixture population has fewer
  subjects than fixed effects, so this operator is necessarily rank deficient —
  the table below gives the subject count, coordinate count and numerical rank
  of the checked-in report, whose `factorization_status` correctly reports
  `not_positive_definite` and whose `information_rank_deficient` diagnostic
  fires. This is not a bug: it is the OPG estimator behaving exactly as it
  must whenever there are fewer subjects than fixed effects, and is shipped
  here as evidence rather than smoothed over.
- `monte-carlo-expected-fim`: the Monte Carlo expected Fisher information
  estimator, E_{Y ~ p(Y|θ)} [ score scoreᵀ ], computed over pseudo-random
  population replicates with deterministic seeding and explicit standard errors.
  Unlike OPG on a small sample, the expectation averages score outer products
  across multiple realizations of the population response, achieving full rank
  and positive definiteness (`spd_cholesky`; see the table below).

The six checked-in oral reports, as they stand:

<!-- operators:start -->
| Operator | Status | Factorization | Subjects | Coordinates | Numerical rank | Negative eigenvalues | Diagnostics |
|---|---|---|---:|---:|---:|---:|---|
| expected information at eta = 0 (`oral.geometry-request.json`) | `warning` | `spd_cholesky` | 2 | 3 | 3 | 0 | `censoring_ignored_design_approximation` |
| `conditional-gauss-newton` | `warning` | `spd_cholesky` | 2 | 3 | 3 | 0 | `censoring_ignored_design_approximation` |
| `population-observed-hessian` | `ok` | `spd_cholesky` | 2 | 3 | 3 | 0 | none |
| `population-laplace-nll-observed-hessian` | `failed` | `not_positive_definite` | 2 | 11 | 9 | 2 | `information_materially_indefinite`, `information_distance_probe_capped` |
| `subject-score-outer-product` | `not_identifiable` | `not_positive_definite` | 2 | 3 | 2 | 1 | `information_rank_deficient`, `information_distance_probe_capped` |
| `monte-carlo-expected-fim` | `ok` | `spd_cholesky` | 0 | 3 | 3 | 0 | none |
<!-- operators:end -->

## The theta-block chart (issue #258)

`population_conditional_nll_observed_hessian`, `population_laplace_nll_observed_hessian`
and `population_mixture_laplace_nll_observed_hessian` are operators over the whole
theta vector, not the fixed effects alone: free fixed effects, then residual
parameters, then Omega log-Cholesky coordinates (`theta_parameter_names`). They
previously ran on the p-coordinate fixed-effect chart and failed the dimension
guard (more operator parameters than chart coordinates).
`analyze_geometry` now probes them on a theta chart that moves each block in its own
chart (`with_free_fixed_coordinates`, `with_free_residual_log_coordinates`, the Omega
log-Cholesky retraction), so weak-direction probes perturb fixed, residual and
covariance coordinates together. Pi/Rho/Sigma-group coordinates are not part of the
chart; those kinds are rejected on occasion/group plans before this point. Fitted
mixture weights are (issue #260, below).

A `population_mixture` plan has no single prediction at latent = 0, so each probe
prediction is reported once per declared class, tagged `mixture_class`
(`probe_predictions_are_per_mixture_class`), and `objective_change` is the
class-marginalized Laplace objective. Plans without a mixture omit the field.

Issue #260 settled what that means on a mixture, with evidence in
[`../mixture_geometry`](../mixture_geometry): the per-class prediction stays the probe
prediction (a posterior-weighted one mixes the model's response with class
reassignment); the Omega segment is the plan's own covariance, which a class that
declares a `random_effect_covariance_overrides` entry never uses
(`mixture_class_omega_overridden`, or `mixture_omega_coordinates_inert` when every
class overrides — and the operator's Omega rows now agree with the objective, which
they did not before); a `MixtureWeights::Fit` plan carries the weights as trailing
additive-log-ratio coordinates (`mixture_weights_are_chart_coordinates`; `Fixed` weights
are held, `mixture_weights_held_not_coordinates`); and `mixture_class_contributions`
splits the theta block into per-class shares that sum to it.

<!-- laplace-hessian:start -->
`oral.geometry-request.population-laplace-nll-observed-hessian.json` runs the exact
Laplace observed Hessian on the oral fixture (11 coordinates).
`oral_geometry_report.population_laplace_nll_observed_hessian.json` is shipped as
evidence rather than smoothed over: the fixture's parameters are not a fitted optimum
and the population has 2 subjects, so this observed Hessian has 2 negative
eigenvalues (`-0.110`, `-0.605`), the report status is `failed`
(`information_materially_indefinite`), and the weak-direction probe along the most negative direction (eigenvalue `-0.605`) shows the objective is not at a minimum: at `fixed_chart_radius` the branch with sign +1 lowers the objective (`objective_change` = -0.147); at `unit_information_distance` the branch with sign +1 lowers the objective (`objective_change` = -0.658). Curvature and
geodesics are still rejected for every observed-Hessian kind.
<!-- laplace-hessian:end -->
