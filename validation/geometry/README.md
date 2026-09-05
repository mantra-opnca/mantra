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

The fixture contains one censored record. Its sampling time is retained under the
explicit uncensored continuous-outcome design approximation, its LLOQ is ignored,
and the report status is therefore `warning`. This is not an LLOQ-aware expected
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
  censoring diagnostic correctly does not fire for it, and its status is `ok`.
- `subject-score-outer-product`: the outer-product-of-gradients (OPG/sandwich)
  estimator, Σ_subject score·scoreᵀ. The fixture population has only two
  subjects against three fixed effects, so this operator is necessarily at
  most rank 2 — the checked-in report shows exactly two positive eigenvalues
  and a numerically-zero third, `factorization_status` correctly reports
  `not_positive_definite`, and the `information_rank_deficient` diagnostic
  fires. This is not a bug: it is the OPG estimator behaving exactly as it
  must whenever there are fewer subjects than fixed effects, and is shipped
  here as evidence rather than smoothed over.
- `monte-carlo-expected-fim`: the Monte Carlo expected Fisher information
  estimator, E_{Y ~ p(Y|θ)} [ score scoreᵀ ], computed over pseudo-random
  population replicates with deterministic seeding and explicit standard errors.
  Unlike OPG on a small N=2 sample, the expectation averages score outer products
  across multiple realizations of the population response, achieving full rank
  and positive definiteness (`spd_cholesky`).

