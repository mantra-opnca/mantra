# Occasion-aware (IOV) parameter uncertainty (issue #52 Stage 4)

Closes the last item Gate B named as planned-but-not-attempted
(`validation/iov_fitting/README.md` §4): parameter uncertainty reporting for a model with an
occasion-level random-effect block. Before this round, `mantra fit-occasion` could not estimate
uncertainty at all — `PopulationMetricField`/`estimate_parameter_uncertainty` (the eta-only path's
metric/report machinery) have no occasion-aware counterpart, so the CLI required
`--acknowledge-no-uncertainty` to proceed.

## What this round built

- `OccasionMetricField` (`crates/mantra-fit/src/geometric_uncertainty_occasion.rs`) — a new sibling
  of `PopulationMetricField`, on the chart `[fixed_log; omega_log_cholesky; pi_log_cholesky;
  residual_log]` (`JointCoordinates`'s own order, matching the occasion fitter's own permutation).
  Its metric is a blockwise expected-information assembly built on
  `mantra_information::occasion_expected_information_blocks_cached` — **dense** (cross-information
  included) among Omega, Pi, and residual, unlike `crate::occasion_fit::assemble_occasion_metric`'s
  own block-diagonal metric. That function stays block-diagonal because its only consumer (the
  trust-region fitter) always accepts steps against the exact objective, so an imperfect metric
  only costs iterations; a reported *uncertainty* covariance has no such downstream correction, so
  this round includes the already-measured (~11% of `sqrt(omega·pi)`,
  `occasion_information::tests::omega_pi_cross_information_relative_magnitude`) cross terms rather
  than silently dropping them. An occasion-aware analog of the eta-only path's
  `ObservedLaplaceHessian` metric kind is out of scope: the occasion population closure's Hessian
  deliberately excludes the Laplace log-determinant's curvature (Research Question A,
  `validation/occasion_logdet_backend_spike/README.md`, still open), so there is no dense
  observed-information primitive to build an occasion analog from without new AD infrastructure.
- `estimate_occasion_parameter_uncertainty`/`OccasionParameterUncertaintyReport`
  (`crates/mantra-fit/src/occasion_uncertainty.rs`) — the occasion-aware sibling of
  `estimate_parameter_uncertainty`/`ParameterUncertaintyReport`, reusing every purely numeric
  helper (ridge escalation shape aside) from `uncertainty.rs` verbatim.
- `mantra fit-occasion` now estimates uncertainty by default (the same `--uncertainty-request`/
  `--uncertainty-draws`/`--uncertainty-d-ofv`/`--no-uncertainty` flags `mantra fit` has), replacing
  the old `--acknowledge-no-uncertainty` requirement.

## Evidence

**Unit-level (every commit):** `occasion_uncertainty::tests::round_trip_estimates_dense_uncertainty_with_draws_and_d_ofv`
fits an IOV fixture, estimates uncertainty with draws and dOFV enabled, and checks the report
qualifies and the dense Omega x Pi cross term survives into the reported metric (nonzero,
symmetric) — the property distinguishing this from the fitter's own block-diagonal metric.
`geometric_uncertainty_occasion::tests` separately checks the metric's block placement (dense among
omega/pi/residual, block-diagonal against fixed) and that the natural/coordinate map round-trips
with a Jacobian matching central differences.

**Independent Monte Carlo cross-check (`just iov-uncertainty-spike`,
`crates/mantra-fit/examples/occasion_uncertainty_monte_carlo.rs`):** the one-compartment IV-bolus
IOV fixture (`CL_i = CL·exp(η_CL + κ_CL)`, truth `CL 4, V 20, ω² 0.09, π² 0.04, σ 0.2`), 8 subjects
× 2 occasions, held fixed across replicates. 300 independent replicate cohorts are simulated at the
truth with fresh `N(0, ω²)`/`N(0, π²)` latent draws and fresh `N(0, σ²)` observation noise per
replicate (`KeyedRng`, seeded and reproducible), each refit from the same perturbed start
(`CL 3, V 24, ω² 0.04, π² 0.01, σ 0.4`). Every replicate's outcome — converged, non-converged, or
errored — is counted and reported; none are silently dropped. The empirical covariance of the
converged replicates' fitted natural values is compared against two analytic covariances computed
once at the truth on the shared design: the dense metric this round built, and a block-diagonal
comparator (same blocks, cross terms zeroed) — both pushed to the natural scale by the same
first-order Jacobian delta method the production report uses.

**Result (300 replicates, seed 20260917): 239 converged, 61 non-converged, 0 errored.**
`V`, `omega_variance`, `pi_variance`, and `SIGMA_ADD` all calibrate close to 1
(empirical/analytic SD ratio 0.89–1.06 for both the dense and block-diagonal comparators); which
comparator calibrates marginally closer varies by parameter and is close either way (mean
`|ratio - 1]` across those four parameters: dense ≈0.06, block-diagonal ≈0.06) — reported as
measured, not asserted in a specific direction, mirroring how
`omega_pi_cross_information_relative_magnitude` itself only reports the cross term's magnitude
rather than asserting how large it "should" be.

**`CL`'s empirical/analytic SD ratio is ≈5, for both comparators identically** (the fixed block
never carries a cross term against anything in either comparator, so the two are exactly equal for
`CL`). This is not a defect in this round's dense-metric change — `V` shares the same fixed-block
treatment and calibrates fine — but a separate, expected consequence of
`occasion_fixed_information_at_zero`'s own declared approximation (fixed-effect information
evaluated at `latent = 0`, mirroring `expected_fim_eta_zero`'s own eta-only precedent): at `n = 8`
subjects, a lognormal-multiplicative random effect on `CL` (both `ω` and `π`, `ω² + π² = 0.13`)
contributes real finite-sample averaging noise to the fixed-effect estimate that a Gauss-Newton
sensitivity evaluated at the population-typical individual does not capture. Left as a known,
reported limitation of the shared `..._at_zero` fixed-block convention (not new to this round, not
specific to the occasion-aware path, and not something the dense-vs-block-diagonal question this
round investigated could fix), not attempted here.

## Reproducing

```sh
just iov-uncertainty-spike
```

Regenerates `reports/occasion_uncertainty_monte_carlo.json` (the full replicate-by-replicate
record and per-parameter SD comparison), and the checked-in schema fixtures
`fixtures/occasion.uncertainty-request.json`/`reports/occasion_uncertainty_round_trip.json`
(`validation/scripts/verify_iov_uncertainty.py` checks the invariants above).
