# Occasion-aware (IOV) parameter uncertainty (issue #52 Stage 4)

Parameter uncertainty reporting for a model with an occasion-level random-effect block, the last
item Gate B named as planned ([`../iov_fitting`](../iov_fitting/README.md) §4).
`PopulationMetricField`/`estimate_parameter_uncertainty` (the eta-only path's metric/report
machinery) have no occasion-aware counterpart, so `mantra fit-occasion` once required
`--acknowledge-no-uncertainty`; the occasion fit (since issue #185, `mantra fit` on an
occasion-level plan) now estimates uncertainty through the siblings below.

## What was built

- `OccasionMetricField` (`crates/mantra-fit/src/geometric_uncertainty_occasion.rs`) — a new sibling
  of `PopulationMetricField`, on the chart `[fixed_log; omega_log_cholesky; pi_log_cholesky;
  residual_log]` (`JointCoordinates`'s own order, matching the occasion fitter's own permutation).
  Its metric is a blockwise expected-information assembly built on
  `mantra_information::occasion_expected_information_blocks_cached` — **dense** (cross-information
  included) among Omega, Pi, and residual, unlike `crate::occasion_fit::assemble_occasion_metric`'s
  own block-diagonal metric. That function stays block-diagonal because its only consumer (the
  trust-region fitter) always accepts steps against the exact objective, so an imperfect metric
  only costs iterations; a reported *uncertainty* covariance has no such downstream correction, so
  the reported covariance includes the cross terms
  (`occasion_information::tests::omega_pi_cross_information_relative_magnitude` prints their size
  relative to `sqrt(omega·pi)`; no report holds it) rather than silently dropping them. An occasion-aware analog of the eta-only path's
  `ObservedLaplaceHessian` metric kind is out of scope: the occasion population closure's Hessian
  deliberately excludes the Laplace log-determinant's curvature (Research Question A,
  [`../occasion_logdet_backend_spike`](../occasion_logdet_backend_spike/README.md), still open), so there is no dense
  observed-information primitive to build an occasion analog from without new AD infrastructure.
- `estimate_occasion_parameter_uncertainty`/`OccasionParameterUncertaintyReport`
  (`crates/mantra-fit/src/occasion_uncertainty.rs`) — the occasion-aware sibling of
  `estimate_parameter_uncertainty`/`ParameterUncertaintyReport`, reusing every purely numeric
  helper (ridge escalation shape aside) from `uncertainty.rs` verbatim.
- The occasion fit now estimates uncertainty by default (the same `--uncertainty-request`/
  `--uncertainty-draws`/`--uncertainty-d-ofv`/`--no-uncertainty` flags as every `mantra fit`),
  replacing the old `--acknowledge-no-uncertainty` requirement.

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
IOV fixture (`CL_i = CL·exp(η_CL + κ_CL)`) on a design held fixed across replicates. Independent
replicate cohorts are simulated at the truth with fresh `N(0, ω²)`/`N(0, π²)` latent draws and fresh
`N(0, σ²)` observation noise per replicate (`KeyedRng`, seeded and reproducible), each refit from the
same perturbed start. Every replicate's outcome — converged, non-converged, or
errored — is counted and reported; none are silently dropped. The empirical covariance of the
converged replicates' fitted natural values is compared against two analytic covariances computed
once at the truth on the shared design: the dense metric above, and a block-diagonal
comparator (same blocks, cross terms zeroed) — both pushed to the natural scale by the same
first-order Jacobian delta method the production report uses.

<!-- monte-carlo:start -->
Design: 8 subjects x 2 occasions; truth `CL 4, SIGMA_ADD 0.2, V 20, omega_variance 0.09, pi_variance 0.04`; start `CL 3, SIGMA_ADD 0.4, V 24, omega_variance 0.04, pi_variance 0.01`.

**Result (300 replicates, seed 20260917): 298 converged, 2 non-converged, 0 errored.**

| parameter | empirical SD | dense SD | empirical / dense | block-diagonal SD | empirical / block-diagonal |
|---|--:|--:|--:|--:|--:|
| `CL` | 0.500 | 0.0868 | 5.760 | 0.0868 | 5.760 |
| `V` | 0.333 | 0.321 | 1.039 | 0.321 | 1.039 |
| `omega_variance` | 0.0581 | 0.0578 | 1.005 | 0.0566 | 1.027 |
| `pi_variance` | 0.0217 | 0.0238 | 0.915 | 0.0232 | 0.938 |
| `SIGMA_ADD` | 0.0257 | 0.0250 | 1.029 | 0.0249 | 1.032 |

`CL`, `V`, `omega_variance`, `pi_variance`, `SIGMA_ADD` calibrate close to 1 (empirical/analytic SD ratio 0.92–5.76 over both comparators); which comparator is closer varies by parameter and is close either way (mean `abs(ratio - 1)` over those 5 parameters: dense 0.984, block-diagonal 0.984).
<!-- monte-carlo:end -->

Which comparator calibrates closer is reported as measured, not asserted in a specific direction,
mirroring how `omega_pi_cross_information_relative_magnitude` itself only reports the cross term's
magnitude rather than asserting how large it "should" be.

<!-- cl-ratio:start -->
**`CL`'s empirical/analytic SD ratio is 5.76, for both comparators identically.** Before issue #330 it was 5.76 (dense analytic SD 0.0868 against an empirical SD of 0.500; `reports/occasion_uncertainty_monte_carlo_4f3bc5ca.json`).
<!-- cl-ratio:end -->

The fixed block never carries a cross term against anything in either comparator, so the two are
exactly equal for `CL`. It is the linearized marginal law's information at each subject's joint
conditional mode, `dmu^T V^-1 dmu` with the `V` the Omega, Pi and residual blocks read
(`OccasionExpectedInformationBlocks::fixed_linearized_marginal`, issue #330), and the production
`OccasionMetricField` reads the same block. Until issue #330 it was `J^T R^-1 J` at `latent = 0`
(`occasion_fixed_information_at_zero`), the information conditional on the random effects: with a
lognormal-multiplicative effect on `CL` (both `omega` and `pi`) the report treated every
subject's and occasion's effect as known, which is the earlier ratio quoted above, at any subject count.
The fit's own metric still reads that block (`FixedEffectMetric`), an optimization device rather
than a reported uncertainty. A bound that reads no MANTRA code holds the new block
(`occasion_information`'s `the_linearized_marginal_fixed_block_is_bounded_by_the_random_effects_variance`:
on `CL`'s log chart at most `N / (omega + pi / K)`).

## Reproducing

```sh
just iov-uncertainty-spike
```

Regenerates `reports/occasion_uncertainty_monte_carlo.json` (the full replicate-by-replicate
record and per-parameter SD comparison), and the checked-in schema fixtures
`fixtures/occasion.uncertainty-request.json`/`reports/occasion_uncertainty_round_trip.json`
(`validation/scripts/verify_iov_uncertainty.py` checks the invariants above);
`python3 validation/scripts/render_iov_uncertainty.py .` renders the design, the result and the
ratios above from the report.

## History

- d6ba6f1b (2026-09-17): the first run, 239 of 300 replicates converged (61 non-converged), SD
  ratios 0.89–1.06 outside `CL` and `CL` about 5; superseded by the rerun at 4f3bc5ca rendered
  above; see git history at d6ba6f1b.
