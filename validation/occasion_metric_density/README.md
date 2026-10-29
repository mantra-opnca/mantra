# The occasion fit's metric density (issue #185)

The occasion fit (`mantra fit` on a plan with an occasion-level block, `rtr[occasion; ...]`) steps
in a Riemannian trust region whose metric is the expected information of its chart coordinates,
`[fixed; omega; pi; rho; residual]`. Its expected-information assembly
(`mantra_information::occasion_expected_information_blocks_cached`) computes every block among the
covariance and residual coordinates, the six cross blocks included. Until issue #185 the metric
kept only the diagonal blocks.

Issue #185 adds `--occasion-metric dense` (`OccasionMetricDensity::Dense`): the fixed block, and
one dense block over `[omega; pi; rho; residual]` with all six cross blocks, placed after each
diagonal block's uninformed coordinates are lifted and before a population prior and the ridge
(`crates/mantra-fit/src/occasion_fit.rs`, `assemble_occasion_metric`; the placement is tested
against a hand-assembled matrix). The metric shapes the trust region's path, never the fitted
point, since every step is accepted against the exact `LaplaceContinuous` objective. So the
question is cost and reach, not the estimand.

Neither density has a block between the fixed effects and a covariance coordinate: the expected
information at `latent = 0` has none. The kappa transform study names that missing fixed x Pi
block as the untested suspect for the ridge its declared SHASH fit crawls along
(`validation/random_effect_transforms/kappa/README.md`, section 4), which a dense covariance block
alone cannot supply.

A plan whose metric is a Monte Carlo score outer product (a hidden-Markov likelihood) keeps only
its diagonal blocks, and `dense` is refused there by name.

## The rule, written before the run

`preregistration.json` lists the fixtures, each fit's iteration budget, the thread count and the
rule. Dense becomes the default only if all four hold:

1. on every fixture where both densities converge, the objectives agree within `1e-3`;
2. on every such fixture, dense takes at most `1.10` times block-diagonal's iterations;
3. dense converges on every fixture where block-diagonal converges;
4. dense either takes less total wall time over the fixtures where both converge, or converges the
   declared SHASH fixture where block-diagonal does not.

Otherwise block-diagonal stays the default.

The fixtures are the occasion-level formulation fixture, the lumped-eta study's `initial_occasion`
start (50 subjects), the nested study's period-recovery fixture (Rho and its cross blocks), and
the kappa transform study's identity, declared SHASH and declared Tukey g-and-h fits. Issue #185's
K = 181 occasion fit is added to the table when it runs (`validation/iov_fitting/README.md`).

## Outcome

<!-- stamp:start -->
Computed at `20c53af225` (clean tree), 4 threads, one fit at a time.
<!-- stamp:end -->

<!-- outcome:start -->
**Decision: `block-diagonal`** is the default occasion metric under the preregistered rule (5 of 6 fixtures converged under both).
<!-- outcome:end -->

<!-- gates:start -->
| condition | outcome | rows |
|---|---|---|
| 1. objectives agree within 0.001 | pass | `iov_lumped_initial_occasion` +2.61e-06; `period_recovery` -2.87e-08; `kappa_identity` -3.31e-06; `kappa_declared_shash` +3.87e-05; `kappa_declared_tukey_g_h` +1.01e-06 |
| 2. dense iterations at most 1.1x | **fail** | `iov_lumped_initial_occasion` 0.83; `period_recovery` 0.62; `kappa_identity` 0.94; `kappa_declared_shash` 2.67; `kappa_declared_tukey_g_h` 1.65 |
| 3. dense converges wherever block-diagonal does | pass | no fixture lost |
| 4. less wall time, or SHASH converges only under dense | **fail** | wall 7.9 s dense vs 4.7 s block-diagonal where both converge; SHASH not gained |
<!-- gates:end -->

## Every fit

<!-- runs:start -->
| fixture | metric | converged | iterations | objective | final gradient norm | objective evaluations | inner Newton iterations | wall (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `iov_formulation` | block-diagonal | **no** | 300 | 3.331494548 | 6.02e+04 | 301 | 2051 | 2.7 |
| `iov_formulation` | dense | **no** | 68 | 2.931230651 | 3.73e+04 | 69 | 588 | 0.5 |
| `iov_lumped_initial_occasion` | block-diagonal | yes | 12 | 213.2527775 | 8.15e-08 | 13 | 2280 | 0.1 |
| `iov_lumped_initial_occasion` | dense | yes | 10 | 213.2527801 | 2.4e-06 | 11 | 2031 | 0.1 |
| `period_recovery` | block-diagonal | yes | 32 | 18.34097358 | 6.4e-06 | 33 | 869 | 0.1 |
| `period_recovery` | dense | yes | 20 | 18.34097355 | 2.59e-06 | 21 | 569 | 0.1 |
| `kappa_identity` | block-diagonal | yes | 17 | -930.8429005 | 6.75e-07 | 18 | 14360 | 0.8 |
| `kappa_identity` | dense | yes | 16 | -930.8429038 | 2.19e-07 | 17 | 13476 | 0.8 |
| `kappa_declared_shash` | block-diagonal | yes | 39 | -975.6813696 | 6.84e-06 | 40 | 29717 | 2.3 |
| `kappa_declared_shash` | dense | yes | 104 | -975.6813309 | 0.000127 | 105 | 51511 | 4.8 |
| `kappa_declared_tukey_g_h` | block-diagonal | yes | 23 | -975.5673276 | 1.43e-06 | 24 | 20579 | 1.5 |
| `kappa_declared_tukey_g_h` | dense | yes | 38 | -975.5673266 | 2.51e-06 | 39 | 31034 | 2.2 |
<!-- runs:end -->

![Gradient norm by iteration, block-diagonal and dense, per fixture](assets/occasion-metric-density.svg)

Dense takes fewer iterations on the lumped-eta start, the period-recovery fixture and the kappa
identity fit, and more on the two transformed-kappa fits, where the shape parameters are fixed
effects the metric couples to nothing. On the declared SHASH fit its gradient levels off near
`1e-4` and the fit ends there (the final gradient norm column), where block-diagonal reaches the
gradient tolerance in 39 iterations.

The `iov_formulation` fixture is the repository's three-subject occasion fixture. Under both
metrics its trust region collapsed (radius near `1e-12`) with the gradient still large and one
subject's conditional Hessian flagged as nearly singular against its prior, so neither fit
converged, and the rule leaves it out. Dense stopped there at a lower objective than
block-diagonal's 300 iterations reached; with three subjects that is not evidence either way.

The declared SHASH fit converges under the block-diagonal metric in this run. An earlier,
unstamped run of the kappa study recorded it not converging in 500 iterations; that study's rerun
at the same revision (`just validation-kappa-transforms`) converges in 39 too.

## Reproduce

```sh
just on-demand occasion-metric-density
```

`validation/scripts/occasion_metric_density.py` runs the fits and applies the rule;
`validation/scripts/render_occasion_metric_density.py` renders this page and fails unless the
report is stamped at a clean tree, covers the preregistered fixtures, and its decision is the
rule's.
