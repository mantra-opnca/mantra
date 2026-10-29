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
<!-- stamp:end -->

<!-- outcome:start -->
<!-- outcome:end -->

<!-- gates:start -->
<!-- gates:end -->

## Every fit

<!-- runs:start -->
<!-- runs:end -->

![Gradient norm by iteration, block-diagonal and dense, per fixture](assets/occasion-metric-density.svg)

## Reproduce

```sh
just on-demand occasion-metric-density
```

`validation/scripts/occasion_metric_density.py` runs the fits and applies the rule;
`validation/scripts/render_occasion_metric_density.py` renders this page and fails unless the
report is stamped at a clean tree, covers the preregistered fixtures, and its decision is the
rule's.
