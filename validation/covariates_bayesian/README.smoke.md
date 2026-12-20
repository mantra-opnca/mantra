# Bayesian covariate search, and the group LASSO as an optimizer (issues #379, #368)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just on-demand covariates-bayesian`; a smoke run never writes it.

<!-- design:start -->
Two-compartment infusion (500 mg over 1 h, samples at 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 24, 36, 48 h), simulated by NumPy alone; CL_i, V1_i, Q_i, V2_i by 2 standardized covariates (8 relationships), non-zero effects of 1, 0.5, 0.25, 0.05 on the log scale. Cells (replicates): 30 subjects at 50% non-zero (1); a test set of 30 subjects per cell. Samplers: 2 chains of 80 warm-up and 80 kept transitions (Metropolis-within-Gibbs four times as long); draw banks of 300 draws per subject.

Priors: regularized horseshoe `{'kind': 'regularized_horseshoe', 'global': {'kind': 'half_cauchy', 'scale': 0.032}, 'local': {'kind': 'half_cauchy', 'scale': 1.0}, 'slab': {'kind': 'student_t', 'df': 3.0, 'scale': 0.5}}`; Bayesian group LASSO `{'kind': 'bayesian_group_lasso', 'rate': {'kind': 'gamma', 'shape': 1.0, 'rate': 0.001}}` (the rate from the prior predictive grid below).

A posterior arm selects a relationship where its central 95% interval excludes zero; an estimator arm where its normal 95% interval does; a selection arm reports its selected set, refitted without penalty, so its intervals are conditional on the selection and a relationship it left out is an effect of zero with no interval. Type S and Type M errors are over the non-zero relationships an arm selected. The held-out gain is the test set's log predictive density over the base model's: posterior predictive for a sample, plug-in for a fit, by one estimator (`mantra held-out-density`).

![What each arm says of four relationships against the truth](assets/posteriors-smoke.png)

![Metrics by arm and cell](assets/metrics-smoke.png)

![Prior predictive sparsity over each prior's hyperparameter](assets/prior_grid.png)
<!-- design:end -->

<!-- metrics:start -->
**30 subjects, 4 of 8 relationships non-zero.**

| arm | ran | bias | MSE | Type 1 | Type 2 | Type S | Type M | held-out gain (nats) | seconds |
|---|---|---|---|---|---|---|---|---|---|
| horseshoe, direct (Gibbs) | 1 of 1 | 0.012 | 0.0053 | 0.00 | 0.25 | 0.00 | 1.00 | 49.5 | 2.5 |
| group LASSO prior, direct (Gibbs) | 1 of 1 | 0.011 | 0.0082 | 0.25 | 0.25 | 0.00 | 1.01 | 44.7 | 2.1 |
| horseshoe, direct (NUTS) | 1 of 1 | 0.026 | 0.0047 | 0.00 | 0.00 | 0.00 | 1.45 | 50.5 | 148.0 |
| group LASSO prior, direct (NUTS) | 1 of 1 | 0.011 | 0.0075 | 0.00 | 0.25 | 0.00 | 0.95 | 44.6 | 133.3 |
| horseshoe, draw bank | 1 of 1 | 0.006 | 0.0070 | 0.00 | 0.25 | 0.00 | 1.02 | n/a | 86.2 |
| group LASSO prior, draw bank | 1 of 1 | 0.010 | 0.0061 | 0.00 | 0.25 | 0.00 | 1.03 | n/a | 71.5 |
| horseshoe, direct, held as the bank | 1 of 1 | 0.008 | 0.0046 | 0.00 | 0.25 | 0.00 | 1.00 | n/a | 2.0 |
| full model (FFEM) | 1 of 1 | 0.011 | 0.0126 | 0.25 | 0.25 | 0.00 | 1.16 | 52.4 | n/a |
| full model, draw bank | 1 of 1 | 0.012 | 0.0136 | 0.25 | 0.25 | 0.00 | 1.17 | n/a | 0.1 |
| SCM+, draw bank | 1 of 1 | -0.010 | 0.0018 | 0.00 | 0.25 | 0.00 | 1.16 | 53.1 | 1.0 |
| SCM+, exact refits | 1 of 1 | -0.010 | 0.0018 | 0.00 | 0.25 | 0.00 | 1.16 | 53.1 | 6.4 |
| COSSAC | 1 of 1 | 0.003 | 0.0089 | 0.25 | 0.25 | 0.00 | 1.07 | 50.4 | 2.1 |
| group LASSO, then refit | 1 of 1 | 0.003 | 0.0089 | 0.25 | 0.25 | 0.00 | 1.07 | 50.4 | 15.1 |
<!-- metrics:end -->

<!-- coverage:start -->
| cell | arm | interval of | effect 0 | effect 1.0 | effect 0.5 | effect 0.25 | effect 0.05 |
|---|---|---|---|---|---|---|---|
| n30_s50 | horseshoe, direct (Gibbs) | posterior | 4 of 4 | 1 of 1 | 1 of 1 | 1 of 1 | 1 of 1 |
| n30_s50 | group LASSO prior, direct (Gibbs) | posterior | 3 of 4 | 1 of 1 | 1 of 1 | 1 of 1 | 1 of 1 |
| n30_s50 | horseshoe, direct (NUTS) | posterior | 4 of 4 | 1 of 1 | 1 of 1 | 1 of 1 | 1 of 1 |
| n30_s50 | group LASSO prior, direct (NUTS) | posterior | 4 of 4 | 1 of 1 | 1 of 1 | 1 of 1 | 1 of 1 |
| n30_s50 | horseshoe, draw bank | posterior | 4 of 4 | 1 of 1 | 1 of 1 | 1 of 1 | 1 of 1 |
| n30_s50 | group LASSO prior, draw bank | posterior | 4 of 4 | 1 of 1 | 1 of 1 | 1 of 1 | 1 of 1 |
| n30_s50 | horseshoe, direct, held as the bank | posterior | 4 of 4 | 1 of 1 | 1 of 1 | 1 of 1 | 1 of 1 |
| n30_s50 | full model (FFEM) | sampling law | 3 of 4 | 1 of 1 | 1 of 1 | 1 of 1 | 1 of 1 |
| n30_s50 | full model, draw bank | sampling law | 3 of 4 | 1 of 1 | 1 of 1 | 1 of 1 | 1 of 1 |
| n30_s50 | SCM+, draw bank | post selection | n/a | 1 of 1 | 1 of 1 | 1 of 1 | n/a |
| n30_s50 | SCM+, exact refits | post selection | n/a | 1 of 1 | 1 of 1 | 1 of 1 | n/a |
| n30_s50 | COSSAC | post selection | 0 of 1 | 1 of 1 | 1 of 1 | 1 of 1 | n/a |
| n30_s50 | group LASSO, then refit | post selection | 0 of 1 | 1 of 1 | 1 of 1 | 1 of 1 | n/a |
<!-- coverage:end -->

<!-- paired:start -->
| cell | replicate | posterior | beside | relationships | median abs z | largest abs z | median SD ratio | same selection | both qualified |
|---|---|---|---|---|---|---|---|---|---|
| n30_s50 | 0 | horseshoe, draw bank | horseshoe, direct, held as the bank | 8 | 0.15 | 0.25 | 0.96 | 8 of 8 | no |
| n30_s50 | 0 | horseshoe, draw bank | horseshoe, direct (Gibbs) | 8 | 0.17 | 0.26 | 0.97 | 8 of 8 | no |
| n30_s50 | 0 | group LASSO prior, draw bank | group LASSO prior, direct (Gibbs) | 8 | 0.13 | 0.28 | 1.02 | 7 of 8 | no |
| n30_s50 | 0 | horseshoe, direct (NUTS) | horseshoe, direct (Gibbs) | 8 | 0.52 | 1.31 | 0.83 | 7 of 8 | no |
| n30_s50 | 0 | group LASSO prior, direct (NUTS) | group LASSO prior, direct (Gibbs) | 8 | 0.37 | 0.89 | 1.02 | 7 of 8 | no |
<!-- paired:end -->

<!-- bank:start -->
| cell | base fits a bank accepted | banks passing their check at the base fit | smallest ESS (median) | largest Pareto k | importance estimate less Laplace at the base (median, nats) |
|---|---|---|---|---|---|
| n30_s50 | 1 of 1 | 0 of 1 | 106.5 | 0.80 | -1.01 |
<!-- bank:end -->

<!-- samplers:start -->
| cell | replicate | arm | draws | qualified | divergences | largest R-hat | smallest bulk ESS | ln tau or ln lambda^2 (mean) | redraw rounds |
|---|---|---|---|---|---|---|---|---|---|
| n30_s50 | 0 | horseshoe, direct (NUTS) | 160 | no | 0 | 2.35 | 3 | -1.17 | n/a |
| n30_s50 | 0 | group LASSO prior, direct (NUTS) | 160 | no | 0 | 1.79 | 3 | 2.44 | n/a |
| n30_s50 | 0 | horseshoe, direct (Gibbs) | 640 | no | 0 | 1.23 | 8 | -1.62 | n/a |
| n30_s50 | 0 | group LASSO prior, direct (Gibbs) | 640 | no | 0 | 1.04 | 62 | 2.88 | n/a |
| n30_s50 | 0 | horseshoe, direct, held as the bank | 640 | no | 0 | 1.10 | 18 | -1.88 | n/a |
| n30_s50 | 0 | horseshoe, draw bank | 160 | no | 37 | 1.06 | 29 | -1.89 | 1 |
| n30_s50 | 0 | group LASSO prior, draw bank | 160 | no | 42 | 1.05 | 39 | 3.38 | 1 |
<!-- samplers:end -->

<!-- lasso:start -->
| cell | replicate | lambda | path penalties with no fit | converged | objective | likelihood | path's | penalty | path's | largest coefficient difference | KKT residual | same groups | uncertainty refused | objective less the path's |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n30_s50 | 0 | 18.606 | 0 | yes | `lasso(LaplaceContinuous)` | 317.2702 | 317.2702 | 26.1091 | 26.1091 | 8.3e-08 | 8.2e-06 | yes | yes | +2.9e-07 |
<!-- lasso:end -->

<!-- sbc:start -->
| arm | prior | sampler | ranked | unqualified | divergences | failed transitions or proposals | quantities outside the band |
|---|---|---|---|---|---|---|---|
| rhs_gibbs | rhs | rhs | 8 of 8 | 2 | 0 | 0 | not tested at this size |
| bgl_gibbs | bgl | bgl | 8 of 8 | 0 | 0 | 0 | not tested at this size |

![Calibration, rhs](assets/sbc_rhs-smoke.png)

![Calibration, bgl](assets/sbc_bgl-smoke.png)
<!-- sbc:end -->

<!-- evidence-tier: smoke -->
