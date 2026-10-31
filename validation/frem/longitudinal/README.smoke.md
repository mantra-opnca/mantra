# Longitudinal FREM: the weight/paracetamol example (issue #212, Stage 2)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just frem-longitudinal-recovery`; a smoke run never writes it.

<!-- recovery:start -->
**rich** (2 replicates of 12 subjects)

| arm | estimand | truth | mean | relative bias | RMSE | 95% coverage | failed / unconverged |
|---|---|---:|---:|---:|---:|---:|---:|
| joint (FREM) | CL0 | 0.556 | 0.4876 | -12.3% | 0.0801 | 0.50 | 0 / 0 |
| joint (FREM) | V0 | 3.51 | 3.391 | -3.4% | 0.133 | 1.00 | 0 / 0 |
| joint (FREM) | BWCL | 1.67 | 1.632 | -2.3% | 0.155 | 1.00 | 0 / 0 |
| joint (FREM) | BWV | 1.11 | 0.937 | -15.6% | 0.393 | 1.00 | 0 / 0 |
| joint (FREM) | SIGMA_PROP | 0.166 | 0.1608 | -3.1% | 0.012 | 1.00 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_CL] | 0.0925 | 0.06358 | -31.3% | 0.0292 | 1.00 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_V] | 0.0315 | 0.01466 | -53.5% | 0.0168 | 0.00 | 0 / 0 |
| joint (FREM) | W0 | 3.61 | 3.58 | -0.8% | 0.107 | 1.00 | 0 / 0 |
| joint (FREM) | KINBASE | 0.00173 | 0.002162 | +24.9% | 0.000455 | 1.00 | 0 / 0 |
| joint (FREM) | SIGMA_BW | 0.1345 | 0.1362 | +1.3% | 0.0072 | 1.00 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_BW0] | 0.00962 | 0.01875 | +94.9% | 0.00923 | 1.00 | 0 / 0 |
| baseline only | CL0 | 0.556 | 0.5299 | -4.7% | 0.0364 | 1.00 | 0 / 0 |
| baseline only | V0 | 3.51 | 3.414 | -2.7% | 0.11 | 1.00 | 0 / 0 |
| baseline only | BWCL | 1.67 | 1.019 | -39.0% | 0.657 | 1.00 | 0 / 0 |
| baseline only | BWV | 1.11 | 0.8286 | -25.4% | 0.535 | 0.50 | 0 / 0 |
| baseline only | SIGMA_PROP | 0.166 | 0.1658 | -0.1% | 0.0113 | 1.00 | 0 / 0 |
| baseline only | omega_variance[ETA_CL] | 0.0925 | 0.07266 | -21.5% | 0.02 | 1.00 | 0 / 0 |
| baseline only | omega_variance[ETA_V] | 0.0315 | 0.01416 | -55.0% | 0.0175 | 0.50 | 0 / 0 |
| interpolation | CL0 | 0.556 | 0.5122 | -7.9% | 0.0491 | 1.00 | 0 / 0 |
| interpolation | V0 | 3.51 | 3.363 | -4.2% | 0.157 | 1.00 | 0 / 0 |
| interpolation | BWCL | 1.67 | 0.9837 | -41.1% | 0.715 | 0.50 | 0 / 0 |
| interpolation | BWV | 1.11 | 0.8229 | -25.9% | 0.438 | 0.50 | 0 / 0 |
| interpolation | SIGMA_PROP | 0.166 | 0.1644 | -1.0% | 0.0102 | 1.00 | 0 / 0 |
| interpolation | omega_variance[ETA_CL] | 0.0925 | 0.07284 | -21.2% | 0.0197 | 1.00 | 0 / 0 |
| interpolation | omega_variance[ETA_V] | 0.0315 | 0.01514 | -51.9% | 0.0164 | 0.50 | 0 / 0 |
| plug-in (ipp) | CL0 | 0.556 | 0.4865 | -12.5% | 0.0813 | 0.50 | 0 / 0 |
| plug-in (ipp) | V0 | 3.51 | 3.389 | -3.4% | 0.134 | 1.00 | 0 / 0 |
| plug-in (ipp) | BWCL | 1.67 | 1.66 | -0.6% | 0.168 | 1.00 | 0 / 0 |
| plug-in (ipp) | BWV | 1.11 | 0.9399 | -15.3% | 0.392 | 1.00 | 0 / 0 |
| plug-in (ipp) | SIGMA_PROP | 0.166 | 0.161 | -3.0% | 0.0121 | 1.00 | 0 / 0 |
| plug-in (ipp) | omega_variance[ETA_CL] | 0.0925 | 0.06402 | -30.8% | 0.0287 | 1.00 | 0 / 0 |
| plug-in (ipp) | omega_variance[ETA_V] | 0.0315 | 0.01482 | -52.9% | 0.0167 | 0.00 | 0 / 0 |
<!-- recovery:end -->

<!-- uncertainty:start -->
**rich**

| arm | estimand | mean reported SE | empirical SD | ratio |
|---|---|---:|---:|---:|
| joint (FREM) | CL0 | 0.0397 | 0.059 | 0.67 |
| joint (FREM) | V0 | 0.152 | 0.0833 | 1.83 |
| joint (FREM) | BWCL | 0.437 | 0.213 | 2.06 |
| joint (FREM) | BWV | 0.286 | 0.499 | 0.57 |
| baseline only | CL0 | 0.0426 | 0.0359 | 1.19 |
| baseline only | V0 | 0.137 | 0.0759 | 1.80 |
| baseline only | BWCL | 0.546 | 0.126 | 4.34 |
| baseline only | BWV | 0.269 | 0.643 | 0.42 |
| interpolation | CL0 | 0.0431 | 0.0314 | 1.37 |
| interpolation | V0 | 0.151 | 0.0751 | 2.01 |
| interpolation | BWCL | 0.378 | 0.285 | 1.32 |
| interpolation | BWV | 0.277 | 0.468 | 0.59 |
| plug-in (ipp) | CL0 | 0.0396 | 0.0597 | 0.66 |
| plug-in (ipp) | V0 | 0.152 | 0.083 | 1.83 |
| plug-in (ipp) | BWCL | 0.44 | 0.236 | 1.86 |
| plug-in (ipp) | BWV | 0.284 | 0.499 | 0.57 |
<!-- uncertainty:end -->

<!-- variance_coverage:start -->
| scenario | arm | estimand | natural scale (declared) | chart |
|---|---|---|---:|---:|
| rich | joint (FREM) | omega_variance[ETA_CL] | 1.00 | 1.00 |
| rich | joint (FREM) | omega_variance[ETA_V] | 0.00 | 1.00 |
| rich | joint (FREM) | omega_variance[ETA_BW0] | 1.00 | 1.00 |
| rich | baseline only | omega_variance[ETA_CL] | 1.00 | 1.00 |
| rich | baseline only | omega_variance[ETA_V] | 0.50 | 1.00 |
| rich | interpolation | omega_variance[ETA_CL] | 1.00 | 1.00 |
| rich | interpolation | omega_variance[ETA_V] | 0.50 | 1.00 |
| rich | plug-in (ipp) | omega_variance[ETA_CL] | 1.00 | 1.00 |
| rich | plug-in (ipp) | omega_variance[ETA_V] | 0.00 | 1.00 |
<!-- variance_coverage:end -->

<!-- runtime:start -->
| scenario | arm | median wall seconds | median peak RSS (MiB) |
|---|---|---:|---:|
| rich | joint (FREM) | 54.1 | 101 |
| rich | baseline only | 0.397 | 30 |
| rich | interpolation | 4.63 | 32 |
| rich | plug-in (ipp) | 17.7 | 45 |
<!-- runtime:end -->

<!-- failures:start -->
No fit failed.
<!-- failures:end -->

<!-- verdicts:start -->
The smoke tier declares no verdicts.
<!-- verdicts:end -->

<!-- findings:start -->
The smoke tier states no findings.
<!-- findings:end -->

<!-- figures:start -->
![Relative bias of the PK estimates by arm.](assets/recovery-bias-smoke.svg)

*Relative bias of the PK estimates by arm.*

![Mean reported standard error over the empirical standard deviation: below one, the interval does not carry the trajectory's uncertainty.](assets/recovery-uncertainty-smoke.svg)

*Mean reported standard error over the empirical standard deviation: below one, the interval does not carry the trajectory's uncertainty.*

![History-conditioned prediction of one subject: prospective from the records up to the first dose, and retrospective.](assets/prediction-smoke.svg)

*History-conditioned prediction of one subject: prospective from the records up to the first dose, and retrospective.*
<!-- figures:end -->

<!-- evidence-tier: smoke -->
