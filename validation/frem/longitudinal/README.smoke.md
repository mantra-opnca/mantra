# Longitudinal FREM: the weight/paracetamol example (issue #212, Stage 2)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just frem-longitudinal-recovery`; a smoke run never writes it.

<!-- recovery:start -->
**rich** (2 replicates of 12 subjects)

| arm | estimand | truth | mean | relative bias | RMSE | 95% coverage | failed / unconverged |
|---|---|---:|---:|---:|---:|---:|---:|
| joint (FREM) | CL0 | 0.556 | 0.4938 | -11.2% | 0.0698 | 0.50 | 0 / 0 |
| joint (FREM) | V0 | 3.51 | 3.399 | -3.2% | 0.114 | 1.00 | 0 / 0 |
| joint (FREM) | BWCL | 1.67 | 1.422 | -14.8% | 0.248 | 1.00 | 0 / 0 |
| joint (FREM) | BWV | 1.11 | 0.9681 | -12.8% | 0.351 | 1.00 | 0 / 0 |
| joint (FREM) | SIGMA_PROP | 0.166 | 0.1612 | -2.9% | 0.0117 | 1.00 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_CL] | 0.0925 | 0.06449 | -30.3% | 0.0282 | 1.00 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_V] | 0.0315 | 0.0136 | -56.8% | 0.0179 | 0.00 | 0 / 0 |
| joint (FREM) | W0 | 3.61 | 3.582 | -0.8% | 0.106 | 1.00 | 0 / 0 |
| joint (FREM) | KINBASE | 0.00173 | 0.002132 | +23.2% | 0.000429 | 1.00 | 0 / 0 |
| joint (FREM) | SIGMA_BW | 0.1345 | 0.136 | +1.1% | 0.00726 | 1.00 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_BW0] | 0.00962 | 0.01868 | +94.2% | 0.00916 | 1.00 | 0 / 0 |
| baseline only | CL0 | 0.556 | 0.4752 | -14.5% | 0.085 | 0.50 | 0 / 0 |
| baseline only | V0 | 3.51 | 3.403 | -3.0% | 0.172 | 1.00 | 0 / 0 |
| baseline only | BWCL | 1.67 | 1.254 | -24.9% | 0.416 | 1.00 | 0 / 0 |
| baseline only | BWV | 1.11 | 0.944 | -15.0% | 0.463 | 0.50 | 0 / 0 |
| baseline only | SIGMA_PROP | 0.166 | 0.1634 | -1.6% | 0.0106 | 1.00 | 0 / 0 |
| baseline only | omega_variance[ETA_CL] | 0.0925 | 0.07575 | -18.1% | 0.0168 | 1.00 | 0 / 0 |
| baseline only | omega_variance[ETA_V] | 0.0315 | 0.0156 | -50.5% | 0.0159 | 0.50 | 0 / 0 |
| interpolation | CL0 | 0.556 | 0.5039 | -9.4% | 0.0565 | 1.00 | 0 / 0 |
| interpolation | V0 | 3.51 | 3.456 | -1.6% | 0.0732 | 1.00 | 0 / 0 |
| interpolation | BWCL | 1.67 | 0.9668 | -42.1% | 0.732 | 0.50 | 0 / 0 |
| interpolation | BWV | 1.11 | 0.8803 | -20.7% | 0.377 | 0.50 | 0 / 0 |
| interpolation | SIGMA_PROP | 0.166 | 0.1633 | -1.6% | 0.0116 | 1.00 | 0 / 0 |
| interpolation | omega_variance[ETA_CL] | 0.0925 | 0.07695 | -16.8% | 0.0156 | 1.00 | 0 / 0 |
| interpolation | omega_variance[ETA_V] | 0.0315 | 0.01508 | -52.1% | 0.0165 | 0.50 | 0 / 0 |
| plug-in (ipp) | CL0 | 0.556 | 0.4931 | -11.3% | 0.0703 | 0.50 | 0 / 0 |
| plug-in (ipp) | V0 | 3.51 | 3.396 | -3.3% | 0.117 | 1.00 | 0 / 0 |
| plug-in (ipp) | BWCL | 1.67 | 1.433 | -14.2% | 0.237 | 1.00 | 0 / 0 |
| plug-in (ipp) | BWV | 1.11 | 0.9732 | -12.3% | 0.35 | 1.00 | 0 / 0 |
| plug-in (ipp) | SIGMA_PROP | 0.166 | 0.1613 | -2.8% | 0.0118 | 1.00 | 0 / 0 |
| plug-in (ipp) | omega_variance[ETA_CL] | 0.0925 | 0.06462 | -30.1% | 0.028 | 1.00 | 0 / 0 |
| plug-in (ipp) | omega_variance[ETA_V] | 0.0315 | 0.01378 | -56.2% | 0.0177 | 0.00 | 0 / 0 |
<!-- recovery:end -->

<!-- uncertainty:start -->
**rich**

| arm | estimand | mean reported SE | empirical SD | ratio |
|---|---|---:|---:|---:|
| joint (FREM) | CL0 | 0.0381 | 0.0447 | 0.85 |
| joint (FREM) | V0 | 0.144 | 0.036 | 4.01 |
| joint (FREM) | BWCL | 0.382 | 0.00715 | 53.47 |
| joint (FREM) | BWV | 0.257 | 0.453 | 0.57 |
| baseline only | CL0 | 0.0439 | 0.0373 | 1.18 |
| baseline only | V0 | 0.16 | 0.191 | 0.84 |
| baseline only | BWCL | 0.552 | 0.0291 | 18.99 |
| baseline only | BWV | 0.278 | 0.612 | 0.45 |
| interpolation | CL0 | 0.0416 | 0.031 | 1.34 |
| interpolation | V0 | 0.15 | 0.0693 | 2.16 |
| interpolation | BWCL | 0.355 | 0.287 | 1.24 |
| interpolation | BWV | 0.258 | 0.422 | 0.61 |
| plug-in (ipp) | CL0 | 0.0377 | 0.0446 | 0.85 |
| plug-in (ipp) | V0 | 0.144 | 0.0352 | 4.08 |
| plug-in (ipp) | BWCL | 0.374 | 0.00128 | 293.00 |
| plug-in (ipp) | BWV | 0.254 | 0.456 | 0.56 |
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
| rich | joint (FREM) | 53.5 | 173 |
| rich | baseline only | 0.255 | 31 |
| rich | interpolation | 4.79 | 31 |
| rich | plug-in (ipp) | 16.6 | 51 |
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
