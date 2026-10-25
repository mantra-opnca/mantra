# Longitudinal FREM: the weight/paracetamol example (issue #212, Stage 2)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just frem-longitudinal-recovery`; a smoke run never writes it.

<!-- recovery:start -->
**rich** (2 replicates of 24 subjects)

| arm | estimand | truth | mean | relative bias | RMSE | 95% coverage | failed / unconverged |
|---|---|---:|---:|---:|---:|---:|---:|
| joint (FREM) | CL0 | 0.556 | 0.5355 | -3.7% | 0.0351 | 1.00 | 0 / 0 |
| joint (FREM) | V0 | 3.51 | 3.301 | -5.9% | 0.226 | 1.00 | 0 / 0 |
| joint (FREM) | BWCL | 1.67 | 1.752 | +4.9% | 0.0831 | 1.00 | 0 / 0 |
| joint (FREM) | BWV | 1.11 | 1.287 | +16.0% | 0.262 | 1.00 | 0 / 0 |
| joint (FREM) | SIGMA_PROP | 0.166 | 0.1705 | +2.7% | 0.00781 | 1.00 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_CL] | 0.0925 | 0.1009 | +9.1% | 0.0244 | 1.00 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_V] | 0.0315 | 0.0247 | -21.6% | 0.0101 | 0.50 | 0 / 0 |
| joint (FREM) | W0 | 3.61 | 3.607 | -0.1% | 0.047 | 1.00 | 0 / 0 |
| joint (FREM) | KIN | 0.0085 | 0.008045 | -5.4% | 0.00061 | 1.00 | 0 / 0 |
| joint (FREM) | SIGMA_BW | 0.135 | 0.1191 | -11.8% | 0.0179 | 0.50 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_BW0] | 0.00962 | 0.004339 | -54.9% | 0.00566 | 0.50 | 0 / 0 |
| joint (FREM) | omega_variance[ETA_KIN] | 0.0841 | 0.1751 | +108.3% | 0.0914 | 1.00 | 0 / 0 |
| baseline only | CL0 | 0.556 | 0.5762 | +3.6% | 0.0297 | 1.00 | 0 / 0 |
| baseline only | V0 | 3.51 | 3.435 | -2.1% | 0.169 | 1.00 | 0 / 0 |
| baseline only | BWCL | 1.67 | 1.43 | -14.4% | 0.328 | 1.00 | 0 / 0 |
| baseline only | BWV | 1.11 | 1.078 | -2.9% | 0.331 | 1.00 | 0 / 0 |
| baseline only | SIGMA_PROP | 0.166 | 0.1747 | +5.2% | 0.0106 | 0.50 | 0 / 0 |
| baseline only | omega_variance[ETA_CL] | 0.0925 | 0.1168 | +26.2% | 0.0392 | 1.00 | 0 / 0 |
| baseline only | omega_variance[ETA_V] | 0.0315 | 0.0283 | -10.2% | 0.00812 | 1.00 | 0 / 0 |
| interpolation | CL0 | 0.556 | 0.5802 | +4.3% | 0.0615 | 1.00 | 0 / 0 |
| interpolation | V0 | 3.51 | 3.382 | -3.7% | 0.182 | 1.00 | 0 / 0 |
| interpolation | BWCL | 1.67 | 1.225 | -26.6% | 0.531 | 0.50 | 0 / 0 |
| interpolation | BWV | 1.11 | 1.095 | -1.3% | 0.239 | 1.00 | 0 / 0 |
| interpolation | SIGMA_PROP | 0.166 | 0.1724 | +3.9% | 0.0083 | 1.00 | 0 / 0 |
| interpolation | omega_variance[ETA_CL] | 0.0925 | 0.1035 | +11.8% | 0.0216 | 1.00 | 0 / 0 |
| interpolation | omega_variance[ETA_V] | 0.0315 | 0.02528 | -19.7% | 0.00922 | 0.50 | 0 / 0 |
| plug-in (ipp) | CL0 | 0.556 | 0.5386 | -3.1% | 0.0305 | 1.00 | 0 / 0 |
| plug-in (ipp) | V0 | 3.51 | 3.295 | -6.1% | 0.232 | 1.00 | 0 / 0 |
| plug-in (ipp) | BWCL | 1.67 | 1.692 | +1.3% | 0.0348 | 1.00 | 0 / 0 |
| plug-in (ipp) | BWV | 1.11 | 1.294 | +16.6% | 0.264 | 1.00 | 0 / 0 |
| plug-in (ipp) | SIGMA_PROP | 0.166 | 0.1711 | +3.1% | 0.00834 | 1.00 | 0 / 0 |
| plug-in (ipp) | omega_variance[ETA_CL] | 0.0925 | 0.1015 | +9.7% | 0.0243 | 1.00 | 0 / 0 |
| plug-in (ipp) | omega_variance[ETA_V] | 0.0315 | 0.02501 | -20.6% | 0.00997 | 0.50 | 0 / 0 |
<!-- recovery:end -->

<!-- uncertainty:start -->
**rich**

| arm | estimand | mean reported SE | empirical SD | ratio |
|---|---|---:|---:|---:|
| joint (FREM) | CL0 | 0.0448 | 0.0403 | 1.11 |
| joint (FREM) | V0 | 0.178 | 0.124 | 1.44 |
| joint (FREM) | BWCL | 0.37 | 0.0206 | 17.99 |
| joint (FREM) | BWV | 0.288 | 0.273 | 1.05 |
| baseline only | CL0 | 0.0676 | 0.0308 | 2.20 |
| baseline only | V0 | 0.212 | 0.215 | 0.98 |
| baseline only | BWCL | 0.766 | 0.317 | 2.42 |
| baseline only | BWV | 0.403 | 0.466 | 0.87 |
| interpolation | CL0 | 0.0449 | 0.08 | 0.56 |
| interpolation | V0 | 0.17 | 0.183 | 0.93 |
| interpolation | BWCL | 0.294 | 0.409 | 0.72 |
| interpolation | BWV | 0.256 | 0.337 | 0.76 |
| plug-in (ipp) | CL0 | 0.0447 | 0.0354 | 1.26 |
| plug-in (ipp) | V0 | 0.179 | 0.123 | 1.45 |
| plug-in (ipp) | BWCL | 0.357 | 0.0383 | 9.32 |
| plug-in (ipp) | BWV | 0.289 | 0.267 | 1.08 |
<!-- uncertainty:end -->

<!-- variance_coverage:start -->
| scenario | arm | estimand | natural scale (declared) | chart |
|---|---|---|---:|---:|
| rich | joint (FREM) | omega_variance[ETA_CL] | 1.00 | 1.00 |
| rich | joint (FREM) | omega_variance[ETA_V] | 0.50 | 1.00 |
| rich | joint (FREM) | omega_variance[ETA_BW0] | 0.50 | 0.50 |
| rich | joint (FREM) | omega_variance[ETA_KIN] | 1.00 | 0.00 |
| rich | baseline only | omega_variance[ETA_CL] | 1.00 | 1.00 |
| rich | baseline only | omega_variance[ETA_V] | 1.00 | 1.00 |
| rich | interpolation | omega_variance[ETA_CL] | 1.00 | 1.00 |
| rich | interpolation | omega_variance[ETA_V] | 0.50 | 1.00 |
| rich | plug-in (ipp) | omega_variance[ETA_CL] | 1.00 | 1.00 |
| rich | plug-in (ipp) | omega_variance[ETA_V] | 0.50 | 1.00 |
<!-- variance_coverage:end -->

<!-- runtime:start -->
| scenario | arm | median wall seconds | median peak RSS (MiB) |
|---|---|---:|---:|
| rich | joint (FREM) | 35.3 | 64 |
| rich | baseline only | 0.595 | 33 |
| rich | interpolation | 10.3 | 35 |
| rich | plug-in (ipp) | 17.3 | 54 |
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
