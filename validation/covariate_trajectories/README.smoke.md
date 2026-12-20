# Curve trajectories: a covariate measured with error along a fitted curve (issue #216)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just covariate-trajectories-recovery`; a smoke run never writes it.

<!-- identification:start -->
| scenario | pre-fit verdict | nulls | weak | smallest efficiency | weakest direction (loadings of at least 0.2) |
|---|---:|---:|---:|---:|---:|
| 3 weights | locally identified at tested points | 0 | 0 | 3.49e-01 | +0.64 `log_WMAX` +0.57 `log_T50` +0.27 `log_V0` +0.24 `omega_log_cholesky_0_0` |
| 3 weights, population curve | locally identified at tested points | 0 | 0 | 2.22e-02 | +0.75 `log_T50` +0.64 `log_WMAX` |
<!-- identification:end -->

<!-- boundary:start -->
Fits per scenario and arm, a failed fit counted where it went: at its own estimates where it was kept with its uncertainty unavailable (issue #323), else at its rerun without uncertainty. SIGMA_W is collapsed below 0.1 of its truth and inflated above 2 times it; *at start* counts fits that left a parameter at its starting value, which is its truth, to the rounding of its chart.

| scenario | arm | fits recorded | SIGMA_W collapsed | SIGMA_W inflated | at start |
|---|---|---:|---:|---:|---:|
| 3 weights | joint | 2 | 0 | 0 | none |
| 3 weights | frozen plug-in, measurement-only fit | 2 | 0 | 0 | none |
| 3 weights, population curve | joint | 2 | 0 | 0 | none |
<!-- boundary:end -->

<!-- recovery:start -->
**3 weights** (2 replicates of 12 subjects; weights at 0, 72, 144 h)

| arm | estimand | truth | mean | relative bias | RMSE | SE / SD | 95% coverage | failed / unconverged |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| joint | CL0 | 0.3 | 0.3295 | +9.8% | 0.0336 | 1.32 | 1.00 | 0 / 0 |
| joint | V0 | 3 | 3.154 | +5.1% | 0.169 | 2.22 | 1.00 | 0 / 0 |
| joint | BWCL | 0.75 | 0.8117 | +8.2% | 0.127 | 0.76 | 1.00 | 0 / 0 |
| joint | SIGMA_PROP | 0.15 | 0.1419 | -5.4% | 0.00814 | 17.86 | 1.00 | 0 / 0 |
| joint | omega_variance[ETA_CL] | 0.09 | 0.09552 | +6.1% | 0.0385 | 0.75 | 1.00 | 0 / 0 |
| joint | omega_variance[ETA_V] | 0.04 | 0.05292 | +32.3% | 0.0222 | 0.91 | 1.00 | 0 / 0 |
| joint | W0 | 3.2 | 3.225 | +0.8% | 0.0818 | 0.80 | 1.00 | 0 / 0 |
| joint | WMAX | 1.5 | 1.652 | +10.1% | 0.16 | 3.04 | 1.00 | 0 / 0 |
| joint | T50 | 120 | 137 | +14.2% | 17.4 | 2.01 | 0.50 | 0 / 0 |
| joint | SIGMA_W | 0.06 | 0.04936 | -17.7% | 0.0291 | 0.26 | 0.50 | 0 / 0 |
| joint | omega_variance[ETA_W0] | 0.01 | 0.008839 | -11.6% | 0.00314 | 0.90 | 1.00 | 0 / 0 |
| joint | omega_variance[ETA_WMAX] | 0.09 | 0.1339 | +48.8% | 0.045 | 4.31 | 1.00 | 0 / 0 |
| frozen plug-in | CL0 | 0.3 | 0.3298 | +9.9% | 0.0338 | 1.34 | 1.00 | 0 / 0 |
| frozen plug-in | V0 | 3 | 3.155 | +5.2% | 0.169 | 2.23 | 1.00 | 0 / 0 |
| frozen plug-in | BWCL | 0.75 | 0.8051 | +7.3% | 0.118 | 0.78 | 1.00 | 0 / 0 |
| frozen plug-in | SIGMA_PROP | 0.15 | 0.1423 | -5.1% | 0.00774 | 8.24 | 1.00 | 0 / 0 |
| frozen plug-in | omega_variance[ETA_CL] | 0.09 | 0.09544 | +6.0% | 0.0385 | 0.75 | 1.00 | 0 / 0 |
| frozen plug-in | omega_variance[ETA_V] | 0.04 | 0.05283 | +32.1% | 0.0221 | 0.92 | 1.00 | 0 / 0 |
| interpolation | CL0 | 0.3 | 0.3263 | +8.8% | 0.0311 | 1.28 | 1.00 | 0 / 0 |
| interpolation | V0 | 3 | 3.154 | +5.1% | 0.169 | 2.20 | 1.00 | 0 / 0 |
| interpolation | BWCL | 0.75 | 0.8686 | +15.8% | 0.169 | 0.75 | 1.00 | 0 / 0 |
| interpolation | SIGMA_PROP | 0.15 | 0.1424 | -5.0% | 0.00756 | 32.70 | 1.00 | 0 / 0 |
| interpolation | omega_variance[ETA_CL] | 0.09 | 0.09574 | +6.4% | 0.038 | 0.76 | 1.00 | 0 / 0 |
| interpolation | omega_variance[ETA_V] | 0.04 | 0.05265 | +31.6% | 0.022 | 0.92 | 1.00 | 0 / 0 |

**3 weights, population curve** (2 replicates of 12 subjects; weights at 0, 72, 144 h)

| arm | estimand | truth | mean | relative bias | RMSE | SE / SD | 95% coverage | failed / unconverged |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| joint | CL0 | 0.3 | 0.3063 | +2.1% | 0.0216 | 1.12 | 1.00 | 0 / 0 |
| joint | V0 | 3 | 3.05 | +1.7% | 0.097 | 1.73 | 1.00 | 0 / 0 |
| joint | BWCL | 0.75 | 0.762 | +1.6% | 0.0405 | 2.74 | 1.00 | 0 / 0 |
| joint | SIGMA_PROP | 0.15 | 0.1547 | +3.2% | 0.0053 | 3.01 | 1.00 | 0 / 0 |
| joint | omega_variance[ETA_CL] | 0.09 | 0.1281 | +42.4% | 0.0494 | 1.22 | 1.00 | 0 / 0 |
| joint | omega_variance[ETA_V] | 0.04 | 0.05106 | +27.7% | 0.0265 | 0.67 | 1.00 | 0 / 0 |
| joint | W0 | 3.2 | 3.194 | -0.2% | 0.00678 | 3.24 | 1.00 | 0 / 0 |
| joint | WMAX | 1.5 | 1.444 | -3.7% | 0.059 | 3.57 | 1.00 | 0 / 0 |
| joint | T50 | 120 | 113.2 | -5.7% | 6.82 | 49.18 | 1.00 | 0 / 0 |
| joint | SIGMA_W | 0.06 | 0.06165 | +2.8% | 0.00786 | 0.67 | 1.00 | 0 / 0 |
<!-- recovery:end -->

<!-- runtime:start -->
| scenario | joint (s) | frozen plug-in (s) | interpolation (s) |
|---|---:|---:|---:|
| 3 weights | 36.9 | 15.9 | 4.9 |
| 3 weights, population curve | 12.7 | — | — |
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
![The clearance exponent by design and arm](assets/density-smoke.svg)

*The clearance exponent's relative bias and 95% interval coverage by weights per subject and arm.*

![The weight measurement error by design](assets/sigma_w-smoke.svg)

*The weight measurement error each joint fit and each plug-in measurement-only fit ended at, on a log scale; a failed fit is drawn hollow where it went: at its own estimates where it was kept with its uncertainty unavailable (issue #323), else at its rerun without uncertainty.*
<!-- figures:end -->

<!-- evidence-tier: smoke -->
