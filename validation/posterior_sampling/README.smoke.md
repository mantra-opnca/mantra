# Posterior samplers: NUTS and Metropolis-within-Gibbs (issue #304)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just posterior-sampling`; a smoke run never writes it.

<!-- provenance:start -->
Every-commit slice, rerun by `just validation`.
<!-- provenance:end -->

<!-- exact_setup:start -->
linear-Gaussian model, 30 subjects, 5 records each; seed 11, 4 chains per sampler.

| sampler | state | warm-up per chain | kept per chain |
|---|---|---:|---:|
| NUTS | non-centred, `w` with `eta = B(c) w` | 300 | 600 |
| Metropolis-within-Gibbs | centred, `eta` | 300 | 1500 |
| random-walk Metropolis on the exact marginal (reference, Rust test support) | population only | 40000 | 100000 |
| NumPy conjugate Gibbs (reference, NumPy 1.26.4, SciPy 1.13.1) | centred | 1000 | 6000 |

![Marginal densities](assets/densities-smoke.png)
<!-- exact_setup:end -->

<!-- exact_agreement:start -->
**Posterior mean** (in parentheses, the difference from the reference in combined Monte Carlo errors; bound ±4)

| coordinate | exact-marginal random walk ± MCSE | NUTS | Metropolis-within-Gibbs | NumPy conjugate Gibbs | NUTS against NumPy | Metropolis-within-Gibbs against NumPy |
|---|---:|---:|---:|---:|---:|---:|
| `A` | 9.71949 ± 0.00163 | 9.72357 (+0.44) | 9.71230 (-2.15) | 9.71533 (-1.95) | +0.90 | -0.94 |
| `B` | 0.46660 ± 0.00027 | 0.46670 (+0.08) | 0.46713 (+0.86) | 0.46696 (+0.98) | -0.19 | +0.28 |
| `log_SIGMA_ADD` | -1.27666 ± 0.00052 | -1.27647 (+0.10) | -1.27165 (+1.58) | -1.27549 (+1.30) | -0.49 | +1.19 |
| `omega_0_0` | 0.12118 ± 0.00098 | 0.12313 (+0.41) | 0.12096 (-0.11) | 0.12202 (+0.61) | +0.23 | -0.51 |
| `omega_1_0` | 0.00209 ± 0.00027 | 0.00076 (-0.89) | 0.00288 (+1.28) | 0.00196 (-0.35) | -0.80 | +1.51 |
| `omega_1_1` | -1.63800 ± 0.00095 | -1.63607 (+0.49) | -1.63863 (-0.30) | -1.63679 (+0.89) | +0.18 | -0.87 |

**Posterior sd** (in parentheses, the difference from the reference in combined Monte Carlo errors; bound ±4)

| coordinate | exact-marginal random walk ± MCSE | NUTS | Metropolis-within-Gibbs | NumPy conjugate Gibbs | NUTS against NumPy | Metropolis-within-Gibbs against NumPy |
|---|---:|---:|---:|---:|---:|---:|
| `A` | 0.21148 ± 0.00101 | 0.20402 (-1.41) | 0.21479 (+1.37) | 0.21222 (+0.50) | -1.55 | +1.04 |
| `B` | 0.03766 ± 0.00017 | 0.03873 (+0.92) | 0.03705 (-1.52) | 0.03730 (-1.35) | +1.22 | -0.62 |
| `log_SIGMA_ADD` | 0.07445 ± 0.00031 | 0.07327 (-0.86) | 0.07706 (+1.45) | 0.07475 (+0.58) | -1.06 | +1.27 |
| `omega_0_0` | 0.12794 ± 0.00057 | 0.13031 (+0.81) | 0.12741 (-0.40) | 0.12789 (-0.07) | +0.82 | -0.35 |
| `omega_1_0` | 0.03689 ± 0.00019 | 0.03765 (+0.63) | 0.03619 (-1.71) | 0.03671 (-0.63) | +0.77 | -1.26 |
| `omega_1_1` | 0.12774 ± 0.00056 | 0.12781 (+0.02) | 0.12588 (-1.42) | 0.12814 (+0.50) | -0.10 | -1.72 |

![Agreement in Monte Carlo errors](assets/agreement-smoke.png)
<!-- exact_agreement:end -->

<!-- exact_diagnostics:start -->
Rank-normalized split R-hat below 1.02 on every coordinate, no divergence and no failure after warm-up:

| sampler | largest R-hat | smallest bulk ESS | smallest tail ESS | divergences | failures | what each chain did |
|---|---:|---:|---:|---:|---:|---|
| NUTS | 1.0070 | 507 | 899 | 0 | 0 | step sizes 0.082 to 0.091, mean depth 5.89, E-BFMI 0.57 or more, 100 divergences in warm-up |
| Metropolis-within-Gibbs | 1.0030 | 614 | 1003 | - | 0 | 6000 exact inverse-Wishart draws, mean step accepted 6000 of 6000, random walk on `log_SIGMA_ADD` |
<!-- exact_diagnostics:end -->

<!-- defect:start -->
| run | per chain | mean of `omega_log_cholesky_1_0` ± MCSE | from the reference (errors) |
|---|---:|---:|---:|
| NUTS at `68371ab4` (record) | 1000 + 16000 | -0.00357 ± 0.00036 | -12.6 |
| NUTS now, this page's run | 300 + 600 | +0.00076 ± 0.00147 | -0.9 |
| exact-marginal random walk |  | +0.00209 ± 0.00027 |  |

![The NUTS defect](assets/nuts_defect-smoke.png)
<!-- defect:end -->

<!-- efficiency:start -->
| case | sampler | kept draws | subject passes after warm-up | smallest bulk ESS | median bulk ESS | smallest ESS per 1000 passes |
|---|---|---:|---:|---:|---:|---:|
| linear-Gaussian | NUTS | 2400 | 5,844,960 (gradient) | 507 | 812 | 0.087 |
| linear-Gaussian | Metropolis-within-Gibbs | 6000 | 1,980,000 (value) | 614 | 4450 | 0.310 |

![Effective draws per subject pass](assets/efficiency-smoke.png)
<!-- efficiency:end -->

<!-- oral:start -->
Full tier only: `just on-demand posterior-sampling`.
<!-- oral:end -->

<!-- evidence-tier: smoke -->
