# Replicated recovery of a moving switch instant (issue #303)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just clocks-replicates`; a smoke run never writes it.

<!-- replicates-design:start -->
| Design | Value |
|---|---|
| subjects per replicate | 40 |
| samples per subject | 18, from 0.5 to 24 h |
| replicates per arm | 1 |
| seeds | 303000 + replicate |
| truth | `K` 0.3, `R` 5, `C` 0.05, `TLAG` 6, `SIGMA_PROP` 0.1, `omega_ETA_K` 0.09, `omega_ETA_T` 0.04 |
| start | `K` 0.24, `R` 4, `C` 0.04, `TLAG` 5.2, `SIGMA_PROP` 0.15, `omega_ETA_K` 0.15, `omega_ETA_T` 0.08 |
<!-- replicates-design:end -->

<!-- replicates-denominators:start -->
| Arm | Replicates | Fit ran | Converged | Usable (converged, qualified uncertainty) | Not usable |
|---|---:|---:|---:|---:|---|
| kink, on its own data | 1 | 1 | 1 | 1 | — |
| jump data, smoothed model (width 0.5 h) | 1 | 1 | 1 | 1 | — |
<!-- replicates-denominators:end -->

<!-- replicates-parameters:start -->
| Arm | Parameter | Truth | Mean estimate | Relative bias | Relative RMSE | Wald 95% coverage (± Monte Carlo SE) | Mean z | SD of z |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| kink, on its own data | `K` | 0.3 | 0.3028 | +0.009 | 0.009 | 1/1 (1.00 ± 0.00) | +0.17 | — |
| kink, on its own data | `R` | 5 | 5.175 | +0.035 | 0.035 | 1/1 (1.00 ± 0.00) | +1.08 | — |
| kink, on its own data | `TLAG` | 6 | 6.189 | +0.032 | 0.032 | 1/1 (1.00 ± 0.00) | +1.04 | — |
| kink, on its own data | `SIGMA_PROP` | 0.1 | 0.09837 | -0.016 | 0.016 | 1/1 (1.00 ± 0.00) | -0.59 | — |
| kink, on its own data | `omega_ETA_K` | 0.09 | 0.1221 | +0.356 | 0.356 | 1/1 (1.00 ± 0.00) | +1.17 | — |
| kink, on its own data | `omega_ETA_T` | 0.04 | 0.03371 | -0.157 | 0.157 | 1/1 (1.00 ± 0.00) | -0.79 | — |
| jump data, smoothed model (width 0.5 h) | `K` | 0.3 | 0.3033 | +0.011 | 0.011 | 1/1 (1.00 ± 0.00) | +0.19 | — |
| jump data, smoothed model (width 0.5 h) | `R` | 5 | 5.118 | +0.024 | 0.024 | 1/1 (1.00 ± 0.00) | +1.44 | — |
| jump data, smoothed model (width 0.5 h) | `C` | 0.05 | 0.04861 | -0.028 | 0.028 | 1/1 (1.00 ± 0.00) | -1.15 | — |
| jump data, smoothed model (width 0.5 h) | `TLAG` | 6 | 6.217 | +0.036 | 0.036 | 1/1 (1.00 ± 0.00) | +1.26 | — |
| jump data, smoothed model (width 0.5 h) | `SIGMA_PROP` | 0.1 | 0.1001 | +0.001 | 0.001 | 1/1 (1.00 ± 0.00) | +0.05 | — |
| jump data, smoothed model (width 0.5 h) | `omega_ETA_K` | 0.09 | 0.1231 | +0.367 | 0.367 | 1/1 (1.00 ± 0.00) | +1.19 | — |
| jump data, smoothed model (width 0.5 h) | `omega_ETA_T` | 0.04 | 0.0307 | -0.232 | 0.232 | 1/1 (1.00 ± 0.00) | -1.33 | — |
<!-- replicates-parameters:end -->

<!-- replicates-figure:start -->
![Each parameter's (estimate - truth) / SE over the replicates, by arm](assets/switch_replicates-smoke.svg)
<!-- replicates-figure:end -->

<!-- evidence-tier: smoke -->
