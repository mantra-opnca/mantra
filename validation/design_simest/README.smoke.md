# Simulation-estimation of population designs (issue #49)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just design-simest`; a smoke run never writes it.

<!-- denominators:start -->
| scenario | design | groups: size, times (h) | criterion | converged | covariance | boundary or runaway | failed |
|---|---|---|---:|---:|---:|---:|---:|
| `base` | baseline | g n=24: 0.50, 2.00, 6.00, 12.00 | 42.640 | 6/6 | 6 | 0 | 0 |
| `base` | selected | g n=24: 0.22, 2.76, 7.39, 17.09 | 44.746 | 5/6 | 5 | 0 | 0 |
| `allocation` | baseline | early n=10: 0.50, 1.00, 2.00; middle n=10: 2.00, 6.00, 10.00; late n=10: 8.00, 16.00, 23.00 | 38.869 | 4/6 | 4 | 0 | 0 |
| `allocation` | rounded | early n=9: 0.50, 1.00, 2.00; middle n=14: 2.00, 6.00, 10.00; late n=7: 8.00, 16.00, 23.00 | 39.096 | 3/6 | 3 | 0 | 0 |
| `allocation` | selected | early n=9: 0.50, 1.00, 2.00; middle n=15: 2.00, 6.00, 10.00; late n=6: 8.00, 16.00, 23.00 | 39.101 | 5/6 | 5 | 0 | 0 |
| `misspecified` | baseline | g n=24: 0.50, 2.00, 6.00, 12.00 | 42.640 | 5/6 | 5 | 0 | 0 |
| `misspecified` | selected | g n=24: 0.22, 2.76, 7.39, 17.09 | 44.746 | 5/6 | 5 | 0 | 0 |
| `misspecified` | reference:bayesian_narrow | g n=24: 0.23, 2.80, 7.51, 17.02 | 44.744 | 5/6 | 5 | 0 | 0 |
| `misspecified` | reference:bayesian_wide | g n=24: 0.15, 2.35, 6.41, 16.09 | 44.513 | 5/6 | 5 | 0 | 0 |
<!-- denominators:end -->

<!-- recovery:start -->
| scenario | design | parameter | bias (converged) ± MC | bias (all returned) | RMSE | SD | SD / predicted SE | coverage ± MC | SD / mean fit SE |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| `base` | selected | `log_CL` | +0.0057 ± 0.0109 | +0.0143 | 0.0224 | 0.0243 | FO 0.38, Laplace 0.32, eta-zero 1.15 | 0.833 ± 0.152 | 0.42 |
| `base` | selected | `log_V` | -0.0429 ± 0.0210 | -0.0479 | 0.0600 | 0.0470 | FO 0.84, Laplace 0.60, eta-zero 1.20 | 0.833 ± 0.152 | 0.79 |
| `base` | selected | `log_Ka` | -0.0419 ± 0.0493 | -0.0614 | 0.1072 | 0.1103 | FO 1.08, Laplace 0.79, eta-zero 1.83 | 0.667 ± 0.192 | 0.96 |
| `allocation` | selected | `log_CL` | -0.0013 ± 0.0328 | +0.0169 | 0.0656 | 0.0733 | FO 1.12, Laplace 1.10 | 0.833 ± 0.152 | 1.17 |
| `allocation` | selected | `log_V` | +0.0185 ± 0.0250 | +0.0257 | 0.0533 | 0.0559 | FO 0.89, Laplace 0.60 | 0.833 ± 0.152 | 0.80 |
| `allocation` | selected | `log_Ka` | -0.0229 ± 0.0848 | -0.0048 | 0.1711 | 0.1896 | FO 1.26, Laplace 0.96 | 0.833 ± 0.152 | 1.09 |
| `misspecified` | selected | `log_CL` | +0.0091 ± 0.0118 | +0.0009 | 0.0252 | 0.0263 | FO 0.41, Laplace 0.35 | 0.833 ± 0.152 | 0.45 |
| `misspecified` | selected | `log_V` | -0.1218 ± 0.0555 | -0.1294 | 0.1648 | 0.1241 | FO 2.22, Laplace 1.59 | 0.333 ± 0.192 | 1.02 |
| `misspecified` | selected | `log_Ka` | -0.1072 ± 0.0744 | -0.1047 | 0.1835 | 0.1665 | FO 1.63, Laplace 1.20 | 0.667 ± 0.192 | 1.03 |
| `misspecified` | reference:bayesian_narrow | `log_CL` | +0.0086 ± 0.0117 | -0.0013 | 0.0250 | 0.0262 | FO 0.41, Laplace 0.34 | 0.833 ± 0.152 | 0.45 |
| `misspecified` | reference:bayesian_narrow | `log_V` | -0.1225 ± 0.0557 | -0.1257 | 0.1656 | 0.1246 | FO 2.23, Laplace 1.60 | 0.333 ± 0.192 | 1.03 |
| `misspecified` | reference:bayesian_narrow | `log_Ka` | -0.1085 ± 0.0747 | -0.0979 | 0.1847 | 0.1671 | FO 1.62, Laplace 1.20 | 0.667 ± 0.192 | 1.03 |
| `misspecified` | reference:bayesian_wide | `log_CL` | +0.0095 ± 0.0115 | -0.0063 | 0.0249 | 0.0258 | FO 0.40, Laplace 0.33 | 0.833 ± 0.152 | 0.44 |
| `misspecified` | reference:bayesian_wide | `log_V` | -0.1164 ± 0.0746 | -0.1250 | 0.1893 | 0.1669 | FO 3.04, Laplace 2.17 | 0.333 ± 0.192 | 1.36 |
| `misspecified` | reference:bayesian_wide | `log_Ka` | -0.0854 ± 0.0879 | -0.0739 | 0.1954 | 0.1966 | FO 2.09, Laplace 1.46 | 0.667 ± 0.192 | 1.19 |
<!-- recovery:end -->

<!-- gains:start -->
| scenario | design | predicted gain over the baseline (ln det) | realized ± approx. SE |
|---|---|---|---:|
| `base` | selected | FO +2.11, Laplace +0.74, eta-zero -0.09 |  |
| `allocation` | rounded | FO +0.23, Laplace +0.61 |  |
| `allocation` | selected | FO +0.23, Laplace +0.69 |  |
| `misspecified` | selected | FO +2.11, Laplace +0.74 |  |
| `misspecified` | reference:bayesian_narrow | FO +2.10, Laplace +0.75 |  |
| `misspecified` | reference:bayesian_wide | FO +1.87, Laplace +0.56 |  |
<!-- gains:end -->

<!-- evidence-tier: smoke -->
