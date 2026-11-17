# Causal exposure-response curves by the parametric g-formula (issue #281)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just causal-er`; a smoke run never writes it.

<!-- accuracy:start -->
**Dose-mediated confounding** (percentage points)

| method | ATE est. | ATE bias | ATE RMSE | R(e=1) est. | R(e=1) bias | R(e=1) RMSE | R(e=2) est. | R(e=2) bias | R(e=2) RMSE | failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ground truth (sampled trials) | 16.11 | — | — | 48.51 | — | — | 64.61 | — | — | — |
| MANTRA g-formula | 21.85 | 5.75 | 7.54 | 49.34 | 0.84 | 3.91 | 71.20 | 6.58 | 6.93 | 0/3 |
| Independent g-formula | 21.79 | 5.68 | 7.48 | 49.77 | 1.27 | 4.18 | 71.56 | 6.95 | 7.12 | 0/3 |
| gnls g-formula | 21.77 | 5.67 | 7.49 | 49.85 | 1.34 | 4.15 | 71.62 | 7.01 | 7.16 | 0/3 |
| Logistic (Early) | 24.48 | 8.37 | 8.60 | 65.62 | 17.11 | 17.14 | 90.09 | 25.48 | 25.50 | 0/3 |
| Logistic (SS) | 9.15 | -6.96 | 7.45 | 48.15 | -0.36 | 3.73 | 57.30 | -7.32 | 7.78 | 0/3 |
| Logistic (TAE) | 9.03 | -7.08 | 9.53 | 55.00 | 6.49 | 7.66 | 64.02 | -0.59 | 2.81 | 0/3 |
| Survival (Early) | 27.40 | 11.30 | 12.14 | 65.38 | 16.87 | 16.88 | 92.78 | 28.17 | 28.56 | 0/3 |
| Survival (SS) | 8.88 | -7.23 | 8.64 | 47.97 | -0.54 | 4.08 | 56.85 | -7.77 | 7.82 | 0/3 |
| Survival (TAE) | 5.57 | -10.53 | 13.48 | 54.99 | 6.48 | 7.80 | 60.56 | -4.05 | 5.75 | 0/3 |
| TV Survival | 7.19 | -8.92 | 10.14 | 51.63 | 3.13 | 5.58 | 58.82 | -5.79 | 5.95 | 0/3 |
| Adj. TV Survival | 12.43 | -3.67 | 8.76 | 53.40 | 4.90 | 7.25 | 65.84 | 1.23 | 3.20 | 0/3 |
| Frozen-mediator mutant | 9.52 | -6.59 | 7.02 | 26.36 | -22.15 | 22.59 | 35.88 | -28.74 | 28.82 | 0/3 |
| Current-exposure mutant | 20.68 | 4.57 | 6.50 | 47.70 | -0.81 | 4.38 | 68.38 | 3.76 | 3.99 | 0/3 |
| *paper ground truth* | *16.58* | — | — | *48.06* | — | — | *64.64* | — | — | — |
| *paper G-formula* | *15.32* | *-1.27* | *5.67* | *47.76* | *-0.30* | *3.69* | *63.08* | *-1.56* | *6.02* | — |

**PK-mediated confounding** (percentage points)

| method | ATE est. | ATE bias | ATE RMSE | R(e=1) est. | R(e=1) bias | R(e=1) RMSE | R(e=2) est. | R(e=2) bias | R(e=2) RMSE | failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ground truth (sampled trials) | -13.88 | — | — | 70.64 | — | — | 56.76 | — | — | — |
| MANTRA g-formula | -15.70 | -1.82 | 5.71 | 68.20 | -2.44 | 6.05 | 52.50 | -4.26 | 11.74 | 0/3 |
| Independent g-formula | -15.65 | -1.77 | 5.54 | 68.45 | -2.19 | 5.19 | 52.80 | -3.96 | 10.68 | 0/3 |
| gnls g-formula | -14.37 | -0.49 | 6.68 | 68.74 | -1.90 | 5.11 | 54.38 | -2.39 | 11.55 | 0/3 |
| Logistic (Early) | -17.50 | -3.63 | 23.29 | 63.53 | -7.11 | 8.57 | 46.03 | -10.74 | 29.76 | 0/3 |
| Logistic (SS) | -18.80 | -4.93 | 31.74 | 54.47 | -16.17 | 22.82 | 35.66 | -21.10 | 26.04 | 0/3 |
| Logistic (TAE) | -51.82 | -37.95 | 40.19 | 78.46 | 7.82 | 8.50 | 26.64 | -30.12 | 31.71 | 0/3 |
| Survival (Early) | -19.30 | -5.42 | 14.55 | 60.31 | -10.33 | 11.08 | 41.01 | -15.75 | 23.54 | 0/3 |
| Survival (SS) | -17.46 | -3.59 | 25.21 | 51.97 | -18.67 | 22.31 | 34.50 | -22.26 | 25.67 | 0/3 |
| Survival (TAE) | -58.26 | -44.38 | 44.68 | 79.74 | 9.10 | 9.11 | 21.48 | -35.28 | 35.64 | 0/3 |
| TV Survival | -35.82 | -21.94 | 25.48 | 73.22 | 2.59 | 2.79 | 37.40 | -19.36 | 23.18 | 0/3 |
| Adj. TV Survival | -32.16 | -18.28 | 22.12 | 76.36 | 5.72 | 6.56 | 44.21 | -12.56 | 15.63 | 0/3 |
| Frozen-mediator mutant | -13.44 | 0.44 | 4.14 | 72.13 | 1.50 | 5.34 | 58.70 | 1.94 | 9.36 | 0/3 |
| Current-exposure mutant | -16.28 | -2.40 | 5.52 | 67.95 | -2.69 | 5.26 | 51.68 | -5.09 | 10.73 | 0/3 |
| *paper ground truth* | *-15.36* | — | — | *70.79* | — | — | *55.43* | — | — | — |
| *paper G-formula* | *-15.04* | *0.32* | *5.12* | *70.78* | *-0.01* | *3.03* | *55.74* | *0.31* | *5.43* | — |
<!-- accuracy:end -->

<!-- agreement:start -->
| scenario | level | replicates | mean MANTRA − oracle (pp) | max abs (pp) | RMS z |
|---|---:|---:|---:|---:|---:|
| Dose-mediated confounding | 1 | 3 | -0.430 | 1.09 | 1.23 |
| Dose-mediated confounding | 2 | 3 | -0.366 | 1.08 | 1.28 |
| PK-mediated confounding | 1 | 3 | -0.256 | 1.19 | 1.00 |
| PK-mediated confounding | 2 | 3 | -0.301 | 1.48 | 1.14 |
<!-- agreement:end -->

<!-- extras:start -->
| fixture | method | R(e=1) bias | R(e=2) bias | ATE bias | ATE RMSE |
|---|---|---:|---:|---:|---:|
| no time-varying confounding | MANTRA g-formula | -4.36 | -10.54 | -6.18 | 6.18 |
| no time-varying confounding | TV Survival | -3.32 | -11.37 | -8.05 | 8.05 |
| no time-varying confounding | Adj. TV Survival | -2.69 | -11.20 | -8.52 | 8.52 |
| sparse PK | MANTRA g-formula | -2.65 | 3.28 | 5.93 | 5.93 |
| sparse PK | Adj. TV Survival | -1.94 | -1.40 | 0.53 | 0.53 |
| missing biomarker + censoring | MANTRA g-formula | -2.91 | -7.13 | -4.22 | 4.22 |
| missing biomarker + censoring | Adj. TV Survival | -2.43 | -10.06 | -7.63 | 7.63 |

Positivity stress (fraction of intervals with support; MANTRA bias in pp):

| gamma_B | supported e=0.5 | supported e=1 | supported e=1.5 | supported e=2 | supported e=2.5 | bias e=1 | bias e=2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.80 | 1.00 | 0.90 | 0.80 | 0.20 | -1.09 | -3.99 |
| 4 | 0.80 | 1.00 | 0.80 | 0.60 | 0.10 | 5.09 | -4.55 |
| 8 | 0.90 | 0.90 | 0.50 | 0.20 | 0.00 | 1.99 | -1.70 |
| 12 | 1.00 | 0.70 | 0.30 | 0.00 | 0.00 | -4.29 | -10.98 |
<!-- extras:end -->

<!-- grid:start -->
| scenario | e=0.5 | e=1 | e=1.5 | e=2 | e=2.5 |
|---|---:|---:|---:|---:|---:|
| Dose-mediated confounding | +8.35 | +1.38 | -6.14 | -13.16 | -18.91 |
| PK-mediated confounding | +7.11 | +0.46 | -7.78 | -15.08 | -20.08 |
<!-- grid:end -->

<!-- denominators:start -->
| set | requested | succeeded | failed (stage) | imputed exposure RMS error |
|---|---:|---:|---|---:|
| Dose-mediated confounding | 3 | 3 | none | 1.28% |
| PK-mediated confounding | 3 | 3 | none | 1.31% |
| sparse PK | 1 | 1 | none | 7.22% |
| missing biomarker + censoring | 1 | 1 | none | 1.23% |
| forced failure (no events) | 1 | 0 | causal_er | — |
<!-- denominators:end -->

<!-- figures:start -->
![The dose-mediated natural course](assets/characteristics_dose-smoke.png)

![The PK-mediated natural course](assets/characteristics_pk-smoke.png)

![Curves by method, dose-mediated](assets/er_curves_dose-smoke.png)

![Curves by method, PK-mediated](assets/er_curves_pk-smoke.png)

![Cumulative risk by interval](assets/cumulative_risk-smoke.png)

![Bias and RMSE](assets/accuracy-smoke.png)

![Agreement with the independent g-formula and the frozen-mediator mutant](assets/agreement-smoke.png)

![Exposure support by biomarker tertile](assets/positivity-smoke.png)

![Positivity stress and exposure imputation](assets/extras-smoke.png)

![Discretization sensitivity](assets/grid_sensitivity-smoke.png)
<!-- figures:end -->

<!-- evidence-tier: smoke -->
