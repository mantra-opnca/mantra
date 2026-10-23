# Simulation-estimation of population designs (issue #49)

On demand (`just design-simest`, the full tier: 200 keyed replicates per design). The report is
stamped with the revision it ran at. `README.smoke.md` is the every-commit slice (6 replicates, three
scenarios).

A design's information predicts how well the parameters will be estimated. This study simulates the
studies the designs describe and fits them, with no other way to the answer.

**How it runs.** `validation/scripts/design_simest_evidence.py` runs the real `mantra design-sampling`
CLI with `simulation_estimation` on each scenario. The baseline, rounded (where an allocation is
searched), selected and reference designs are each:
* materialized as the event document a study would run;
* simulated from the truth on common random numbers (the same random effects per subject id, the
  same residual per record);
* fitted replicate by replicate with the default `Rtr` from a start 20% away.

Every replicate stays in its denominator. Recovery is on each parameter's chart coordinate. Each
information operator's predicted SE sits beside the empirical SD, and each operator's predicted gain
over the baseline sits beside the realized one (`ln det` of the recovery parameters' covariance).

**Scenarios.** All are on the oral one-compartment model with combined error and IIV on CL, V and Ka
(CL-V correlated), unless noted.

| scenario | what varies |
|---|---|
| `base` | one group of 24, four movable samples in `(0, 24)` h; FO information with the Laplace and eta-zero operators as comparators |
| `sparse`, `rich` | three groups of 16 with two samples each (one schedule of two samples cannot inform eleven coordinates, and mantra refuses it as rank deficient); one group of 16 with six samples |
| `low_variability`, `high_variability` | Omega x 0.25 and residual SDs x 0.5; Omega x 4 and residual SDs x 2 |
| `allocation` | 30 subjects over three fixed elementary schedules: relaxed, rounded and exchanged allocations |
| `unbalanced` | two groups of 24 and 6, three movable samples each |
| `two_endpoint` | an indirect-response PK/PD model, concentration and response sampled alternately |
| `timing` | `base`, each sample taken at its design time plus a uniform error of up to 0.5 h |
| `misspecified` | `base`, simulated with CL 50% higher and Ka 40% lower than the design point; the designs for a narrow and a wide prior on log CL and log Ka are references |
| `laplace` | the Laplace expected information as the search's operator (256 virtual subjects; FO criterion as the Hessian model; re-evaluated on fresh draws), against the FO-optimal design |

## Denominators

<!-- denominators:start -->
| scenario | design | groups: size, times (h) | criterion | converged | covariance | boundary or runaway | failed |
|---|---|---|---:|---:|---:|---:|---:|
| `base` | baseline | g n=24: 0.50, 2.00, 6.00, 12.00 | 42.640 | 194/200 | 194 | 18 | 0 |
| `base` | selected | g n=24: 0.22, 2.76, 7.39, 17.09 | 44.746 | 194/200 | 194 | 5 | 0 |
| `sparse` | baseline | a n=16: 0.50, 4.00; b n=16: 1.00, 8.00; c n=16: 2.00, 12.00 | 27.542 | 57/200 | 52 | 39 | 0 |
| `sparse` | selected | a n=16: 0.19, 23.05; b n=16: 0.37, 1.27; c n=16: 3.88, 13.67 | 39.814 | 51/200 | 51 | 4 | 0 |
| `rich` | baseline | g n=16: 0.50, 1.00, 2.00, 4.00, 8.00, 12.00 | 41.940 | 193/200 | 193 | 20 | 0 |
| `rich` | selected | g n=16: 0.22, 1.88, 3.55, 4.67, 15.73, 15.73 | 44.955 | 191/200 | 191 | 7 | 0 |
| `low_variability` | baseline | g n=24: 0.50, 2.00, 6.00, 12.00 | 50.647 | 200/200 | 200 | 38 | 0 |
| `low_variability` | selected | g n=24: 0.23, 3.02, 7.77, 17.04 | 52.827 | 200/200 | 200 | 10 | 0 |
| `high_variability` | baseline | g n=24: 0.50, 2.00, 6.00, 12.00 | 35.062 | 133/200 | 133 | 11 | 0 |
| `high_variability` | selected | g n=24: 0.21, 2.42, 7.04, 17.24 | 37.206 | 100/200 | 100 | 2 | 0 |
| `allocation` | baseline | early n=10: 0.50, 1.00, 2.00; middle n=10: 2.00, 6.00, 10.00; late n=10: 8.00, 16.00, 23.00 | 38.869 | 133/200 | 133 | 22 | 0 |
| `allocation` | rounded | early n=9: 0.50, 1.00, 2.00; middle n=14: 2.00, 6.00, 10.00; late n=7: 8.00, 16.00, 23.00 | 39.096 | 132/200 | 132 | 28 | 0 |
| `allocation` | selected | early n=9: 0.50, 1.00, 2.00; middle n=15: 2.00, 6.00, 10.00; late n=6: 8.00, 16.00, 23.00 | 39.101 | 130/200 | 130 | 23 | 0 |
| `unbalanced` | baseline | a n=24: 0.50, 2.00, 8.00; b n=6: 1.00, 6.00, 12.00 | 35.752 | 185/200 | 185 | 58 | 0 |
| `unbalanced` | selected | a n=24: 0.22, 3.26, 13.45; b n=6: 4.30, 4.30, 24.00 | 43.700 | 151/200 | 151 | 6 | 0 |
| `two_endpoint` | baseline | g n=24: 0.50, 2.00, 4.00, 8.00, 12.00, 24.00 | 51.699 | 200/200 | 200 | 0 | 0 |
| `two_endpoint` | selected | g n=24: 2.64, 1.62, 13.90, 6.62, 13.90, 19.99 | 52.457 | 200/200 | 200 | 0 | 0 |
| `timing` | baseline | g n=24: 0.50, 2.00, 6.00, 12.00 | 42.640 | 191/200 | 191 | 20 | 0 |
| `timing` | selected | g n=24: 0.22, 2.76, 7.39, 17.09 | 44.746 | 179/200 | 179 | 6 | 0 |
| `misspecified` | baseline | g n=24: 0.50, 2.00, 6.00, 12.00 | 42.640 | 172/200 | 172 | 47 | 0 |
| `misspecified` | selected | g n=24: 0.22, 2.76, 7.39, 17.09 | 44.746 | 160/200 | 160 | 24 | 0 |
| `misspecified` | reference:bayesian_narrow | g n=24: 0.23, 2.80, 7.51, 17.02 | 44.744 | 165/200 | 165 | 37 | 0 |
| `misspecified` | reference:bayesian_wide | g n=24: 0.15, 2.35, 6.41, 16.09 | 44.513 | 147/200 | 147 | 24 | 0 |
| `laplace` | baseline | g n=24: 0.50, 2.00, 6.00, 12.00 | 41.553 | 194/200 | 194 | 18 | 0 |
| `laplace` | selected | g n=24: 0.14, 2.20, 3.29, 15.26 | 43.470 | 174/200 | 174 | 7 | 0 |
| `laplace` | reference:first_order_optimum | g n=24: 0.22, 2.76, 7.39, 17.09 | 42.862 | 194/200 | 194 | 5 | 0 |
<!-- denominators:end -->

## Recovery of the fixed effects

<!-- recovery:start -->
| scenario | design | parameter | bias (converged) ± MC | bias (all returned) | RMSE | SD | SD / predicted SE | coverage ± MC | SD / mean fit SE |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| `base` | selected | `log_CL` | -0.0019 ± 0.0045 | -0.0012 | 0.0623 | 0.0624 | FO 0.97, Laplace 0.97, eta-zero 2.95 | 0.935 ± 0.017 | 1.00 |
| `base` | selected | `log_V` | +0.0001 ± 0.0044 | -0.0017 | 0.0611 | 0.0613 | FO 1.10, Laplace 0.93, eta-zero 1.56 | 0.890 ± 0.022 | 1.00 |
| `base` | selected | `log_Ka` | -0.0004 ± 0.0086 | -0.0026 | 0.1201 | 0.1204 | FO 1.18, Laplace 0.97, eta-zero 2.00 | 0.890 ± 0.022 | 1.02 |
| `sparse` | selected | `log_CL` | +0.0242 ± 0.0092 | +0.0643 | 0.0691 | 0.0654 | FO 0.98, Laplace 0.98 | 0.245 ± 0.030 | 0.98 |
| `sparse` | selected | `log_V` | +0.0216 ± 0.0102 | +0.0217 | 0.0751 | 0.0726 | FO 1.23, Laplace 0.98 | 0.225 ± 0.030 | 1.02 |
| `sparse` | selected | `log_Ka` | +0.0180 ± 0.0165 | -0.0129 | 0.1177 | 0.1175 | FO 0.99, Laplace 0.87 | 0.240 ± 0.030 | 0.95 |
| `rich` | selected | `log_CL` | -0.0075 ± 0.0053 | -0.0027 | 0.0737 | 0.0735 | FO 0.95, Laplace 0.93 | 0.910 ± 0.020 | 0.98 |
| `rich` | selected | `log_V` | -0.0013 ± 0.0046 | -0.0028 | 0.0636 | 0.0638 | FO 1.08, Laplace 0.95 | 0.905 ± 0.021 | 0.99 |
| `rich` | selected | `log_Ka` | -0.0136 ± 0.0104 | -0.0181 | 0.1443 | 0.1440 | FO 1.34, Laplace 0.97 | 0.815 ± 0.027 | 1.04 |
| `low_variability` | selected | `log_CL` | -0.0014 ± 0.0022 | -0.0014 | 0.0310 | 0.0311 | FO 0.96, Laplace 0.98 | 0.965 ± 0.013 | 1.00 |
| `low_variability` | selected | `log_V` | -0.0005 ± 0.0020 | -0.0005 | 0.0289 | 0.0289 | FO 1.02, Laplace 0.94 | 0.960 ± 0.014 | 1.01 |
| `low_variability` | selected | `log_Ka` | -0.0001 ± 0.0041 | -0.0001 | 0.0577 | 0.0578 | FO 1.01, Laplace 0.94 | 0.945 ± 0.016 | 1.01 |
| `high_variability` | selected | `log_CL` | -0.0115 ± 0.0137 | +0.0285 | 0.1365 | 0.1367 | FO 1.09, Laplace 1.06 | 0.475 ± 0.035 | 1.07 |
| `high_variability` | selected | `log_V` | +0.0020 ± 0.0157 | +0.0266 | 0.1562 | 0.1569 | FO 1.44, Laplace 0.98 | 0.440 ± 0.035 | 1.10 |
| `high_variability` | selected | `log_Ka` | +0.0026 ± 0.0273 | +0.0135 | 0.2718 | 0.2732 | FO 1.97, Laplace 0.98 | 0.310 ± 0.033 | 1.11 |
| `allocation` | selected | `log_CL` | -0.0089 ± 0.0068 | +0.0239 | 0.0780 | 0.0778 | FO 1.19, Laplace 1.11 | 0.605 ± 0.035 | 1.21 |
| `allocation` | selected | `log_V` | -0.0083 ± 0.0060 | +0.0086 | 0.0683 | 0.0681 | FO 1.08, Laplace 0.82 | 0.610 ± 0.034 | 0.96 |
| `allocation` | selected | `log_Ka` | -0.0035 ± 0.0160 | +0.0026 | 0.1819 | 0.1826 | FO 1.22, Laplace 0.96 | 0.585 ± 0.035 | 1.05 |
| `unbalanced` | selected | `log_CL` | +0.0011 ± 0.0053 | +0.0087 | 0.0646 | 0.0648 | FO 1.08, Laplace 1.07 | 0.700 ± 0.032 | 1.12 |
| `unbalanced` | selected | `log_V` | +0.0104 ± 0.0049 | +0.0062 | 0.0614 | 0.0607 | FO 1.14, Laplace 0.94 | 0.690 ± 0.033 | 1.02 |
| `unbalanced` | selected | `log_Ka` | +0.0060 ± 0.0087 | -0.0126 | 0.1067 | 0.1069 | FO 0.92, Laplace 0.83 | 0.740 ± 0.031 | 0.88 |
| `two_endpoint` | selected | `log_KEL` | -0.0016 ± 0.0041 | -0.0016 | 0.0577 | 0.0578 | FO 3.78, Laplace 0.96 | 0.415 ± 0.035 | 0.98 |
| `two_endpoint` | selected | `log_KIN` | -0.0082 ± 0.0059 | -0.0082 | 0.0838 | 0.0836 | FO 1.29, Laplace 1.04 | 0.875 ± 0.023 | 1.14 |
| `two_endpoint` | selected | `log_KOUT` | -0.0078 ± 0.0055 | -0.0078 | 0.0780 | 0.0778 | FO 1.28, Laplace 1.05 | 0.880 ± 0.023 | 1.15 |
| `two_endpoint` | selected | `log_IMAX` | +0.0195 ± 0.0071 | +0.0195 | 0.1025 | 0.1009 | FO 1.42, Laplace 1.15 | 0.840 ± 0.026 | 1.17 |
| `two_endpoint` | selected | `log_IC50` | +0.0354 ± 0.0160 | +0.0354 | 0.2285 | 0.2263 | FO 1.38, Laplace 1.10 | 0.850 ± 0.025 | 1.14 |
| `timing` | selected | `log_CL` | -0.0018 ± 0.0048 | +0.0027 | 0.0640 | 0.0641 | FO 1.00, Laplace 1.00 | 0.860 ± 0.025 | 1.03 |
| `timing` | selected | `log_V` | +0.0011 ± 0.0046 | +0.0014 | 0.0617 | 0.0618 | FO 1.11, Laplace 0.94 | 0.825 ± 0.027 | 1.01 |
| `timing` | selected | `log_Ka` | +0.0057 ± 0.0094 | +0.0049 | 0.1252 | 0.1254 | FO 1.23, Laplace 1.01 | 0.810 ± 0.028 | 1.03 |
| `misspecified` | selected | `log_CL` | -0.0035 ± 0.0050 | -0.0159 | 0.0627 | 0.0628 | FO 0.98, Laplace 0.98 | 0.775 ± 0.030 | 0.99 |
| `misspecified` | selected | `log_V` | -0.0123 ± 0.0109 | -0.0384 | 0.1381 | 0.1380 | FO 2.47, Laplace 2.10 | 0.510 ± 0.035 | 1.27 |
| `misspecified` | selected | `log_Ka` | -0.0023 ± 0.0143 | -0.0125 | 0.1805 | 0.1810 | FO 1.77, Laplace 1.46 | 0.590 ± 0.035 | 1.18 |
| `misspecified` | reference:bayesian_narrow | `log_CL` | -0.0041 ± 0.0049 | -0.0150 | 0.0623 | 0.0623 | FO 0.97, Laplace 0.97 | 0.800 ± 0.028 | 0.99 |
| `misspecified` | reference:bayesian_narrow | `log_V` | -0.0138 ± 0.0107 | -0.0391 | 0.1374 | 0.1371 | FO 2.45, Laplace 2.09 | 0.530 ± 0.035 | 1.27 |
| `misspecified` | reference:bayesian_narrow | `log_Ka` | -0.0045 ± 0.0138 | -0.0162 | 0.1771 | 0.1776 | FO 1.73, Laplace 1.43 | 0.620 ± 0.034 | 1.16 |
| `misspecified` | reference:bayesian_wide | `log_CL` | -0.0030 ± 0.0051 | -0.0194 | 0.0620 | 0.0621 | FO 0.96, Laplace 0.96 | 0.710 ± 0.032 | 0.99 |
| `misspecified` | reference:bayesian_wide | `log_V` | -0.0095 ± 0.0108 | -0.0473 | 0.1308 | 0.1309 | FO 2.39, Laplace 2.02 | 0.465 ± 0.035 | 1.20 |
| `misspecified` | reference:bayesian_wide | `log_Ka` | +0.0057 ± 0.0150 | -0.0147 | 0.1817 | 0.1822 | FO 1.94, Laplace 1.50 | 0.515 ± 0.035 | 1.17 |
| `laplace` | selected | `log_CL` | -0.0055 ± 0.0047 | +0.0024 | 0.0614 | 0.0614 | Laplace 0.93, FO 0.93 | 0.850 ± 0.025 | 0.95 |
| `laplace` | selected | `log_V` | +0.0044 ± 0.0043 | +0.0032 | 0.0561 | 0.0561 | Laplace 0.92, FO 1.09 | 0.825 ± 0.027 | 0.94 |
| `laplace` | selected | `log_Ka` | +0.0061 ± 0.0093 | +0.0013 | 0.1230 | 0.1232 | Laplace 1.01, FO 1.12 | 0.825 ± 0.027 | 1.02 |
<!-- recovery:end -->

![SD over predicted SE](assets/sd_over_predicted.png)

## Predicted and realized gains

<!-- gains:start -->
| scenario | design | predicted gain over the baseline (ln det) | realized ± approx. SE |
|---|---|---|---:|
| `base` | selected | FO +2.11, Laplace +1.31, eta-zero -0.09 | +7.08 ± 0.48 |
| `sparse` | selected | FO +12.27, Laplace +4.67 | +18.04 ± 0.91 |
| `rich` | selected | FO +3.02, Laplace +2.64 | +7.55 ± 0.48 |
| `low_variability` | selected | FO +2.18, Laplace +1.72 | +2.18 ± 0.47 |
| `high_variability` | selected | FO +2.14, Laplace +1.74 | +4.12 ± 0.62 |
| `allocation` | rounded | FO +0.23, Laplace +0.39 | -1.12 ± 0.58 |
| `allocation` | selected | FO +0.23, Laplace +0.43 | +0.11 ± 0.58 |
| `unbalanced` | selected | FO +7.95, Laplace +2.46 | +9.85 ± 0.52 |
| `two_endpoint` | selected | FO +0.76, Laplace -0.10 | +0.31 ± 0.40 |
| `timing` | selected | FO +2.11, Laplace +1.31 | +2.24 ± 0.49 |
| `misspecified` | selected | FO +2.11, Laplace +1.31 | +1.18 ± 0.52 |
| `misspecified` | reference:bayesian_narrow | FO +2.10, Laplace +1.29 | -1.15 ± 0.51 |
| `misspecified` | reference:bayesian_wide | FO +1.87, Laplace +1.37 | -1.95 ± 0.53 |
| `laplace` | selected | Laplace +1.92, FO -1.10 | +3.58 ± 0.49 |
| `laplace` | reference:first_order_optimum | Laplace +1.31, FO +2.11 | +7.08 ± 0.48 |
<!-- gains:end -->

## The Laplace search

<!-- laplace:start -->
|  | value |
|---|---:|
| Laplace criterion of the selected design, search draws | 43.4698 |
| the same design, fresh draws | 41.7532 |
| the baseline, fresh draws | 41.2334 |
<!-- laplace:end -->

## Reproduce

```sh
just on-demand design-simest      # the full tier, on a clean tree; commit the reports
just design-simest-smoke          # the every-commit slice
```

<!-- evidence-tier: full -->
