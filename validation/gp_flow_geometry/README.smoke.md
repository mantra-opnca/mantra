<!-- evidence-tier: smoke -->

# Shared-field variational study: smoke run (issue #337)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just gp-flow-geometry`; a smoke run never writes it.

Two data sets a scenario, to show that every arm and figure works. The numbers are no result.

## Decision

Computed at `bf626eafb2`.

**Decision by the protocol's rule: go.**

| Check | Margin | Found | Met |
|---|---:|---:|---|
| Largest prediction difference, residual SDs, below | 0.1 | 0.00293 | yes |
| Lowest coverage of the 90% intervals, at least | 0.85 | field 91.7%, auc 87.5%, trough 87.5% | yes |
| Log density per record against no correction, nothing omitted, at least | -0.01 | -0.005 (-0.013 to +0.004) | yes |
| Share of data sets flagged: sparse above, rich not above | 0.5 | sparse 100.0%, rich 0.0% | yes |
| Gain per record over no correction under a saturable truth, interval above | 0 | +0.122 (+0.117 to +0.126) | yes |
| Evaluations saved by natural steps, at least | 0.2 | 94.6% | yes |

The process against the spline, log density per held-out record: saturable elimination +0.046 (+0.007 to +0.086); steep drop, outside the basis +0.344 (+0.015 to +0.673). By the rule a claim for the kernel itself is supported.

## Figures

![The correction recovered from one data set, by arm](assets/recovered-smoke.png)

![Gains by data set, coverage by quantity, and what the data say of the correction](assets/study-smoke.png)

## Every arm

| Truth | Arm | Fitted | Converged | 100 mg | 300 mg | 200 mg repeated | 600 mg | Correction | Log rate | AUC | Trough | KREF bias, % | SD of k bias, % | Median s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Draws of the prior | Gaussian process, others held | 2 of 2 | 2 | -0.804 | -1.26 | -1.81 | -1.75 | 91.7% | 91.7% | 87.5% | 87.5% | -0 | +0 | 4.5 |
| Draws of the prior | Mean field, others held | 2 of 2 | 2 | -0.808 | -1.26 | -1.83 | -1.74 | 33.3% | 33.3% | 12.5% | 25.0% | -0 | +0 | 1.1e+02 |
| Draws of the prior | Gaussian process | 2 of 2 | 2 | -0.985 | -1.2 | -2.29 | -1.9 | 91.7% | 83.3% | 37.5% | 37.5% | -6 | +13 | 27 |
| Nothing omitted | Gaussian process | 2 of 2 | 2 | -0.692 | -1.58 | -1.28 | -1.99 | 75.0% | 50.0% | 75.0% | 50.0% | +4 | -0 | 29 |
| Nothing omitted | Cubic spline | 2 of 2 | 2 | -0.693 | -1.6 | -1.28 | -2.22 | 75.0% | 50.0% | 62.5% | 50.0% | +2 | -0 | 57 |
| Nothing omitted | No correction | 2 of 2 | 2 | -0.709 | -1.54 | -1.29 | -1.96 |  |  |  |  | +5 | +0 | 0.16 |
| Saturable elimination | Gaussian process | 2 of 2 | 2 | -0.897 | -2.21 | -2.45 | -3.18 | 0.0% | 100.0% | 75.0% | 62.5% | -18 | -8 | 39 |
| Saturable elimination | Cubic spline | 2 of 2 | 2 | -0.901 | -2.22 | -2.57 | -3.04 | 0.0% | 91.7% | 100.0% | 75.0% | -14 | -9 | 79 |
| Saturable elimination | Network | 2 of 2 | 0 | -0.919 | -2.3 | -2.44 | -3.03 | 100.0% | 100.0% | 100.0% | 100.0% | -13 | +0 | 7.9e+02 |
| Saturable elimination | No correction | 2 of 2 | 2 | -1.09 | -2.31 | -2.53 | -3.44 |  |  |  |  | -43 | +55 | 0.18 |
| Saturable elimination | True mechanism | 2 of 2 | 2 | -0.896 | -2.21 | -2.38 | -2.93 |  |  |  |  | -2 | -10 | 4.4 |
| Fixed smooth curve | Gaussian process | 2 of 2 | 2 | -0.551 | -1.65 | -1.5 | -2.27 | 100.0% | 58.3% | 100.0% | 62.5% | +3 | -20 | 31 |
| Fixed smooth curve | Process, no anchor | 2 of 2 | 2 | -0.555 | -1.68 | -1.51 | -2.35 | 0.0% | 66.7% | 100.0% | 87.5% | +7 | -19 | 43 |
| Fixed smooth curve | No correction | 2 of 2 | 2 | -0.569 | -1.63 | -1.55 | -2.56 |  |  |  |  | -12 | -15 | 0.15 |
| Steep drop, outside the basis | Gaussian process | 2 of 2 | 2 | -0.615 | -2.13 | -2.24 | -2.9 | 25.0% | 66.7% | 50.0% | 75.0% | -8 | +8 | 30 |
| Steep drop, outside the basis | Cubic spline | 2 of 2 | 2 | -0.604 | -2.14 | -3.27 | -45.4 | 58.3% | 25.0% | 37.5% | 25.0% | +11 | +11 | 77 |
| Steep drop, outside the basis | No correction | 2 of 2 | 2 | -0.783 | -2.79 | -2.48 | -3.5 |  |  |  |  | -5 | +45 | 0.22 |
| Saturable, one dose and 4 samples | Gaussian process | 2 of 2 | 2 | -1.35 | -2.2 | -2.82 | -27.5 | 66.7% | 83.3% | 100.0% | 100.0% | -6 | +10 | 23 |
| Saturable, one dose and 4 samples | No correction | 2 of 2 | 2 | -1.48 | -3.42 | -16.8 | -129 |  |  |  |  | -27 | +21 | 0.11 |
| Saturable, one dose and 4 samples | True mechanism | 2 of 2 | 2 | -1.44 | -2.16 | -2.44 | -4.03 |  |  |  |  | +11 | +7 | 2.6 |

No fit failed.

## Paired gains

| Truth | Pair | Data sets | Trained range | 600 mg |
|---|---|---:|---:|---:|
| Draws of the prior | Gaussian process over Gaussian process, others held | 2 | -0.202 (-0.319 to -0.086) | -0.155 (-0.201 to -0.108) |
| Draws of the prior | Gaussian process over mean field, others held | 2 | -0.193 (-0.302 to -0.083) | -0.165 (-0.199 to -0.131) |
| Nothing omitted | Gaussian process over cubic spline | 2 | +0.006 (+0.005 to +0.007) | +0.226 (+0.026 to +0.427) |
| Nothing omitted | Gaussian process over no correction | 2 | -0.005 (-0.013 to +0.004) | -0.031 (-0.037 to -0.025) |
| Nothing omitted | Cubic spline over no correction | 2 | -0.011 (-0.019 to -0.003) | -0.257 (-0.463 to -0.051) |
| Saturable elimination | Gaussian process over cubic spline | 2 | +0.046 (+0.007 to +0.086) | -0.142 (-0.411 to +0.128) |
| Saturable elimination | Gaussian process over network | 2 | +0.035 (+0.013 to +0.058) | -0.157 (-0.612 to +0.298) |
| Saturable elimination | Gaussian process over no correction | 2 | +0.122 (+0.117 to +0.126) | +0.259 (-0.116 to +0.634) |
| Saturable elimination | Gaussian process over true mechanism | 2 | -0.025 (-0.045 to -0.005) | -0.250 (-0.599 to +0.100) |
| Saturable elimination | Cubic spline over no correction | 2 | +0.076 (+0.040 to +0.111) | +0.400 (+0.295 to +0.505) |
| Saturable elimination | Network over no correction | 2 | +0.087 (+0.068 to +0.105) | +0.416 (+0.335 to +0.496) |
| Saturable elimination | True mechanism over no correction | 2 | +0.147 (+0.122 to +0.172) | +0.509 (+0.483 to +0.534) |
| Fixed smooth curve | Gaussian process over process, no anchor | 2 | +0.011 (+0.003 to +0.019) | +0.085 (+0.016 to +0.154) |
| Fixed smooth curve | Gaussian process over no correction | 2 | +0.014 (+0.010 to +0.018) | +0.293 (+0.102 to +0.484) |
| Steep drop, outside the basis | Gaussian process over cubic spline | 2 | +0.344 (+0.015 to +0.673) | +42.542 (+2.143 to +82.941) |
| Steep drop, outside the basis | Gaussian process over no correction | 2 | +0.355 (+0.055 to +0.656) | +0.598 (+0.279 to +0.917) |
| Steep drop, outside the basis | Cubic spline over no correction | 2 | +0.012 (-0.016 to +0.040) | -41.944 (-82.662 to -1.226) |
| Saturable, one dose and 4 samples | Gaussian process over no correction | 2 | +5.123 (+4.037 to +6.208) | +101.098 (+61.149 to +141.047) |
| Saturable, one dose and 4 samples | Gaussian process over true mechanism | 2 | -0.109 (-0.179 to -0.040) | -23.492 (-45.461 to -1.523) |
| Saturable, one dose and 4 samples | True mechanism over no correction | 2 | +5.232 (+4.077 to +6.387) | +124.590 (+106.610 to +142.570) |

## Averaging over the posterior

| Truth | Arm | Data sets | Gain per record of averaging over the posterior |
|---|---|---:|---:|
| Draws of the prior | Gaussian process | 2 | -0.019 (-0.046 to +0.008) |
| Nothing omitted | Gaussian process | 2 | +0.002 (-0.001 to +0.006) |
| Nothing omitted | Cubic spline | 2 | -0.003 (-0.008 to +0.001) |
| Saturable elimination | Gaussian process | 2 | +0.390 (-0.006 to +0.786) |
| Saturable elimination | Cubic spline | 2 | +0.373 (-0.009 to +0.755) |
| Saturable elimination | Network | 2 | -0.038 (-0.054 to -0.021) |
| Fixed smooth curve | Gaussian process | 2 | +0.002 (-0.001 to +0.004) |
| Steep drop, outside the basis | Gaussian process | 2 | +0.113 (+0.017 to +0.209) |
| Steep drop, outside the basis | Cubic spline | 2 | +0.122 (+0.003 to +0.241) |
| Saturable, one dose and 4 samples | Gaussian process | 2 | +6.103 (+3.827 to +8.379) |

## Against the exact posterior

1 of 1 data sets have a reference of enough effective draws.

| Quantity | Exact posterior holds | Structured holds | Its SD over the exact | Mean field holds | Its SD over the exact  |
|---|---:|---:|---:|---:|---:|
| Correction | 100.0% | 100.0% | 0.967 | 50.0% | 0.272 |
| Typical AUC | 100.0% | 100.0% | 0.967 | 25.0% | 0.283 |
| Typical trough | 100.0% | 100.0% | 0.978 | 50.0% | 0.302 |

## What the data determine

| Truth | Four largest, unadjusted | Four largest, adjusted | Informed, unadjusted | Informed, adjusted | Flagged |
|---|---:|---:|---:|---:|---:|
| Draws of the prior | 7.5e+02, 2.4e+02, 35, 5.7 | 3.3e+02, 1.9e+02, 24, 4 | 4 | 3.5 | 0.0% |
| Nothing omitted | 8.6e+02, 2.3e+02, 38, 6.3 | 3.4e+02, 1.6e+02, 26, 3.8 | 4 | 4 | 0.0% |
| Saturable elimination | 1e+03, 4.3e+02, 83, 21 | 7.1e+02, 3.6e+02, 55, 13 | 5 | 4.5 | 0.0% |
| Fixed smooth curve | 7.2e+02, 2.3e+02, 31, 3.1 | 2.7e+02, 1.6e+02, 17, 1.6 | 4 | 4 | 0.0% |
| Steep drop, outside the basis | 7e+02, 2.3e+02, 38, 6 | 4.2e+02, 1.7e+02, 22, 3.7 | 4 | 4 | 0.0% |
| Saturable, one dose and 4 samples | 43, 2.1, 0.022, 0.00016 | 7.1, 0.58, 0.0068, 5.4e-05 | 2 | 1 | 100.0% |

## Evidence

| Arm | Data sets | Median effective draws | Bound less evidence, nats | -ln evidence less the process's |
|---|---:|---:|---:|---:|
| Gaussian process | 1 of 1 | 199 | 0.014 | reference |
| Cubic spline | 1 of 1 | 199 | 0.021 | +1.42 |
| Network | 1 of 1 | 2.38 | -3.5 | +4.72 |

## Natural steps and cost

A search that never came within the gap counts every evaluation it used. 1 of 1 data sets: natural steps came within the gap of the better end in a median of 23 evaluations, L-BFGS in 423; not reached in 0 and 1.

| Features | Subjects | Records | Draws | Seconds, one thread | Evaluations | Seconds each |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 20 | 240 | 12 | 3.24 | 37 | 0.087 |
