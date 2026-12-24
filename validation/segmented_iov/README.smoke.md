# Segmented IOV with inferred breakpoints (issue #293)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just segmented-iov-full`; a smoke run never writes it.

<!-- oracle:start -->
| Case | Subjects | Segmentations | Mixture term | Posterior over K | Cut inclusion | Laplace term per segmentation |
|---|---:|---:|---:|---:|---:|---:|
| iv | 3 | 114 | 1.9e-09 | 1.2e-10 | 1.2e-09 | 2.4e-07 |
| michaelis_menten | 3 | 24 | 7.4e-09 | 4.7e-10 | 1.7e-09 | 2.2e-08 |
<!-- oracle:end -->

<!-- exact:start -->
| Case | Computed by | Subjects | Segmentations | Mixture term | Posterior over K | Cut inclusion | Exact marginal per segmentation |
|---|---|---:|---:|---:|---:|---:|---:|
| linear_level | brute force | 6 | 138 | 5.3e-15 | 1.2e-15 | 8.3e-16 | 1.4e-14 |
| linear_level | product partition | 6 | – | 1.8e-15 | 7.8e-16 | 1.8e-15 | – |
| linear_slope | brute force | 6 | 138 | 3.8e-13 | 9.2e-14 | 5.9e-14 | 3.7e-12 |
<!-- exact:end -->

<!-- design:start -->
2 replicates of 24 subjects per scenario; a false positive or negative is a Bayes factor for a change at least, or below, 3.
<!-- design:end -->

<!-- figure:start -->
![Segmented IOV calibration](assets/calibration-smoke.png)
<!-- figure:end -->

<!-- arms:start -->
| Scenario | Arm | Converged | CL bias | Sigma bias | omega^2 bias | pi^2 bias | Law at a vertex | Qualified Wald | CL coverage | pi coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | true cuts | 2 / 2 | +5% | +4% | -1% | +2% | – | 2 | 1.00 | 1.00 |
| base | segmented, law fixed | 2 / 2 | +5% | +5% | +10% | -7% | – | 2 | 1.00 | 1.00 |
| base | segmented, law fitted | 2 / 2 | +5% | +6% | +1% | +10% | 1 | 2 | 1.00 | 0.50 |
| base | profile/MAP | 2 / 2 | +7% | +5% | -92% | +91% | – | 0 | – | – |
| base | no IOV | 2 / 2 | +3% | +30% | +93% | – | – | 2 | 1.00 | – |
| base | smooth trend | 2 / 2 | +7% | +14% | +139% | – | – | 2 | 1.00 | – |
| strong change | true cuts | 2 / 2 | +13% | -3% | -71% | -31% | – | 1 | 1.00 | 0.00 |
| strong change | segmented, law fixed | 2 / 2 | +13% | -5% | -17% | -41% | – | 2 | 1.00 | 1.00 |
| strong change | segmented, law fitted | 2 / 2 | +13% | -5% | -53% | -32% | 0 | 2 | 1.00 | 0.50 |
| strong change | profile/MAP | 2 / 2 | +14% | -4% | -100% | -18% | – | 0 | – | – |
| strong change | no IOV | 2 / 2 | +10% | +63% | +194% | – | – | 2 | 1.00 | – |
| strong change | smooth trend | 2 / 2 | +6% | +37% | +262% | – | – | 2 | 1.00 | – |
| no change | true cuts | 2 / 2 | +5% | -3% | +15% | +15% | – | 0 | – | – |
| no change | segmented, law fixed | 2 / 2 | +5% | -4% | +128% | -98% | – | 2 | 1.00 | 0.50 |
| no change | segmented, law fitted | 2 / 2 | +5% | -3% | +16% | +14% | 2 | 1 | 1.00 | 1.00 |
| no change | profile/MAP | 2 / 2 | +5% | -4% | +48% | -19% | – | 0 | – | – |
| no change | no IOV | 2 / 2 | +5% | -3% | +130% | – | – | 2 | 1.00 | – |
| no change | smooth trend | 2 / 2 | +6% | -5% | +132% | – | – | 2 | 1.00 | – |
| beyond Kmax | true cuts | 2 / 2 | +5% | -6% | +56% | -3% | – | 2 | 1.00 | 1.00 |
| beyond Kmax | segmented, law fixed | 2 / 2 | +8% | +2% | -5% | +15% | – | 2 | 1.00 | 1.00 |
| beyond Kmax | segmented, law fitted | 2 / 2 | +8% | +1% | +7% | +5% | 0 | 2 | 1.00 | 1.00 |
| beyond Kmax | no IOV | 2 / 2 | -2% | +154% | +244% | – | – | 2 | 1.00 | – |
| beyond Kmax | Kmax 3, law fitted | 2 / 2 | +7% | -6% | +17% | +5% | 0 | 1 | 1.00 | 1.00 |
| censored | true cuts | 2 / 2 | +4% | +3% | -44% | -18% | – | 0 | – | – |
| censored | segmented, law fixed | 2 / 2 | +3% | +1% | -31% | -24% | – | 2 | 1.00 | 1.00 |
| censored | segmented, law fitted | 2 / 2 | +3% | +1% | -25% | -30% | 0 | 2 | 1.00 | 1.00 |
| censored | no IOV | 2 / 2 | +4% | +41% | +13% | – | – | 2 | 1.00 | – |
| irregular | true cuts | 2 / 2 | -2% | +5% | +11% | +30% | – | 2 | 1.00 | 1.00 |
| irregular | segmented, law fixed | 2 / 2 | -1% | +5% | +18% | +25% | – | 2 | 1.00 | 1.00 |
| irregular | segmented, law fitted | 2 / 2 | -2% | +6% | -28% | +77% | 0 | 2 | 1.00 | 0.50 |
| irregular | no IOV | 2 / 2 | -1% | +42% | +125% | – | – | 2 | 1.00 | – |
| small cohort | true cuts | 2 / 2 | -4% | +0% | -44% | +16% | – | 2 | 1.00 | 1.00 |
| small cohort | segmented, law fixed | 2 / 2 | -6% | +1% | -53% | +22% | – | 2 | 1.00 | 1.00 |
| small cohort | segmented, law fitted | 2 / 2 | -6% | +1% | -56% | +23% | 0 | 2 | 0.50 | 1.00 |
| small cohort | no IOV | 2 / 2 | -4% | +41% | +42% | – | – | 2 | 1.00 | – |
| high error | true cuts | 2 / 2 | -0% | -7% | -5% | +33% | – | 2 | 1.00 | 1.00 |
| high error | segmented, law fixed | 2 / 2 | -1% | -8% | +37% | +2% | – | 2 | 1.00 | 1.00 |
| high error | segmented, law fitted | 2 / 2 | -1% | -8% | +18% | +22% | 0 | 2 | 1.00 | 1.00 |
| high error | no IOV | 2 / 2 | -1% | +1% | +119% | – | – | 2 | 1.00 | – |
<!-- arms:end -->

<!-- detection:start -->
| Scenario | Count law | Subjects | Decidable | Prior on a change | Posterior, changed | Posterior, unchanged | False positive | False negative | MAP count right |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | fixed | 48 | 48 | 0.50 | 0.73 | 0.28 | 0.00 | 0.38 | 0.65 |
| base | fitted | 48 | 24 | 0.61 | 0.79 | 0.47 | 0.00 | 0.56 | 0.48 |
| strong change | fixed | 48 | 48 | 0.50 | 0.84 | 0.17 | 0.00 | 0.23 | 0.83 |
| strong change | fitted | 48 | 48 | 0.44 | 0.82 | 0.11 | 0.00 | 0.23 | 0.83 |
| no change | fixed | 48 | 48 | 0.50 | – | 0.50 | 0.00 | – | 0.98 |
| no change | fitted | 48 | 0 | 0.00 | – | 0.00 | – | – | 1.00 |
| beyond Kmax | fixed | 48 | 48 | 0.50 | 0.82 | 0.13 | 0.00 | 0.28 | 0.60 |
| beyond Kmax | fitted | 48 | 48 | 0.65 | 0.83 | 0.12 | 0.00 | 0.28 | 0.58 |
| censored | fixed | 48 | 48 | 0.50 | 0.75 | 0.37 | 0.08 | 0.33 | 0.73 |
| censored | fitted | 48 | 48 | 0.75 | 0.83 | 0.67 | 0.08 | 0.33 | 0.44 |
| irregular | fixed | 48 | 48 | 0.50 | 0.68 | 0.26 | 0.00 | 0.47 | 0.79 |
| irregular | fitted | 48 | 48 | 0.31 | 0.58 | 0.14 | 0.00 | 0.47 | 0.75 |
| small cohort | fixed | 40 | 40 | 0.50 | 0.75 | 0.22 | 0.00 | 0.32 | 0.72 |
| small cohort | fitted | 40 | 40 | 0.41 | 0.72 | 0.13 | 0.00 | 0.32 | 0.78 |
| high error | fixed | 48 | 48 | 0.50 | 0.64 | 0.42 | 0.03 | 0.68 | 0.69 |
| high error | fitted | 48 | 48 | 0.47 | 0.63 | 0.36 | 0.03 | 0.63 | 0.73 |
<!-- detection:end -->

<!-- calibration:start -->
| Scenario | Inclusion bin | Candidates | Mean inclusion probability | Share that were true cuts |
|---|---|---:|---:|---:|
| base | [0.0, 0.2) | 105 | 0.11 | 0.10 |
| base | [0.2, 0.4) | 16 | 0.26 | 0.38 |
| base | [0.4, 0.6) | 10 | 0.48 | 0.50 |
| base | [0.6, 0.8) | 2 | 0.70 | 1.00 |
| base | [0.8, 1.0) | 11 | 0.93 | 1.00 |
| strong change | [0.0, 0.2) | 109 | 0.07 | 0.07 |
| strong change | [0.2, 0.4) | 8 | 0.25 | 0.12 |
| strong change | [0.4, 0.6) | 3 | 0.47 | 0.00 |
| strong change | [0.6, 0.8) | 3 | 0.65 | 0.33 |
| strong change | [0.8, 1.0) | 20 | 0.99 | 1.00 |
| no change | [0.0, 0.2) | 26 | 0.19 | 0.00 |
| no change | [0.2, 0.4) | 116 | 0.24 | 0.00 |
| no change | [0.4, 0.6) | 2 | 0.46 | 0.00 |
| beyond Kmax | [0.0, 0.2) | 91 | 0.07 | 0.24 |
| beyond Kmax | [0.2, 0.4) | 8 | 0.27 | 0.62 |
| beyond Kmax | [0.4, 0.6) | 4 | 0.53 | 0.75 |
| beyond Kmax | [0.6, 0.8) | 3 | 0.70 | 0.67 |
| beyond Kmax | [0.8, 1.0) | 36 | 0.99 | 0.97 |
| censored | [0.0, 0.2) | 97 | 0.12 | 0.13 |
| censored | [0.2, 0.4) | 20 | 0.27 | 0.10 |
| censored | [0.4, 0.6) | 10 | 0.47 | 0.30 |
| censored | [0.6, 0.8) | 5 | 0.72 | 0.80 |
| censored | [0.8, 1.0) | 12 | 0.98 | 1.00 |
| irregular | [0.0, 0.2) | 111 | 0.10 | 0.10 |
| irregular | [0.2, 0.4) | 16 | 0.26 | 0.12 |
| irregular | [0.4, 0.6) | 2 | 0.43 | 0.00 |
| irregular | [0.6, 0.8) | 2 | 0.71 | 1.00 |
| irregular | [0.8, 1.0) | 12 | 0.95 | 1.00 |
| small cohort | [0.0, 0.2) | 92 | 0.09 | 0.11 |
| small cohort | [0.2, 0.4) | 8 | 0.28 | 0.25 |
| small cohort | [0.4, 0.6) | 2 | 0.44 | 1.00 |
| small cohort | [0.6, 0.8) | 5 | 0.70 | 1.00 |
| small cohort | [0.8, 1.0) | 13 | 0.99 | 0.92 |
| high error | [0.0, 0.2) | 84 | 0.15 | 0.13 |
| high error | [0.2, 0.4) | 49 | 0.27 | 0.16 |
| high error | [0.4, 0.6) | 5 | 0.50 | 0.20 |
| high error | [0.6, 0.8) | 2 | 0.73 | 0.50 |
| high error | [0.8, 1.0) | 4 | 0.93 | 1.00 |
<!-- calibration:end -->

<!-- beyond_kmax:start -->
| Count law | Subjects with 3 true changes | Mean posterior at K = 2 | MAP count at K = 2 |
|---|---:|---:|---:|
| fixed | 9 | 0.60 | 0.56 |
| fitted | 9 | 0.67 | 0.67 |

Refitting each replicate with `Kmax = 3` lowers the objective by 9.7 on average, in 2 of 2 replicates.
<!-- beyond_kmax:end -->

<!-- critical_care:start -->
1 replicate(s) of 16 patients.

| Arm | Converged | CL bias | Renal exponent bias | Sigma bias | omega^2 bias | pi^2 bias |
|---|---:|---:|---:|---:|---:|---:|
| renal covariate only | 1 / 1 | +6% | -87% | +101% | +259% | – |
| control: covariate only, error-free labs | 1 / 1 | +8% | -30% | +93% | +247% | – |
| daily occasions | 1 / 1 | +5% | -92% | -17% | +250% | -61% |
| segmented, law fixed | 1 / 1 | +4% | -100% | -12% | +123% | +3% |
| segmented, law fitted | 1 / 1 | +2% | -102% | -13% | -100% | +93% |

| Count law | Patients changed | Unchanged | Posterior on a change, changed | Unchanged | Bayes factor >= 3, changed | Unchanged | Cut mass at the true change's dose |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed | 7 | 9 | 0.70 | 0.27 | 0.57 | 0.00 | 0.46 |
| fitted | 7 | 9 | 0.58 | 0.03 | 0.57 | 0.00 | 0.42 |
<!-- critical_care:end -->

<!-- critical_care_figure:start -->
![Critical-care profiles by arm](assets/critical-care-smoke.png)
<!-- critical_care_figure:end -->

<!-- imm_reference:start -->
| Filter | Filtered probability | Predictive log density | Predictive mean |
|---|---:|---:|---:|
| IMM, stable cohort support (19 points), p_jump 0 | 3.6e-14 | 1.7e-13 | 6.6e-14 |
| IMM, stable cohort support (19 points), p_jump 0.05 | 1.4e-14 | 1.0e-14 | 5.9e-14 |
| IMM, test cohort support (11 points), p_jump 0 | 3.9e-15 | 2.5e-14 | 1.1e-14 |
| IMM, test cohort support (11 points), p_jump 0.05 | 1.8e-15 | 4.2e-15 | 1.4e-14 |
<!-- imm_reference:end -->

<!-- imm:start -->
16 stable training patients, 8 test patients.

| Arm | Records scored | Log score | log CL error (RMSE) | Changes detected | Median delay (h) | Patients with a false switch |
|---|---:|---:|---:|---:|---:|---:|
| IMM, stable cohort support (19 points), p_jump 0 | 45 | -213.4 | 0.234 | 3 / 7 | 19.1 | 1 / 4 |
| IMM, stable cohort support (19 points), p_jump 0.05 | 45 | -119.0 | 0.229 | 4 / 7 | 17.5 | 3 / 4 |
| IMM, test cohort support (11 points), p_jump 0 | 45 | -92.6 | 0.181 | 1 / 7 | 31.2 | 1 / 4 |
| IMM, test cohort support (11 points), p_jump 0.05 | 45 | -83.8 | 0.171 | 1 / 7 | 20.8 | 1 / 4 |
| segmented mixture (prefixes) | 45 | -89.1 | 0.098 | 3 / 7 | 15.9 | 0 / 4 |
| no change, LaplaceContinuous (prefixes) | 45 | -101.8 | – | – | – | – |
<!-- imm:end -->

<!-- imm_figure:start -->
![IMM and segmented profiles](assets/imm-smoke.png)
<!-- imm_figure:end -->

<!-- ordered_time:start -->
Each count's term, `-ln p_K(y)`, and the error of each approximation against the exact integral:

| Design | Subject | K | Exact | Laplace error | AGQ (3 nodes) error | Mode on a record | Separated modes | Failed seeds |
|---|---|---:|---:|---:|---:|---|---:|---:|
| sparse | s0 | 1 | 7.694 | +0.441 | – | yes | 1 | 0 / 9 |
| sparse | s0 | 2 | 8.404 | -0.246 | – | yes | 1 | 30 / 36 |
| sparse | s1 | 1 | 8.631 | +0.096 | – | no | 0 | 0 / 9 |
| sparse | s1 | 2 | 8.640 | +0.891 | – | yes | 2 | 3 / 36 |
| sparse | s2 | 1 | 36.817 | -0.439 | – | no | 0 | 0 / 9 |
| sparse | s2 | 2 | 13.204 | -0.105 | – | no | 0 | 1 / 36 |

The mixture over counts, and its difference from the exact one:

| Design | Subject | Exact Stage 3 mixture | Laplace | Stage 1 (record grid) |
|---|---|---:|---:|---:|
| sparse | s0 | 7.075 | +0.044 | +0.050 |
| sparse | s1 | 9.328 | +0.342 | +0.120 |
| sparse | s2 | 14.814 | -0.105 | -1.281 |
<!-- ordered_time:end -->

<!-- evidence-tier: smoke -->
