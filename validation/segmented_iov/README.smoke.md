# Segmented IOV with inferred breakpoints (issue #293)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just segmented-iov-full`; a smoke run never writes it.

<!-- oracle:start -->
| Case | Subjects | Segmentations | Mixture term | Posterior over K | Cut inclusion | Laplace term per segmentation |
|---|---:|---:|---:|---:|---:|---:|
| iv | 3 | 114 | 1.9e-09 | 1.2e-10 | 1.2e-09 | 2.4e-07 |
| michaelis_menten | 3 | 24 | 7.4e-09 | 4.7e-10 | 1.7e-09 | 2.2e-08 |
<!-- oracle:end -->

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
| strong change | true cuts | 2 / 2 | +13% | -3% | -71% | -31% | – | 1 | 1.00 | 0.00 |
| strong change | segmented, law fixed | 2 / 2 | +13% | -5% | -17% | -41% | – | 2 | 1.00 | 1.00 |
| strong change | segmented, law fitted | 2 / 2 | +13% | -5% | -53% | -32% | 0 | 2 | 1.00 | 0.50 |
| strong change | profile/MAP | 2 / 2 | +14% | -4% | -100% | -18% | – | 0 | – | – |
| strong change | no IOV | 2 / 2 | +10% | +63% | +194% | – | – | 2 | 1.00 | – |
| no change | true cuts | 2 / 2 | +5% | -3% | +15% | +15% | – | 0 | – | – |
| no change | segmented, law fixed | 2 / 2 | +5% | -4% | +128% | -98% | – | 2 | 1.00 | 0.50 |
| no change | segmented, law fitted | 2 / 2 | +5% | -3% | +16% | +14% | 2 | 1 | 1.00 | 1.00 |
| no change | profile/MAP | 2 / 2 | +5% | -4% | +48% | -19% | – | 0 | – | – |
| no change | no IOV | 2 / 2 | +5% | -3% | +130% | – | – | 2 | 1.00 | – |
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
<!-- calibration:end -->

<!-- evidence-tier: smoke -->
