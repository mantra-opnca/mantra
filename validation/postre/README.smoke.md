# Likelihood-surface covariate identification (issue #318)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just postre-study`; a smoke run never writes it.

<!-- selection:start -->
| scenario | method | planned | failed or no selection | TPR (pair) | FPR (pair) | exactly the truth |
|---|---|---:|---:|---:|---:|---:|
| `null` | PostRe, arm G (Gaussian MAP) | 1 | 0 |  | 0.000 | 1.000 |
| `null` | PostRe, arm G, chi-square-scaled tolerance | 1 | 0 |  | 0.000 | 1.000 |
| `null` | PostRe, arm H (horseshoe) | 1 | 0 |  | 0.000 | 1.000 |
| `null` | stepwise, direct fits | 1 | 0 |  | 0.000 | 1.000 |
| `null` | EBE regression | 1 | 0 |  | 0.000 | 1.000 |
| `null` | Ooka et al. posterior summaries | 1 | 0 |  | 0.000 | 1.000 |
| `null` | score screen (#85) | 1 | 0 |  | 0.000 | 1.000 |
| `null` | COSSAC, Laplace refits (#365) | 1 | 0 |  | 0.000 | 1.000 |
| `null` | SAMBA, Laplace refits (#365) | 1 | 0 |  | 0.000 | 1.000 |
| `null` | covSAMBA, Laplace refits (#365) | 1 | 0 |  | 0.000 | 1.000 |
| `null` | COSSAC, SAEM + importance sampling (#365) | 1 | 0 |  | 0.000 | 1.000 |
| `null` | SAMBA, SAEM + importance sampling (#365) | 1 | 0 |  | 0.000 | 1.000 |
| `null` | covSAMBA, SAEM + importance sampling (#365) | 1 | 0 |  | 0.000 | 1.000 |
| `wt_power_075` | PostRe, arm G (Gaussian MAP) | 1 | 0 | 1.000 | 0.250 | 0.000 |
| `wt_power_075` | PostRe, arm G, chi-square-scaled tolerance | 1 | 0 | 1.000 | 0.000 | 1.000 |
| `wt_power_075` | PostRe, arm H (horseshoe) | 1 | 0 | 1.000 | 0.000 | 1.000 |
| `wt_power_075` | stepwise, direct fits | 1 | 0 | 0.000 | 0.250 | 0.000 |
| `wt_power_075` | EBE regression | 1 | 0 | 0.000 | 0.250 | 0.000 |
| `wt_power_075` | Ooka et al. posterior summaries | 1 | 0 | 0.000 | 0.250 | 0.000 |
| `wt_power_075` | score screen (#85) | 1 | 0 | 1.000 | 0.250 | 0.000 |
| `wt_power_075` | COSSAC, Laplace refits (#365) | 1 | 0 | 0.000 | 0.250 | 0.000 |
| `wt_power_075` | SAMBA, Laplace refits (#365) | 1 | 0 | 0.000 | 0.250 | 0.000 |
| `wt_power_075` | covSAMBA, Laplace refits (#365) | 1 | 0 | 0.000 | 0.250 | 0.000 |
| `wt_power_075` | COSSAC, SAEM + importance sampling (#365) | 1 | 0 | 0.000 | 0.250 | 0.000 |
| `wt_power_075` | SAMBA, SAEM + importance sampling (#365) | 1 | 0 | 0.000 | 0.250 | 0.000 |
| `wt_power_075` | covSAMBA, SAEM + importance sampling (#365) | 1 | 0 | 0.000 | 0.250 | 0.000 |
<!-- selection:end -->

<!-- fidelity:start -->
| refitted structures | median abs. error (nats) | max abs. error (nats) |
|---:|---:|---:|
| 6 | 5.77e-06 | 8.92e-06 |
<!-- fidelity:end -->

<!-- banks:start -->
| scenario | replicate | anchor - fit (nats) | reconciliation (rel.) | cold start (nats) | arm G qualified | arm H qualified | selection reversed by refit | failed stages |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `null` | 0 | 0.00e+00 | 0.0e+00 | 1.1e-07 | True | True | False | none |
| `wt_power_075` | 0 | 0.00e+00 | 0.0e+00 | 4.2e-08 | True | False | False | none |
<!-- banks:end -->

<!-- figures:start -->
![Pair recovery by scenario and method (95% Wilson intervals)](assets/recovery-smoke.png)

![Recycled against exact frozen-nuisance objective at every refitted structure](assets/fidelity-smoke.png)

![The CL~WT coefficient: recycled, frozen-nuisance fit and full refit, against the truth](assets/effect-smoke.png)
<!-- figures:end -->

<!-- evidence-tier: smoke -->
