# PostRe's many-covariate stage: effect sizes (issue #318)

> **Smoke slice.** This page is the reduced run of this study at the current tree, rewritten by `just validation`. The full study is [`README.md`](README.md), regenerated on demand by `just postre-many`; a smoke run never writes it.

<!-- identity:start -->
| pair of readings | largest difference in an effect (complete data) |
|---|---:|
| full model and FREM on the bank | 5.51e-10 |
| full model and FREM, refitted | 4.51e-08 |
<!-- identity:end -->

<!-- effects:start -->
| scenario | method | true effect | estimates | bias along the truth's sign | RMSE | 95% coverage | intervals |
|---|---|---|---:|---:|---:|---:|---:|
| `smoke` | full model on the bank (FFEM) | none | 4 | +0.0000 | 0.0178 | 1.000 | 4 |
| `smoke` | full model on the bank (FFEM) | small | 2 | -0.0270 | 0.0293 | 1.000 | 2 |
| `smoke` | full model on the bank (FFEM) | large | 2 | -0.0028 | 0.0105 | 1.000 | 2 |
| `smoke` | FREM on the bank | none | 4 | +0.0000 | 0.0178 | 1.000 | 4 |
| `smoke` | FREM on the bank | small | 2 | -0.0270 | 0.0293 | 1.000 | 2 |
| `smoke` | FREM on the bank | large | 2 | -0.0028 | 0.0105 | 1.000 | 2 |
| `smoke` | full model, refitted (FFEM) | none | 4 | +0.0000 | 0.0182 | 1.000 | 4 |
| `smoke` | full model, refitted (FFEM) | small | 2 | -0.0267 | 0.0291 | 1.000 | 2 |
| `smoke` | full model, refitted (FFEM) | large | 2 | -0.0030 | 0.0108 | 1.000 | 2 |
| `smoke` | FREM, refitted | none | 4 | +0.0000 | 0.0182 | 1.000 | 4 |
| `smoke` | FREM, refitted | small | 2 | -0.0267 | 0.0291 | 1.000 | 2 |
| `smoke` | FREM, refitted | large | 2 | -0.0030 | 0.0108 | 1.000 | 2 |
| `smoke` | draw stepwise | none | 4 | +0.0000 | 0.0000 |  |  |
| `smoke` | draw stepwise | small | 2 | -0.0844 | 0.0844 |  |  |
| `smoke` | draw stepwise | large | 2 | +0.0095 | 0.0131 |  |  |
| `smoke` | draw SCM+ | none | 4 | +0.0000 | 0.0000 |  |  |
| `smoke` | draw SCM+ | small | 2 | -0.0844 | 0.0844 |  |  |
| `smoke` | draw SCM+ | large | 2 | +0.0095 | 0.0131 |  |  |
| `smoke` | draw COSSAC-like | none | 4 | +0.0000 | 0.0000 |  |  |
| `smoke` | draw COSSAC-like | small | 2 | -0.0530 | 0.0622 |  |  |
| `smoke` | draw COSSAC-like | large | 2 | +0.0074 | 0.0133 |  |  |
| `smoke` | draw SAMBA-like | none | 4 | +0.0000 | 0.0000 |  |  |
| `smoke` | draw SAMBA-like | small | 2 | -0.0530 | 0.0622 |  |  |
| `smoke` | draw SAMBA-like | large | 2 | +0.0074 | 0.0133 |  |  |
| `smoke` | stepwise, every structure refitted | none | 4 | +0.0000 | 0.0000 |  |  |
| `smoke` | stepwise, every structure refitted | small | 2 | -0.0844 | 0.0844 |  |  |
| `smoke` | stepwise, every structure refitted | large | 2 | +0.0096 | 0.0134 |  |  |
| `smoke` | COSSAC, Laplace refits | none | 4 | +0.0000 | 0.0000 |  |  |
| `smoke` | COSSAC, Laplace refits | small | 2 | -0.0528 | 0.0622 |  |  |
| `smoke` | COSSAC, Laplace refits | large | 2 | +0.0075 | 0.0136 |  |  |
| `smoke` | SAMBA, Laplace refits | none | 4 | +0.0000 | 0.0000 |  |  |
| `smoke` | SAMBA, Laplace refits | small | 2 | -0.0528 | 0.0622 |  |  |
| `smoke` | SAMBA, Laplace refits | large | 2 | +0.0075 | 0.0136 |  |  |
| `smoke` | covSAMBA, Laplace refits | none | 4 | +0.0000 | 0.0000 |  |  |
| `smoke` | covSAMBA, Laplace refits | small | 2 | -0.0528 | 0.0622 |  |  |
| `smoke` | covSAMBA, Laplace refits | large | 2 | +0.0075 | 0.0136 |  |  |
| `smoke` | COSSAC, SAEM + importance sampling | none | 4 | +0.0000 | 0.0000 |  |  |
| `smoke` | COSSAC, SAEM + importance sampling | small | 2 | -0.0531 | 0.0623 |  |  |
| `smoke` | COSSAC, SAEM + importance sampling | large | 2 | +0.0070 | 0.0140 |  |  |
| `smoke` | SAMBA, SAEM + importance sampling | none | 4 | +0.0000 | 0.0000 |  |  |
| `smoke` | SAMBA, SAEM + importance sampling | small | 2 | -0.0531 | 0.0623 |  |  |
| `smoke` | SAMBA, SAEM + importance sampling | large | 2 | +0.0070 | 0.0140 |  |  |
| `smoke` | covSAMBA, SAEM + importance sampling | none | 4 | +0.0000 | 0.0000 |  |  |
| `smoke` | covSAMBA, SAEM + importance sampling | small | 2 | -0.0531 | 0.0623 |  |  |
| `smoke` | covSAMBA, SAEM + importance sampling | large | 2 | +0.0070 | 0.0140 |  |  |
<!-- effects:end -->

<!-- selection:start -->
| scenario | method | planned | failed | TPR (pair) | FPR (pair) | exactly the truth |
|---|---|---:|---:|---:|---:|---:|
| `smoke` | draw stepwise | 1 | 0 | 0.500 | 0.000 | 0.000 |
| `smoke` | draw SCM+ | 1 | 0 | 0.500 | 0.000 | 0.000 |
| `smoke` | draw COSSAC-like | 1 | 0 | 0.750 | 0.000 | 0.000 |
| `smoke` | draw SAMBA-like | 1 | 0 | 0.750 | 0.000 | 0.000 |
| `smoke` | draw LASSO | 1 | 0 | 0.750 | 0.000 | 0.000 |
| `smoke` | draw AALASSO (PsN rule) | 1 | 0 | 1.000 | 0.000 | 1.000 |
| `smoke` | draw AALASSO (one-SE) | 1 | 0 | 0.500 | 0.000 | 0.000 |
| `smoke` | draw projpred (CV Gaussian) | 1 | 0 | 0.500 | 0.000 | 0.000 |
| `smoke` | draw projpred (CV Gaussian, best size) | 1 | 0 | 0.500 | 0.000 | 0.000 |
| `smoke` | stepwise, every structure refitted | 1 | 0 | 0.500 | 0.000 | 0.000 |
| `smoke` | COSSAC, Laplace refits | 1 | 0 | 0.750 | 0.000 | 0.000 |
| `smoke` | SAMBA, Laplace refits | 1 | 0 | 0.750 | 0.000 | 0.000 |
| `smoke` | covSAMBA, Laplace refits | 1 | 0 | 0.750 | 0.000 | 0.000 |
| `smoke` | COSSAC, SAEM + importance sampling | 1 | 0 | 0.750 | 0.000 | 0.000 |
| `smoke` | SAMBA, SAEM + importance sampling | 1 | 0 | 0.750 | 0.000 | 0.000 |
| `smoke` | covSAMBA, SAEM + importance sampling | 1 | 0 | 0.750 | 0.000 | 0.000 |
<!-- selection:end -->

<!-- conventional:start -->
| scenario | method | objective | runs | samples per subject | sample sets (median) | failed fits | failed proposals | runs whose selected fit carries a note | standard error of the selected objective (median) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `smoke` | COSSAC, Laplace refits | `LaplaceContinuous` | 1 | 10 | 4 | 0 | 0 | 0 |  |
| `smoke` | SAMBA, Laplace refits | `LaplaceContinuous` | 1 | 1 | 2 | 0 | 0 | 0 |  |
| `smoke` | covSAMBA, Laplace refits | `LaplaceContinuous` | 1 | 10 | 2 | 0 | 0 | 0 |  |
| `smoke` | COSSAC, SAEM + importance sampling | `ImportanceSamplingContinuous` | 1 | 10 | 4 | 0 | 0 | 1 | 0.084 |
| `smoke` | SAMBA, SAEM + importance sampling | `ImportanceSamplingContinuous` | 1 | 1 | 2 | 0 | 0 | 1 | 0.084 |
| `smoke` | covSAMBA, SAEM + importance sampling | `ImportanceSamplingContinuous` | 1 | 10 | 2 | 0 | 0 | 1 | 0.084 |
<!-- conventional:end -->

<!-- cost:start -->
| stage or method | replicates | median (s) | max (s) | median structure fits |
|---|---:|---:|---:|---:|
| base model fit | 1 | 0.26 | 0.26 |  |
| draw bank build | 1 | 0.12 | 0.12 |  |
| full model on the bank (FFEM) | 1 | 0.21 | 0.21 |  |
| FREM on the bank | 1 | 0.15 | 0.15 |  |
| full model, refitted (FFEM) | 1 | 0.86 | 0.86 |  |
| FREM, refitted | 1 | 1.58 | 1.58 |  |
| draw stepwise | 1 | 1.69 | 1.69 | 28 |
| draw SCM+ | 1 | 1.33 | 1.33 | 22 |
| draw COSSAC-like | 1 | 0.42 | 0.42 | 6 |
| draw SAMBA-like | 1 | 0.21 | 0.21 | 2 |
| draw LASSO | 1 | 5.58 | 5.58 |  |
| draw AALASSO (PsN rule) | 1 | 5.97 | 5.97 |  |
| draw AALASSO (one-SE) | 1 | 6.05 | 6.05 |  |
| draw projpred (CV Gaussian) | 1 | 11.12 | 11.12 |  |
| draw projpred (CV Gaussian, best size) | 1 | 11.12 | 11.12 |  |
| stepwise, every structure refitted | 1 | 6.44 | 6.44 | 28 |
| COSSAC, Laplace refits | 1 | 1.48 | 1.48 | 6 |
| SAMBA, Laplace refits | 1 | 0.37 | 0.37 | 2 |
| covSAMBA, Laplace refits | 1 | 0.47 | 0.47 | 2 |
| COSSAC, SAEM + importance sampling | 1 | 29.06 | 29.06 | 6 |
| SAMBA, SAEM + importance sampling | 1 | 8.36 | 8.36 | 2 |
| covSAMBA, SAEM + importance sampling | 1 | 8.71 | 8.71 | 2 |
<!-- cost:end -->

<!-- cost_ratio:start -->
| scenario | on the bank | by model refits | bank method (s) | bank build + method (s) | refits (s) | refits / (bank build + method) |
|---|---|---|---:|---:|---:|---:|
| `smoke` | full model on the bank (FFEM) | full model, refitted (FFEM) | 0.21 | 0.33 | 0.86 | 2.6 |
| `smoke` | FREM on the bank | FREM, refitted | 0.15 | 0.27 | 1.58 | 6.0 |
| `smoke` | draw stepwise | stepwise, every structure refitted | 1.69 | 1.80 | 6.44 | 3.6 |
| `smoke` | draw COSSAC-like | COSSAC, Laplace refits | 0.42 | 0.54 | 1.48 | 2.7 |
| `smoke` | draw SAMBA-like | SAMBA, Laplace refits | 0.21 | 0.33 | 0.37 | 1.1 |
<!-- cost_ratio:end -->

<!-- failures:start -->
| scenario | stage | replicates | count | named failure |
|---|---|---|---:|---:|
|  |  |  | 0 | none |
<!-- failures:end -->

<!-- figures:start -->
![Estimated against true effects, by effect-size estimator](assets/effects-smoke.png)

![RMSE of each method's effects by the truth's size](assets/error-smoke.png)

![Coverage of the 95% intervals](assets/coverage-smoke.png)

![Pair selection by method](assets/selection-smoke.png)

![Run time by method, on the bank and by model refits](assets/cost-smoke.png)
<!-- figures:end -->

<!-- evidence-tier: smoke -->
