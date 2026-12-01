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
<!-- selection:end -->

<!-- cost:start -->
| stage or method | replicates | median (s) | max (s) | median structure fits |
|---|---:|---:|---:|---:|
| base model fit | 1 | 0.08 | 0.08 |  |
| draw bank build | 1 | 0.05 | 0.05 |  |
| full model on the bank (FFEM) | 1 | 0.09 | 0.09 |  |
| FREM on the bank | 1 | 0.05 | 0.05 |  |
| full model, refitted (FFEM) | 1 | 0.20 | 0.20 |  |
| FREM, refitted | 1 | 0.34 | 0.34 |  |
| draw stepwise | 1 | 0.39 | 0.39 | 28 |
| draw SCM+ | 1 | 0.31 | 0.31 | 22 |
| draw COSSAC-like | 1 | 0.12 | 0.12 | 6 |
| draw SAMBA-like | 1 | 0.07 | 0.07 | 2 |
| draw LASSO | 1 | 1.09 | 1.09 |  |
| draw AALASSO (PsN rule) | 1 | 1.26 | 1.26 |  |
| draw AALASSO (one-SE) | 1 | 1.21 | 1.21 |  |
| draw projpred (CV Gaussian) | 1 | 2.40 | 2.40 |  |
| draw projpred (CV Gaussian, best size) | 1 | 2.40 | 2.40 |  |
| stepwise, every structure refitted | 1 | 0.92 | 0.92 | 28 |
<!-- cost:end -->

<!-- cost_ratio:start -->
| scenario | on the bank | by model refits | bank method (s) | bank build + method (s) | refits (s) | refits / (bank build + method) |
|---|---|---|---:|---:|---:|---:|
| `smoke` | full model on the bank (FFEM) | full model, refitted (FFEM) | 0.09 | 0.14 | 0.20 | 1.5 |
| `smoke` | FREM on the bank | FREM, refitted | 0.05 | 0.11 | 0.34 | 3.2 |
| `smoke` | draw stepwise | stepwise, every structure refitted | 0.39 | 0.45 | 0.92 | 2.1 |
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
